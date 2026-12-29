#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Audio buffer processor for managing and synchronizing audio streams.

This module provides an AudioBufferProcessor that handles buffering and synchronization
of audio from both user input and bot output sources, with support for various audio
configurations and event-driven processing.
"""

import struct
import time
from dataclasses import dataclass

from loguru import logger

from pipecat.audio.recording.base_recording_storage import BaseRecordingStorage
from pipecat.audio.utils import (
    create_stream_resampler,
    interleave_stereo_audio,
    is_silence,
    mix_audio,
    mix_channels,
)
from pipecat.frames.frames import (
    AudioBufferStartRecordingFrame,
    AudioBufferStopRecordingFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputAudioRawFrame,
    StartFrame,
    TTSTextFrame,
    UserMuteStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.utils.deprecation import warn_deprecated
from pipecat.utils.errors import ErrorCategory

# How often audio is handed to storage when no buffer_size is given.
_STORAGE_BUFFER_SECS = 30

# Events superseded by on_user_turn_audio and on_bot_turn_audio.
_DEPRECATED_TURN_AUDIO_EVENTS = {
    "on_user_turn_audio_data": "on_user_turn_audio",
    "on_bot_turn_audio_data": "on_bot_turn_audio",
}


@dataclass
class TurnAudioData:
    """One speaker's audio for one conversation turn.

    Parameters:
        turn_number: The turn this audio belongs to.
        audio: Everything the speaker said during the turn, as raw PCM, with
            the pauses between their runs of speech left out.
        sample_rate: Sample rate of the audio in Hz.
        num_channels: Number of channels in the audio.
    """

    turn_number: int
    audio: bytes
    sample_rate: int
    num_channels: int


class AudioBufferProcessor(FrameProcessor):
    """Processes and buffers audio frames from both input (user) and output (bot) sources.

    This processor manages audio buffering and synchronization, providing both merged and
    track-specific audio access through event handlers. It supports various audio configurations
    including sample rate conversion and mono/stereo output.

    Events:

    - on_audio_data: Triggered when buffer_size is reached, providing merged audio
    - on_track_audio_data: Triggered when buffer_size is reached, providing separate tracks
    - on_user_turn_audio: Triggered when a turn ends, providing a :class:`TurnAudioData` with
      everything the user said during it
    - on_bot_turn_audio: Triggered when a turn ends, providing a :class:`TurnAudioData` with
      everything the bot said during it
    - on_bot_utterance: Triggered when a bot voice segment ends, providing the
      spoken text and its byte-accurate [start_ms, end_ms] span (and per-word
      spans) measured against the recorded audio timeline
    - on_recording_started: Triggered when recording starts (state transitions to active)
    - on_recording_stopped: Triggered after recording stops and the final audio has been
      emitted
    - on_recording_stored: Triggered once a recording is stored, with where it was stored.
      Only with ``storage``
    - on_user_turn_audio_data: Triggered when the user stops speaking, providing that run of
      speech

      .. deprecated:: 1.8.0
          Use ``on_user_turn_audio`` instead. Will be removed in 2.0.0.

    - on_bot_turn_audio_data: Triggered when the bot stops speaking, providing that run of
      speech

      .. deprecated:: 1.8.0
          Use ``on_bot_turn_audio`` instead. Will be removed in 2.0.0.

    Storage:

    Given a ``storage``, such as
    :class:`~pipecat.audio.recording.s3.S3RecordingStorage`, the processor
    stores each recording while the call runs: from when recording starts
    until it stops, including when the pipeline ends or is cancelled. Audio
    is handed to the storage every ``buffer_size`` bytes, or every 30 seconds
    when ``buffer_size`` is 0, which is also when ``on_audio_data`` and
    ``on_track_audio_data`` fire. Uploads run in the background, so stopping
    doesn't wait for them, and ``on_recording_stored`` fires once each
    recording is stored. Cleanup waits up to the storage's
    ``cleanup_timeout_secs`` (60 by default) for the last one, then aborts
    it. If the storage fails, the recording is discarded and a non-fatal
    error is pushed upstream.

    Audio handling:

    - Mono output (num_channels=1): User and bot audio are mixed
    - Stereo output (num_channels=2): User audio on left, bot audio on right
    - Automatic resampling of incoming audio to match desired sample_rate
    - Silence insertion for non-continuous audio streams
    - Buffer synchronization between user and bot audio
    """

    def __init__(
        self,
        *,
        sample_rate: int | None = None,
        num_channels: int = 1,
        buffer_size: int = 0,
        enable_turn_audio: bool = False,
        auto_start_recording: bool = False,
        storage: BaseRecordingStorage | None = None,
        **kwargs,
    ):
        """Initialize the audio buffer processor.

        Args:
            sample_rate: Desired output sample rate. If None, uses source rate.
            num_channels: Number of channels (1 for mono, 2 for stereo). Defaults to 1.
            buffer_size: Size in bytes both tracks must reach before triggering
                events. 0 for no buffering, or 30 seconds of audio when
                ``storage`` is set.
            enable_turn_audio: Whether turn audio event handlers should be triggered.
            auto_start_recording: Whether to start recording automatically when
                the pipeline starts, without requiring a call to
                :meth:`start_recording` or an ``AudioBufferStartRecordingFrame``.
            storage: Where to store each recording while the call runs.
            **kwargs: Additional arguments passed to parent class.
        """
        super().__init__(**kwargs)
        self._init_sample_rate = sample_rate
        self._sample_rate = 0
        self._audio_buffer_size_1s = 0
        self._num_channels = num_channels
        self._buffer_size = buffer_size
        self._enable_turn_audio = enable_turn_audio
        self._auto_start_recording = auto_start_recording
        self._storage = storage
        if storage:
            storage.add_event_handler("on_recording_stored", self._on_recording_stored)
            storage.add_event_handler("on_recording_error", self._on_recording_error)

        self._user_audio_buffer = bytearray()
        self._bot_audio_buffer = bytearray()

        self._user_speaking = False
        self._bot_speaking = False
        # Audio for the run of speech in progress, folded into the turn buffer
        # once the speaker stops.
        self._user_turn_audio_buffer = bytearray()
        self._bot_turn_audio_buffer = bytearray()
        # Everything each speaker has said so far in the current turn.
        self._user_turn_audio = bytearray()
        self._bot_turn_audio = bytearray()
        self._turn_tracker_attached = False

        # Tracks whether to apply a fade-in to the next non-silence bot audio frame.
        # Set True on BotStartedSpeakingFrame so the first speech chunk of each new
        # utterance fades in, eliminating the 0→amplitude click at sentence boundaries.
        self._bot_needs_fade_in: bool = False

        self._recording = False

        self._input_resampler = create_stream_resampler()
        self._output_resampler = create_stream_resampler()
        self._last_user_buffer_update_time: float | None = None
        self._last_bot_buffer_update_time: float | None = None

        # --- Byte-accurate bot-utterance boundary capture --------------------
        # Recording position is measured in BOT-TRACK bytes (mono, 16-bit). The
        # user and bot buffers are kept length-synced (silence-padded), so a
        # bot-track byte offset equals the offset into the final merged .wav.
        # ``_bot_track_emitted`` accumulates the bot-track length of every
        # flushed on_audio_data chunk so positions survive the periodic buffer
        # resets (buffer_size flush). Boundaries are taken from where audio is
        # actually written — never wall-clock — so they line up with the .wav
        # to the sample, and the bot-stop VAD tail is excluded.
        self._bot_track_emitted: int = 0
        self._utt_active: bool = False
        self._utt_pending_start: bool = False
        self._utt_start_bytes: int | None = None
        self._utt_end_bytes: int = 0
        self._utt_words: list[dict] = []

        self._register_event_handler("on_audio_data")
        self._register_event_handler("on_track_audio_data")
        self._register_event_handler("on_user_turn_audio_data")
        self._register_event_handler("on_bot_turn_audio_data")
        self._register_event_handler("on_bot_utterance")
        self._register_event_handler("on_user_turn_audio")
        self._register_event_handler("on_bot_turn_audio")
        self._register_event_handler("on_recording_started")
        self._register_event_handler("on_recording_stopped")
        self._register_event_handler("on_recording_stored")

    def add_event_handler(self, event_name: str, handler):
        """Add an event handler for the specified event.

        Args:
            event_name: The name of the event to handle.
            handler: The function to call when the event occurs.
        """
        replacement = _DEPRECATED_TURN_AUDIO_EVENTS.get(event_name)
        if replacement:
            warn_deprecated(
                f"`{event_name}` is deprecated since 1.8.0 and will be removed in 2.0.0. "
                f"Use `{replacement}` instead.",
                stacklevel=2,
            )
        super().add_event_handler(event_name, handler)

    @property
    def sample_rate(self) -> int:
        """Current sample rate of the audio processor.

        Returns:
            The sample rate in Hz.
        """
        return self._sample_rate

    @property
    def num_channels(self) -> int:
        """Number of channels in the audio output.

        Returns:
            Number of channels (1 for mono, 2 for stereo).
        """
        return self._num_channels

    def has_audio(self) -> bool:
        """Check if either user or bot audio buffers contain data.

        Returns:
            True if either buffer contains audio data.
        """
        return self._buffer_has_audio(self._user_audio_buffer) or self._buffer_has_audio(
            self._bot_audio_buffer
        )

    def merge_audio_buffers(self) -> bytes:
        """Merge user and bot audio buffers into a single audio stream.

        For mono output, audio is mixed. For stereo output, user audio is placed
        on the left channel and bot audio on the right channel.

        Returns:
            Mixed audio data as bytes.
        """
        if self._num_channels == 1:
            return mix_audio(bytes(self._user_audio_buffer), bytes(self._bot_audio_buffer))
        elif self._num_channels == 2:
            return interleave_stereo_audio(
                bytes(self._user_audio_buffer), bytes(self._bot_audio_buffer)
            )
        else:
            return b""

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the processor.

        Args:
            setup: Configuration object containing setup parameters.
        """
        await super().setup(setup)
        self._sample_rate = self._init_sample_rate or setup.audio_out_sample_rate
        self._audio_buffer_size_1s = self._sample_rate * 2
        if self._storage and self._buffer_size == 0:
            # Without a buffer size, audio is emitted only when recording
            # stops, so storage would receive the whole call at once.
            self._buffer_size = self._audio_buffer_size_1s * _STORAGE_BUFFER_SECS
        if self._storage:
            await self._storage.setup(setup.task_manager)

    async def start_recording(self):
        """Start recording audio from both user and bot.

        Initializes recording state, resets audio buffers and triggers the
        ``on_recording_started`` event. Does nothing when recording is already
        active.
        """
        if self._recording:
            return
        self._recording = True
        self._reset_recording()
        await self._input_resampler.reset()
        await self._output_resampler.reset()
        if self._storage:
            await self._storage.start_recording(self._sample_rate, self._num_channels)
        await self._call_event_handler("on_recording_started")

    async def stop_recording(self):
        """Stop recording and trigger final audio data handlers.

        Calls audio handlers with any remaining buffered audio before stopping,
        then triggers the ``on_recording_stopped`` event. Does nothing when
        recording is not active.

        Stops at once, so bot audio still queued in the pipeline isn't recorded.
        To stop after queued audio has played, push an
        ``AudioBufferStopRecordingFrame`` instead.
        """
        if not self._recording:
            return
        # Close any in-progress bot utterance (call ended mid-speech) before the
        # final flush resets the buffers and the byte counters.
        await self._finalize_bot_utterance()
        await self._call_on_audio_data_handler()
        self._reset_recording(clear_turn_audio=False)
        self._recording = False
        if self._storage:
            await self._storage.stop_recording()
        await self._call_event_handler("on_recording_stopped")

    async def cleanup(self):
        """Stop recording, wait for recordings still being stored, and clean up.

        Waits as long as the storage's ``cleanup_timeout_secs``.
        """
        await self.stop_recording()
        if self._storage:
            await self._storage.cleanup()
        await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process incoming audio frames and manage audio buffers.

        Args:
            frame: The frame to process.
            direction: The direction of frame flow in the pipeline.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            if self._enable_turn_audio:
                self._attach_turn_tracker()
            if self._auto_start_recording:
                await self.start_recording()

        if isinstance(frame, AudioBufferStartRecordingFrame):
            await self.start_recording()
        elif isinstance(frame, AudioBufferStopRecordingFrame):
            await self.stop_recording()

        if self._recording:
            await self._process_recording(frame)

        if isinstance(frame, (CancelFrame, EndFrame)):
            await self.stop_recording()

        await self.push_frame(frame, direction)

    async def _process_recording(self, frame: Frame):
        """Process audio frames for recording."""
        # Track speaking state here (not just in _process_turn_recording) so the
        # silence-injection guards below work regardless of enable_turn_audio.
        if isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._bot_needs_fade_in = True
            # No bot audio arrives between replies, so each reply starts the
            # resampler clean instead of with the end of the previous one.
            await self._output_resampler.reset()
            # Open a byte-accurate utterance span. The true onset is marked when
            # the first bot audio of this utterance is actually written (in the
            # OutputAudioRawFrame branch) — BotStartedSpeaking can lead the audio
            # by a frame, so we don't trust this instant for the start offset.
            self._utt_active = True
            self._utt_pending_start = True
            self._utt_start_bytes = None
            self._utt_end_bytes = self._bot_position_bytes()
            self._utt_words = []
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            # Fade out the last few ms of the utterance that just finished so
            # the transition to silence (or to the next utterance's silence gap)
            # doesn't create an audible click in the recording.
            self._apply_fade_out(self._bot_audio_buffer)
            # Close the span using the position of the LAST audio actually
            # written — NOT now: BotStoppedSpeaking fires ~350ms (the VAD tail)
            # after the speech ends, which would otherwise bleed into silence.
            await self._finalize_bot_utterance()
        elif isinstance(frame, TTSTextFrame):
            # Record where each spoken text chunk lands on the recording timeline
            # (these frames are released by the output transport on its audio
            # playback clock, so their position tracks the audio closely).
            if self._utt_active:
                self._utt_words.append(
                    {"text": frame.text or "", "at_bytes": self._bot_position_bytes()}
                )
        elif isinstance(frame, UserMuteStoppedFrame):
            # Likewise for user audio, which doesn't arrive while the user is muted.
            await self._input_resampler.reset()

        resampled = None
        raw_resampled = None
        if isinstance(frame, InputAudioRawFrame):
            resampled = await self._resample_input_audio(frame)
            raw_resampled = resampled
            # Ignoring in case we don't have audio
            if len(resampled) > 0:
                now = time.monotonic()
                # Insert silence for any wall-clock gap since the user buffer was
                # last written (covers muted microphone and other silent periods).
                user_silence_inserted = self._fill_buffer_silence_gap(
                    self._user_audio_buffer, self._last_user_buffer_update_time, now, len(resampled)
                )
                if user_silence_inserted:
                    resampled = self._apply_fade_in(resampled)
                self._last_user_buffer_update_time = now
                # Sync bot buffer to current user position before adding user audio.
                # We sync BEFORE extending to align both buffers at the same starting timestamp.
                # For example, user buffer is at 100 bytes, and you receive 20 bytes of new audio
                #  - Bot buffer sees User is at 100. Bot pads itself to 100.
                #  - User buffer adds 20. User is now at 120.
                #  - Outcome: At index 100-120, we have User Audio and (potentially) Bot Audio or silence. They are aligned
                # This gives the opportunity to the bot to send audio.
                #
                # If we synced AFTER, we'd pad the bot buffer with silence for the same
                # window we just gave to the user, effectively "overwriting" that time slot
                # with silence and causing the bot's audio to flicker or cut out.
                #
                # Skip silence injection if the bot is actively speaking to avoid
                # inserting silence in the middle of a bot utterance (causes crackling).
                if not self._bot_speaking:
                    self._sync_buffer_to_position(
                        self._bot_audio_buffer, len(self._user_audio_buffer)
                    )
                    # Advance the bot timestamp so that when bot audio resumes we
                    # only fill the gap *after* this user frame, not all the way
                    # back to the last bot frame (which would double-count
                    # silence already injected by the sync above).
                    self._last_bot_buffer_update_time = time.monotonic()
                # Add user audio.
                self._user_audio_buffer.extend(resampled)
        elif isinstance(frame, OutputAudioRawFrame):
            resampled = await self._resample_output_audio(frame)
            raw_resampled = resampled
            # Ignoring in case we don't have audio
            if len(resampled) > 0:
                now = time.monotonic()
                # Insert silence for any wall-clock gap since the bot buffer was
                # last written (covers idle periods between bot utterances, e.g.
                # while a slow function call runs).
                silence_inserted = self._fill_buffer_silence_gap(
                    self._bot_audio_buffer, self._last_bot_buffer_update_time, now, len(resampled)
                )
                # Fade in new audio at the start of each utterance (BotStarted) or
                # after a long silence gap, to avoid the abrupt 0→amplitude click.
                if (self._bot_needs_fade_in or silence_inserted) and not is_silence(resampled):
                    resampled = self._apply_fade_in(resampled)
                    self._bot_needs_fade_in = False
                self._last_bot_buffer_update_time = now
                # Sync user buffer to current bot position before adding bot audio.
                # Skip silence injection if the user is actively speaking to avoid
                # inserting silence in the middle of a user utterance (causes crackling).
                if not self._user_speaking:
                    self._sync_buffer_to_position(
                        self._user_audio_buffer, len(self._bot_audio_buffer)
                    )
                    # Advance the timestamp so that when user audio resumes we
                    # only fill the gap *after* the last bot frame, not all the
                    # way back to the last user frame (which would double-count
                    # silence already injected by the sync above).
                    self._last_user_buffer_update_time = time.monotonic()
                # Mark the byte-accurate utterance onset at the first real audio
                # write (after any gap/sync padding, so it points at speech).
                if self._utt_pending_start:
                    self._utt_start_bytes = self._bot_position_bytes()
                    self._utt_pending_start = False
                # Add bot audio.
                self._bot_audio_buffer.extend(resampled)
                # Extend the utterance end to just past the audio we just wrote.
                if self._utt_active:
                    self._utt_end_bytes = self._bot_position_bytes()

        if self._buffer_size > 0:
            await self._emit_full_buffers()

        # Process turn recording with preprocessed data.
        if self._enable_turn_audio:
            await self._process_turn_recording(frame, raw_resampled)

    def _sync_buffer_to_position(self, buffer: bytearray, target_position: int):
        """Pad buffer with silence if it's behind the target position.

        This ensures both buffers stay synchronized by padding the lagging
        buffer before new audio is added to the other buffer.

        Args:
            buffer: The buffer to potentially pad.
            target_position: The position (in bytes) the buffer should reach.
        """
        current_len = len(buffer)
        if current_len < target_position:
            silence_needed = target_position - current_len
            buffer.extend(b"\x00" * silence_needed)

    # Duration of the crossfade applied at silence boundaries (in seconds).
    _SILENCE_FADE_S: float = 0.020  # 20 ms

    def _apply_fade_out(self, buffer: bytearray) -> None:
        """Apply a short linear fade-out to the end of *buffer*.

        Smooths the transition from speech to silence so no abrupt amplitude
        jump (click/tick) occurs at the silence boundary.
        """
        if self._sample_rate == 0 or len(buffer) == 0:
            return
        fade_samples = int(self._sample_rate * self._SILENCE_FADE_S)
        fade_bytes = fade_samples * 2  # 16-bit PCM
        if len(buffer) < fade_bytes:
            fade_bytes = len(buffer) & ~1  # use what we have, keep alignment
            fade_samples = fade_bytes // 2
        if fade_samples == 0:
            return
        start = len(buffer) - fade_bytes
        for i in range(fade_samples):
            offset = start + i * 2
            sample = struct.unpack_from("<h", buffer, offset)[0]
            fade = (fade_samples - 1 - i) / fade_samples  # 1.0 → 0.0
            struct.pack_into("<h", buffer, offset, int(sample * fade))

    def _apply_fade_in(self, audio: bytes) -> bytes:
        """Apply a short linear fade-in to the beginning of *audio*.

        Smooths the transition from silence to speech so no abrupt amplitude
        jump (click/tick) occurs when an utterance resumes after a gap.
        """
        if self._sample_rate == 0 or len(audio) == 0:
            return audio
        fade_samples = int(self._sample_rate * self._SILENCE_FADE_S)
        fade_bytes = fade_samples * 2
        if len(audio) < fade_bytes:
            fade_bytes = len(audio) & ~1
            fade_samples = fade_bytes // 2
        if fade_samples == 0:
            return audio
        buf = bytearray(audio)
        for i in range(fade_samples):
            offset = i * 2
            sample = struct.unpack_from("<h", buf, offset)[0]
            fade = i / fade_samples  # 0.0 → 1.0
            struct.pack_into("<h", buf, offset, int(sample * fade))
        return bytes(buf)

    def _fill_buffer_silence_gap(
        self,
        buffer: bytearray,
        last_update_time: float | None,
        now: float,
        frame_bytes: int,
    ) -> bool:
        """Insert silence into a buffer when a wall-clock gap is detected.

        Called before adding new audio to a buffer. Compares the elapsed
        wall-clock time since the buffer was last written against the duration
        of the incoming frame. Any excess time (e.g., a muted mic or an idle
        period between bot utterances) is filled with silence so the recorded
        utterances remain temporally separated.

        A short fade-out is applied to the existing buffer before silence is
        inserted, and the caller should apply a fade-in to the incoming audio
        frame to avoid audible click/tick artefacts at the boundaries.

        Args:
            buffer: The audio buffer to pad (user or bot).
            last_update_time: Monotonic time of the last write to this buffer,
                or None if the buffer has never been written.
            now: Current monotonic time.
            frame_bytes: Byte length of the incoming (resampled) audio frame.

        Returns:
            True if silence was inserted (caller should fade-in the new audio).
        """
        if last_update_time is None or self._sample_rate == 0:
            return False

        elapsed = now - last_update_time
        frame_duration = frame_bytes / (self._sample_rate * 2)
        gap = elapsed - frame_duration

        if gap > 0.2:  # 200 ms threshold — safely above normal jitter
            silence_bytes = int(gap * self._sample_rate * 2)
            silence_bytes -= silence_bytes % 2  # keep 16-bit alignment
            if silence_bytes > 0:
                self._apply_fade_out(buffer)
                buffer.extend(b"\x00" * silence_bytes)
                return True
        return False

    async def _process_turn_recording(self, frame: Frame, resampled_audio: bytes | None = None):
        """Process frames for turn-based audio recording."""
        # Speaking state (_user_speaking / _bot_speaking) is maintained by
        # _process_recording so it is always up-to-date here.
        if isinstance(frame, UserStoppedSpeakingFrame):
            await self._call_event_handler(
                "on_user_turn_audio_data", self._user_turn_audio_buffer, self.sample_rate, 1
            )
            self._end_user_run()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._call_event_handler(
                "on_bot_turn_audio_data", self._bot_turn_audio_buffer, self.sample_rate, 1
            )
            self._end_bot_run()

        if isinstance(frame, InputAudioRawFrame) and resampled_audio:
            self._user_turn_audio_buffer.extend(resampled_audio)
            # In the case of the user, we need to keep a short buffer of audio
            # since VAD notification of when the user starts speaking comes
            # later.
            if (
                not self._user_speaking
                and len(self._user_turn_audio_buffer) > self._audio_buffer_size_1s
            ):
                discarded = len(self._user_turn_audio_buffer) - self._audio_buffer_size_1s
                self._user_turn_audio_buffer = self._user_turn_audio_buffer[discarded:]
        elif self._bot_speaking and isinstance(frame, OutputAudioRawFrame) and resampled_audio:
            self._bot_turn_audio_buffer.extend(resampled_audio)

    def _attach_turn_tracker(self):
        """Emit turn audio when the pipeline's turn tracker ends a turn."""
        if self._turn_tracker_attached:
            return

        worker = self.pipeline_worker
        turn_tracker = worker.turn_tracking_observer if worker else None
        if turn_tracker is None:
            logger.warning(
                f"{self}: enable_turn_audio is set but turn tracking is off, so no turn audio "
                "will be reported. Construct the pipeline worker with enable_turn_tracking=True."
            )
            return

        @turn_tracker.event_handler("on_turn_ended")
        async def on_turn_ended(tracker, turn_number: int, duration: float, interrupted: bool):
            await self._emit_turn_audio(turn_number)

        self._turn_tracker_attached = True

    def _end_user_run(self):
        """Fold the user's finished run of speech into the current turn."""
        self._user_turn_audio.extend(self._user_turn_audio_buffer)
        self._user_turn_audio_buffer = bytearray()

    def _end_bot_run(self):
        """Fold the bot's finished run of speech into the current turn."""
        self._bot_turn_audio.extend(self._bot_turn_audio_buffer)
        self._bot_turn_audio_buffer = bytearray()

    async def _emit_turn_audio(self, turn_number: int):
        """Report each speaker's audio for a turn that just ended."""
        # A barge-in ends the turn before the bot stops, so the bot's last run is
        # closed here. Closing the user's would pull the start of their
        # interruption into the turn it interrupted.
        self._end_bot_run()

        user_audio = self._user_turn_audio
        bot_audio = self._bot_turn_audio
        self._user_turn_audio = bytearray()
        self._bot_turn_audio = bytearray()

        if user_audio:
            await self._call_event_handler(
                "on_user_turn_audio",
                TurnAudioData(
                    turn_number=turn_number,
                    audio=bytes(user_audio),
                    sample_rate=self.sample_rate,
                    num_channels=1,
                ),
            )
        if bot_audio:
            await self._call_event_handler(
                "on_bot_turn_audio",
                TurnAudioData(
                    turn_number=turn_number,
                    audio=bytes(bot_audio),
                    sample_rate=self.sample_rate,
                    num_channels=1,
                ),
            )

    async def _emit_full_buffers(self):
        """Emit the buffered audio once both tracks have reached the buffer size.

        The tracks fill up in turns, so one is usually a frame or so behind the
        other. Padding it here would put silence in the middle of its audio, so
        both are cut where the shorter one ends, and what the longer one has
        beyond that is kept for next time. A speaker who is quiet doesn't hold
        the audio back, since their track is kept in sync with silence.
        """
        end = min(len(self._user_audio_buffer), len(self._bot_audio_buffer))
        if end < self._buffer_size:
            return

        user_rest = self._user_audio_buffer[end:]
        bot_rest = self._bot_audio_buffer[end:]
        del self._user_audio_buffer[end:]
        del self._bot_audio_buffer[end:]
        await self._call_on_audio_data_handler()
        self._user_audio_buffer = user_rest
        self._bot_audio_buffer = bot_rest

    async def _call_on_audio_data_handler(self):
        """Call the audio data event handlers with buffered audio."""
        if not self._recording:
            return

        if len(self._user_audio_buffer) == 0 and len(self._bot_audio_buffer) == 0:
            return

        # Fade the bot buffer end ONLY when alignment will zero-pad it (i.e. the
        # bot track is shorter than the user track). In that case the bot audio
        # ends abruptly into the silence padding, which clicks without a fade.
        #
        # During continuous bot speech the bot track is the longest (it's the one
        # that hit the buffer-size limit and triggered this flush), so it flows
        # seamlessly into the next buffer. Fading it here would carve a 20ms dip
        # into the MIDDLE of a word every buffer-flush (~5s) — the audible "tick"
        # heard mid-word. So we skip the fade in that case.
        if self._bot_speaking and len(self._bot_audio_buffer) < len(self._user_audio_buffer):
            self._apply_fade_out(self._bot_audio_buffer)
            self._bot_needs_fade_in = True

        # Final alignment before we send the audio (adds zeros after faded end)
        self._align_track_buffers()

        # Call original handler with merged audio
        merged_audio = self.merge_audio_buffers()
        if self._storage:
            await self._storage.write_audio(merged_audio)
        await self._call_event_handler(
            "on_audio_data", merged_audio, self._sample_rate, self._num_channels
        )

        # Call new handler with separate tracks
        await self._call_event_handler(
            "on_track_audio_data",
            bytes(self._user_audio_buffer),
            bytes(self._bot_audio_buffer),
            self._sample_rate,
            self._num_channels,
        )

        # Account the bot-track bytes we just flushed so byte-accurate utterance
        # offsets stay correct after the caller resets the primary buffers. The
        # tracks are aligned above, so the bot length equals this chunk's
        # duration on the recording timeline.
        self._bot_track_emitted += len(self._bot_audio_buffer)

    async def _on_recording_stored(self, storage: BaseRecordingStorage, location: str):
        await self._call_event_handler("on_recording_stored", location)

    async def _on_recording_error(self, storage: BaseRecordingStorage, error: Exception):
        # Only this recording is lost, so the processor stays usable whatever
        # category the exception would get.
        await self.push_error(
            f"Recording storage failed: {error}", error, category=ErrorCategory.UNKNOWN
        )

    def _buffer_has_audio(self, buffer: bytearray) -> bool:
        """Check if a buffer contains audio data."""
        return buffer is not None and len(buffer) > 0

    def _bot_position_bytes(self) -> int:
        """Current write position on the bot track, in bytes from recording start.

        Includes bytes already flushed via on_audio_data plus the bytes still in
        the live bot buffer, so it is stable across buffer_size flushes.
        """
        return self._bot_track_emitted + len(self._bot_audio_buffer)

    def _bytes_to_ms(self, num_bytes: int) -> float:
        """Convert a bot-track byte offset to milliseconds (mono, 16-bit PCM)."""
        if self._sample_rate <= 0:
            return 0.0
        return (num_bytes / (self._sample_rate * 2)) * 1000.0

    async def _finalize_bot_utterance(self):
        """Emit ``on_bot_utterance`` for the bot voice segment that just ended.

        The span is byte-accurate against the recorded audio timeline: the start
        is the first audio sample written for the utterance and the end is the
        last sample written (the bot-stop VAD tail is excluded). Per-word spans
        are derived from where each TTS text chunk landed. No-op if no audio was
        actually written during the segment.
        """
        active = self._utt_active
        start_bytes = self._utt_start_bytes
        end_bytes = self._utt_end_bytes
        words = self._utt_words
        # Reset first so a failure can't leak state into the next utterance.
        self._utt_active = False
        self._utt_pending_start = False
        self._utt_start_bytes = None
        self._utt_end_bytes = 0
        self._utt_words = []

        if not active or start_bytes is None or end_bytes <= start_bytes:
            return

        text = "".join(w["text"] for w in words).strip()
        start_ms = round(self._bytes_to_ms(start_bytes))
        end_ms = round(self._bytes_to_ms(end_bytes))

        # Per-word spans: each word runs from its own write position to the next
        # word's (clamped within the utterance). Empty/whitespace chunks dropped.
        real = [w for w in words if (w["text"] or "").strip()]
        word_spans: list[dict] = []
        for i, w in enumerate(real):
            ws = max(start_bytes, min(w["at_bytes"], end_bytes))
            we = (
                end_bytes
                if i + 1 >= len(real)
                else max(ws, min(real[i + 1]["at_bytes"], end_bytes))
            )
            word_spans.append(
                {
                    "text": w["text"],
                    "start_ms": round(self._bytes_to_ms(ws)),
                    "end_ms": round(self._bytes_to_ms(we)),
                }
            )

        await self._call_event_handler("on_bot_utterance", text, start_ms, end_ms, word_spans)

    def _reset_recording(self, clear_turn_audio: bool = True):
        """Reset recording state and buffers."""
        self._reset_all_audio_buffers(clear_turn_audio=clear_turn_audio)
        self._last_user_buffer_update_time = None
        self._last_bot_buffer_update_time = None
        self._bot_needs_fade_in = False
        # Byte-accurate utterance capture state.
        self._bot_track_emitted = 0
        self._utt_active = False
        self._utt_pending_start = False
        self._utt_start_bytes = None
        self._utt_end_bytes = 0
        self._utt_words = []

    def _reset_all_audio_buffers(self, clear_turn_audio: bool = True):
        """Reset all audio buffers to empty state."""
        self._reset_primary_audio_buffers()
        if clear_turn_audio:
            self._reset_turn_audio_buffers()

    def _reset_primary_audio_buffers(self):
        """Clear user and bot buffers while preserving turn buffers and timestamps."""
        self._user_audio_buffer = bytearray()
        self._bot_audio_buffer = bytearray()
        now = time.monotonic()
        self._last_user_buffer_update_time = now
        self._last_bot_buffer_update_time = now

    def _reset_turn_audio_buffers(self):
        """Clear user and bot turn buffers while preserving primary buffers and timestamps."""
        self._user_turn_audio_buffer = bytearray()
        self._bot_turn_audio_buffer = bytearray()
        self._user_turn_audio = bytearray()
        self._bot_turn_audio = bytearray()

    def _align_track_buffers(self):
        """Pad the shorter track with silence so both tracks stay in sync."""
        user_len = len(self._user_audio_buffer)
        bot_len = len(self._bot_audio_buffer)
        if user_len == bot_len:
            return

        target_len = max(user_len, bot_len)
        if user_len < target_len:
            self._sync_buffer_to_position(self._user_audio_buffer, target_len)
        if bot_len < target_len:
            self._sync_buffer_to_position(self._bot_audio_buffer, target_len)

    async def _resample_input_audio(self, frame: InputAudioRawFrame) -> bytes:
        """Mix the frame down to mono and resample it to the target sample rate."""
        audio = mix_channels(frame.audio, frame.num_channels)
        return await self._input_resampler.resample(audio, frame.sample_rate, self._sample_rate)

    async def _resample_output_audio(self, frame: OutputAudioRawFrame) -> bytes:
        """Mix the frame down to mono and resample it to the target sample rate."""
        audio = mix_channels(frame.audio, frame.num_channels)
        return await self._output_resampler.resample(audio, frame.sample_rate, self._sample_rate)
