#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Base LLM service implementation for services that use the AsyncOpenAI client."""

import ast
import asyncio
import json
import re
import time
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Optional

from loguru import logger
from openai import (
    NOT_GIVEN as OPENAI_NOT_GIVEN,
)
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AsyncStream,
    BadRequestError,
    DefaultAsyncHttpxClient,
    Timeout,
    UnprocessableEntityError,
)
from openai._types import NotGiven as OpenAINotGiven
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk
from pydantic import BaseModel, Field

from pipecat.adapters.llm.base_llm_adapter import LLMContextConversionError
from pipecat.adapters.llm.services.open_ai_adapter import (
    OpenAILLMAdapter,
    OpenAILLMInvocationParams,
)
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    Frame,
    FunctionCallsFromLLMInfoFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    UserStartedSpeakingFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import FunctionCallFromLLM, LLMService
from pipecat.services.openai._errors import classify_openai_error
from pipecat.services.settings import LLMSettings
from pipecat.utils.deprecation import deprecated
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.http import TIMEOUT_EXCEPTIONS, connection_limits
from pipecat.utils.tracing.service_decorators import traced_llm
from pipecat.utils.types import NOT_GIVEN, NotGiven, assert_given, is_given


# Longest wait for the next streamed completion chunk before the generation
# is abandoned as wedged. Generous vs. healthy inter-chunk gaps (tens of ms;
# first chunk = prefill, seconds) but bounded, so a server that accepts the
# request and then never streams cannot silently freeze the turn.
STREAM_CHUNK_TIMEOUT_SECS = 15

# Longest wait for closing a completion stream before abandoning the
# connection. Cleanup over a dead socket can otherwise hang un-cancellably.
STREAM_CLEANUP_TIMEOUT_SECS = 2

# How many times to re-run a generation that came back empty (no text, no tool
# call) before giving up to idle handling. One retry was too few for a model
# that empties transiently (Gemma-4 stalled a live turn after a single failed
# retry); each retry is a fresh attempt and only fires on an otherwise-dead turn.
MAX_EMPTY_COMPLETION_RETRIES = 3

# Wall-clock budget for ALL generation attempts of a single turn (the initial
# generation plus every empty-completion retry plus every connection retry).
# The three retry layers otherwise multiply with no aggregate bound, so a
# degraded server can hold a live turn open for minutes while the caller hears
# silence. Sized against a healthy sub-second time-to-first-token: several
# attempts still fit, but a slow server stops the ladder early instead of
# stacking timeouts.
EMPTY_RETRY_TOTAL_BUDGET_SECS = 6.0

# Bounds for the AsyncOpenAI client built by `create_client`. The SDK defaults
# are max_retries=2 and timeout=600s, and `retry_on_timeout` defaults to False,
# so without these a single completion on a black-holed endpoint is awaited with
# no bound at all — on a voice pipeline that is a ten-minute dead-air turn.
# Every value is overridable per-service via the `client_max_retries` and
# `client_timeout` constructor arguments.
CLIENT_MAX_RETRIES = 1
CLIENT_CONNECT_TIMEOUT_SECS = 5.0
CLIENT_READ_TIMEOUT_SECS = 30.0
CLIENT_WRITE_TIMEOUT_SECS = 10.0
CLIENT_POOL_TIMEOUT_SECS = 5.0

# `run_inference` is out-of-band (not on the conversational path) and, unlike a
# live turn, NON-streaming: the server sends nothing at all until the whole
# completion is generated. httpx's `read` timeout therefore bounds total
# generation there, not time-to-first-byte, so the conversational
# CLIENT_READ_TIMEOUT_SECS would silently cap post-call analysis — transcript
# summaries, variable/slot extraction, call tagging, DNC classification — at a
# value chosen for first-token latency. Those calls get their own, much looser
# per-request bound, overridable via the `inference_timeout_secs` constructor
# argument. It is still a bound: the SDK default is 600s.
INFERENCE_TIMEOUT_SECS = 180.0


def _repair_truncated_json(text) -> Optional[dict]:
    """Best-effort repair of a JSON object cut off mid-generation.

    Closes an unterminated string and any unclosed braces, then re-parses.
    Returns the parsed dict, or None when the text is not a repairable
    object (wrong shape, or still invalid after closing).
    """
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s.startswith("{"):
        return None
    # Drop a dangling escape at the very end ('\' with nothing after it).
    if s.endswith("\\"):
        s = s[:-1]
    # Close an unterminated string: count unescaped quotes.
    quotes = len(re.findall(r'(?<!\\)"', s))
    if quotes % 2 == 1:
        s += '"'
    # Trim a trailing comma or colon left hanging by the cut.
    s = re.sub(r"[,:]\s*$", "", s)
    # A key without a value ("key" at object level) can't be salvaged —
    # drop it back to the previous comma/brace.
    s += "}" * max(0, s.count("{") - s.count("}"))
    try:
        parsed = json.loads(s)
    except json.JSONDecodeError:
        # Last resort: drop the final (possibly half-written) member.
        s2 = re.sub(r',\s*"[^"]*"?\s*:?\s*("[^"]*"?)?\s*}\s*$', "}", s)
        try:
            parsed = json.loads(s2)
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _recover_leaked_tool_call(content: str, known_names):
    """Recover a tool call the model emitted as plain text.

    Some models (notably Gemma-3 served by vLLM's ``pythonic`` tool parser)
    cannot emit prose and a structured ``tool_calls`` delta in the same
    generation, so they fall back to writing the call into the assistant
    *content* as ``[func(arg=...)]`` or bare ``func(arg=...)``. When that
    happens no structured tool call is produced and the call is never executed.

    This scans ``content`` for a call to one of the registered ``known_names``,
    balance-matching parentheses (so nested lists/dicts are handled) and parsing
    the keyword arguments with :func:`ast.literal_eval`. It is deliberately
    strict — it only matches a *known* tool name immediately followed by a
    balanced ``(...)`` whose kwargs are pure literals — so ordinary text (even
    Hebrew prose containing parentheses) will not false-positive.

    Args:
        content: The accumulated assistant content from the stream.
        known_names: Iterable of registered tool names to look for.

    Returns:
        ``(name, args_dict, start, end)`` for the matched span, where ``start``
        and ``end`` bound the call text (including any wrapping ``[`` / ``]``),
        or ``None`` if no recognizable call is found.
    """
    if not content or not known_names:
        return None
    for name in known_names:
        idx = 0
        while True:
            pos = content.find(name, idx)
            if pos == -1:
                break
            idx = pos + len(name)
            # Require a standalone identifier (not a substring of a larger word).
            if pos > 0 and (content[pos - 1].isalnum() or content[pos - 1] == "_"):
                continue
            # The next non-space character must open the argument list.
            j = idx
            while j < len(content) and content[j] == " ":
                j += 1
            if j >= len(content) or content[j] != "(":
                continue
            # Balance parentheses, respecting string literals.
            depth = 0
            k = j
            in_str = None
            while k < len(content):
                c = content[k]
                if in_str:
                    if c == in_str and content[k - 1] != "\\":
                        in_str = None
                elif c in "\"'":
                    in_str = c
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            if k >= len(content) or depth != 0:
                continue
            call_src = content[pos : k + 1]
            try:
                node = ast.parse(call_src, mode="eval").body
            except SyntaxError:
                continue
            if not isinstance(node, ast.Call):
                continue
            try:
                args = {
                    kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg is not None
                }
            except (ValueError, SyntaxError):
                continue
            start, end = pos, k + 1
            # Absorb a quote wrapper (`['func(...)']`) so the leftover `['`/`']`
            # never masks the real tail of any co-spoken prose.
            if (
                start > 0
                and content[start - 1] in "\"'"
                and end < len(content)
                and content[end] == content[start - 1]
            ):
                start -= 1
                end += 1
            # Absorb the pythonic-list wrapper `[ ... ]` if present.
            if start > 0 and content[start - 1] == "[":
                start -= 1
            if end < len(content) and content[end] == "]":
                end += 1
            return name, args, start, end
    # Degenerate list forms with no parsable call: the model names the tool as
    # a (possibly quoted) list item — `[func]`, `['func']`, `["func()"]`. No
    # arguments survive that form, but the intent is unambiguous for a
    # registered name, and leaving it as text means it is stripped from speech
    # and the call silently dropped.
    for name in known_names:
        m = re.search(
            r"\[\s*(['\"]?)" + re.escape(name) + r"(?:\s*\(\s*\))?\1\s*\]",
            content,
        )
        if m:
            return name, {}, m.start(), m.end()
    return None


# Reasoning markup a thinking model leaks into ``delta.content``. Gemma-4's
# canonical form is the ``<|thought|>…<|/thought|>`` special token (which the
# server-side ``--reasoning-parser gemma4`` separates into ``reasoning_content``),
# but the model also emits TEXTUAL pseudo-tags no server parser catches — run
# 2002 streamed a plain ``<thought`` + English CoT straight to TTS and the
# caller heard ~46s of "Analyze the user input…" read aloud. Other model
# families use ``<think>`` / ``<thinking>``. Tags may or may not be piped,
# may lack the closing ``>``, and can be split across stream chunks.
# Tag-word terminator: not a LOWERCASE word char. A plain \b would reject a
# ">"-less opener glued straight onto the CoT ("<thoughtThinking Process:"),
# while a lowercase lookahead still protects prose ("<thoughts", "<thoughtful").
# The lookahead's class is scoped case-SENSITIVE ((?-i:…)) — under the
# pattern-wide IGNORECASE it would otherwise reject uppercase too.
_REASONING_OPEN_RE = re.compile(
    r"<\|?(?:thought|thinking|think)(?!(?-i:[a-z0-9_]))\|?>?", re.IGNORECASE
)
# The CLOSER requires its terminating ``>`` (unlike the opener, whose ``>`` is
# optional to match run 2002's ">"-less pseudo-tag). Two reasons: (a) a closer
# split across per-token deltas ("</thought" + ">") must never half-match and
# leak the residual ">" into speech, and (b) held CoT prose that merely
# MENTIONS a closer ("if we emit </think here…") must not end the hold and
# stream the rest of the reasoning. A ">"-less closer therefore never matches:
# the block simply holds to end of stream, where the CoT-signature flush drops
# it and the empty-completion retry regenerates — degraded but never spoken.
_REASONING_CLOSE_RE = re.compile(r"<\|?/(?:thought|thinking|think)\b\|?>", re.IGNORECASE)
# Canonical complete tag forms, used to decide whether a chunk-final fragment
# ("<thou", or a full-but-extendable match like "<thought" that may still grow
# its "|>"/">") must be held back until more of the stream arrives.
_REASONING_TAG_FORMS = (
    "<|thought|>",
    "<|thinking|>",
    "<|think|>",
    "<thought>",
    "<thinking>",
    "<think>",
)


_REASONING_CLOSE_FORMS = (
    "<|/thought|>",
    "<|/thinking|>",
    "<|/think|>",
    "</thought>",
    "</thinking>",
    "</think>",
)


def _could_grow_into_reasoning_tag(fragment: str) -> bool:
    """True if ``fragment`` (starting at ``<``) is a proper prefix of a tag form."""
    low = fragment.lower()
    return any(form.startswith(low) and form != low for form in _REASONING_TAG_FORMS)


def _could_grow_into_reasoning_closer(fragment: str) -> bool:
    """True if ``fragment`` (starting at ``<``) is a proper prefix of a closer form."""
    low = fragment.lower()
    return any(form.startswith(low) and form != low for form in _REASONING_CLOSE_FORMS)


# What genuine leaked reasoning looks like right after the opening tag —
# Gemma-4's CoT always leads with an English "Thinking Process:" preamble
# (optionally wrapped in markdown emphasis). Used ONLY to classify a block that
# never closed: an opener followed by this is a run-to-limit thought (discard);
# an opener followed by anything else is the model going straight to its answer
# behind a lone opener (keep the answer). Mirrors the aggregate-level heuristic
# in the API layer's delivery sanitizer.
_REASONING_COT_SIGNATURE_RE = re.compile(r"^\s*[*_#`\s]*thinking\s+process\b", re.IGNORECASE)


class ReasoningTagGate:
    """Stateful stream filter that keeps model reasoning out of visible text.

    Everything downstream of the LLM service — TTS, the assistant context
    aggregator, transcripts, the run-page feed — consumes ``LLMTextFrame``
    chunks, and the per-sentence sanitizers there are stateless: the interior
    sentences of a chain-of-thought block carry no marker at all, so once the
    opening tag has streamed past, nothing downstream can tell reasoning from
    speech. This gate is the single stateful choke point: feed every content
    delta through :meth:`feed` and push only what comes back.

    States: ``detect`` (start of stream / after a closed block — buffer until
    the text is classified as a reasoning opener or real content), ``hold``
    (after an opener — text is withheld, not yet judged: a closing tag proves
    it was reasoning and discards it, releasing what follows), ``pass`` (real
    content — emit, watching for a mid-stream opener and holding back a
    chunk-final fragment that could still grow into a tag).

    A block that never closes is judged at :meth:`flush`: a CoT signature
    ("Thinking Process…") means run-to-limit reasoning — discarded, so the
    caller treats the completion like an empty one and retries. Anything else
    means the model answered directly behind a lone opener (a real Gemma-4
    no-thinking-mode artifact) — the withheld text IS the reply and is
    released. Holding costs latency only on turns that emit an opener at all;
    normal turns stream through immediately.

    That lone-opener case is also bounded mid-stream by
    :attr:`REASONING_HOLD_MAX_CHARS`: waiting for ``flush()`` to release it means
    downstream TTS gets nothing until the generation finishes, so
    time-to-first-audio becomes full generation time. Past the bound, a held
    block with no closer and no CoT signature is released and the gate starts
    streaming (still swallowing a closer if one turns up later).
    """

    # Longest closer form ("<|/thinking|>") — the overlap a windowed re-scan of
    # newly held text needs so a closer spanning the window edge still matches.
    _CLOSER_OVERLAP = 13

    # Upper bound on how much text `hold` may withhold before giving up on ever
    # seeing a closer and releasing what it has. Without this, Gemma-4's
    # no-thinking-mode artifact — a lone opener with no closer, followed by the
    # real reply — withholds the ENTIRE reply until flush(), so downstream TTS
    # receives nothing until generation completes and time-to-first-audio
    # becomes full generation time instead of first-token time. Genuine CoT is
    # both far longer than this and identified by its signature, which is
    # re-checked before every release, so a real thought block still holds.
    REASONING_HOLD_MAX_CHARS = 240

    def __init__(self):
        self._mode = "detect"
        self._buf = ""
        # Hold-mode scan cursor: text below this offset was already searched
        # for a closer, so each feed re-scans only the new tail (+ overlap)
        # instead of the whole held block — O(n) over a long run-to-limit CoT.
        self._held_scanned = 0
        # Set when `hold` released text on the size bound rather than on a
        # closer: a closer may still arrive, and it must be swallowed rather
        # than spoken. Cleared once one is seen.
        self._stray_closer_pending = False
        self.visible_text = ""
        self.suppressed_chars = 0
        self.suppressed_preview = ""
        self.bounded_releases = 0

    def _suppress(self, text: str):
        self.suppressed_chars += len(text)
        if len(self.suppressed_preview) < 120:
            self.suppressed_preview += text[: 120 - len(self.suppressed_preview)]

    def feed(self, delta: str) -> str:
        """Consume one content delta; return the part safe to emit (often "")."""
        if not delta:
            return ""
        self._buf += delta
        out = []
        while self._buf:
            if self._mode == "hold":
                # The closer regex requires its terminating ">", so a closer
                # arriving split across deltas ("</thought" + ">") simply
                # doesn't match yet — keep holding until it completes (or the
                # stream ends and flush judges the block).
                m = _REASONING_CLOSE_RE.search(
                    self._buf, max(0, self._held_scanned - self._CLOSER_OVERLAP)
                )
                if m:
                    # The closer proves everything before it was reasoning.
                    self._suppress(self._buf[: m.end()])
                    self._buf = self._buf[m.end() :]
                    self._held_scanned = 0
                    self._stray_closer_pending = False
                    self._mode = "detect"
                    continue
                self._held_scanned = len(self._buf)
                if len(
                    self._buf
                ) > self.REASONING_HOLD_MAX_CHARS and not _REASONING_COT_SIGNATURE_RE.match(
                    self._buf
                ):
                    # Held past the bound with no closer and no CoT signature:
                    # this is a lone opener in front of the actual reply, so
                    # stop batching it and start streaming. Logged so the
                    # release rate is measurable before the bound is retuned.
                    logger.debug(
                        f"ReasoningTagGate: releasing {len(self._buf)} held chars — "
                        f"no closer within {self.REASONING_HOLD_MAX_CHARS} chars and no "
                        f"chain-of-thought signature"
                    )
                    self.bounded_releases += 1
                    out.append(self._buf)
                    self._buf = ""
                    self._held_scanned = 0
                    self._stray_closer_pending = True
                    self._mode = "pass"
                break  # withhold until a closer or end of stream
            elif self._mode == "detect":
                probe = self._buf.lstrip()
                if not probe:
                    break  # only whitespace so far — wait
                if not probe.startswith("<"):
                    self._mode = "pass"
                    continue
                m = _REASONING_OPEN_RE.match(probe)
                if m and m.end() == len(probe) and _could_grow_into_reasoning_tag(m.group(0)):
                    # A chunk-final match that may still be growing ("<thought"
                    # → "<thought>", "<think" → "<thinking>"): committing now
                    # would leave the tag's residue (">"/"ing>") to leak as
                    # speech on the next delta. Wait for more of the stream.
                    break
                if m:
                    consumed = (len(self._buf) - len(probe)) + m.end()
                    self._suppress(self._buf[:consumed])
                    self._buf = self._buf[consumed:]
                    self._mode = "hold"
                    continue
                if _could_grow_into_reasoning_tag(probe):
                    break  # "<thou" — wait for more before deciding
                self._mode = "pass"
                continue
            else:  # pass
                if self._stray_closer_pending:
                    # A bounded release above started streaming a block whose
                    # closer had not arrived yet. If it turns up now it belongs
                    # to that block: swallow it instead of speaking it.
                    mc = _REASONING_CLOSE_RE.search(self._buf)
                    if mc:
                        out.append(self._buf[: mc.start()])
                        self._suppress(self._buf[mc.start() : mc.end()])
                        self._buf = self._buf[mc.end() :]
                        self._stray_closer_pending = False
                        continue
                m = _REASONING_OPEN_RE.search(self._buf)
                if m and m.end() == len(self._buf) and _could_grow_into_reasoning_tag(m.group(0)):
                    # Same still-growing guard as detect: emit what precedes
                    # the candidate tag, hold the fragment itself.
                    out.append(self._buf[: m.start()])
                    self._buf = self._buf[m.start() :]
                    break
                if m:
                    out.append(self._buf[: m.start()])
                    self._suppress(self._buf[m.start() : m.end()])
                    self._buf = self._buf[m.end() :]
                    self._mode = "hold"
                    continue
                i = self._buf.rfind("<")
                if i != -1 and (
                    _could_grow_into_reasoning_tag(self._buf[i:])
                    or (
                        self._stray_closer_pending
                        and _could_grow_into_reasoning_closer(self._buf[i:])
                    )
                ):
                    out.append(self._buf[:i])
                    self._buf = self._buf[i:]
                else:
                    out.append(self._buf)
                    self._buf = ""
                break
        emitted = "".join(out)
        self.visible_text += emitted
        return emitted

    def flush(self) -> str:
        """End of stream: settle whatever is still buffered.

        In ``hold`` (an opener with no closer): a CoT signature marks the text
        as run-to-limit reasoning — dropped; otherwise it is the model's reply
        behind a lone opener — released. In ``detect``/``pass`` the buffer was
        only a *potential* tag fragment; the stream is over, so it is ordinary
        text and is emitted.
        """
        tail, self._buf = self._buf, ""
        if self._mode == "hold" and _REASONING_COT_SIGNATURE_RE.match(tail):
            self._suppress(tail)
            return ""
        self.visible_text += tail
        return tail


def _append_ephemeral_user_note(params: dict, note: str) -> None:
    """Attach a request-only instruction to ``params["messages"]``.

    Merged into a trailing plain user turn (as a copy — the message dict may be
    shared with the live context) rather than appended beside it:
    strict-alternation chat templates (gemma3 pythonic) reject two consecutive
    plain user turns with HTTP 400, and the Speaches 400-recovery then rebuilds
    the request from the raw context — silently dropping the note it was meant
    to carry. Appended as its own user message only when the history doesn't
    end in a plain user turn.
    """
    messages = list(params.get("messages") or [])
    last = messages[-1] if messages else None
    if (
        isinstance(last, dict)
        and last.get("role") == "user"
        and isinstance(last.get("content"), str)
    ):
        messages[-1] = {**last, "content": f"{last['content']}\n\n{note}"}
    else:
        messages.append({"role": "user", "content": note})
    params["messages"] = messages


class InterruptionMarkerGate:
    """Stateful stream filter that keeps parroted interruption notes out of visible text.

    When a barge-in cuts a reply short, the application layer patches the
    assistant context message with a bracketed reconciliation note —
    ``[interrupted by the caller; the caller did NOT hear …]`` — so the model
    knows what the caller missed. The note is context-only; it is never
    legitimate model OUTPUT. But a model that just read one in its context can
    parrot the pattern into its next reply (prod run 2022: Gemma-26B copied the
    note verbatim, question and all, and TTS read "interrupted by the caller…"
    aloud to the caller). Downstream sanitizers are stateless per-chunk, so a
    note split across sentence-aggregated chunks slips past them — the same
    argument that made :class:`ReasoningTagGate` stateful.

    Feed the reasoning-gated deltas through :meth:`feed`; push only what comes
    back. A span opening with any of the known note openers — ``[interrupted``
    in any casing, or the Hebrew shapes a Hebrew-emitting model parrots the
    same pattern into (``[נקטע``, ``[קטיעה``, ``[הופסק``) — is suppressed
    through its closing ``]``. A chunk-final fragment that could still grow
    into an opener (``"[interr"``, ``"[נק"``) is held until decidable. A span
    that never closes is suppressed to end of stream and discarded at
    :meth:`flush` — annotation-shaped text is meta, never speech — so a
    note-only completion counts as an empty one and the empty-completion retry
    regenerates a real reply. A completion that kept visible text but lost its
    QUESTION to the gate (``suppressed_has_question``) is retried once the same
    way — see the question-swallowed retry in ``_process_context``.
    """

    _OPENERS = ("[interrupted", "[נקטע", "[קטיעה", "[הופסק")

    def __init__(self):
        self._mode = "pass"
        self._buf = ""
        self.visible_text = ""
        self.suppressed_chars = 0
        self.suppressed_preview = ""
        self.suppressed_has_question = False

    def _suppress(self, text: str):
        self.suppressed_chars += len(text)
        if "?" in text:
            self.suppressed_has_question = True
        if len(self.suppressed_preview) < 120:
            self.suppressed_preview += text[: 120 - len(self.suppressed_preview)]

    def feed(self, delta: str) -> str:
        """Consume one visible delta; return the part safe to emit (often all of it)."""
        if not delta:
            return ""
        self._buf += delta
        out = []
        while self._buf:
            if self._mode == "suppress":
                close = self._buf.find("]")
                if close == -1:
                    # No closer yet: the span is meta text either way, so drop
                    # what has accumulated (keeps memory bounded on a runaway
                    # span) and keep suppressing.
                    self._suppress(self._buf)
                    self._buf = ""
                    break
                self._suppress(self._buf[: close + 1])
                self._buf = self._buf[close + 1 :]
                self._mode = "pass"
                continue
            lowered = self._buf.lower()
            start = min(
                (s for s in (lowered.find(o) for o in self._OPENERS) if s != -1),
                default=-1,
            )
            if start != -1:
                out.append(self._buf[:start])
                self._buf = self._buf[start:]
                self._mode = "suppress"
                continue
            # Hold a chunk-final fragment that could still grow into an
            # opener ("[", "[interr", "[נק", …): committing it now would leak
            # the note's head once the next delta completes the word.
            hold = len(self._buf)
            i = self._buf.rfind("[")
            if i != -1 and any(o.startswith(lowered[i:]) for o in self._OPENERS):
                hold = i
            out.append(self._buf[:hold])
            self._buf = self._buf[hold:]
            break
        emitted = "".join(out)
        self.visible_text += emitted
        return emitted

    def flush(self) -> str:
        """End of stream: settle whatever is still buffered.

        A held ``[``-fragment turned out to be ordinary text — emitted. An
        unclosed suppressed span is annotation residue — discarded.
        """
        tail, self._buf = self._buf, ""
        if self._mode == "suppress":
            self._suppress(tail)
            return ""
        self.visible_text += tail
        return tail


# The head of a meta-aside: a parenthesized span the model addresses to the
# SYSTEM rather than to the caller, labelled and colon-terminated — "(Note to
# system: … I should transition to the next stage using `transition_to_3` …)",
# "(Note: Since I cannot actually check a database …)". The label may be
# wrapped in Markdown emphasis, which is how the model marks it as an aside.
# Anchored on label + colon inside a paren: a phone agent never speaks that
# shape, in any language, so the pattern cannot swallow real speech.
_META_ASIDE_CUE_RE = re.compile(
    r"\(\s*\**\s*"
    r"(?:note|nb|internal|system|meta|aside|reminder|instructions?|thought"
    r"|הערה|הערת|פנימי|מערכת|תזכורת|הוראות|הוראה|מחשבה)\b"
    r"[^)\n]{0,40}?:",
    re.IGNORECASE,
)


class MetaAsideGate:
    """Stateful stream filter that keeps model asides-to-the-system out of visible text.

    A model reasoning about its own instructions sometimes writes the reasoning
    into the reply as a labelled parenthetical — prod run 2044: Gemma-26B
    appended ``*(Note to system: … I should transition to the next stage using
    `transition_to_3`. The opening sentence of the next stage will be played
    automatically.)*`` to an otherwise fine Hebrew answer. It is meta, never
    speech, and it reaches every downstream consumer: TTS, the context
    aggregator, and the stored transcript.

    Downstream sanitizers are stateless per-chunk, so an aside split across
    sentence-aggregated chunks is only partly removed — in run 2044 the tail
    was stripped and the head was not, and TTS read the leftover ``<br>. *``
    aloud as "br". Gating at the stream, before aggregation, is the only place
    the whole span is visible at once — the same argument that made
    :class:`ReasoningTagGate` and :class:`InterruptionMarkerGate` stateful.

    Feed the marker-gated deltas through :meth:`feed`; push only what comes
    back. A parenthesized span whose head matches the aside cue is suppressed
    through its closing ``)``, together with the Markdown emphasis wrapping it
    on either side. An ordinary parenthesis is released as soon as the cue is
    ruled out. A span that never closes is suppressed to end of stream and
    discarded at :meth:`flush` — an aside-only completion counts as an empty
    one, so the empty-completion retry regenerates a real reply.
    """

    # Markdown emphasis the model wraps an aside in ("*(Note: …)*").
    _WRAPPER = "*_"
    # Chars after "(" needed before the cue can be ruled out: the longest head
    # the pattern can match is well under this.
    _CUE_LOOKAHEAD = 64

    def __init__(self):
        self._mode = "pass"
        self._buf = ""
        self.visible_text = ""
        self.suppressed_chars = 0
        self.suppressed_preview = ""

    def _suppress(self, text: str):
        self.suppressed_chars += len(text)
        if len(self.suppressed_preview) < 120:
            self.suppressed_preview += text[: 120 - len(self.suppressed_preview)]

    def _wrapper_run_start(self, upto: int) -> int:
        """Index where the emphasis run ending at ``upto`` begins."""
        i = upto
        while i > 0 and self._buf[i - 1] in self._WRAPPER:
            i -= 1
        return i

    def feed(self, delta: str) -> str:
        """Consume one visible delta; return the part safe to emit (often all of it)."""
        if not delta:
            return ""
        self._buf += delta
        out = []
        while self._buf:
            if self._mode == "suppress":
                close = self._buf.find(")")
                if close == -1:
                    # No closer yet: the span is meta either way, so drop what
                    # has accumulated (keeps memory bounded on a runaway span)
                    # and keep suppressing.
                    self._suppress(self._buf)
                    self._buf = ""
                    break
                self._suppress(self._buf[: close + 1])
                self._buf = self._buf[close + 1 :]
                self._mode = "tail"
                continue
            if self._mode == "tail":
                # Absorb the closing emphasis run (")*") so it is not left
                # behind as an orphan marker for TTS to voice.
                i = 0
                while i < len(self._buf) and self._buf[i] in self._WRAPPER:
                    i += 1
                self._suppress(self._buf[:i])
                self._buf = self._buf[i:]
                if not self._buf:
                    break  # run may still be growing — stay in tail
                self._mode = "pass"
                continue
            if self._mode == "decide":
                # The buffer starts with the aside's opening emphasis run (if
                # any) followed by "(".
                k = self._buf.index("(")
                rest = self._buf[k:]
                m = _META_ASIDE_CUE_RE.match(rest)
                if m:
                    self._suppress(self._buf[: k + m.end()])
                    self._buf = self._buf[k + m.end() :]
                    self._mode = "suppress"
                    continue
                if len(rest) < self._CUE_LOOKAHEAD and ")" not in rest and "\n" not in rest:
                    break  # cue still possible — wait for more of the stream
                # Ordinary parenthesis: release the wrapper and the "(", then
                # keep scanning after it.
                out.append(self._buf[: k + 1])
                self._buf = self._buf[k + 1 :]
                self._mode = "pass"
                continue
            # pass
            i = self._buf.find("(")
            if i != -1:
                # An emphasis run glued to the "(" belongs to the candidate
                # aside — hold it back until the cue is decided.
                j = self._wrapper_run_start(i)
                out.append(self._buf[:j])
                self._buf = self._buf[j:]
                self._mode = "decide"
                continue
            # Hold a chunk-final emphasis run: the next delta may open an
            # aside right behind it, and committing the run now would leak the
            # wrapper as speech.
            hold = self._wrapper_run_start(len(self._buf))
            out.append(self._buf[:hold])
            self._buf = self._buf[hold:]
            break
        emitted = "".join(out)
        self.visible_text += emitted
        return emitted

    def flush(self) -> str:
        """End of stream: settle whatever is still buffered.

        A held parenthesis or emphasis run turned out to be ordinary text —
        emitted. An unclosed suppressed span, and the emphasis run trailing a
        closed one, are aside residue — discarded.
        """
        tail, self._buf = self._buf, ""
        if self._mode in ("suppress", "tail"):
            self._suppress(tail)
            return ""
        self.visible_text += tail
        return tail


@dataclass
class OpenAILLMSettings(LLMSettings):
    """Settings for BaseOpenAILLMService.

    Parameters:
        max_completion_tokens: Maximum completion tokens to generate.
    """

    # Override inherited LLMSettings fields to also accept the OpenAI SDK's
    # sentinel, which the service stores here so these fields can be passed
    # through unchanged to the AsyncOpenAI client.
    frequency_penalty: float | None | NotGiven | OpenAINotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    presence_penalty: float | None | NotGiven | OpenAINotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )
    seed: int | None | NotGiven | OpenAINotGiven = field(default_factory=lambda: NOT_GIVEN)
    temperature: float | None | NotGiven | OpenAINotGiven = field(default_factory=lambda: NOT_GIVEN)
    top_p: float | None | NotGiven | OpenAINotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_tokens: int | None | NotGiven | OpenAINotGiven = field(default_factory=lambda: NOT_GIVEN)
    max_completion_tokens: int | None | NotGiven | OpenAINotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )


# OpenAI models that predate strict JSON schema replies: gpt-3.5, gpt-4 and
# gpt-4-turbo, the first gpt-4o snapshot, chatgpt-4o and the o1 previews.
OPENAI_MODEL_WITHOUT_RESPONSE_SCHEMA = re.compile(
    r"^(gpt-3\.5|gpt-4($|-)|gpt-4o-2024-05-13|chatgpt-4o|o1-mini|o1-preview)"
)


class BaseOpenAILLMService(LLMService[OpenAILLMAdapter]):
    """Base class for all services that use the AsyncOpenAI client.

    This service consumes LLMContextFrame frames, which contain a reference to
    an LLMContext object. The context defines what is sent to the LLM for
    completion, including user, assistant, and system messages, as well as tool
    choices and function call configurations.
    """

    Settings = OpenAILLMSettings
    _settings: Settings

    # Set by services for providers other than OpenAI. Without a key the OpenAI
    # client falls back to OPENAI_API_KEY and would send it to that provider.
    _requires_api_key = False

    supports_developer_role: bool = True
    """Whether this service's API supports the "developer" message role.

    OpenAI's native API supports it, but some OpenAI-compatible services
    (e.g. Cerebras) do not. Subclasses that don't support it should set
    this to ``False``, which causes the adapter to convert "developer"
    messages to "user" messages before sending them to the API.
    """

    supports_response_schema: bool = True
    """Whether the API can enforce a response schema. OpenAI-compatible
    services whose API cannot should set this to ``False``."""

    @deprecated(
        "`BaseOpenAILLMService.InputParams` is deprecated since 0.0.105 and will be removed in "
        "2.0.0. Use `BaseOpenAILLMService.Settings` instead."
    )
    class InputParams(BaseModel):
        """Input parameters for OpenAI model configuration.

        .. deprecated:: 0.0.105
            Use ``settings=BaseOpenAILLMService.Settings(...)`` instead of
            ``params=InputParams(...)``.
            Will be removed in 2.0.0.

        Parameters:
            frequency_penalty: Penalty for frequent tokens (-2.0 to 2.0).
            presence_penalty: Penalty for new tokens (-2.0 to 2.0).
            seed: Random seed for deterministic outputs.
            temperature: Sampling temperature (0.0 to 2.0).
            top_k: Top-k sampling parameter (currently ignored by OpenAI).
            top_p: Top-p (nucleus) sampling parameter (0.0 to 1.0).
            max_tokens: Maximum tokens in response (deprecated, use max_completion_tokens).
            max_completion_tokens: Maximum completion tokens to generate.
            service_tier: Service tier to use (e.g., "auto", "flex", "priority").
            extra: Additional model-specific parameters.
        """

        frequency_penalty: float | None = Field(  # pyright: ignore[reportAssignmentType]
            default_factory=lambda: OPENAI_NOT_GIVEN, ge=-2.0, le=2.0
        )
        presence_penalty: float | None = Field(  # pyright: ignore[reportAssignmentType]
            default_factory=lambda: OPENAI_NOT_GIVEN, ge=-2.0, le=2.0
        )
        seed: int | None = Field(  # pyright: ignore[reportAssignmentType]
            default_factory=lambda: OPENAI_NOT_GIVEN, ge=0
        )
        temperature: float | None = Field(  # pyright: ignore[reportAssignmentType]
            default_factory=lambda: OPENAI_NOT_GIVEN, ge=0.0, le=2.0
        )
        # Note: top_k is currently not supported by the OpenAI client library,
        # so top_k is ignored right now.
        top_k: int | None = Field(default=None, ge=0)
        top_p: float | None = Field(  # pyright: ignore[reportAssignmentType]
            default_factory=lambda: OPENAI_NOT_GIVEN, ge=0.0, le=1.0
        )
        max_tokens: int | None = Field(  # pyright: ignore[reportAssignmentType]
            default_factory=lambda: OPENAI_NOT_GIVEN, ge=1
        )
        max_completion_tokens: int | None = Field(  # pyright: ignore[reportAssignmentType]
            default_factory=lambda: OPENAI_NOT_GIVEN, ge=1
        )
        service_tier: str | None = Field(  # pyright: ignore[reportAssignmentType]
            default_factory=lambda: OPENAI_NOT_GIVEN
        )
        extra: dict[str, Any] | None = Field(default_factory=dict)

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key=None,
        base_url=None,
        organization=None,
        project=None,
        default_headers: Mapping[str, str] | None = None,
        service_tier: str | None = None,
        params: InputParams | None = None,
        settings: Settings | None = None,
        retry_timeout_secs: float | None = 5.0,
        retry_on_timeout: bool | None = False,
        client_max_retries: int | None = None,
        client_timeout: Timeout | None = None,
        inference_timeout_secs: float | None = None,
        **kwargs,
    ):
        """Initialize the BaseOpenAILLMService.

        Args:
            model: The OpenAI model name to use (e.g., "gpt-4.1", "gpt-4o").

                .. deprecated:: 0.0.105
                    Use ``settings=BaseOpenAILLMService.Settings(model=...)`` instead.
                    Will be removed in 2.0.0.

            api_key: OpenAI API key. If None, uses environment variable.
            base_url: Custom base URL for OpenAI API. If None, uses default.
            organization: OpenAI organization ID.
            project: OpenAI project ID.
            default_headers: Additional HTTP headers to include in requests.
            service_tier: Service tier to use (e.g., "auto", "flex", "priority").
            params: Input parameters for model configuration and behavior.

                .. deprecated:: 0.0.105
                    Use ``settings=BaseOpenAILLMService.Settings(...)`` instead.
                    Will be removed in 2.0.0.

            settings: Runtime-updatable settings. When provided alongside deprecated
                parameters, ``settings`` values take precedence.
            retry_timeout_secs: How long an inference may go without producing
                output before it is abandoned and re-issued, when
                ``retry_on_timeout`` is set. Defaults to 5.0 seconds.
            retry_on_timeout: Whether to re-issue the request once if the first
                attempt produces no output within ``retry_timeout_secs``.
            client_max_retries: HTTP retries the AsyncOpenAI client performs per
                request. Defaults to ``CLIENT_MAX_RETRIES``; the SDK default of 2
                is too many to sit inside a live conversational turn.
            client_timeout: ``openai.Timeout`` for the AsyncOpenAI client. Defaults
                to the ``CLIENT_*_TIMEOUT_SECS`` constants. Raise the read timeout
                for long non-conversational generations.
            inference_timeout_secs: Per-request timeout applied to
                :meth:`run_inference` only. Defaults to ``INFERENCE_TIMEOUT_SECS``.
                Out-of-band inference is non-streaming, so this bounds total
                generation, not time-to-first-byte, and must be much looser than
                the conversational ``client_timeout``.
            **kwargs: Additional arguments passed to the parent LLMService.

        Raises:
            ValueError: If the service is for a provider other than OpenAI and
                ``api_key`` is empty.
        """
        if self._requires_api_key and not api_key:
            raise ValueError(f"{type(self).__name__} requires an api_key.")

        # 1. Initialize default_settings with hardcoded defaults
        default_settings = self.Settings(
            model="gpt-4.1",
            system_instruction=None,
            frequency_penalty=OPENAI_NOT_GIVEN,
            presence_penalty=OPENAI_NOT_GIVEN,
            seed=OPENAI_NOT_GIVEN,
            temperature=OPENAI_NOT_GIVEN,
            top_p=OPENAI_NOT_GIVEN,
            top_k=None,
            max_tokens=OPENAI_NOT_GIVEN,
            max_completion_tokens=OPENAI_NOT_GIVEN,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            extra={},
        )

        # 2. Apply direct init arg overrides (no warnings in base class)
        if model is not None:
            default_settings.model = model

        # 3. Apply params overrides — only if settings not provided
        if params is not None and not settings:
            default_settings.frequency_penalty = params.frequency_penalty
            default_settings.presence_penalty = params.presence_penalty
            default_settings.seed = params.seed
            default_settings.temperature = params.temperature
            default_settings.top_p = params.top_p
            default_settings.max_tokens = params.max_tokens
            default_settings.max_completion_tokens = params.max_completion_tokens
            if isinstance(params.extra, dict):
                default_settings.extra = params.extra

        # 4. Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            settings=default_settings,
            **kwargs,
        )
        self._service_tier = service_tier
        self._retry_timeout_secs = retry_timeout_secs
        self._retry_on_timeout = retry_on_timeout
        # Read by create_client, so these must be set before it runs.
        self._client_max_retries = client_max_retries
        self._client_timeout = client_timeout
        self._inference_timeout_secs = (
            inference_timeout_secs if inference_timeout_secs is not None else INFERENCE_TIMEOUT_SECS
        )
        self._full_model_name: str = ""
        self._client = self.create_client(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            project=project,
            default_headers=default_headers,
            **kwargs,
        )

        if self._settings.system_instruction:
            logger.debug(f"{self}: Using system instruction: {self._settings.system_instruction}")

        # Store pending function calls that need to be executed after TTS
        self._pending_function_calls = []

        # --- Tool-call loop guard ---------------------------------------
        # A failing/empty tool call (e.g. web_search with no query → Tavily
        # 400) gets its error result written back to the context, which
        # re-prompts the LLM, which can emit the same bad call again — an
        # infinite tool-call loop that freezes the turn. We cap how many
        # *consecutive* tool-call rounds a single user turn may trigger.
        # Once the cap is hit, get_chat_completions() strips tools/tool_choice
        # for the follow-up completion, forcing a plain text answer that can
        # never loop. The counter resets on each new user turn.
        self._max_tool_call_rounds_per_turn = 2
        self._tool_call_rounds_this_turn = 0

        # Cumulative ReasoningTagGate activity for this service instance. The
        # gate previously only logged, so a gate bug was indistinguishable from
        # a genuinely empty completion and its rate was not queryable at all.
        self._reasoning_suppressed_chars_total = 0
        self._reasoning_bounded_releases_total = 0
        # Cumulative InterruptionMarkerGate activity, same rationale.
        self._marker_suppressed_chars_total = 0
        # Cumulative MetaAsideGate activity, same rationale.
        self._aside_suppressed_chars_total = 0

    async def cleanup(self):
        """Release service resources and close the OpenAI-compatible client."""
        await super().cleanup()
        await self._client.close()

    def create_client(
        self,
        api_key=None,
        base_url=None,
        organization=None,
        project=None,
        default_headers=None,
        **kwargs,
    ):
        """Create an AsyncOpenAI client instance.

        The client is bounded: without an explicit ``max_retries`` and ``timeout``
        the SDK defaults to 2 retries and a 600s timeout, which on a voice
        pipeline means one black-holed endpoint can hold a live turn open for
        half an hour. Both bounds are overridable via the ``client_max_retries``
        and ``client_timeout`` constructor arguments.

        Note that subclasses which build their own client (Azure, Google, AWS)
        must apply their own bounds; this only covers the shared AsyncOpenAI path,
        which is what every OpenAI-compatible provider inherits.

        Args:
            api_key: OpenAI API key.
            base_url: Custom base URL for the API.
            organization: OpenAI organization ID.
            project: OpenAI project ID.
            default_headers: Additional HTTP headers.
            **kwargs: Additional client configuration arguments.

        Returns:
            Configured AsyncOpenAI client instance.
        """
        # getattr: a subclass may build its client before BaseOpenAILLMService
        # __init__ has run (Azure does this for its endpoint/api_version).
        configured_retries = getattr(self, "_client_max_retries", None)
        max_retries = configured_retries if configured_retries is not None else CLIENT_MAX_RETRIES
        timeout = getattr(self, "_client_timeout", None) or Timeout(
            connect=CLIENT_CONNECT_TIMEOUT_SECS,
            read=CLIENT_READ_TIMEOUT_SECS,
            write=CLIENT_WRITE_TIMEOUT_SECS,
            pool=CLIENT_POOL_TIMEOUT_SECS,
        )
        return AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            project=project,
            http_client=DefaultAsyncHttpxClient(
                limits=connection_limits(
                    max_keepalive_connections=100, max_connections=1000, keepalive_expiry=None
                )
            ),
            default_headers=default_headers,
            max_retries=max_retries,
            timeout=timeout,
        )

    def can_generate_metrics(self) -> bool:
        """Check if this service can generate processing metrics.

        Returns:
            True, as OpenAI service supports metrics generation.
        """
        return True

    def set_full_model_name(self, full_model_name: str):
        """Set the full AI model name.

        Args:
            full_model_name: The full name of the AI model to use.
        """
        self._full_model_name = full_model_name

    def get_full_model_name(self):
        """Get the current full model name.

        Returns:
            The full name of the AI model being used.
        """
        return self._full_model_name

    async def get_chat_completions(self, context: LLMContext) -> AsyncStream[ChatCompletionChunk]:
        """Get streaming chat completions from OpenAI API with optional timeout and retry.

        Args:
            context: Context to use for the chat completion.
                Contains messages, tools, and tool choice.

        Returns:
            Async stream of chat completion chunks.
        """
        adapter = self.get_llm_adapter()
        self._log_llm_response(context)

        params_from_context = await adapter.get_llm_invocation_params(
            context,
            system_instruction=assert_given(self._settings.system_instruction),
            convert_developer_to_user=not self.supports_developer_role,
        )

        params = self.build_chat_completion_params(params_from_context)

        # Force-tool only on the FIRST completion of a turn. tool_choice="required"
        # (a per-node routing backstop) lives in settings.extra, so it persists
        # across re-prompts — meaning the follow-up completion *after* a tool
        # result is ALSO compelled to call a tool, and so on, spinning a routing
        # node through 3 dispatches/turn (set_caller_gender / transitions re-fired
        # every round → huge latency + stuck call). Once this turn has already
        # produced one tool call, downgrade "required" → "auto" so the follow-up
        # can answer in text and END the turn. The first completion still honors
        # "required" (the forced transition), so reliability is unchanged.
        if self._tool_call_rounds_this_turn >= 1 and params.get("tool_choice") == "required":
            params["tool_choice"] = "auto"

        # Tool-call loop guard: once a single user turn has triggered the max
        # number of consecutive tool-call rounds, disable tools for the
        # follow-up completion so the model is forced to answer in plain text.
        # This guarantees a failing/empty tool (e.g. web_search with no query)
        # can never spin in an infinite re-prompt loop.
        if self._tool_call_rounds_this_turn >= self._max_tool_call_rounds_per_turn:
            if params.get("tools"):
                logger.warning(
                    f"{self}: tool-call loop guard hit "
                    f"({self._tool_call_rounds_this_turn} consecutive rounds this "
                    f"turn); disabling tools for this completion to force a text answer"
                )
            params.pop("tools", None)
            params.pop("tool_choice", None)

        # An empty completion with tools enabled is almost always the server's
        # tool parser swallowing a malformed textual call (vLLM pythonic buffers
        # `[`-prefixed output, fails to parse e.g. `['func()']`, and streams
        # NOTHING — run 636's 11.7s dead turn). Re-sending the identical request
        # just reproduces the swallow, so the retry drops tools: prose comes
        # through, and a call the model still leaks as text is executed by
        # _recover_leaked_tool_call. tool_choice="required" (routing nodes) is
        # exempt — those force the structured path server-side and need the call.
        if (
            getattr(self, "_empty_retry_depth", 0) > 0
            and params.get("tools")
            and params.get("tool_choice") != "required"
        ):
            logger.warning(
                f"{self}: retrying an empty completion without tools so the "
                f"server tool parser cannot swallow the output again"
            )
            params.pop("tools", None)
            params.pop("tool_choice", None)

        # Final empty retry: the identical context has already produced every
        # previous attempt's empty completion, and a deterministic-ish model
        # (Gemma-4 emptied 4x in a row on run 2000) will just reproduce it.
        # Append an ephemeral instruction so the prompt differs and explicitly
        # demands text. Request-only — params["messages"] is rebuilt from the
        # context per call, so the shared context is never polluted.
        if getattr(self, "_empty_retry_depth", 0) >= MAX_EMPTY_COMPLETION_RETRIES:
            nudge = (
                # Routing nodes keep tool_choice="required" through retries —
                # there the empty was a swallowed malformed call, so demand a
                # correct call, not prose.
                "(Your previous replies were empty. Emit the required tool call correctly now.)"
                if params.get("tools")
                # Everything generated here is SPOKEN to the caller — the
                # nudge must forbid meta-commentary or the model narrates its
                # own state aloud ("Note to user: the model was instructed…",
                # observed live on a stress run).
                else "(Your previous replies were empty and the caller is "
                "still waiting. Say the next thing to the caller NOW, in the "
                "conversation's language. Output ONLY the words the caller "
                "should hear — no notes, no explanations, no mention of "
                "instructions or internal state, no English unless the "
                "conversation is in English.)"
            )
            _append_ephemeral_user_note(params, nudge)

        # One-shot correction armed by the question-swallowed retry (and by an
        # empty retry whose discarded note carried a question): the previous
        # completion wrapped its real content in interruption-note notation, so
        # the retry must be TOLD what survived and to continue in plain words —
        # the identical context otherwise tends to reproduce the identical note
        # (runs 2137/2139). Request-only like the nudge above, and consumed
        # here so it can never outlive the request it was armed for. Written
        # WITHOUT brackets so the correction itself never becomes parroting
        # bait for the very gate that made it necessary.
        correction_heard = getattr(self, "_marker_correction_pending", None)
        if correction_heard is not None:
            self._marker_correction_pending = None
            if correction_heard:
                correction = (
                    "(Internal correction, invisible to the caller. Do not "
                    "mention it or apologize for it. Part of your last reply "
                    "copied the internal interruption-note format, so it was "
                    "discarded and never spoken aloud. The caller has heard "
                    f"only: “{correction_heard}”. Continue from exactly there "
                    "without repeating those words: say the missing part in "
                    "plain spoken words in the conversation's language, and if "
                    "you owe the caller a question, ask it now, briefly and "
                    "naturally. Never use square-bracket notation in a reply.)"
                )
            else:
                correction = (
                    "(Internal correction, invisible to the caller. Do not "
                    "mention it or apologize for it. Your last reply was only "
                    "internal interruption-note text, so it was discarded and "
                    "never spoken aloud. Reply to the caller again in plain "
                    "spoken words in the conversation's language, and if you "
                    "owe the caller a question, ask it now, briefly and "
                    "naturally. Never use square-bracket notation in a reply.)"
                )
            _append_ephemeral_user_note(params, correction)

        async def _create():
            # One reconnect retry: a transient connection blip otherwise kills
            # the whole turn (run 1999 — APIConnectionError → dead air).
            try:
                return await self._client.chat.completions.create(**params)
            except APIConnectionError:
                # ...but not past this turn's total generation budget: the
                # reconnect stacks on top of the empty-completion ladder and the
                # SDK's own retries, and the caller is already waiting.
                if self._generation_budget_remaining() <= 0:
                    logger.warning(
                        f"{self}: connection error on completion request — "
                        f"generation budget exhausted, not reconnecting"
                    )
                    raise
                logger.warning(
                    f"{self}: connection error on completion request — "
                    f"retrying once on a fresh connection"
                )
                await asyncio.sleep(0.3)
                return await self._client.chat.completions.create(**params)

        if self._retry_on_timeout:
            try:
                chunks = await asyncio.wait_for(_create(), timeout=self._retry_timeout_secs)
                return chunks
            except (TimeoutError, APITimeoutError):
                # Retry, this time without a timeout so we get a response
                logger.debug(f"{self}: Retrying chat completion due to timeout")
                chunks = await _create()
                return chunks
        else:
            chunks = await _create()
            return chunks

    def build_chat_completion_params(self, params_from_context: OpenAILLMInvocationParams) -> dict:
        """Build parameters for chat completion request.

        Subclasses can override this to customize parameters for different providers.

        Args:
            params_from_context: Parameters, derived from the LLM context, to
                use for the chat completion. Contains messages, tools, and tool
                choice.

        Returns:
            Dictionary of parameters for the chat completion request.
        """
        params = {
            "model": self._settings.model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "frequency_penalty": self._settings.frequency_penalty,
            "presence_penalty": self._settings.presence_penalty,
            "seed": self._settings.seed,
            "temperature": self._settings.temperature,
            "top_p": self._settings.top_p,
            "max_tokens": self._settings.max_tokens,
            "max_completion_tokens": self._settings.max_completion_tokens,
            "service_tier": self._service_tier
            if self._service_tier is not None
            else OPENAI_NOT_GIVEN,
        }

        # Messages, tools, tool_choice
        params.update(params_from_context)

        params.update(self._settings.extra)

        # `extra` outlives the request that justified it: a routing node parks
        # tool_choice="required" there, and the next completion built through
        # here may carry NO tools at all (run_inference — extraction/realign/
        # attribution — and any node whose function list is empty). OpenAI
        # tolerates the orphan tool_choice; Google's OpenAI-compat endpoint
        # 400s the whole request ("When using `tool_choice`, `tools` must be
        # set"), silently killing the extraction. No tools → no tool_choice.
        if not params.get("tools"):
            params.pop("tool_choice", None)

        return params

    @staticmethod
    def _merge_extra_body(params: dict[str, Any], fields: Mapping[str, Any]):
        """Add provider-specific fields to a request's ``extra_body``.

        The OpenAI client rejects keyword arguments it doesn't know, so fields
        specific to an OpenAI-compatible provider travel in ``extra_body``,
        which the client merges into the request JSON as-is.

        Args:
            params: Request parameters, updated in place. An ``extra_body``
                already there, supplied through ``Settings.extra``, wins key by
                key, matching how ``extra`` overrides every other request
                parameter. It is copied rather than modified.
            fields: Fields to add. Unset and ``None`` values are omitted.
        """
        extra_body = {
            name: value for name, value in fields.items() if is_given(value) and value is not None
        }
        extra_body.update(params.get("extra_body") or {})
        if extra_body:
            params["extra_body"] = extra_body

    @staticmethod
    def model_supports_response_schema(model: str) -> bool:
        """Whether a model can enforce a response schema.

        OpenAI models before gpt-4o-mini and gpt-4o-2024-08-06 cannot.

        Args:
            model: The model name.
        """
        return not OPENAI_MODEL_WITHOUT_RESPONSE_SCHEMA.match(model)

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        """Run a one-shot, out-of-band (i.e. out-of-pipeline) inference with the given LLM context.

        This path carries its own per-request timeout (``inference_timeout_secs``,
        default ``INFERENCE_TIMEOUT_SECS``) instead of the client's conversational
        read timeout. The completion is non-streaming, so the client's read bound
        would apply to total generation rather than to time-to-first-byte and would
        cap post-call analysis at a value picked for a live turn.

        Args:
            context: The LLM context containing conversation history.
            max_tokens: Optional maximum number of tokens to generate. If provided,
                overrides the service's default max_tokens/max_completion_tokens setting.
            system_instruction: Optional system instruction to use for this inference.
                If provided, overrides any system instruction in the context.
            response_schema: Optional JSON schema the reply must follow. The
                service asks the provider to enforce it, so the reply is JSON
                text matching the schema.

        Returns:
            The LLM's response as a string, or None if no response is generated.
        """
        result, _ = await self.run_inference_with_usage(
            context,
            max_tokens=max_tokens,
            system_instruction=system_instruction,
            response_schema=response_schema,
        )
        return result

    async def run_inference_with_usage(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> tuple[str | None, LLMTokenUsage | None]:
        """Run a one-shot inference and return the response with its token usage.

        See :meth:`LLMService.run_inference_with_usage` (OpenAI's
        ``prompt_tokens`` already include cached tokens, so no normalization is
        needed) and :meth:`run_inference` for the timeout and output-hygiene
        semantics of this path.
        """
        effective_instruction = system_instruction or assert_given(
            self._settings.system_instruction
        )
        adapter = self.get_llm_adapter()
        invocation_params = await adapter.get_llm_invocation_params(
            context,
            system_instruction=effective_instruction,
            convert_developer_to_user=not self.supports_developer_role,
        )

        # Build params using the same method as streaming completions
        params = self.build_chat_completion_params(invocation_params)

        # Override for non-streaming
        params["stream"] = False
        params.pop("stream_options", None)

        # Override max_tokens if provided
        if max_tokens is not None:
            # Use max_completion_tokens for newer models, fallback to max_tokens
            if "max_completion_tokens" in params:
                params["max_completion_tokens"] = max_tokens
            else:
                params["max_tokens"] = max_tokens

        # Out-of-band inference gets its own, looser per-request timeout: see the
        # INFERENCE_TIMEOUT_SECS note. `extra` may already carry an explicit
        # timeout; if it does, respect it.
        if "timeout" not in params:
            inference_timeout = getattr(self, "_inference_timeout_secs", None)
            if inference_timeout is None:
                inference_timeout = INFERENCE_TIMEOUT_SECS
            params["timeout"] = inference_timeout

        response_schema = self._check_response_schema(response_schema)
        if response_schema is not None:
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": response_schema, "strict": True},
            }

        # LLM completion
        response = await self._client.chat.completions.create(**params)

        # getattr: OpenAI-compatible endpoints don't all report usage.
        raw_usage = getattr(response, "usage", None)
        usage = self._token_usage(raw_usage) if raw_usage else None

        content = response.choices[0].message.content
        # Same reasoning hygiene as the streaming path: a thinking model can
        # prefix its answer with a <thought>/<think> block, which would poison
        # every out-of-band consumer (variable extraction JSON, call tagging,
        # DNC classification, summaries). One whole-string pass through the
        # gate applies identical semantics: closed blocks dropped, run-to-limit
        # CoT dropped, a direct answer behind a lone opener kept.
        if content and "<" in content:
            gate = ReasoningTagGate()
            cleaned = gate.feed(content) + gate.flush()
            if gate.suppressed_chars:
                logger.warning(
                    f"{self}: suppressed {gate.suppressed_chars} chars of leaked "
                    f"model reasoning from run_inference output"
                )
            content = cleaned
        # And the same parroted-annotation hygiene (see InterruptionMarkerGate).
        if content and "[" in content:
            marker_gate = InterruptionMarkerGate()
            cleaned = marker_gate.feed(content) + marker_gate.flush()
            if marker_gate.suppressed_chars:
                logger.warning(
                    f"{self}: suppressed {marker_gate.suppressed_chars} chars of "
                    f"parroted interruption-annotation text from run_inference output"
                )
            content = cleaned
        # And the same aside-to-the-system hygiene (see MetaAsideGate).
        if content and "(" in content:
            aside_gate = MetaAsideGate()
            cleaned = aside_gate.feed(content) + aside_gate.flush()
            if aside_gate.suppressed_chars:
                logger.warning(
                    f"{self}: suppressed {aside_gate.suppressed_chars} chars of "
                    f"model meta-aside text from run_inference output"
                )
            content = cleaned
        return content, usage

    # Clock read by the per-turn generation budget. Indirected through an
    # overridable attribute so a test can inject a fake clock without
    # monkeypatching the stdlib `time` module, which is process-global and would
    # also replace asyncio's event-loop clock.
    _generation_clock: Callable[[], float] = staticmethod(time.monotonic)

    def _generation_budget_remaining(self) -> float:
        """Seconds left in this turn's total generation budget.

        Returns ``inf`` when no deadline has been stamped (a generation started
        outside ``_process_context``), so the budget can only ever shorten a
        retry ladder, never block a first attempt.
        """
        deadline = getattr(self, "_turn_generation_deadline", None)
        if deadline is None:
            return float("inf")
        return deadline - self._generation_clock()

    def _token_usage(self, usage: CompletionUsage) -> LLMTokenUsage:
        """Convert a chat completion's usage into Pipecat's token usage.

        Follows OpenAI's convention, where ``completion_tokens`` includes the
        reasoning tokens reported in ``completion_tokens_details``. Providers
        that report reasoning elsewhere, or apart from ``completion_tokens``,
        override this.

        Args:
            usage: The usage reported with the completion.

        Returns:
            The token usage to report.
        """
        cached_tokens = (
            usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else None
        )
        # Tokens written into the prompt cache, billed above the input rate.
        # Providers without prompt caching omit the field, which reads as "not
        # reported" rather than zero.
        cache_write_tokens = (
            getattr(usage.prompt_tokens_details, "cache_write_tokens", None)
            if usage.prompt_tokens_details
            else None
        )
        reasoning_tokens = (
            usage.completion_tokens_details.reasoning_tokens
            if usage.completion_tokens_details
            else None
        )
        return LLMTokenUsage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            cache_read_input_tokens=cached_tokens,
            cache_creation_input_tokens=cache_write_tokens,
            reasoning_tokens=reasoning_tokens,
        )

    @traced_llm
    async def _process_context(self, context: LLMContext):
        # Stamp the wall-clock budget for this turn's whole retry ladder on the
        # outermost generation only; the recursive empty-completion and
        # question-swallowed retries below re-enter this method and must share
        # one deadline. Three retry layers (retry recursion, the connection
        # retry, and the SDK's own max_retries) otherwise multiply into
        # minutes of dead air on a degraded server.
        if (
            getattr(self, "_empty_retry_depth", 0) == 0
            and getattr(self, "_marker_question_retry_depth", 0) == 0
        ):
            self._turn_generation_deadline = (
                self._generation_clock() + EMPTY_RETRY_TOTAL_BUDGET_SECS
            )

        functions_list = []
        arguments_list = []
        tool_id_list = []
        func_idx = 0
        function_name = ""
        arguments = ""
        tool_call_id = ""
        # Accumulate streamed content so we can recover a tool call the model
        # emitted as plain text instead of a structured tool_calls delta.
        content_buffer = ""
        # Keep leaked chain-of-thought (<thought>/<think> blocks) out of every
        # downstream consumer: only what the gate emits is pushed as text.
        # ``content_buffer`` stays RAW so tool-call recovery still sees a call
        # written inside a reasoning block.
        reasoning_gate = ReasoningTagGate()
        # Chained after the reasoning gate: a parroted interruption note must
        # never reach TTS, the context aggregator, or transcripts.
        marker_gate = InterruptionMarkerGate()
        # Last in the chain: an aside the model addresses to the system rather
        # than the caller, same "never speech, never stored" rationale.
        aside_gate = MetaAsideGate()

        # Reset pending function calls when processing a new context
        self._pending_function_calls = []

        # Flag to store whether some text was generated in the current generation
        text_generated_signal = False

        await self.start_ttfb_metrics()

        # Generate chat completions from LLMContext
        chunk_stream = await self.get_chat_completions(context)

        # Ensure stream and its async iterator are closed on cancellation/exception
        # to prevent socket leaks and uvloop crashes. Closing the iterator first
        # cascades cleanup through nested async generators (httpx/httpcore internals),
        # preventing uvloop's broken asyncgen finalizer from firing on Python 3.12+
        # (MagicStack/uvloop#699).
        @asynccontextmanager
        async def _closing(stream):
            chunk_iter = stream.__aiter__()
            try:
                yield chunk_iter
            finally:
                # Bounded: this finally also runs on cancellation, and over a
                # wedged connection aclose() itself can hang forever — which
                # makes the task un-cancellable, blocks _start_interruption's
                # inline cancel, and freezes the whole pipeline (run 350).
                # Past the bound the socket is leaked; process teardown reaps.
                async def _cleanup():
                    # Close the iterator first to cascade cleanup through
                    # nested async generators (httpx/httpcore internals).
                    if hasattr(chunk_iter, "aclose"):
                        await chunk_iter.aclose()
                    # Then close the stream to release HTTP resources.
                    if hasattr(stream, "close"):
                        await stream.close()
                    elif hasattr(stream, "aclose"):
                        await stream.aclose()

                try:
                    await asyncio.wait_for(_cleanup(), STREAM_CLEANUP_TIMEOUT_SECS)
                except TimeoutError:
                    logger.warning(
                        f"{self}: stream cleanup timed out after "
                        f"{STREAM_CLEANUP_TIMEOUT_SECS}s — abandoning the connection"
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.warning(f"{self}: stream cleanup failed: {e}")

        async def _timeout_guarded(it):
            # A server that accepts the request but then stops streaming (the
            # response never produces another chunk and never terminates)
            # would otherwise hang this generation forever: heartbeats queue
            # behind it, the pipeline stalls, and the call goes silent until
            # hangup (run 350). Bound the wait per chunk and treat a timeout
            # as end-of-stream — if nothing was generated, the empty-completion
            # retry below re-runs the turn on a fresh connection.
            while True:
                try:
                    yield await asyncio.wait_for(it.__anext__(), STREAM_CHUNK_TIMEOUT_SECS)
                except StopAsyncIteration:
                    return
                except TimeoutError:
                    logger.warning(
                        f"{self}: no stream chunk for {STREAM_CHUNK_TIMEOUT_SECS}s — "
                        f"server stopped streaming mid-response; treating as end of stream"
                    )
                    return

        # Providers differ in how often they send usage: some once at the end,
        # others a cumulative snapshot on every chunk. Holding the latest and
        # reporting it after the stream keeps that to one report per completion.
        token_usage: LLMTokenUsage | None = None

        try:
            async with _closing(chunk_stream) as chunk_iter:
                async for chunk in _timeout_guarded(chunk_iter):
                    if chunk.usage:
                        token_usage = self._token_usage(chunk.usage)

                    if chunk.model and self.get_full_model_name() != chunk.model:
                        self.set_full_model_name(chunk.model)

                    if chunk.choices is None or len(chunk.choices) == 0:
                        continue

                    await self.stop_ttfb_metrics()

                    if not chunk.choices[0].delta:
                        continue

                    if chunk.choices[0].delta.tool_calls:
                        # A turn that only calls tools produces no answer text, so
                        # the call itself is what the caller gets and TTFAT ends
                        # here rather than going unmeasured.
                        await self.stop_ttfat_metrics()

                        # We're streaming the LLM response to enable the fastest response times.
                        # For text, we just yield each chunk as we receive it and count on consumers
                        # to do whatever coalescing they need (eg. to pass full sentences to TTS)
                        #
                        # If the LLM is a function call, we'll do some coalescing here.
                        # If the response contains a function name, we'll yield a frame to tell consumers
                        # that they can start preparing to call the function with that name.
                        # We accumulate all the arguments for the rest of the streamed response, then when
                        # the response is done, we package up all the arguments and the function name and
                        # yield a frame containing the function name and the arguments.

                        tool_call = chunk.choices[0].delta.tool_calls[0]
                        if tool_call.index != func_idx:
                            functions_list.append(function_name)
                            arguments_list.append(arguments or "{}")
                            tool_id_list.append(tool_call_id)
                            function_name = ""
                            arguments = ""
                            tool_call_id = ""
                            func_idx += 1
                        if tool_call.function and tool_call.function.name:
                            function_name += tool_call.function.name
                            tool_call_id = tool_call.id
                        if tool_call.function and tool_call.function.arguments:
                            # Keep iterating through the response to collect all the argument fragments
                            arguments += tool_call.function.arguments
                    elif chunk.choices[0].delta.content:
                        content_buffer += chunk.choices[0].delta.content
                        visible_delta = aside_gate.feed(
                            marker_gate.feed(reasoning_gate.feed(chunk.choices[0].delta.content))
                        )
                        if visible_delta:
                            text_generated_signal = True
                            await self._push_llm_text(visible_delta)

                    # When gpt-4o-audio / gpt-4o-mini-audio is used for llm or stt+llm
                    # we need to get LLMTextFrame for the transcript
                    elif (
                        hasattr(chunk.choices[0].delta, "audio")
                        and chunk.choices[0].delta.audio
                        and chunk.choices[0].delta.audio.get("transcript")
                    ):
                        await self.push_frame(
                            LLMTextFrame(chunk.choices[0].delta.audio["transcript"])
                        )
        finally:
            # Report even if the response is interrupted or cancelled mid-stream.
            if token_usage:
                await self.start_llm_usage_metrics(token_usage)

        # Recover a tool call the model emitted as plain text instead of a
        # structured tool_calls delta (e.g. Gemma-3 via vLLM's pythonic parser
        # writes `[func(args)]` into the content). Only fires when no structured
        # call was produced AND the content contains a call to a *registered*
        # tool, so the normal path is untouched. The recovered call is fed into
        # the same variables the block below consumes, reusing all of its
        # tested defer/run logic.
        #
        # Respect the per-turn loop guard: once it has tripped, get_chat_completions
        # strips `tools` from the request to force a plain-text answer — but a model
        # like Gemma keeps LEAKING the call as text regardless, and recovering it
        # would re-execute a call that keeps getting rejected (missing-slot /
        # waiting-for-user / stray transition), spinning the exact infinite loop the
        # guard exists to stop. So when the guard is active, do NOT recover: let the
        # leaked syntax stay plain text (stripped from speech downstream) and end the
        # turn on the model's words.
        # Release any held-back stream tail, then settle what is actually
        # VISIBLE this turn. Reasoning the gate suppressed exists in the raw
        # buffer but was never pushed downstream — every "did we say anything /
        # what did we say" signal below must use the visible text, or a
        # thought-only completion counts as a spoken reply and the turn dies
        # silently.
        gate_tail = (
            aside_gate.feed(marker_gate.feed(reasoning_gate.flush()) + marker_gate.flush())
            + aside_gate.flush()
        )
        if gate_tail:
            text_generated_signal = True
            await self._push_llm_text(gate_tail)
        # The aside gate is the last filter before push, so its visible text
        # is exactly what went downstream — the "did we say anything / what
        # did we say" signals below must read it, or a note-only completion
        # counts as a spoken reply and the turn dies silently.
        visible_text = aside_gate.visible_text
        self._reasoning_bounded_releases_total += reasoning_gate.bounded_releases
        if reasoning_gate.suppressed_chars:
            self._reasoning_suppressed_chars_total += reasoning_gate.suppressed_chars
            logger.warning(
                f"{self}: suppressed {reasoning_gate.suppressed_chars} chars of "
                f"leaked model reasoning from the stream "
                f"(starts: {reasoning_gate.suppressed_preview[:80]!r}; "
                f"{self._reasoning_suppressed_chars_total} chars / "
                f"{self._reasoning_bounded_releases_total} bounded releases this session)"
            )
        if marker_gate.suppressed_chars:
            self._marker_suppressed_chars_total += marker_gate.suppressed_chars
            logger.warning(
                f"{self}: suppressed {marker_gate.suppressed_chars} chars of "
                f"parroted interruption-annotation text from the stream "
                f"(starts: {marker_gate.suppressed_preview[:80]!r}; "
                f"{self._marker_suppressed_chars_total} chars this session)"
            )
        if aside_gate.suppressed_chars:
            self._aside_suppressed_chars_total += aside_gate.suppressed_chars
            logger.warning(
                f"{self}: suppressed {aside_gate.suppressed_chars} chars of "
                f"model meta-aside text from the stream "
                f"(starts: {aside_gate.suppressed_preview[:80]!r}; "
                f"{self._aside_suppressed_chars_total} chars this session)"
            )

        loop_guard_tripped = self._tool_call_rounds_this_turn >= self._max_tool_call_rounds_per_turn
        # Recover a call the model wrote as prose (structured tool_calls empty).
        # Runs on the RAW buffer: a call written inside a reasoning block is
        # still a real call. Hoisted above the empty-retry so a thought-only
        # completion that DID decide on a call executes it instead of burning a
        # retry on a fresh generation.
        recovered = None
        if not function_name and content_buffer and not loop_guard_tripped:
            recovered = _recover_leaked_tool_call(
                content_buffer, [n for n in self._functions.keys() if n]
            )
        # EMPTY-GENERATION RETRY: no visible text and no tool call = a dead
        # turn — the caller hears silence and unanswered messages pile up (two
        # consecutive empty completions swallowed a booking slot and a phone
        # number on a live flow; wf15 run 1893 stalled at the party node after
        # ONE empty + one failed retry). A completion that was ONLY suppressed
        # reasoning is just as dead as a truly empty one. A single retry is not
        # enough for a model that empties transiently (Gemma-4): retry up to
        # MAX_EMPTY_COMPLETION_RETRIES, each a fresh attempt on the same
        # context, before giving up to idle handling. Healthy turns never reach
        # here, so this adds latency only to a turn that would otherwise have
        # gone silent.
        #
        # The depth cap alone is not a latency bound: each attempt can take as
        # long as the client's read timeout, so the ladder is also cut off by
        # EMPTY_RETRY_TOTAL_BUDGET_SECS of wall clock measured from the turn's
        # first generation. On a healthy server (sub-second TTFT) the budget
        # never binds and all retries run; on a degraded one the caller gets the
        # fall-through to idle handling seconds earlier instead of waiting out
        # every attempt.
        if not function_name and not recovered and not visible_text.strip():
            depth = getattr(self, "_empty_retry_depth", 0)
            budget_left = self._generation_budget_remaining()
            if depth < MAX_EMPTY_COMPLETION_RETRIES and budget_left > 0:
                self._empty_retry_depth = depth + 1
                if marker_gate.suppressed_has_question:
                    # The note-only completion carried a question inside the
                    # discarded note: aim the retry with the correction
                    # instead of re-rolling blind — the same context tends to
                    # reproduce the same note (runs 2137/2139 regenerated it
                    # verbatim).
                    self._marker_correction_pending = ""
                try:
                    logger.warning(
                        f"{self}: empty completion (no visible text, no tool calls) — "
                        f"retry {self._empty_retry_depth}/{MAX_EMPTY_COMPLETION_RETRIES} "
                        f"({budget_left:.1f}s of budget left)"
                    )
                    await self._process_context(context)
                finally:
                    self._empty_retry_depth -= 1
                    self._marker_correction_pending = None
                return
            if depth < MAX_EMPTY_COMPLETION_RETRIES:
                # Stopped by the clock rather than the attempt count. Logged
                # distinctly so the exhaustion rate is measurable before anyone
                # tunes EMPTY_RETRY_TOTAL_BUDGET_SECS.
                logger.warning(
                    f"{self}: empty completion — retry budget exhausted after "
                    f"{depth + 1} attempt(s) in {EMPTY_RETRY_TOTAL_BUDGET_SECS:.1f}s; "
                    f"giving up on this turn"
                )

        # QUESTION-SWALLOWED RETRY: the marker gate stripped a parroted
        # interruption note that carried a question, and the visible remainder
        # asks nothing — the caller gets a bare acknowledgment and the flow
        # dead-ends (prod runs 2137/2139: "סבבה, הבנתי" with the survey's next
        # question inside the discarded note, twice in a row, until the caller
        # hung up). The model's INTENT was right each time; only the envelope
        # was fatal. So run one corrective retry under an ephemeral request-only
        # instruction (same mechanism as the final empty-retry nudge): the
        # already-pushed prefix has been spoken and stays, and the retry is told
        # to continue from it — its output arrives downstream as the turn's next
        # sentence. No tool call exempts the turn: a transition delivers the
        # destination's opening deterministically, so nothing is owed here.
        if (
            not function_name
            and not recovered
            and visible_text.strip()
            and "?" not in visible_text
            and marker_gate.suppressed_has_question
        ):
            depth = getattr(self, "_marker_question_retry_depth", 0)
            budget_left = self._generation_budget_remaining()
            if depth < 1 and budget_left > 0:
                self._marker_question_retry_depth = depth + 1
                self._marker_correction_pending = visible_text.strip()[-160:]
                try:
                    logger.warning(
                        f"{self}: marker gate swallowed this turn's question "
                        f"(kept: {visible_text.strip()[-60:]!r}) — one corrective "
                        f"retry ({budget_left:.1f}s of budget left)"
                    )
                    await self._process_context(context)
                finally:
                    self._marker_question_retry_depth = depth
                    self._marker_correction_pending = None
                return
            logger.warning(
                f"{self}: marker gate swallowed this turn's question — "
                + (
                    "correction already retried once; leaving the reply as spoken"
                    if depth >= 1
                    else "generation budget exhausted; leaving the reply as spoken"
                )
            )

        # What the caller actually HEARS this turn. For a recovered leaked call
        # this is the visible text minus the call syntax — the raw form ends
        # with "[transition_to_x()]", which masks the real tail of the spoken
        # reply (a trailing "?" that downstream open-question guards key on).
        spoken_text = visible_text
        if recovered:
            rec_name, rec_args, rec_start, rec_end = recovered
            function_name = rec_name
            arguments = json.dumps(rec_args)
            tool_call_id = f"recovered_{func_idx}"
            logger.warning(
                f"{self}: recovered tool call '{rec_name}' emitted as plain "
                f"text (structured tool_calls was empty)"
            )
            # If the call was the only SPEAKABLE content, downstream stripping
            # leaves nothing to play — so no BotStoppedSpeakingFrame will fire
            # to flush a deferred call and the transition would be silently
            # dropped at the next generation. Judge the remainder's
            # speakability, not mere non-emptiness: a markdown fence /
            # "tool_code" label / stray punctuation around the recovered call
            # all strip to silence downstream (run 96 fence precedent).
            # ``rec_start``/``rec_end`` index the RAW buffer; the call may sit
            # inside a suppressed reasoning block and not appear in the visible
            # text at all, so remove it from the visible text by value.
            call_text = content_buffer[rec_start:rec_end]
            remainder = visible_text
            if call_text and call_text in remainder:
                remainder = remainder.replace(call_text, " ")
            remainder = remainder.strip()
            # Fence/label residue around the recovered call is never
            # spoken — exclude it from the spoken-text signal too, or a
            # trailing ``` masks the reply's real tail (the engine's
            # open-question end guard keys on a trailing "?").
            spoken_text = re.sub(
                r"`{2,}[ \t]*[A-Za-z_][\w-]*|`{2,}|\btool_code\b", "", remainder
            ).strip()
            speakable = re.sub(r"[\s.,;:!?\-–—'\"()\[\]]+", "", spoken_text)
            if not speakable:
                text_generated_signal = False

        # if we got a function name and arguments, check to see if it's a function with
        # a registered handler. If so, run the registered callback, save the result to
        # the context, and re-prompt to get a chat answer. If we don't have a registered
        # handler, raise an exception.
        if function_name:
            # This completion produced at least one tool call: count it as one
            # round against the per-turn loop guard. The next completion (the
            # re-prompt after the tool result) will have tools stripped once the
            # cap is reached (see get_chat_completions).
            self._tool_call_rounds_this_turn += 1

            # added to the list as last function name and arguments not added to the list
            functions_list.append(function_name)
            arguments_list.append(arguments or "{}")
            tool_id_list.append(tool_call_id)

            function_calls = []

            for function_name, arguments, tool_id in zip(
                functions_list, arguments_list, tool_id_list
            ):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    # A generation that hits its token limit mid-arguments
                    # leaves unterminated JSON. Repair (close the dangling
                    # string/braces) and retry — a partially captured call
                    # beats a dropped one, and blank fields are validated by
                    # the application's own handlers.
                    repaired = _repair_truncated_json(arguments)
                    if repaired is None:
                        logger.warning(
                            f"{self}: Failed to parse function call arguments: {arguments}"
                        )
                        continue
                    logger.warning(
                        f"{self}: repaired truncated function call arguments: "
                        f"{str(arguments)[:80]!r}"
                    )
                    arguments = repaired

                # Drop a malformed web_search call with an empty/missing query
                # before it can run (Tavily would 400 and the error result would
                # re-prompt the model into the same bad call). Skipping it here
                # lets the model answer in plain text instead of looping.
                if (
                    function_name == "web_search"
                    and not str((arguments or {}).get("query", "")).strip()
                ):
                    logger.warning(
                        f"{self}: dropping web_search call with empty/missing 'query' "
                        f"argument (malformed); model must answer without it"
                    )
                    continue

                function_calls.append(
                    FunctionCallFromLLM(
                        context=context,
                        tool_call_id=tool_id,
                        function_name=function_name,
                        arguments=arguments,
                    )
                )

            # Every collected call was dropped (e.g. only a malformed
            # web_search). Nothing to run or defer — let the turn proceed with
            # whatever text was generated.
            if not function_calls:
                return

            # Send the info frame with function calls so that it can be traced by service_decorators
            await self.push_frame(
                FunctionCallsFromLLMInfoFrame(function_calls=function_calls),
                direction=FrameDirection.DOWNSTREAM,
            )

            # Reliable co-emission signal for downstream consumers (the workflow
            # engine's destination-generation suppression). Reading it here — the
            # moment we know whether THIS generation produced spoken prose — is
            # race-free, unlike inferring it from the aggregated assistant message
            # in the shared context, which on a real (WebRTC) call is often not yet
            # committed when the deferred transition handler runs (→ the engine
            # sees "silent", lets the destination node generate, and the caller
            # hears TWO replies for one turn). True only for real, non-whitespace
            # prose, matching the defer condition below.
            # Visible text only: suppressed reasoning never reached TTS, so a
            # thought-only completion must count as silent here or the deferred
            # call below waits forever for a BotStoppedSpeakingFrame.
            self._last_generation_had_text = bool(text_generated_signal and visible_text.strip())
            # The words themselves, for guards that need more than the bool —
            # e.g. the workflow engine's open-question end guard reads the
            # trailing "?" of the co-spoken reply. Reading the aggregated
            # assistant message from the shared context has the same race as
            # above (not yet committed when a deferred handler runs).
            self._last_generation_text = (
                spoken_text.strip() if self._last_generation_had_text else ""
            )

            # If text was generated, defer function calls until after TTS plays
            # Otherwise, execute them immediately. Whitespace-only or fully
            # suppressed (reasoning-only) content never reaches TTS, so no
            # BotStoppedSpeakingFrame would ever flush the deferred calls —
            # treat it as no text and run them now.
            if text_generated_signal and visible_text.strip():
                self._pending_function_calls = function_calls
                logger.debug(
                    f"{self}: Deferring {len(function_calls)} function calls until after TTS"
                )
            else:
                logger.debug(f"{self}: Executing {len(function_calls)} function calls")
                await self.run_function_calls(function_calls)

    def _classify_error(self, exception: Exception) -> ErrorCategory | None:
        """Classify a content-filter rejection as ``ErrorCategory.CONTENT_FILTERED``.

        Args:
            exception: The exception to classify.

        Returns:
            The category, or None to fall back to the status code.
        """
        return classify_openai_error(exception)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Process frames for LLM completion requests.

        Handles LLMContextFrame to trigger LLM completions.

        Args:
            frame: The frame to process.
            direction: The direction of frame processing.
        """
        await super().process_frame(frame, direction)

        # A new user turn resets the tool-call loop guard: the user has spoken
        # again, so the per-turn budget of consecutive tool-call rounds starts
        # fresh.
        if isinstance(frame, UserStartedSpeakingFrame):
            self._tool_call_rounds_this_turn = 0

        # Handle BotStoppedSpeakingFrame to execute pending function calls
        if isinstance(frame, BotStoppedSpeakingFrame):
            if self._pending_function_calls:
                logger.debug(
                    f"{self}: Executing {len(self._pending_function_calls)} deferred function calls after TTS"
                )
                await self.run_function_calls(self._pending_function_calls)
                self._pending_function_calls = []
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMContextFrame):
            try:
                await self.push_frame(LLMFullResponseStartFrame())
                await self.start_processing_metrics()
                await self._process_context(frame.context)
            except TIMEOUT_EXCEPTIONS as e:
                await self._call_event_handler("on_completion_timeout")
                await self.push_error(error_msg="LLM completion timeout", exception=e)
            except LLMContextConversionError as e:
                await self.push_error(error_msg=str(e), exception=e)
                # A conversion failure (e.g. an unsupported file MIME type, corrupt
                # base64 data) can't reach the API at all, but is just as much
                # evidence of an invalid file as a rejection from OpenAI itself, so
                # it gets the same best-effort cleanup.
                frame.context.remove_invalid_file_message()
            except Exception as e:
                # Only the payload-shaped errors (bad request, unprocessable
                # content, payload too large — the latter has no dedicated
                # OpenAI exception class, so match its status code) are
                # grounds to remove a pending file message on a best-effort
                # basis. The rest of the 4xx range — auth, permissions,
                # not-found, rate limiting — says nothing about whether our
                # request (or its file) was bad, and removing the file there
                # would discard it for no benefit: the file isn't what needs
                # fixing before the next retry can succeed. When a message is
                # removed as a result of this error, the fault lay in
                # application-supplied content and the context is repaired, so
                # the error is pushed as APPLICATION instead of letting the
                # rejection classify as permanent and cost the service its
                # usability. A content-filter rejection keeps its own category
                # even when a file is removed, since no response is coming.
                removed = (
                    isinstance(e, (BadRequestError, UnprocessableEntityError))
                    or (isinstance(e, APIStatusError) and e.status_code == 413)
                ) and frame.context.remove_invalid_file_message()
                await self.push_error(
                    error_msg=f"Error during completion: {e}",
                    exception=e,
                    category=classify_openai_error(e)
                    or (ErrorCategory.APPLICATION if removed else None),
                )
            finally:
                await self.stop_processing_metrics()
                end_frame = LLMFullResponseEndFrame()
                if self._pending_function_calls:
                    end_frame.deferred_function_calls = [
                        fc.function_name for fc in self._pending_function_calls
                    ]
                await self.push_frame(end_frame)
        else:
            await self.push_frame(frame, direction)
