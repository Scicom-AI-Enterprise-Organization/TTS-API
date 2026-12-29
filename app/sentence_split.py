"""Sentence boundaries and request-local generation for long speech requests."""
import asyncio
import re
from contextlib import aclosing
from dataclasses import dataclass, field

from app import env, speech_tokens
from app.interleave import (Turn, build_prompt, fallback_hold_tokens, fit_interleave,
                            seconds_to_tokens, tokens_to_str)
from app.length_guard import token_budget

# Require whitespace after Western punctuation. Decimal points, dotted host
# names, email addresses and query strings therefore stay inside their token.
_END = re.compile(r"""([.?!。？！]+)["'”’»）)\]」』】]*""")
_LINK = re.compile(r"(?:https?://|www\.)\S+|(?<!\S)\S+@\S+", re.I)
_TITLES = frozenset("""
    mr mrs ms dr prof assoc asst rev hon capt col lt gen maj sgt cmdr brig insp supt
    en pn cik tn tuan encik puan ir ts ar sr hj hjh ust ustz yb ybhg datuk dato drs no
""".split())


def _after_title(text, dot):
    # Read only the word immediately preceding this period, regardless of its length.
    start = dot
    while start and text[start - 1].isalpha():
        start -= 1
    word = text[start:dot].casefold()
    return word in _TITLES or (len(word) == 1 and word.isascii())


def split_sentences(text: str, min_chars: int, piece_chars: int) -> list[str]:
    """Cut normalized speech at sentence ends. Keep short leads with what follows."""
    if len(text) < min_chars:
        return [text]
    start = 0
    parts = []
    links = _LINK.finditer(text)
    link = next(links, None)
    for match in _END.finditer(text):
        end = match.end()
        if end == len(text):
            break
        if not text[end].isspace():
            if not any(ch in "。？！" for ch in match[1]):
                continue
            while link and link.end() <= end:
                link = next(links, None)
            if link and link.start() < end:
                continue
        if match[1] == "." and _after_title(text, match.start()):
            continue
        if end - start < piece_chars:
            continue
        part = text[start:end].strip()
        if len(part) >= piece_chars and re.search(r"\w", part):
            parts.append(part)
            start = end

    tail = text[start:].strip()
    if not parts:
        return [text]
    # A very short last sentence has no next piece to attach to.
    if len(tail) < min(15, piece_chars) or not re.search(r"\w", tail):
        parts[-1] += text[start:].rstrip()
    else:
        parts.append(tail)
    assert "".join("".join(parts).split()) == "".join(text.split())
    return parts if len(parts) > 1 else [text]


def _batch(delta, pending):
    """Accept native code arrays or text deltas split inside a token."""
    batch = getattr(delta, "codes", None)
    if batch is not None:
        return batch, ""
    text = pending + delta
    # Only a partial speech tag can span two reads. Bound malformed input.
    prefix, separator, remainder = text.rpartition("|>")
    return speech_tokens.parse_ids(prefix + separator), remainder[-32:]


@dataclass
class SentencePlan:
    """One producer, one decoder stream. Only complete pieces can prime the next."""
    pieces: list[str]
    voice: str
    max_tokens: int
    retain: int
    shared_limit: bool = True
    history: list[Turn] = field(default_factory=list)
    prompts: list[str] | None = None
    final_cut: bool = False
    length_cuts: int = 0
    repeat_cuts: int = 0
    trimmed_tokens: int = 0

    def fit(self, piece, remaining):
        limit = min(remaining, token_budget(piece)) if env.LENGTH_GUARD else remaining
        return fit_interleave(
            self.history, piece, limit, env.LM_MAX_MODEL_LEN,
            seconds_to_tokens(env.INTERLEAVE_MAX_S), env.INTERLEAVE_MIN_GEN_TOKENS,
            self.retain, self.voice,
        )

    async def _attempt(self, stream, emit, hold, disconnected):
        codes = []
        pending = ""
        reason = None
        previous, repeats, trimmed = None, 0, 0
        async with aclosing(stream):
            async for delta, finish in stream:
                if await disconnected():
                    raise asyncio.CancelledError
                reason = finish or reason
                batch, pending = _batch(delta, pending)
                if not batch:
                    continue
                if env.REPEAT_GUARD:
                    kept = []
                    for code in batch:
                        repeats = repeats + 1 if code == previous else 1
                        previous = code
                        if repeats <= env.REPEAT_KEEP_TOKENS:
                            kept.append(code)
                        else:
                            trimmed += 1
                        if repeats >= env.REPEAT_GUARD_TOKENS:
                            reason = "repeat"
                            break
                    batch = kept
                codes.extend(batch)
                if hold:
                    if len(codes) < hold and reason != "repeat":
                        continue
                    hold = 0
                    batch = codes[:]
                if batch:
                    await emit(speech_tokens.delta(tokens_to_str(batch), batch))
                if reason == "repeat":
                    break  # aclosing aborts the LM request immediately

        if reason not in ("stop", "length", "repeat"):
            raise RuntimeError("Sentence generation ended without a valid finish reason")
        if hold and codes and reason == "length":
            await emit(speech_tokens.delta(tokens_to_str(codes), codes))
        return codes, reason, trimmed

    async def run(self, open_stream, emit, disconnected):
        """Stream codes immediately. Only an explicit caller limit spans pieces."""
        remaining = self.max_tokens
        for index, piece in enumerate(self.pieces):
            turns, limit = self.fit(piece, remaining)
            while True:
                if await disconnected(force=True):
                    raise asyncio.CancelledError
                prompt = build_prompt(turns, self.voice, piece)
                if self.prompts is not None:
                    self.prompts.append(prompt)
                hold = fallback_hold_tokens(piece) if turns and env.INTERLEAVE_FALLBACK else 0
                codes, reason, trimmed = await self._attempt(
                    open_stream(prompt, limit), emit, hold, disconnected)
                if reason == "stop" and len(codes) < hold:
                    # No codes emitted yet. Retry only this piece without history.
                    turns = []
                    continue
                break

            self.trimmed_tokens += trimmed
            self.final_cut = reason != "stop"
            if reason == "stop":
                if not codes:
                    raise RuntimeError("Sentence generation returned no speech")
                self.history.append(Turn(piece, codes, self.voice))
            elif reason == "repeat":
                self.repeat_cuts += 1
            else:
                self.length_cuts += 1

            if self.shared_limit:
                # A caller limit counts raw LM output, including discarded repeats.
                remaining -= len(codes) + trimmed + int(reason == "stop")
                if remaining <= 0 and index + 1 < len(self.pieces):
                    if not self.final_cut:
                        self.length_cuts += 1
                    self.final_cut = True
                    break
        return "length" if self.repeat_cuts or self.length_cuts else "stop"
