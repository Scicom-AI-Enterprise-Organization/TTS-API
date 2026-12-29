"""Bound runaway speech generation using the current turn's spoken text."""

import re
import unicodedata

import numpy as np

# At 50 tokens/s, budget for pauses, spelling and slower readings, including
# generation with history. These are upper allowances, not duration estimates.
_PARTS = re.compile(r"(?P<word>[A-Za-zÀ-ÖØ-öø-ÿ]+)|\S")


def token_budget(text: str) -> int:
    """Generation allowance including room for EOS, before caller/context limits."""
    tokens = 100
    for match in _PARTS.finditer(unicodedata.normalize("NFKC", text)):
        part = match[0]
        if match.lastgroup == "word":
            # A separately spoken initial gets more time than a letter in a word.
            tokens += 50 if len(part) == 1 else 14 + 6 * len(part)
        elif part.isdecimal():
            tokens += 64
        elif part.isalpha():
            # Count Han characters individually, including unspaced numbers.
            tokens += 34
        elif part in ",;:.!?。、":
            tokens += 40
    return tokens


async def fade_on_cut(chunks, was_cut, samples: int):
    """Keep only a short PCM16 tail until the producer reports its final outcome.

    The finish reason can arrive after the final audio chunk. Check it at EOF,
    after any interleave fallback, and preserve every sample on a normal stop.
    """
    tail = b""
    keep = 2 * samples
    async for chunk in chunks:
        data = tail + chunk
        emit = max(0, len(data) - keep) // 2 * 2
        tail = data[emit:]
        if emit:
            yield data[:emit]

    if tail:
        if was_cut():
            pcm = np.frombuffer(tail, dtype="<i2")
            # Half cosine, ending at zero even for a one-sample reply.
            gain = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, len(pcm)))
            tail = np.rint(pcm * gain[::-1]).astype("<i2").tobytes()
        yield tail
