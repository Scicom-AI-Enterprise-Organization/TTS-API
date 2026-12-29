"""CPU-only checks for the speech length budget and final PCM ramp."""
import asyncio
import runpy
from pathlib import Path

import numpy as np
import pytest

from app.length_guard import fade_on_cut, token_budget


def test_default_off(monkeypatch):
    monkeypatch.delenv("LENGTH_GUARD", raising=False)
    env = Path(__file__).parents[1] / "app" / "env.py"
    assert runpy.run_path(str(env))["LENGTH_GUARD"] is False
    monkeypatch.setenv("LENGTH_GUARD", "true")
    assert runpy.run_path(str(env))["LENGTH_GUARD"] is True


def test_spoken_allowances():
    assert 100 < token_budget("OK.") < 250
    assert token_budget("123") > token_budget("A B C") > token_budget("ABC")
    assert token_budget("１２３") == token_budget("123")
    assert token_budget("你好") == token_budget("你 好") > token_budget("你")
    assert token_budget("a, b") > token_budget("a b")
    assert token_budget("satu dua tiga") == token_budget("  satu   dua\ntiga  ")
    assert token_budget("long " * 200) > 3072  # caller/context limits still apply


async def render(pcm, step, cut, samples=480):
    finished = False

    async def chunks():
        nonlocal finished
        for i in range(0, len(pcm), step):
            yield pcm[i:i + step]
        finished = True

    def was_cut():
        assert finished  # finish_reason may arrive in a separate final LM delta
        return cut

    return b"".join([b async for b in fade_on_cut(chunks(), was_cut, samples)])


@pytest.mark.parametrize("step", [1, 17, 960, 8192])
def test_pcm_tail_is_independent_of_chunking(step):
    pcm = np.full(3100, -15000, dtype="<i2").tobytes()
    assert asyncio.run(render(pcm, step, False)) == pcm
    faded = asyncio.run(render(pcm, step, True))
    assert len(faded) == len(pcm)
    assert faded[:-960] == pcm[:-960]
    ramp = np.frombuffer(faded[-960:], dtype="<i2")
    assert ramp[0] == -15000 and ramp[-1] == 0
    assert np.all(np.diff(ramp) >= 0)
    assert -7600 < ramp[240] < -7400


def test_empty_and_very_short_tails():
    assert asyncio.run(render(b"", 1, True)) == b""
    assert asyncio.run(render(b"\xff\x7f", 1, True)) == b"\0\0"
    assert asyncio.run(render(b"\xff\x7f" * 2, 1, True)) == b"\xff\x7f\0\0"


def test_first_chunk_does_not_wait_for_the_last():
    async def chunks():
        yield b"x" * 2000
        raise AssertionError("looked ahead into a later decoder window")

    async def first():
        stream = fade_on_cut(chunks(), lambda: False, 480)
        assert await anext(stream) == b"x" * 1040
        await stream.aclose()

    asyncio.run(first())
