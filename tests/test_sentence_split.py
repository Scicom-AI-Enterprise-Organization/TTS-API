"""Offline sentence and stream checks. No server, model or device needed."""
import ast
import asyncio
import base64
import contextlib
import io
import json
import logging
import re
import struct
import time
import wave
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app import env, interleave, speech_tokens, tracing
from app.crossfade import Crossfade
from app.fade import fade_in_pcm16
from app.length_guard import fade_on_cut, token_budget
from app.sentence_split import SentencePlan, split_sentences
from app.timestretch import WSOLA, float_to_pcm16, pcm16_to_float


@pytest.mark.parametrize("prefix", ["Mr.", "Mrs.", "Dr.", "En.", "Pn.", "No.", "Ms.", "J.", "U.S."])
def test_titles_and_initials(prefix):
    first = f"Ask {prefix} Lee."
    assert split_sentences(first + " Ask again!", 1, 1) == [first, "Ask again!"]


@pytest.mark.parametrize("text", [
    "RM 1,201.40 and 1.05", "name.first+test@example.net", "https://example.net/a.b?x=1.2&y=3",
    "x@y.co.uk", "192.168.1.1", "https://example.net/one!two", "https://example.net/中！文",
])
def test_no_split_inside_token(text):
    assert split_sentences(text + ". Next.", 1, 1) == [text + ".", "Next."]


def test_boundaries():
    text = 'Hi! Look here. “Really?” 好的。下一句！还有吗？'
    assert split_sentences(text, 1, 1) == [
        "Hi!", "Look here.", "“Really?”", "好的。", "下一句！", "还有吗？"]
    assert split_sentences(text, 120, 40) == [text]
    first = "Yes. This is a sentence that goes after a short lead."
    last = "Here is another complete sentence with a short tail. Bye!"
    assert split_sentences(first + "\n" + last, 30, 40) == [first, last]
    assert split_sentences("no marks " * 100, 30, 40) == ["no marks " * 100]


@pytest.fixture
def api(monkeypatch):
    """Load only the actual request handlers, avoiding model startup at module import."""
    for key, value in dict(LENGTH_GUARD=True, REPEAT_GUARD=False, REPEAT_GUARD_TOKENS=1250,
                           REPEAT_KEEP_TOKENS=100,
                           INTERLEAVE_FALLBACK=True, INTERLEAVE_MAX_S=20, LM_MAX_MODEL_LEN=4096,
                           INTERLEAVE_MIN_GEN_TOKENS=1000, DUMMY_TOKENS_FILE="",
                           SENTENCE_SPLIT=True, SENTENCE_SPLIT_MIN_CHARS=1,
                           SENTENCE_SPLIT_PIECE_CHARS=1, MAX_RETAIN_INTERLEAVE=5).items():
        monkeypatch.setattr(env, key, value)
    path = Path(__file__).parents[1] / "app/main.py"
    tree = ast.parse(path.read_text())
    names = {"normalize_request_text", "_pre_normalize", "_post_normalize", "interleave_context",
             "tts_stream", "stream_speech", "load_interleave", "run_sentences", "audio_response",
             "time_stretch_pcm16", "prompt_for_log", "speech_tokens_response", "_no_audio"}
    tree.body = [n for n in tree.body if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))
                 and n.name in names]
    for node in tree.body:
        node.decorator_list = []

    async def decode(ids, parent=None):
        if isinstance(ids, str):
            ids = speech_tokens.parse_ids(ids)
        return None, np.full(len(ids) * 480, 0.25, dtype=np.float32)

    ctx = {**vars(env), **vars(interleave), **globals()}
    ctx.update(sr=24000, codebook_size=50, metrics=NS(audio_seconds=lambda s: None),
               TOKEN_RE=speech_tokens.TOKEN_RE, decode_speech_token=decode,
               INTERLEAVE_MAX_TOKENS=1000, TTSRequest=object, Request=object,
               NormalizerMode=NS(llm="llm"),
               HTTPException=lambda **kw: RuntimeError(kw["detail"]),
               StreamingResponse=lambda it, **kw: it, Response=lambda content, **kw: content,
               JSONResponse=lambda data, **kw: data, STREAM_CROSSFADE=True, DEBUG_AUDIO=False,
               FADE_IN_MS=10, interleave_store=interleave.MemoryInterleaveStore(600, 1000, 5))
    exec(compile(tree, str(path), "exec"), ctx)
    return ctx


TEXT = "First phrase. Second phrase? Third phrase!"


async def request(api, generate, fmt="tokens", backend="native", key="id", text=TEXT,
                  limit=None, disconnected=None, rate=1.0, hop=1., llm=False):
    async def lines(body):
        async for delta, reason in generate(body["prompt"], body):
            choice = dict(text=delta, finish_reason=reason)
            yield b"data: " + json.dumps(dict(choices=[choice])).encode() + b"\n"
        yield b"data: [DONE]\n"

    def post(url, headers, json):
        return contextlib.nullcontext(NS(status=200, content=lines(json)))

    api.update(LM_BACKEND=backend, lm_local=NS(stream=generate),
               aiohttp=NS(ClientSession=lambda: contextlib.nullcontext(NS(post=post))))
    if not llm:
        api["normalize_request_text"] = AsyncMock(return_value=text)
    data = NS(input="Unexpanded", mode="rule", voice="v", model="m", max_tokens=limit or 3072,
              model_fields_set={"max_tokens"} if limit else set(), interleave_id=key,
              max_retain_interleave=5, temperature=.3, repetition_penalty=1.15,
              playback_speed=hop, playback_overlap_speed=.2, stream_normalize=True,
              stream_normalize_carry=True, response_format={"sse": "pcm", "stream_wav": "wav"}.get(fmt, fmt),
              stream_format="sse" if fmt == "sse" else "audio", stream=fmt != "wav",
              speaking_rate=rate, return_prompt=True)
    if llm:
        data.input, data.mode = text, api["NormalizerMode"].llm
        data.normalize_malaysian, data.prompt = True, None
    req = NS(headers={}, is_disconnected=disconnected or AsyncMock(return_value=False))
    return await api["tts_stream"](data, req)


def source(seen, finishes=("stop", "stop", "stop"), count=90):
    async def generate(prompt, body):
        i = len(seen)
        seen.append((prompt, body["max_tokens"]))
        n = body["max_tokens"] if finishes[i] == "length" else count
        yield interleave.tokens_to_str([i] * n), None
        yield "", finishes[i]
    return generate


@pytest.mark.parametrize("backend", ["native", "inprocess", "http"])
@pytest.mark.parametrize("fmt", ["tokens", "sse", "pcm", "wav"])
def test_one_stream_one_turn(api, backend, fmt):
    seen = []
    store = api["interleave_store"]
    store.append("id", interleave.Turn("Old.", [8] * 50, "v", time.time() - 1))

    async def check():
        result = await request(api, source(seen), fmt, backend)
        if fmt == "tokens":
            assert result["tokens"] == [0] * 90 + [1] * 90 + [2] * 90
            assert result["prompts"] == [p for p, _ in seen]
            assert result["prompt"] == seen[0][0]
            return
        if fmt == "wav":
            with wave.open(io.BytesIO(result)) as w:
                pcm = w.readframes(w.getnframes())
        else:
            chunks = [x async for x in result]
            if fmt == "sse":
                assert chunks[-1] == "data: [DONE]\n\n"
                assert json.loads(chunks[-2][6:])["type"] == "speech.audio.done"
                chunks = [base64.b64decode(json.loads(x[6:])["audio"]) for x in chunks[:-2]]
            pcm = b"".join(chunks)
        samples = np.frombuffer(pcm, dtype="<i2")
        assert len(samples) == 270 * 480
        assert samples[0] == 0 and np.all(samples[240:] > 0)

    asyncio.run(check())
    assert len(seen) == 3
    assert [n for _, n in seen] == [token_budget(t) for t in split_sentences(TEXT, 1, 1)]
    assert all("Old." in p for p, _ in seen)
    assert "Third" not in seen[0][0] and "Second" in seen[2][0]
    turns = store.get("id")
    assert len(turns) == 2 and turns[-1].text == TEXT
    assert turns[-1].tokens == [0] * 90 + [1] * 90 + [2] * 90


def test_guard_cut_is_local_and_cannot_pollute_store(api, caplog):
    seen = []
    with caplog.at_level(logging.INFO):
        result = asyncio.run(request(api, source(seen, ("stop", "length", "stop"))))
    assert len(seen) == 3 and "First" in seen[2][0] and "Second" not in seen[2][0]
    assert result["finish_reason"] == "length" and not result["interleave"]["stored"]
    assert result["tokens"][-90:] == [2] * 90
    assert not api["interleave_store"].get("id")
    assert "length_cuts=1 repeat_cuts=0" in caplog.text


def test_request_budget_includes_eos(api):
    seen = []
    result = asyncio.run(request(api, source(seen, ("stop", "length")), limit=130))
    assert [n for p, n in seen] == [130, 39]
    assert result["finish_reason"] == "length" and len(result["tokens"]) == 129
    assert not api["interleave_store"].get("id")


@pytest.mark.parametrize("fmt", ["pcm", "sse", "stream_wav"])
def test_first_audio_arrives_before_first_piece_finishes(api, fmt):
    async def check():
        release = asyncio.Event()
        closed = asyncio.Event()
        calls = []

        async def generate(prompt, body):
            calls.append(prompt)
            try:
                yield "<|s_9|>" * 90, None
                await release.wait()
                yield "", "stop"
            finally:
                closed.set()

        stream = await request(api, generate, fmt, key=None)
        if fmt == "stream_wav":
            assert (await anext(stream)).startswith(b"RIFF")
        assert await asyncio.wait_for(anext(stream), 2)
        await stream.aclose()
        assert closed.is_set()
        assert len(calls) == 1

    asyncio.run(check())


def test_mid_piece_disconnect_aborts_and_skips_history(api):
    calls, closed = [], []

    async def generate(prompt, body):
        calls.append(prompt)
        try:
            yield "<|s_7|>" * 60, None
            yield "", "stop"
        finally:
            closed.append(prompt)

    api["DISCONNECT_POLL_S"] = 0
    gone = AsyncMock(side_effect=[False, False, False, False, True])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(request(api, generate, disconnected=gone))
    assert len(calls) == 2 and calls == closed
    assert not api["interleave_store"].get("id")


def test_retry_only_unreleased_piece_without_caller_history(api):
    seen = []

    async def generate(prompt, body):
        seen.append(prompt)
        yield "<|s_8|>" if len(seen) == 2 else "<|s_7|>" * 60, "stop"

    result = asyncio.run(request(api, generate, key=None))
    assert len(seen) == 4 and "First" in seen[1] and "First" not in seen[2]
    assert "Second" in seen[2] and "Second" in seen[3] and "First" in seen[3]
    assert result["tokens"] == [7] * 180 and "interleave" not in result


@pytest.mark.parametrize("fmt", ["tokens", "pcm"])
def test_done_without_finish_cannot_commit_even_with_split_off(api, fmt):
    api["SENTENCE_SPLIT"] = False

    async def check():
        out = await request(api, source([], (None,)), fmt, "http")
        if fmt == "pcm":
            assert [x async for x in out]
        else:
            assert not out["interleave"]["stored"]

    asyncio.run(check())
    assert not api["interleave_store"].get("id")


def test_missing_middle_finish_aborts_split(api):
    seen = []
    with pytest.raises(RuntimeError, match="finish reason"):
        asyncio.run(request(api, source(seen, ("stop", None)), backend="http"))
    assert len(seen) == 2 and not api["interleave_store"].get("id")


def test_repeat_across_delta_boundary_aborts_only_this_piece(api, monkeypatch, caplog):
    monkeypatch.setattr(env, "REPEAT_GUARD", True)
    seen, closed = [], []

    async def generate(prompt, body):
        seen.append(prompt)
        try:
            if len(seen) == 2:
                yield "<|s_8|>" * 249 + "<|s_1|><|s_", None
                yield "2|>" + "<|s_2|>" * 1248, None
                yield speech_tokens.delta("<|s_2|><|s_3|>", [2, 3]), None
                pytest.fail("continued after the 1250th code")
            yield "<|s_4|>" * 60, "stop"
        finally:
            closed.append(prompt)

    monkeypatch.setattr(env, "LENGTH_GUARD", False)
    with caplog.at_level(logging.INFO):
        out = asyncio.run(request(api, generate))
    assert out["tokens"] == [4] * 60 + [8] * 100 + [1] + [2] * 100 + [4] * 60
    assert out["trimmed_tokens"] == 149 + 1150
    assert seen == closed and "Second" not in seen[2] and "First" in seen[2]
    assert out["finish_reason"] == "length" and not out["interleave"]["stored"]
    assert "length_cuts=0 repeat_cuts=1" in caplog.text


@pytest.mark.parametrize("backend", ["native", "inprocess", "http"])
def test_repeat_guard_alone_fades_after_stretch(api, monkeypatch, backend):
    for key in ("SENTENCE_SPLIT", "LENGTH_GUARD", "REPEAT_GUARD"):
        api[key] = key == "REPEAT_GUARD"
        monkeypatch.setattr(env, key, api[key])

    async def check():
        stream = await request(api, source([], count=1300), "pcm", backend, rate=1.2)
        pcm = b"".join([b async for b in stream])
        assert pcm[-2:] == b"\0\0" and any(pcm[-960:])
        assert len(pcm) < 250 * 480 * 2

    asyncio.run(check())
    assert not api["interleave_store"].get("id")


def test_limits_and_retention(api, monkeypatch):
    monkeypatch.setattr(env, "INTERLEAVE_MAX_S", 2)
    monkeypatch.setattr(env, "LM_MAX_MODEL_LEN", 280)
    monkeypatch.setattr(env, "INTERLEAVE_MIN_GEN_TOKENS", 90)
    api["MAX_RETAIN_INTERLEAVE"] = 1
    seen = []
    asyncio.run(request(api, source(seen), key=None))
    assert "First" not in seen[2][0] and "Second" in seen[2][0]
    assert all(len(speech_tokens.parse_ids(p)) <= 100 for p, n in seen)
    assert seen[-1][1] < token_budget("Third phrase!")


def test_default_cap_is_per_piece_and_counter_resets(api, monkeypatch):
    monkeypatch.setattr(env, "LENGTH_GUARD", False)
    monkeypatch.setattr(env, "REPEAT_GUARD", True)
    seen = []

    async def same_code(prompt, body):
        seen.append(body["max_tokens"])
        yield "<|s_3|>" * 125, "stop"

    out = asyncio.run(request(api, same_code))
    assert seen == [3072] * 3
    assert out["finish_reason"] == "stop" and len(out["tokens"]) == 300
    assert out["trimmed_tokens"] == 75


@pytest.mark.parametrize("crossfade", [False, True])
def test_middle_cut_continues_to_natural_audio_end(api, crossfade):
    api["STREAM_CROSSFADE"] = crossfade
    seen = []

    async def play():
        stream = await request(api, source(seen, ("stop", "length", "stop")), "pcm")
        return b"".join([b async for b in stream])

    pcm = asyncio.run(play())
    assert pcm[-2:] != bytes(2)
    assert len(seen) == 3 and not api["interleave_store"].get("id")
    assert "Second" not in seen[2][0] and "First" in seen[2][0]


def test_final_cut_has_one_stream_ending(api):
    async def play():
        stream = await request(api, source([], ("stop", "stop", "length")), "sse")
        events = [x async for x in stream]
        assert events[-1] == "data: [DONE]\n\n"
        assert json.loads(events[-2][6:])["type"] == "speech.audio.done"
        assert base64.b64decode(json.loads(events[-3][6:])["audio"])[-2:] == bytes(2)

    asyncio.run(play())
    assert not api["interleave_store"].get("id")


def test_split_and_repeat_are_independent_opt_ins(monkeypatch):
    import runpy

    for setting in ("SENTENCE_SPLIT", "REPEAT_GUARD", "REPEAT_GUARD_TOKENS", "REPEAT_KEEP_TOKENS"):
        monkeypatch.delenv(setting, raising=False)
    defaults = runpy.run_path(env.__file__)
    assert defaults["SENTENCE_SPLIT"] is defaults["REPEAT_GUARD"] is False
    assert defaults["REPEAT_GUARD_TOKENS"] == 1250
    assert defaults["REPEAT_KEEP_TOKENS"] == 100
    monkeypatch.setenv("REPEAT_GUARD", "true")
    repeat_only = runpy.run_path(env.__file__)
    assert repeat_only["REPEAT_GUARD"] and not repeat_only["SENTENCE_SPLIT"]


@pytest.mark.parametrize("title", ["Prof.", "Capt.", "Ir.", "Ts.", "Assoc.", "PROF."])
def test_professional_titles_at_default_boundary(title):
    first = f"The name on the letter that arrived this morning is {title} Lim."
    second = "We will visit the house tomorrow morning."
    assert split_sentences(first + " " + second, 60, 40) == [first, second]


def test_wav_header_only_does_not_start_lm(api):
    async def check():
        started = asyncio.Event()

        async def generate(prompt, body):
            started.set()
            await asyncio.Event().wait()
            yield "", "stop"

        stream = await request(api, generate, "stream_wav")
        assert len(await anext(stream)) == 44
        await asyncio.sleep(0)
        await stream.aclose()
        assert not started.is_set()
        assert not api["interleave_store"].get("id")

    asyncio.run(check())


@pytest.mark.parametrize("backend", ["native", "inprocess", "http"])
def test_second_piece_failure_is_an_sse_error(api, backend):
    async def check():
        async def generate(prompt, body):
            if "Second" in prompt:
                raise RuntimeError("private backend detail")
            yield "<|s_7|>" * 120, "stop"

        stream = await request(api, generate, "sse", backend)
        events = [x async for x in stream]
        assert "speech.audio.delta" in events[0]
        assert not any("speech.audio.done" in x or "[DONE]" in x for x in events)
        error = json.loads(events[-1][6:])
        assert error["type"] == "error" and error["error"]["message"]
        assert "private backend detail" not in events[-1]
        assert not api["interleave_store"].get("id")

    asyncio.run(check())


@pytest.mark.parametrize("backend", ["native", "http"])
@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("fail_at", [1, 2])
def test_decoder_failure_does_not_store_lm_output(api, backend, split, fail_at):
    api["SENTENCE_SPLIT"] = split
    seen = []
    decode = api["decode_speech_token"]
    calls = 0

    async def fail_decode(ids, parent=None):
        nonlocal calls
        calls += 1
        if calls == fail_at:
            raise RuntimeError("decoder failed")
        return await decode(ids, parent)

    api["decode_speech_token"] = fail_decode

    async def check():
        stream = await request(api, source(seen), "pcm", backend)
        with pytest.raises(RuntimeError, match="decoder failed"):
            async for _ in stream:
                pass
        assert len(seen) == (3 if split else 1)
        assert not api["interleave_store"].get("id")

    asyncio.run(check())


def test_lm_ahead_of_consumer_commits_only_at_audio_eof(api):
    async def check():
        store = api["interleave_store"]
        seen = []
        stream = await request(api, source(seen), "pcm")
        assert await anext(stream)
        assert len(seen) == 3 and not store.get("id")
        await stream.aclose()
        assert not store.get("id")

        stream = await request(api, source([]), "pcm")
        async for chunk in stream:
            assert chunk and not store.get("id")
        turn, = store.get("id")
        assert len(turn.tokens) == 270 and turn.nsamp == 270 * 480

    asyncio.run(check())


def enable_repeat(api, monkeypatch):
    for name in ("SENTENCE_SPLIT", "LENGTH_GUARD", "REPEAT_GUARD"):
        api[name] = name == "REPEAT_GUARD"
        monkeypatch.setattr(env, name, api[name])


@pytest.mark.parametrize("backend", ["native", "inprocess", "http"])
@pytest.mark.parametrize("fmt", ["tokens", "sse", "pcm", "wav", "stream_wav"])
@pytest.mark.parametrize("run", [100, 1007])
def test_repeat_recovery(api, monkeypatch, caplog, backend, fmt, run):
    enable_repeat(api, monkeypatch)
    expected = [7] * 100 + [4] * 100 + [9, 4]

    async def generate(prompt, body):
        for ids in ([7] * 100 + [4], [4] * 99, [4] * (run - 100), [9, 4]):
            text = interleave.tokens_to_str(ids)
            yield speech_tokens.delta(text, ids) if backend == "native" else text, None
        yield "", "stop"

    async def check():
        out = await request(api, generate, fmt, backend)
        if fmt == "tokens":
            assert out["finish_reason"] == "stop" and out["tokens"] == expected
            assert out.get("trimmed_tokens", 0) == run - 100
            assert ("trimmed_tokens" in out) == (run > 100)
            return
        if fmt == "wav":
            with wave.open(io.BytesIO(out)) as w:
                pcm = w.readframes(w.getnframes())
        else:
            chunks = [chunk async for chunk in out]
            if fmt == "sse":
                chunks = [base64.b64decode(json.loads(x[6:])["audio"]) for x in chunks[:-2]]
            if fmt == "stream_wav":
                chunks = chunks[1:]
            pcm = b"".join(chunks)
        assert len(pcm) == len(expected) * 960 and pcm[-2:] != bytes(2)

    with caplog.at_level(logging.INFO):
        asyncio.run(check())
    assert f"repeat_cuts=0 trimmed_tokens={run - 100}" in caplog.text
    assert api["interleave_store"].get("id")[-1].tokens == expected


def test_raw_budget_and_trimmed_prompt(api, monkeypatch):
    monkeypatch.setattr(env, "LENGTH_GUARD", False)
    monkeypatch.setattr(env, "REPEAT_GUARD", True)
    seen = []

    async def generate(prompt, body):
        seen.append(body["max_tokens"])
        if len(seen) == 1:
            yield "<|s_1|>" * 160, "stop"
        else:
            assert speech_tokens.parse_ids(prompt) == [1] * 100
            yield "<|s_2|>" * 39, "stop"

    out = asyncio.run(request(api, generate, limit=201))
    assert seen == [201, 40]
    assert out["finish_reason"] == "length" and out["trimmed_tokens"] == 60
    assert not out["interleave"]["stored"]


async def timed_playback(api, raw, finish):
    # Virtual LM clock at 500 codes/s. Consume each PCM chunk immediately and
    # play at 24 kHz. Only bytes already sent can cover a gap in generation.
    now = 0.0

    async def generate(prompt, body):
        nonlocal now
        for index, code in enumerate(raw, 1):
            now = index / 500
            yield speech_tokens.delta(f"<|s_{code}|>", [code]), None
            await asyncio.sleep(0)
        yield "", finish

    stream = await request(api, generate, "pcm", key=None, hop=2.)
    start = None
    sent = 0
    margin = float("inf")
    async for chunk in stream:
        if start is None:
            start = now
        else:
            margin = min(margin, start + sent / 48000 - now)
        sent += len(chunk)
    return sent / 48000, margin


@pytest.mark.parametrize("crossfade", [True, False])
@pytest.mark.parametrize("run", [1007, 1249, 1250])
def test_repeat_playout_reserve(api, monkeypatch, crossfade, run):
    enable_repeat(api, monkeypatch)
    api["STREAM_CROSSFADE"] = crossfade
    # Earliest observed onset. Model a recovery and an abort at the boundary.
    raw = [1, 2] * 247 + [3] * run + [4, 5] * 125
    seconds, margin = asyncio.run(timed_playback(api, raw, "stop"))
    assert margin > 0
    assert seconds == (494 + 100 + (250 if run < 1250 else 0)) / 50


@pytest.mark.parametrize("reject", [False, True], ids=["accepted", "changed-digit"])
def test_llm_readback_before_length_guard(api, monkeypatch, tmp_path, reject):
    """Exercise the real reply check and fallback. Only the two model calls are faked."""
    from app import dictation, llm_normalizer as norm, rules, sentence_split
    from app.spoken_normalizer import normalize

    raw = "Your full name is NAVIN A/L SURESH, IC 900101-01-1234, phone 019-2222 2222, fee RM5."
    ic = "nine zero zero one zero one, zero one, one two three four"
    phone = "zero one nine, two two two two, two two two two"
    prefix = f"Your full name is Navin anak lelaki Suresh, IC {ic}, phone {phone}, fee "
    spoken = prefix.replace(phone, "zero one nine, triple two, triple two, double two")      # run_pauses(), the last step
    expected = spoken + ("five ringgit." if reject else "five Malaysian ringgit.")
    reply = (prefix + "five Malaysian ringgit").replace("three four", "three six" if reject else "three four")
    content = json.dumps({"normalized": reply})
    response = NS(status=200, text=AsyncMock(return_value=json.dumps(
        {"choices": [{"message": {"content": content}}]})))
    session = NS(post=lambda *a, **kw: contextlib.nullcontext(response))
    monkeypatch.setattr(norm.aiohttp, "ClientSession", lambda **kw: contextlib.nullcontext(session))
    monkeypatch.setattr(norm, "OPENAI_BASE_URL", "http://normalizer.invalid")
    monkeypatch.setattr(norm, "OPENAI_MODEL_NAME", "test")
    for name in ("NormalizerMode", "LLMNormalizerError", "needs_normalization", "ic_words",
                 "phone_words", "ringgit_words", "date_words", "plain_capitals", "names_in_capitals",
                 "sayable_capitals", "parent_words", "voice_spelling", "mail_words", "fallback_language",
                 "prompt_language", "code_words", "sentence_language", "quoted_monthly_bill"):
        api[name] = getattr(norm, name)
    for name in ("sanitize_markdown", "product_names", "before_replace_mapping", "replace_mapping"):
        api[name] = getattr(rules, name)
    api["dictation_words"] = dictation.dictation_words
    api.update(OPENAI_BASE_URL=norm.OPENAI_BASE_URL, OPENAI_MODEL_NAME=norm.OPENAI_MODEL_NAME,
               LLM_NORMALIZER_SKIP_PLAIN=True, LLM_NORMALIZER_RULE_FIRST=False,
               llm_normalize=AsyncMock(wraps=norm.llm_normalize), spoken_normalize=normalize,
               interleave_store=interleave.FileInterleaveStore(str(tmp_path), 600, 1000, 5),
               SENTENCE_SPLIT=False, REPEAT_GUARD=True, LENGTH_GUARD=True)
    monkeypatch.setattr(env, "SENTENCE_SPLIT", False)
    monkeypatch.setattr(env, "REPEAT_GUARD", True)
    budget_inputs = []

    def budget(text):
        budget_inputs.append(text)
        return token_budget(text)

    monkeypatch.setattr(sentence_split, "token_budget", budget)
    seen = []
    out = asyncio.run(request(api, source(seen), text=raw, llm=True, hop=.75))
    api["llm_normalize"].assert_awaited_once_with(
        prefix + "RM5.", prompt=None, keep=[ic, phone, "anak lelaki"], context=(), codes=[])
    response.text.assert_awaited_once()
    assert out["normalized"] == expected
    assert budget_inputs and set(budget_inputs) == {expected}
    assert seen == [(interleave.build_prompt([], "v", expected), token_budget(expected))]
    assert api["interleave_store"].get("id")[-1].text == expected
