"""CPU checks for the native sampler and the optional vLLM worker processor."""
import asyncio
from collections import deque
import runpy
import sys
from types import SimpleNamespace as NS

import pytest

from app import env, lm_inprocess

torch = pytest.importorskip("torch")
# Small stand-ins for the checkpoint's two stop IDs. No vocabulary constants.
STOPS = {3, 5}


def test_opt_in(monkeypatch):
    monkeypatch.delenv("LM_PENALTY_SKIP_STOP", raising=False)
    assert runpy.run_path(env.__file__)["LM_PENALTY_SKIP_STOP"] is False
    monkeypatch.setenv("LM_PENALTY_SKIP_STOP", "True")
    assert runpy.run_path(env.__file__)["LM_PENALTY_SKIP_STOP"] is True


def native(monkeypatch, enabled, prompt, unstick=0, vocab=8):
    monkeypatch.setitem(sys.modules, "flashinfer", NS())
    monkeypatch.setitem(sys.modules, "app.lm_native.model", NS(Qwen3=object))
    monkeypatch.setattr(env, "LM_PENALTY_SKIP_STOP", enabled)
    monkeypatch.setattr(env, "LM_UNSTICK_TOKENS", unstick)
    module = runpy.run_module("app.lm_native.engine", alter_sys=True)
    engine = object.__new__(module["Engine"])
    engine.waiting = deque([module["Seq"](prompt, 3, 0., 2., None)])
    engine.running = []
    engine.free_rows = deque([1])
    engine.free_pages = deque([1])
    engine.page_size = 32
    engine.block_table = torch.zeros(2, 1, dtype=torch.int32)
    engine.device = torch.device("cpu")
    engine.pin = NS(to=lambda x, dtype, device: torch.tensor(x, dtype=dtype, device=device))
    engine.eos = ({0} if vocab == 8 else {151643, 151645}) if unstick else STOPS
    engine.penalizable = module["_penalizable_tokens"](engine.eos, vocab, engine.device)
    engine.penalty = torch.ones(2, vocab, dtype=torch.bool)  # stale state from prior requests
    engine.rep_t = torch.ones(2)
    engine.temp_t = torch.ones(2)
    engine.true_ = torch.tensor(True)
    engine.cur_tok = torch.zeros(2, dtype=torch.long)
    if unstick:
        # Small vocabulary with IDs 1 and 2 as speech, 0 as EOS and 3+ as padding.
        if vocab == 8:
            engine._sample.__globals__.update(SPEECH_START=1, SPEECH_END=3)
        engine.unstick_blocked = module["_unstick_blocked"](engine.eos, vocab, engine.device)
        engine.speech_runs = torch.tensor([0, 42], dtype=torch.int32)
    engine._admit()
    return engine


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("history", [True, False])
@pytest.mark.parametrize("stop", sorted(STOPS))
@pytest.mark.parametrize("score,other", [(4., 3.), (-4., -6.)])
def test_native_sampler(monkeypatch, enabled, history, stop, score, other):
    prompt = ([1, 3, 5, 5] if history else []) + [1, 2]
    engine = native(monkeypatch, enabled, prompt.copy())
    assert engine.running[0].prompt == prompt
    assert engine.penalty[0].all()
    expected = set(prompt) - (STOPS if enabled else set())
    assert engine.penalty[1].nonzero().flatten().tolist() == sorted(expected)

    logits = torch.full((1, 8), -100.)
    logits[0, stop], logits[0, 6] = score, other
    rows = torch.tensor([1])
    penalized = history and not enabled
    selected = 6 if penalized else stop
    assert engine._sample(logits, rows).item() == selected
    assert engine.penalty[1, stop].item() == (not enabled)
    # A repeated non-stop still loses to a fresh token for either sign.
    logits[0, stop], logits[0, 1] = -100., score
    logits[0, 6], logits[0, 7] = -100., other
    assert engine._sample(logits, rows).item() == 7
    assert engine.penalty[1, 7]


@pytest.mark.parametrize("enabled", [True, False])
def test_engine_and_sampling_options(monkeypatch, enabled):
    monkeypatch.setattr(lm_inprocess, "_engine", None)
    monkeypatch.setattr(lm_inprocess, "_lock", None)
    monkeypatch.setattr(lm_inprocess, "LM_PENALTY_SKIP_STOP", enabled)
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)
    monkeypatch.setitem(sys.modules, "vllm", NS(
        AsyncEngineArgs=dict, AsyncLLMEngine=NS(from_engine_args=lambda args: args), SamplingParams=dict))
    args = asyncio.run(lm_inprocess.get_engine())
    body = dict(temperature=.3, max_tokens=100, repetition_penalty=1.15)
    params = lm_inprocess.sampling_params(body)
    if enabled:
        assert args["logits_processors"] == ["app.lm_stop_penalty:StopExemptPenalty"]
        assert params == dict(body, repetition_penalty=1., extra_args={"speech_repetition_penalty": 1.15})
        with pytest.raises(ValueError):
            lm_inprocess.sampling_params(dict(body, repetition_penalty=0))
    else:
        assert "logits_processors" not in args
        assert params == body


@pytest.mark.parametrize("history", [True, False])
def test_worker_penalty(monkeypatch, history):
    monkeypatch.setitem(sys.modules, "vllm.v1.sample.logits_processor", NS(AdapterLogitsProcessor=object))
    worker = runpy.run_module("app.lm_stop_penalty")["StopExemptPenalty"]()
    assert not worker.is_argmax_invariant()
    params = NS(extra_args={"speech_repetition_penalty": 2.}, all_stop_token_ids=STOPS)
    apply = worker.new_req_logits_processor(params)
    prompt = ([3, 5, 5] if history else []) + [1, 2]
    scores = torch.tensor([0., 4., -4., 4., 4., -4., -4., 1.])
    assert apply(prompt, [], scores.clone()).tolist() == [0., 2., -8., 4., 4., -4., -4., 1.]
    output = [1, 4, 4, 6, 3, 5, -1]
    assert apply(prompt, output, scores.clone()).tolist() == [0., 2., -8., 4., 2., -4., -8., 1.]


def test_incompatible_runner(monkeypatch):
    monkeypatch.setattr(lm_inprocess, "_engine", None)
    monkeypatch.setattr(lm_inprocess, "_lock", None)
    monkeypatch.setattr(lm_inprocess, "LM_PENALTY_SKIP_STOP", True)
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    with pytest.raises(ValueError, match="VLLM_USE_V2_MODEL_RUNNER=0"):
        asyncio.run(lm_inprocess.get_engine())


def test_vllm_adapter_with_checkpoint_eos(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.v1.sample.logits_processor import BatchUpdate
    from app.lm_stop_penalty import StopExemptPenalty

    monkeypatch.setattr(lm_inprocess, "LM_PENALTY_SKIP_STOP", True)
    params = lm_inprocess.sampling_params(dict(temperature=.3, max_tokens=10, repetition_penalty=2.))
    params.update_from_generation_config({"eos_token_id": [3, 5]}, eos_token_id=3)
    worker = StopExemptPenalty(None, torch.device("cpu"), False)
    outputs = []
    worker.update_state(BatchUpdate(batch_size=1, removed=[], added=[(0, params, [1, 3, 5], outputs)], moved=[]))
    scores = torch.tensor([[1., -2., 3., 4., 5., -6.]])
    assert worker.apply(scores.clone()).tolist() == [[1., -4., 3., 4., 5., -6.]]
    outputs.extend([2, 3])
    assert worker.apply(scores.clone()).tolist() == [[1., -4., 1.5, 4., 5., -6.]]


@pytest.mark.parametrize("backend", ["inprocess", "http"])
def test_unstick_requires_native(monkeypatch, backend):
    monkeypatch.setenv("LM_BACKEND", backend)
    monkeypatch.setenv("LM_MODEL", "checkpoint")
    monkeypatch.delenv("CODEC_URL", raising=False)
    monkeypatch.delenv("LM_UNSTICK_TOKENS", raising=False)
    assert runpy.run_path(env.__file__)["LM_UNSTICK_TOKENS"] == 0
    monkeypatch.setenv("LM_UNSTICK_TOKENS", "75")
    with pytest.raises(ValueError, match="LM_UNSTICK_TOKENS"):
        runpy.run_path(env.__file__)


def test_unstick_counter_and_eos(monkeypatch, caplog):
    import logging
    import numpy as np

    e = native(monkeypatch, False, [1, 1, 1], unstick=3)
    assert e.speech_runs[1] == 0
    e.eos, e.dispatch, e.retired, e.last_event = {0}, None, [], None
    e.code_of = np.arange(8)
    e.text_of = str
    e.n_tokens = e.n_finished = 0
    seq = e.running[0]
    seq.sink = lambda *args: None
    seq.max_tokens = 100
    rows = torch.tensor([1])
    # Prompt and non-speech runs never trigger. Step after three speech
    # tokens masks padding, continues on repetition and resets on a change.
    with caplog.at_level(logging.INFO):
        for token, count, steps in [(4, 0, 0)] * 4 + [
            (1, 1, 0), (1, 2, 0), (1, 3, 0), (1, 4, 1), (2, 1, 2),
            (4, 0, 2), (2, 1, 2), (2, 2, 2), (2, 3, 2), (0, 0, 3),
        ]:
            logits = torch.full((1, 8), -torch.inf)
            logits[0, token] = 10.
            if e.speech_runs[1] >= 3:
                logits[0, 3:] = 1000.
            sampled = e._sample(logits, rows)
            assert sampled.item() == token
            e._process(NS(event=NS(synchronize=lambda: None), host=sampled, seqs=[seq]))
            assert seq.speech_run == count == e.speech_runs[1].item()
            assert seq.unstick_steps == steps
    assert seq.finished == "stop"
    assert caplog.text.count("Speech guards unstick_steps=3 finish=stop") == 1


def test_unstick_seed_and_batch_isolation(monkeypatch):
    def run(threshold):
        e = native(monkeypatch, False, [1], unstick=threshold)
        e.penalty.zero_()
        e.temp_t[0] = .3  # stochastic neighbour, greedy stuck request
        e.rep_t[:] = 1.
        rows = torch.tensor([1, 0])
        torch.manual_seed(17)
        results = []
        for i in range(100):
            # The first row has 0.92 probability of silence before sharpening.
            # Alternate the neighbour's candidates to preclude any run.
            logits = torch.full((2, 8), -torch.inf)
            logits[0, 1:3] = torch.tensor([2.5, 0.])
            logits[1, 1 + i % 2] = 1.
            logits[1, 7] = .9
            results.append(e._sample(logits, rows))
        return torch.stack(results), torch.get_rng_state()

    baseline, state = run(0)
    hot, hot_state = run(5)
    again, _ = run(5)
    assert torch.equal(hot_state, state)
    assert torch.equal(hot, again)
    assert torch.equal(hot[:, 1], baseline[:, 1])
    assert torch.equal(hot[:5], baseline[:5])
    assert (baseline[:, 0] == 1).all() and (hot[:, 0] == 2).any()


@pytest.mark.parametrize("temperature", [0., .3, 1., 1.4])
def test_unstick_temperature_after_penalty(monkeypatch, temperature):
    e = native(monkeypatch, True, [1, 1], unstick=1)
    e.temp_t[1] = temperature
    e.cur_tok[1] = 1
    e.speech_runs[1] = 1
    logits = torch.tensor([[0., 4., 1., 100., 100., 100., 100., 100.]])
    expected = torch.tensor([[0., 2., 1.] + [-torch.inf] * 5]) / max(temperature, 1.)
    original = torch.Tensor.softmax
    observed = []

    def capture(tensor, *args, **kwargs):
        observed.append(tensor.clone())
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "softmax", capture)
    e._sample(logits, torch.tensor([1]))
    assert torch.equal(observed[0], expected)
    assert e.temp_t[1].item() == pytest.approx(temperature)


@pytest.mark.parametrize("speech,stop", [(151670, 151643), (217205, 151645)])
def test_unstick_speech_boundaries(monkeypatch, speech, stop):
    e = native(monkeypatch, False, [speech], unstick=2, vocab=217208)
    rows = torch.tensor([1])
    logits = torch.full((1, 217208), -torch.inf)
    for token in [151669, 151669, 217206, 217206, speech, speech]:
        logits.fill_(-torch.inf)
        logits[0, token] = 1.
        assert e._sample(logits, rows).item() == token
        if token != speech:
            assert e.speech_runs[1] == 0
    logits.fill_(-torch.inf)
    logits[0, stop] = 0.
    logits[0, [0, 123, 151669, 217206, 217207]] = 1000.
    assert e._sample(logits, rows).item() == stop
    assert e.speech_runs[1] == 0


@pytest.mark.parametrize("skip_stop", [False, True])
def test_recovery_mask_is_local_to_active_row(monkeypatch, skip_stop):
    e = native(monkeypatch, skip_stop, [151645], unstick=75, vocab=217208)
    e.temp_t.fill_(.3)
    e.penalty[0].zero_()
    e.speech_runs[:] = torch.tensor([74, 75])
    e.cur_tok.fill_(151670)
    # Reverse batch order to catch masking by batch position instead of request.
    rows = torch.tensor([1, 0])
    logits = torch.full((2, 217208), -torch.inf)
    logits[:, 123] = 1000.
    logits[:, 151670] = 1.
    assert e._sample(logits, rows).tolist() == [151670, 123]
    assert e.speech_runs.tolist() == [0, 76]
    assert e.penalty[1, 123].item() is False
    assert e.penalty[0, 123].item() is True
    # Both endpoints and both stops, with no other non-speech ID admitted.
    allowed = (~e.unstick_blocked).nonzero().flatten()
    assert torch.equal(allowed, torch.cat((torch.tensor([151643, 151645]), torch.arange(151670, 217206))))
