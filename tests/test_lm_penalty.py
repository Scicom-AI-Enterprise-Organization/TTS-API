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


def native(monkeypatch, enabled, prompt):
    monkeypatch.setitem(sys.modules, "flashinfer", NS())
    monkeypatch.setitem(sys.modules, "app.lm_native.model", NS(Qwen3=object))
    monkeypatch.setattr(env, "LM_PENALTY_SKIP_STOP", enabled)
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
    engine.penalizable = module["_penalizable_tokens"](STOPS, 8, engine.device)
    engine.penalty = torch.ones(2, 8, dtype=torch.bool)  # stale state from prior requests
    engine.rep_t = torch.ones(2)
    engine.temp_t = torch.ones(2)
    engine.true_ = torch.tensor(True)
    engine.cur_tok = torch.zeros(2, dtype=torch.long)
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
