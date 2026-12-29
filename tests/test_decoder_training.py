"""Keep decoder evaluation examples paired and routed LM batches free of real audio targets."""
import json
import random
import sys

import numpy as np
import pytest

from finetune.decoder.decode import take_paths


def test_all_generations_survive_duplicate_ids(tmp_path):
    rows = [{'id': uid, 'tokens': [i]} for i, uid in enumerate(('a', 'a', 'a.2', 'a', 'dir/file'))]
    got = list(take_paths(map(json.dumps, rows), tmp_path))
    assert [x for x, _ in got] == rows
    assert len({path for _, path in got}) == len(rows)
    assert got[0][1] == str(tmp_path / 'a.wav')
    assert got[-1][1] == str(tmp_path / 'dir__file.wav')


def test_eval_crops_match_across_code_sources():
    torch = pytest.importorskip('torch')
    from finetune.decoder.data import AudioCodes

    data = AudioCodes.__new__(AudioCodes)
    data.lm = True
    data.inputs = False
    codes = np.arange(80)
    waveform = np.repeat(codes, 480)
    data.by_src = {'clips': [(codes, waveform, 0, 80, 'x', 'group', [codes + i for i in (100, 200, 300)])]}
    rng1, rng2 = random.Random(1), random.Random(1)
    variants = random.Random(2)
    for _ in range(3):
        ref, audio = data.batch(rng1, 12, 16)
        alt, same = data.batch(rng2, 12, 16, lm=1, variant_rng=variants)
        assert torch.equal(audio, same)
        assert torch.equal(ref, alt % 100) and torch.all(alt >= 100)


def test_route_and_warmup():
    pytest.importorskip('torch')
    from finetune.decoder.train import training_source

    rng = random.Random(8)
    assert training_source(rng, 1, True, True) == (0, False)
    assert training_source(rng, 1, True, False) == (1, True)
    assert training_source(rng, 0, True, False) == (0, False)
    assert training_source(rng, .3, False, False) == (.3, False)


def test_missing_guard_rejected_before_loading_weights(monkeypatch):
    pytest.importorskip('torch')
    from finetune.decoder.train import main

    monkeypatch.setattr(sys, 'argv', ['train', '--data', 'unused', '--out', 'unused', '--mix',
                                      'clips=1', '--route', '--lm-codes', '.5'])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2
