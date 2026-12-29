"""CPU tests for causal indexing, ending supervision and gradient accumulation."""
import json

import pytest

torch = pytest.importorskip('torch')
from finetune.lm.repair import (build_pair, check_disjoint, kl_positions, make_eval_windows,
                                masked_kl, repair_loss, stop_kl_sums, stop_stats)


@pytest.mark.parametrize('eos, last, tail', [(1003, 1002, 65), (None, 1001, 64)])
def test_kl_positions_cover_the_tail_and_late_speech(eos, last, tail):
    pos = kl_positions(3, last + 2, eos, 128, generator=torch.Generator().manual_seed(42))
    assert pos.dtype == torch.long
    assert len(pos) == 128 and pos.tolist() == sorted(set(pos.tolist()))
    assert pos.min() >= 2
    assert (pos[:-tail] < 500).any() and (pos[:-tail] > 500).any()
    assert pos[-tail:].tolist() == list(range(last + 1 - tail, last + 1))


def test_causal_targets_include_only_recorded_stops():
    # Two prompt tokens, two codes, optionally a stop. Index i predicts i+1.
    ids = torch.tensor([9, 8, 4, 5, 2])
    assert ids[kl_positions(2, 5, 4, 8) + 1].tolist() == [4, 5, 2]
    assert ids[kl_positions(2, 4, None, 8) + 1].tolist() == [4, 5]
    assert kl_positions(2, 5, 4, 1, end_window=0).tolist() == [3]
    assert kl_positions(2, 2, None, 4).numel() == 0
    with pytest.raises(ValueError):
        kl_positions(2, 5, 3, 8)


def test_eval_reproducible_and_independent_of_training_rng():
    rows = [dict(id='first', prompt_len=4, seq_len=1100, eos_index=1099),
            dict(id='next', prompt_len=4, seq_len=720, eos_index=None)]
    state = torch.get_rng_state()
    saved = make_eval_windows(rows, 13)
    assert torch.equal(state, torch.get_rng_state())
    assert json.loads(json.dumps(saved)) == make_eval_windows(rows, 13)
    assert saved != make_eval_windows(rows, 14)
    assert [w['positions'][-1] for w in saved] == [1098, 718]


def test_masked_kl_matches_reference_direction_weight_and_gradient():
    teacher = torch.tensor([[1., 2.], [2., -2.], [1., 2.], [-1., 0.]], requires_grad=True)
    student = torch.zeros_like(teacher, requires_grad=True)
    positions = torch.tensor([1, 3])
    loss, n = masked_kl(student, teacher, positions, eos_weight=3., eos_index=4)
    q = teacher.detach().softmax(-1)
    expected = (q * (q.log() - student.log_softmax(-1))).sum(-1)
    torch.testing.assert_close(loss, expected[1] + 3 * expected[3])
    assert n == 2
    loss.backward()
    assert teacher.grad is None
    assert student.grad[[0, 2]].count_nonzero() == 0
    assert torch.isfinite(student.grad).all()
    assert masked_kl(student, student, positions)[0].abs() < 1e-6
    with pytest.raises(ValueError):
        masked_kl(student, teacher, positions, eos_weight=2.)


def test_stop_kl_excludes_history_and_padding_and_matches_bernoulli():
    # Closed history, current speech + end, another true end, padded row.
    targets = torch.tensor([1, 0, 3, 1, 3])
    valid = torch.tensor([0., 1., 1., 1., 0.])
    teacher = torch.tensor([[.1, .5, .1, .3], [.4, .1, .4, .1], [.1, .4, .1, .4],
                            [.1, .2, .2, .5], [.1, .4, .1, .4]]).log().requires_grad_()
    student = torch.zeros_like(teacher, requires_grad=True)
    end, ne, speech, ns = stop_kl_sums(student, teacher, targets, valid, stop_ids=(1, 3))
    assert (ne, ns) == (2, 1)
    q = torch.tensor([[.2, .8], [.8, .2], [.7, .3]])
    expected = (q * (q / .5).log()).sum(1)
    torch.testing.assert_close(speech, expected[0])
    torch.testing.assert_close(end, expected[1:].sum())
    (end / ne + speech / ns).backward()
    assert teacher.grad is None
    assert student.grad[[0, 4]].count_nonzero() == 0
    assert (student.grad[1, [1, 3]] > 0).all()
    assert (student.grad[2:4, [1, 3]] < 0).all()


def test_stop_kl_cropped_take_and_saturated_logits():
    # Teacher favors continuing. Preserve its gradient even at p(stop) ~ 1.
    student = torch.tensor([[0., 90., 90.]], dtype=torch.bfloat16, requires_grad=True)
    teacher = torch.tensor([[90., 0., 0.]])
    end, ne, speech, ns = stop_kl_sums(student, teacher, torch.tensor([0]),
                                        torch.tensor([True]), stop_ids=(1, 2))
    assert end == ne == 0 and ns == 1
    assert speech.dtype == torch.float32 and torch.isfinite(speech)
    (end / ne.clamp_min(1) + speech / ns).backward()
    assert torch.isfinite(student.grad).all() and student.grad[0, 0] < 0


def test_stop_kl_preserves_total_mass_when_stop_ids_swap():
    logits = torch.tensor([[0., 8., -1.]])
    args = logits, logits[:, [0, 2, 1]], torch.tensor([1]), torch.tensor([True])
    end, ne, speech, ns = stop_kl_sums(*args, stop_ids=(1, 2))
    assert end.abs() < 1e-6 and ne == 1 and speech == ns == 0
    for invalid in ((), (1, 1), (0, 1, 2), (1, 3)):
        with pytest.raises(ValueError):
            stop_kl_sums(*args, stop_ids=invalid)


def test_stop_probabilities_ignore_prompt_and_padding():
    probs = torch.tensor([[.01, .98, .01], [.8, .1, .1], [.6, .3, .1],
                          [.2, .3, .5], [.01, .01, .98]])
    end, peak = stop_stats(probs.log(), 4, prompt_len=2, stop_ids=(1, 2))
    assert end.item() == pytest.approx(.8)
    assert peak.item() == pytest.approx(.4)
    assert stop_stats(probs.log(), 2, prompt_len=2, stop_ids=(1, 2))[1] == 0
    with pytest.raises(ValueError):
        stop_stats(probs.log(), None, stop_ids=(1, 2))


@pytest.mark.parametrize('train, held', [
    ({'text': 'Please, repeat.'}, {'text': 'PLEASE repeat!'}),
    ({'text': 'Code', 'digits': '001-22'}, {'text': 'Number', 'digits': '00122'}),
    ({'text': 'Code 00-1234'}, {'text': 'Repeat zero zero one two three four.'}),
    ({'text': 'Sifar satu satu dua'}, {'text': 'Repeat zero one one two'}),
])
def test_reject_overlap(train, held):
    with pytest.raises(ValueError, match='overlaps'):
        check_disjoint([train], [held])
    check_disjoint([train], [{'text': 'New number 987654'}])


def test_pair_split_preserves_codes_and_actual_stop():
    good = dict(tokens=[0, 2, 65535], finish='stop', stop_id=151643)
    loop = dict(tokens=[0, 2, 2, 2], finish='length')
    assert build_pair(good, loop, 2) == {
        'prefix': [151670, 151672], 'chosen': [217205, 151643], 'rejected': [151672, 151672]}
    # Exact shared prefix plus stop is a legitimate preference over an overrun.
    assert build_pair(dict(good, tokens=[0, 2]), loop, 2)['chosen'] == [151643]
    crop = dict(tokens=[0, 2, 7], finish='stop', cropped=True)
    assert build_pair(crop, loop, 2)['chosen'] == [151677]
    with pytest.raises(ValueError, match='rejected-only'):
        build_pair(loop, good, 2)
    with pytest.raises(ValueError, match='prefix'):
        build_pair(good, dict(loop, tokens=[0, 1, 2]), 2)
    with pytest.raises(ValueError, match='distinct'):
        build_pair(good, good, 2)
    with pytest.raises(ValueError, match='recorded'):
        build_pair(dict(good, stop_id=None), loop, 2)
    for invalid in (dict(crop, stop_id=151645), dict(loop, stop_id=151645)):
        with pytest.raises(ValueError, match='cannot append'):
            build_pair(good, invalid, 2)


@pytest.mark.parametrize('size', [8, 3, 1])
def test_accumulated_gradients_match_full_batch(size):
    # Unequal lengths expose the bias of averaging microbatch CE means.
    gen = torch.Generator().manual_seed(98)
    logits = torch.randn(8, 2, 10, 7, dtype=torch.float64, generator=gen, requires_grad=True)
    ref = torch.randn(logits.shape, dtype=logits.dtype, generator=gen, requires_grad=True)
    lengths = torch.tensor([[1, 3], [2, 4], [3, 5], [4, 6], [9, 1], [9, 3], [10, 3], [10, 6]])
    mask = torch.arange(10) < lengths.unsqueeze(-1)
    n = int(lengths[:, 0].sum())

    def sums(z, active):
        return (z.log_softmax(-1)[..., 0] * active).sum(-1).unbind(1)

    c, r = sums(logits, mask)
    u, v = sums(ref.detach(), mask)
    expected = -torch.nn.functional.logsigmoid(.15 * (c - u - r + v)).mean() - .2 * c.sum() / n
    grad, = torch.autograd.grad(expected, logits)
    total = 0.
    for start in range(0, 8, size):
        sl = slice(start, start + size)
        loss = repair_loss(*sums(logits[sl], mask[sl]), *sums(ref[sl], mask[sl]),
                           batch_pairs=8, batch_chosen_tokens=n, beta=.15, ce_weight=.2)
        total += loss.item()
        loss.backward()
    assert total == pytest.approx(expected.item())
    assert ref.grad is None
    torch.testing.assert_close(logits.grad, grad, rtol=1e-12, atol=1e-12)


def test_reject_invalid_stop_or_code():
    good = dict(tokens=[2, 0], finish='stop', stop_id=151645)
    for bad in [dict(good, stop_id=0), dict(good, tokens=[2, -1]),
                dict(good, tokens=[2, 65536]), dict(good, finish='error')]:
        with pytest.raises(ValueError):
            build_pair(good, bad, 1)
    with pytest.raises(ValueError, match='outside logits'):
        masked_kl(torch.ones(2, 3), torch.ones(2, 3), torch.tensor([1]), 2., eos_index=3)


def test_digit_keys_include_raw_digits_and_preserve_leading_zeros():
    check_disjoint([{'text': 'Read 0123'}], [{'text': 'Repeat 123'}])
    with pytest.raises(ValueError, match='digits'):
        check_disjoint([{'text': 'Read 7'}], [{'text': 'Code', 'digits': '7'}])
    with pytest.raises(ValueError, match='digits'):
        check_disjoint([{'text': 'Read 01 23'}], [{'text': 'Repeat ０１２３'}])
