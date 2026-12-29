"""Offline training helpers for preference pairs and clean speech continuations.

Token indices include the prompt. For a true completion, seq_len includes the
recorded stop token and eos_index is its index. A logit at i predicts token i+1.
Use unpadded lengths. No tokenizer, decoder or model weights are needed here.
"""
import re
import unicodedata

import torch
import torch.nn.functional as F

CODE_OFFSET = 151670
STOP_IDS = (151645, 151643)


def kl_positions(prompt_len: int, seq_len: int, eos_index: int | None,
                 max_positions: int, end_window: int = 64,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Sorted CPU logit indices for one take, without replacement.

    Reserve up to end_window final speech predictions plus one slot for
    an actual stop if present. Use a larger budget to sample earlier speech.
    """
    if not 1 <= prompt_len <= seq_len or max_positions < 1 or end_window < 0:
        raise ValueError("invalid prompt, sequence length or sampling budget")
    if eos_index is not None and (eos_index < prompt_len or eos_index != seq_len - 1):
        raise ValueError("EOS must be the last target after the prompt")
    first, stop = prompt_len - 1, seq_len - 1
    count = min(max_positions, stop - first)
    if count == stop - first:
        return torch.arange(first, stop)
    tail = min(count, end_window + int(eos_index is not None))
    boundary = stop - tail
    if count == tail:
        return torch.arange(boundary, stop)
    earlier = torch.randperm(boundary - first, generator=generator)[:count - tail]
    return torch.cat((first + earlier.sort().values, torch.arange(boundary, stop)))


def masked_kl(student_logits, teacher_logits, positions, eos_weight=1.0, *, eos_index=None):
    """Sum KL(teacher || student) at selected rows of two [time, vocab] tensors.

    Returns the sum and the unweighted token count. For an already gathered
    projection, pass local indices and remap eos_index to one past the EOS
    prediction row. Never infer EOS from the last selected position.
    """
    if student_logits.ndim != 2 or teacher_logits.shape != student_logits.shape:
        raise ValueError("expected matching [time, vocab] logits")
    if positions.ndim != 1 or positions.dtype != torch.long:
        raise ValueError("expected a vector of logit indices")
    if eos_weight < 0 or (eos_weight != 1 and eos_index is None):
        raise ValueError("weighting requires an explicit EOS index and nonnegative weight")
    if eos_index is not None and not 1 <= eos_index <= len(student_logits):
        raise ValueError("EOS prediction outside logits")
    pos = positions.to(student_logits.device)
    student = student_logits.index_select(0, pos).float().log_softmax(-1)
    teacher = teacher_logits.detach().index_select(0, pos).float().log_softmax(-1)
    losses = F.kl_div(student, teacher, log_target=True, reduction='none').sum(-1)
    if eos_weight != 1:
        losses = torch.where(pos == eos_index - 1, losses * eos_weight, losses)
    return losses.sum(), positions.numel()


def stop_kl_sums(student_logits, teacher_logits, targets, valid, *, stop_ids=STOP_IDS):
    """Match the teacher's probability of stopping on identical causal prefixes.

    Pass [rows, vocab] logits and the next token ID at each row. Mark only
    recorded current-turn targets in valid, excluding history and padding
    (both can contain stop IDs). A cropped take has no final stop target.

    Return (end_sum, end_count, speech_sum, speech_count) for separate means
    over the full batch. Clamp each denominator to at least one. A long
    utterance should not dilute the loss on the single actual ending.
    """
    if student_logits.ndim != 2 or teacher_logits.shape != student_logits.shape:
        raise ValueError("expected matching [rows, vocab] logits")
    if targets.shape != student_logits.shape[:1] or valid.shape != targets.shape:
        raise ValueError("expected one target and validity flag per row")
    vocab = student_logits.size(1)
    if (not stop_ids or len(set(stop_ids)) != len(stop_ids) or len(stop_ids) == vocab
            or not 0 <= min(stop_ids) <= max(stop_ids) < vocab):
        raise ValueError("expected distinct stop IDs and at least one continuation ID")
    ids = torch.as_tensor(stop_ids, device=student_logits.device, dtype=torch.long)

    def binary_log_probs(logits):
        # Compute both masses directly. Subtracting p(stop) from one loses
        # the continuation gradient when a confident stop rounds to one.
        z = logits.float()
        stop = z.index_select(1, ids).logsumexp(1)
        speech = z.index_fill(1, ids, -torch.inf).logsumexp(1)
        return torch.stack((stop, speech), dim=1).log_softmax(1)

    teacher = binary_log_probs(teacher_logits.detach())
    student = binary_log_probs(student_logits)
    losses = F.kl_div(student, teacher, log_target=True, reduction='none').sum(1)
    end = (targets[:, None] == ids).any(1)
    valid = valid.bool()
    at_end, in_speech = valid & end, valid & ~end
    return ((losses * at_end).sum(), at_end.sum(),
            (losses * in_speech).sum(), in_speech.sum())


@torch.no_grad()
def stop_stats(logits, eos_index, *, prompt_len=1, stop_ids=STOP_IDS):
    """Return total stop probability at the true end and its earlier peak.

    Pass [time, vocab] logits after any desired decoding transforms. Excludes
    prompt targets and padding. With no earlier speech predictions the peak is 0.
    """
    if logits.ndim != 2 or eos_index is None or not 1 <= prompt_len <= eos_index <= len(logits):
        raise ValueError("expected [time, vocab] logits and a true end after the prompt")
    if not stop_ids or len(set(stop_ids)) != len(stop_ids) or not 0 <= min(stop_ids) <= max(stop_ids) < logits.size(1):
        raise ValueError("invalid stop IDs")
    z = logits[prompt_len - 1:eos_index].float()
    prob = (z[:, list(stop_ids)].logsumexp(-1) - z.logsumexp(-1)).exp()
    return prob[-1], prob[:-1].max() if len(prob) > 1 else prob.new_zeros(())


def make_eval_windows(rows, seed, max_positions=128, end_window=64):
    """Freeze the KL sample for each row in input order without using training RNG.

    Rows supply id, prompt_len, seq_len and eos_index (explicitly None if
    unfinished). Keep the returned list alongside the ordered evaluation set.
    """
    rng = torch.Generator().manual_seed(seed)
    windows = []
    for row in rows:
        pos = kl_positions(row['prompt_len'], row['seq_len'], row['eos_index'],
                           max_positions, end_window, rng)
        windows.append({'id': row['id'], 'positions': pos.tolist()})
    return windows


_SPOKEN = {word: str(i) for words in ('zero one two three four five six seven eight nine',
                                      'kosong satu dua tiga empat lima enam tujuh lapan sembilan')
           for i, word in enumerate(words.split())}
_SPOKEN.update(oh='0', sifar='0')


def _keys(row):
    text = unicodedata.normalize('NFKC', row['text']).casefold()
    words = re.findall(r'[^\W\d_]+|\d+', text)
    if not words:
        raise ValueError("missing evaluation text")
    yield 'text', ' '.join(words)
    if row.get('digits') not in (None, ''):
        digits = re.sub(r'[\s,-]', '', str(row['digits']))
        if not digits.isdecimal():
            raise ValueError("digits must preserve each digit including leading zeros")
        yield 'digits', digits
    # Also catch numbers in carrier sentences without annotated digits.
    # A single spoken number word can be an article or an interjection.
    run = []
    for word in words + ['']:
        if word.isdecimal() or word in _SPOKEN:
            run.append(word)
        else:
            if len(run) > 1 or (run and run[0].isdecimal()):
                yield 'digits', ''.join(_SPOKEN.get(w, w) for w in run)
            run.clear()


def check_disjoint(train_rows, held_rows):
    """Reject repeated text or digit sequences across splits, without logging content."""
    held = {key for row in held_rows for key in _keys(row)}
    for index, row in enumerate(train_rows):
        for key in _keys(row):
            if key in held:
                raise ValueError(f"held-out {key[0]} overlaps training row {index}")


def repair_loss(chosen_logp, rejected_logp, ref_chosen, ref_rejected, *,
                batch_pairs, batch_chosen_tokens, beta=0.1, ce_weight=0.0):
    """Contribution of this microbatch to the full DPO + chosen CE objective.

    Inputs are per-pair sums of next-token log probabilities after the split.
    Pass the same two full-batch counts at every backward call. DPO has one
    observation per pair, CE one per chosen target, including a real stop.
    Sum gradients directly, without dividing again by the accumulation steps.
    """
    if chosen_logp.ndim != 1 or any(t.shape != chosen_logp.shape
                                    for t in (rejected_logp, ref_chosen, ref_rejected)):
        raise ValueError("expected four equal length vectors of sequence log probabilities")
    if not 0 < len(chosen_logp) <= batch_pairs <= batch_chosen_tokens:
        raise ValueError("invalid accumulated batch counts")
    margin = (chosen_logp - rejected_logp) - (ref_chosen.detach() - ref_rejected.detach())
    dpo = -F.logsigmoid(beta * margin).sum() / batch_pairs
    return dpo - ce_weight * chosen_logp.sum() / batch_chosen_tokens


def _take_ids(take, *, chosen):
    finish = take['finish']
    if finish not in ('stop', 'length'):
        raise ValueError("unknown finish reason")
    if chosen and finish == 'length':
        raise ValueError("length-capped takes are rejected-only")
    codes = take['tokens']
    if any(type(code) is not int or not 0 <= code < 65536 for code in codes):
        raise ValueError("expected raw speech codes only")
    ids = [CODE_OFFSET + code for code in codes]
    stop = take.get('stop_id')
    if take.get('cropped', False) or finish == 'length':
        if stop is not None:
            raise ValueError("cannot append a stop to a cropped or capped span")
    elif type(stop) is not int or stop not in STOP_IDS:
        raise ValueError("complete take needs its recorded stop ID")
    else:
        ids.append(stop)
    return ids


def build_pair(chosen, rejected, split):
    """Validate two full speech takes and split them into model token IDs.

    Each take has tokens (raw codes including the shared prefix), finish
    ('stop' or 'length'), optional cropped flag and stop_id only for a full
    completion. Split counts shared speech codes, excluding the text prompt.
    Prepend the same encoded prompt to both sides when training. Output IDs
    are already offset and may be passed directly to the language model.
    """
    if not 0 <= split <= min(len(chosen['tokens']), len(rejected['tokens'])):
        raise ValueError("split outside speech codes")
    good = _take_ids(chosen, chosen=True)
    bad = _take_ids(rejected, chosen=False)
    if good[:split] != bad[:split]:
        raise ValueError("prefix differs before split")
    if not good[split:] or not bad[split:] or good == bad:
        raise ValueError("need two distinct nonempty endings")
    return {'prefix': good[:split], 'chosen': good[split:], 'rejected': bad[split:]}
