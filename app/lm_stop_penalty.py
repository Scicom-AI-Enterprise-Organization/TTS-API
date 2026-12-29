"""Optional vLLM 0.31 V1 worker plugin. Loaded only for in-process evaluation."""
import torch
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor


class StopExemptPenalty(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        penalty = (params.extra_args or {}).get("speech_repetition_penalty", 1.0)
        if penalty == 1.0:
            return None
        # vLLM combines tokenizer EOS and generation_config EOS before admission.
        stops = params.all_stop_token_ids
        if not stops:
            raise ValueError("LM_PENALTY_SKIP_STOP requires checkpoint EOS token IDs")

        def apply(prompt_ids, output_ids, logits):
            # The adapter supplies the current output list on each step. Charge
            # each distinct ID once, even when it appears on both sides.
            seen = set(prompt_ids)
            seen.update(output_ids)
            seen.difference_update(stops)
            seen.discard(-1)  # async scheduling placeholder
            ids = torch.tensor(list(seen), device=logits.device, dtype=torch.long)
            values = logits.index_select(0, ids)
            adjusted = torch.where(values > 0, values / penalty, values * penalty)
            return logits.index_copy_(0, ids, adjusted)

        return apply
