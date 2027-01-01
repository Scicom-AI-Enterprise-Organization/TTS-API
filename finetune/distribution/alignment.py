"""Check script order and estimate repeated number word spans with Whisper cross-attention."""

import itertools
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import soxr
import torch
from acoustic import read_pcm
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.generation_whisper import (
    _dynamic_time_warping,
    _median_filter,
)

digits = r"zero|one|two|three|four|five|six|seven|eight|nine|satu|dua|tiga|empat|lima|enam|tujuh|lapan|sembilan|kosong"
repeat = re.compile(r"\b(" + digits + r")\b(?:\W+\1\b)+", re.IGNORECASE)


def lang(text):
    return (
        "ms"
        if len(
            re.findall(
                r"\b(saya|anda|boleh|untuk|yang|dan|ini|itu|akan|encik|cik|puan)\b",
                text.lower(),
            )
        )
        >= 2
        else "en"
    )


def align(model, processor, x, features):
    tok = processor.tokenizer
    text = x["text"]
    tok.set_prefix_tokens(
        language=lang(text), task="transcribe", predict_timestamps=False
    )
    ids = tok.encode(text)
    n = len(tok.prefix_tokens)
    assert tok.decode(ids[n:-1]) == text
    end = [len(tok.decode(ids[n:i])) for i in range(n, len(ids))]
    spans = [(m.start(), m.end()) for m in repeat.finditer(text)]
    hit = np.array(
        [any(a < d and b > c for c, d in spans) for a, b in itertools.pairwise(end)]
        + [False]
    )
    # Each query predicts the following token. Keep the EOS query for trailing silence.
    out = model(
        features,
        decoder_input_ids=torch.tensor([ids[:-1]], device="cuda"),
        output_attentions=True,
        use_cache=False,
    )
    w = torch.stack(
        [
            out.cross_attentions[i][0, j, n - 1 :, : len(x["tokens"])]
            for i, j in model.generation_config.alignment_heads
        ]
    ).float()
    w = (w - w.mean(1, keepdim=True)) / w.std(1, keepdim=True).clamp_min(1e-6)
    a = _median_filter(w, 7).mean(0).cpu().numpy()
    i, j = _dynamic_time_warping(-a)
    mask = np.zeros(len(x["tokens"]), dtype=bool)
    mask[j] = hit[i]
    return np.flatnonzero(mask).tolist()


def similarity(a, b):
    words = lambda t: re.findall(r"\w+", t.lower())
    return SequenceMatcher(None, words(a), words(b), autojunk=False).ratio()


@torch.inference_mode()
def main():
    path, checkpoint = sys.argv[1:]
    rows = json.loads(Path(path).read_text())
    torch.cuda.set_per_process_memory_fraction(
        10 * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
    p = WhisperProcessor.from_pretrained(checkpoint)
    m = (
        WhisperForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.float16, attn_implementation="eager"
        )
        .eval()
        .cuda()
    )

    def features(batch):
        y = [soxr.resample(read_pcm(x), 24000, 16000) for x in batch]
        return (
            p(y, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
        )

    masks = {}
    for x in rows:
        if repeat.search(x["text"]):
            masks[x["id"]] = align(m, p, x, features([x]))
    print("digit lines, frames", len(masks), sum(map(len, masks.values())))
    dest = Path(path).parent
    (dest / "digits.json").write_text(json.dumps(masks))
    scores = {}
    m.set_attn_implementation("sdpa")
    for language in ("ms", "en"):
        group = [
            x for x in rows if x["source"] == "late" and lang(x["text"]) == language
        ]
        for k in range(0, len(group), 12):
            batch = group[k : k + 12]
            gen = m.generate(
                features(batch),
                language=language,
                task="transcribe",
                max_new_tokens=240,
            )
            for x, t in zip(batch, p.batch_decode(gen, skip_special_tokens=True)):
                scores[x["id"]] = similarity(x["text"], t)
    print(
        "script similarity percentiles",
        np.percentile(list(scores.values()), [0, 5, 50, 95]),
        "below .6",
        sum(v < 0.6 for v in scores.values()),
    )
    (dest / "check.json").write_text(json.dumps(scores))
    print("peak GB", torch.cuda.max_memory_reserved() / 1e9)


if __name__ == "__main__":
    main()
