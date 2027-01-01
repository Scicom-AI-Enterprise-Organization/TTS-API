# Speech code diagnostics

These offline scripts compare recorded codes with a causal speech model and with its saved takes. Run from the repository root using the decoder training environment with CUDA, Transformers, soxr, torchaudio and the released codec cached. Set `PYTHONPATH=.`. Run `python finetune/distribution/checks.py` for small CPU checks.

Keep the entire working directory private. The inputs, alignments, training examples, code sequences and checkpoints can contain sensitive data. Use a different directory for each study.

## Input

`$D/indexed.json` is a shuffled JSON array of clips for one speaker. Each row has a unique `id`, `speaker`, `text`, an array of integer `tokens` in [0, 65535], a path `wav` to **headerless** little-endian mono PCM16 at 24 kHz, and the starting offset `off` in frames of 480 samples. Set `source` to `early` or `late` from independent delivery records. The optional boolean `overlap` marks known text overlap in the earlier set. Check the original training manifests separately. A decoder split alone cannot establish language model exposure.

`$TAKES` is JSONL with one row per generated take and fields `id`, zero-based take number `k` and nonempty `tokens`. Use a complete matched panel from the early set. The models must share the same special tokens and prompt format. The alignment script uses a multilingual Whisper checkpoint with alignment heads.

## Measurement

```bash
export PYTHONPATH=.
P=finetune/distribution
python "$P/acoustic.py" "$D/indexed.json" "$TAKES"
python "$P/alignment.py" "$D/indexed.json" "$WHISPER"
python "$P/usage.py" "$D/indexed.json" "$TAKES" > "$D/usage.jsonl"
python "$P/teacher.py" "$D/indexed.json" "$SFT" "$D/base.jsonl"
python "$P/teacher.py" "$D/indexed.json" "$MODEL" "$D/model.jsonl" --sampler
python "$P/teacher.py" "$D/indexed.json" "$MODEL" "$D/history.jsonl" --sampler --history 5
python "$P/summarize.py" "$D/model.jsonl"
python "$P/summarize.py" "$D/model.jsonl" "$D/base.jsonl"
```

- Acoustic classes are proxies from the common decoded waveform. Quiet means centered RMS below −50 dBFS over 40 ms. Voiced means normalized autocorrelation above 0.4 at a lag from 60 through 320 samples. Other active frames are labeled unvoiced.
- Each perturbation row measures the same clip after removing five frames on either side. Values are count, nearest-frame disagreement, same-index disagreement, time-aligned log-mel MAE in dB with a 70 dB floor, then eight digit disagreement rates in ascending significance. Noise is white at 60 dB SNR. The entropy array contains the half-sample and full-sample estimates across random offsets, then eight marginal entropies. They measure sensitivity at fixed time. An offset shared across a sequence can be learned from the prefix. Do not deduct those numbers from next-code NLL.
- The script check uses word sequence similarity of at least 0.6 for the late set. Number spans use Whisper attention and dynamic time warping on spelled-out English and Malay digit runs. These span boundaries are approximate. A code repeat and a repeated word measure different events.
- Usage reports count a repeat anywhere earlier in the same take. Adjacent repeat denominators include first frames. Run bins are 1, 2, 3, 4 and 5+. Tail is the mass of codes seen at most five times. Sparse bigram entropy is a sample statistic with severe downward bias when most pairs occur once.
- Teacher forcing scores only speech targets under the full vocabulary. Marginal digit scores condition on emitting speech. Each history uses unrelated earlier recordings. The first and last cuts cover 50 frames each without overlap. The second component of a sampler prefix is 0 for no penalty or 1 for a sign-aware 1.15 penalty on previously used prompt and take tokens, excluding both stop IDs. The first component is temperature. No truncation or generation guard is simulated. Near mass includes the target and valid one-level changes to one digit. Top-50 ties use the best rank. Entropy and loss use natural logs.
- Each summary gives the frame-weighted mean and the 2.5th and 97.5th percentiles from 2,000 line bootstrap draws. Two score files must have exactly the same input, selection and order. The contrast is first minus second.

## Controlled adaptation

```bash
python "$P/offsets.py" "$D/indexed.json" "$D/offsets" --epochs 3
python "$P/fit.py" "$D/offsets/train.jsonl" "$MODEL" "$D/trial" --count "$TRAIN_COUNT"
python "$P/evaluate.py" "$D/offsets/eval.jsonl" "$MODEL" --folder "$D/trial"
python "$P/evaluate.py" "$D/held.json" "$MODEL" --blend "$SFT"
```

Supply the checked late rows alone in `held.json`, in the indexed format. The offset encoder rejects shared normalized text between the two partitions. It advances each waveform by 1–479 samples, zero-pads the tail and keeps the original frame count. Both arms use the same resampling and encoding path. The fixed arm reuses the zero-offset encoding. The shifted arm receives one new offset per epoch. The two training runs reset the random seed, use identical minibatches and train rank-16 adapters on the attention and feed-forward projections for three epochs. Only speech codes contribute to loss. Each optimizer step averages over the actual targets in up to eight clips. The optional `--stream` reads complete blocks while the encoder runs.

Evaluate the final merged checkpoints on stored codes, a fresh unshifted encode, and two held-out offsets. Weight interpolation uses FP32 arithmetic and rounds to BF16 once per mix. Tests on the same held-out lines share uncertainty. Check free generation, termination, digit accuracy and blind listening before considering a deployment.

### End supervision and retention

```bash
python "$P/fit.py" "$D/offsets/train.jsonl" "$MODEL" "$D/trial" --count "$TRAIN_COUNT" --arm fixed --end-weight 4 --name ends
python "$P/fit.py" "$D/offsets/train.jsonl" "$MODEL" "$D/trial" --count "$TRAIN_COUNT" --arm fixed --end-weight 4 --name ends_keep --keep "$D/keep.jsonl"
python "$P/endpoints.py" "$D/held.json" "$MODEL" "$D/trial/ends" "$D/trial/ends_keep"
```

These runs require complete recordings. A positive end weight adds one target (151645) after the final speech frame of each clip. The weighted cross-entropy denominator is the number of speech frames plus the sum of end weights. The default weight of zero omits that target.

Prepare a shuffled private retention file with one JSON object per complete take containing `speaker`, `text`, `tokens` and `end: true`. Screen numeric takes for correct counts and keep evaluation scripts separate. Remove normalized text overlaps before training. Supply at least one row per three recording presentations across all epochs. The trainer consumes these rows in file order, carrying remainders across batches. For each update with retention rows, it adds the mean forward KL from the frozen base to the adapted model over all speech predictions and the final stop decision on those rows. The teacher uses the same prefixes with adapters disabled. The logged training loss excludes KL.

## Pause placement

Build one private JSONL file per model and one for the recorded lines. For each take, call `pauses.measure(db, windows, marks)` and add the line index `i` and take index `k` to its result. Give the reference one row per line. The list `db` holds 20 ms RMS levels in dBFS every 10 ms. For each pair of adjacent script words, supply a window from the end of one aligned word to the beginning of the next in 10 ms units. Label the intervening text `comma`, `period`, `other` for other punctuation, or `none`. Use the same alignment method for all voices.

The detector uses a threshold 30 dB below each line's 95th percentile level. It records internal gaps of at least 60 ms and counts long pauses from 250 ms. A gap's midpoint selects the nearest inter-word span within 30 ms, or falls into the unmarked category. The second analysis expands the tolerance to 100 ms. These labels estimate placement. They cannot establish why the speaker paused.

```bash
python "$P/pauses.py" "$D/reference.jsonl" "$D/live.jsonl" "$D/candidate.jsonl"
```

Durations are milliseconds. Residual duration includes short gaps. Each line has equal weight. Signed differences and absolute errors are computed against the reference per take, then averaged over takes within line. Placement errors count marked boundaries with a long pause on only one side, once per boundary. The live comparison subtracts the corresponding live statistic on the same lines. Bootstrap intervals resample whole lines.

## Stopping

```bash
python "$P/endpoints.py" "$D/held.json" "$MODEL" "$CANDIDATE" --takes "$TAKES"
```

List checkpoints in comparison order. Use a checked set of clips longer than 11 frames. The optional take file must use the same line IDs. Speech loss and entropy exclude the stop decision. The endpoint score sums the probabilities of both stop IDs after all recorded speech codes. It reports raw model scores and scores at temperature 0.3 with repetition penalty 1.15. The stop IDs are exempt. Each line counts once for endpoint statistics and proportionally to its frame count for speech scores. The paired baseline is the first checkpoint.

For takes over 1.6 times the recorded duration, the script also scores the generated prefix at the recording's length, well before the generated end, and at the generated end. The same frame number need not correspond to the same spoken word. Check pause placement and transcript agreement before attributing a long take to a missed stop. Scores here omit generation guards.
