# Linear combiner on a frozen base

Train a base model normally and freeze it. Then fit a small linear map that combines two hidden
states at the last position: `h`, the base's final hidden state, and `T1`, the hidden state obtained
by feeding `RMSNorm(h)` back in as the input embedding of one extra position and running the stack
again (a single Coconut-style latent step; Hao et al., 2024):

```
h' = (1 + α)·h + M·T1 + β        α a scalar, M 512×512, β a 512-vector; 262,657 parameters
logits = lm_head(h')
```

All parameters start at zero, so the map starts as an exact no-op. In
[`train_gpt.py`](train_gpt.py) the latent step is `forward_h_thinking_last`, the map is
`LinearCombiner`, and the last-position measure is `eval_chunked_with_combiner`. Fitting a linear
read-out on frozen representations is a classical idea (linear probes, Alain & Bengio, 2016); what
this one reads in addition is the latent step.

## The one logged run

[`train.log`](train.log): eight GPUs, a 1024-token vocabulary, 11 layers, no depth recurrence, seed
1337, one training shard.

| | |
|---|---|
| Base training | 4,034 steps in 468 s |
| Artifact | 14,132,094 bytes |
| Standard score (sliding window, after quantization), base only | 1.2670 BPB |
| Full validation split without the sliding window, base only | 1.2890 BPB |
| Combiner fit | 80 AdamW steps on cached features, under a second; batch loss 3.52 at the first step, 2.21 at the last |

The combiner is not applied in the standard score: it needs one extra forward pass per scored
position, which was too expensive at every position. So on the challenge's metric this entry equals
its base model.

A separate measure scores only the last position of each non-overlapping 2048-token chunk of the
validation split (30,284 positions). The log reports it three ways, after quantization:

| Path | BPB | Loss (nats) |
|---|---|---|
| Plain base path | 1.2734 | 2.146 |
| No-op combiner | 2.1443 | 3.613 |
| Fitted combiner | 2.1397 | 3.605 |

The log's own summary line reports the fitted combiner as 0.866 BPB worse than the base path.

## Reading the result

No gain is shown.

- A no-op combiner should reproduce the plain base path exactly. Here the two differ by 0.87 BPB on
  the same positions, so one of the two evaluation paths is wrong. The base path's 1.27 is in line
  with the standard score; 2.14 is not what a prediction from 2,048 tokens of context should score.
  The combiner path's numbers are therefore the doubtful ones.
- One candidate cause, not tested: the rotary position table is cached for one sequence length and
  rebuilt whenever the length changes (`Rotary.forward` in `train_gpt.py`). The latent-step path
  alternates between 2,048 and 2,049 positions, so it rebuilds the table on every call, and at 2,049
  it uses a rescaled base; the plain base path keeps reusing the table built for 2,048. The
  combiner's training features came through the same path, and its no-op starting loss, 3.52 nats,
  matches the doubtful numbers and not the base path's 2.15.
- The fitted combiner is 0.005 BPB better than the no-op combiner, but that is a difference between
  two numbers from the doubtful path, with one seed.
- The fit's batch loss fell from 3.52 to 2.21 nats over 20 passes through 2,048 cached sequences per
  process, while on validation the fitted combiner moved the loss only from 3.613 to 3.605. Most of
  the training improvement did not transfer.

The write-up submitted with this entry in April read the discrepancy the other way, as a fault in
the base path, and reported a gain, citing re-runs whose logs were not kept. The files here do not
support that reading. This page replaces it.

## Status

Submitted to the challenge's non-record track in a pull request, which closed unmerged in July 2026
when we deleted the fork it came from. The model file is not included here.
[`combiner_summary.json`](combiner_summary.json) is the summary the run wrote.

`train_gpt.py` is a modified copy of [`../curriculum-and-pmi/train_gpt_v1.py`](../curriculum-and-pmi/train_gpt_v1.py);
its header names the upstream source.
