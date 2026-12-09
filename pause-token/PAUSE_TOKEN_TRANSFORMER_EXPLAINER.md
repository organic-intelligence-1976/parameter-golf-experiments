# Internal Pause-Token Transformer Explainer

> **Note added 2026-12-09.** Written on 2026-04-29, before any of the runs in
> [`results/`](results/), and kept as written apart from a few working-process remarks. Of the
> test plan below, the 9-layer control and the 9-layer shared-RoPE pause model were run on 8×H100
> for 600 s, as was an 8-layer sparse-pause model. The 11-layer reference was not run, and
> interleaved RoPE was run only in the 4×H100 proxies. Sparse pauses (`PAUSE_EVERY_N_TOKENS > 1`)
> came later and are described in the result READMEs. What the runs recorded is in
> [`README.md`](README.md).

This document is an overview of the internal pause-token idea for
the Parameter Golf challenge. It is meant for someone who already understands
the competition and wants to judge whether the idea is promising, legal, and
worth implementing.

## One-Sentence Version

Add a learned internal pause vector after every visible token, run the normal
causal transformer over the interleaved stream, and predict the next visible
token only from those internal pause positions, while keeping the external model
interface exactly identical to a normal language model.

## What We Want To Add

Externally, the model still looks like an ordinary causal LM:

```python
logits = model.forward_logits(input_ids)  # [B, T_visible, vocab]
loss = model(input_ids, target_ids)       # scalar visible-token CE
```

Internally, each visible token gets followed by one learned pause slot:

```text
visible sequence:  x0 x1 x2 x3 ...
internal sequence: x0 tau0 x1 tau1 x2 tau2 x3 tau3 ...
```

The pause vector `tau` is not a tokenizer token. It has no token ID, no target,
and no emitted output. It is just a learned embedding inserted inside the model.

Prediction shifts from visible positions to pause positions:

```text
normal LM: x0 predicts x1, x1 predicts x2, x2 predicts x3
pause LM:  tau0 predicts x1, tau1 predicts x2, tau2 predicts x3
```

So the model projects logits only from:

```python
h[:, 1::2, :]
```

and never exposes pause-position details to callers.

## Why This Might Help

In a standard causal transformer, the hidden state at `x_i` has to both encode
the visible token and serve as the prediction state for `x_{i+1}`. The pause
model gives prediction its own learned query slot:

```text
x_i -> tau_i -> predict x_{i+1}
```

The hope is that `tau_i` becomes a small internal "thinking step" conditioned on
the prefix. This adds serial computation between reading the current token and
predicting the next token without changing the target space or tokenizer.

The idea is attractive for Parameter Golf because it adds only about
`d_model` learned parameters. In a 512-wide model, that is 512 floats before
compression, which is negligible compared with the 16 MB artifact budget.

## Why This Is Not A Tokenizer Trick

No data is rewritten. The validation stream and targets remain ordinary visible
tokens. The BPB denominator still counts ordinary validation bytes. Generation
would still append only visible sampled tokens.

The pause slot is closer to an architectural wrapper around a normal LM than a
new vocabulary item:

```text
visible in -> wrapped model -> visible logits out
```

If implemented correctly, the training loop, validation loop, tokenizer, and
generation caller cannot tell that pause slots exist.

## The Compute Objection

The obvious downside is compute. Interleaving one pause after every visible
token doubles the internal sequence length:

```text
visible_T = 1024 -> internal_T = 2048
```

With causal attention, this is expensive. An 11-layer pause model is unlikely to
be a free win over an 11-layer normal model under a 10-minute wall-clock limit.

That is not the main hypothesis.

## The Actual Golf Hypothesis

The competition-relevant bet is:

```text
fewer layers / smaller width
+
internal pause slots
=
similar effective reasoning depth
+
better BPB per wall-clock second
```

For example, compare:

```text
11-layer normal model
vs
9-layer pause model
```

The pause model may spend more compute per visible token than a 9-layer normal
model, but it also has fewer layers than the 11-layer reference. The question is
whether the pause slot gives enough extra serial processing to make a shallower
model competitive.

This matters because top Parameter Golf submissions are constrained by both
artifact size and wall-clock. If the pause wrapper lets a smaller model recover
some quality while fitting a better speed/quality tradeoff, it could be useful.

## What Would Count As A Fair Test

Do not only compare an 11-layer normal model with an 11-layer pause model. That
mostly asks whether extra compute helps.

Also do not make equal visible-token count, equal step count, or equal internal
sequence length the primary matching rule. Parameter Golf constrains wall-clock:
each submission gets the same hardware and the same training-time cap. The clean
test should mirror that.

Primary rule:

```text
same hardware
same 600s training cap
same dataset/tokenizer setup
same visible context length where feasible
each variant runs however many steps fit
visible tokens seen is reported afterward
```

The minimum useful wall-clock-matched table is:

```text
1. normal reference
   layers = 11
   width = 512
   pause = off
   visible_T = baseline_T
   internal_T = baseline_T
   train cap = 600s

2. shallower normal control
   layers = 9
   width = 512
   pause = off
   visible_T = baseline_T
   internal_T = baseline_T
   train cap = 600s

3A. shallower pause, interleaved RoPE
   layers = 9
   width = 512
   pause = on
   pause_rope_mode = interleaved
   visible_T = baseline_T
   internal_T = 2 * baseline_T
   train cap = 600s

3B. shallower pause, shared RoPE
   layers = 9
   width = 512
   pause = on
   pause_rope_mode = shared
   visible_T = baseline_T
   internal_T = 2 * baseline_T
   train cap = 600s

4. smaller pause variant, if either 3A or 3B is promising
   layers = 8 or 9
   width <= 512
   pause = on
   pause_rope_mode = best of interleaved/shared
   visible_T = baseline_T
   internal_T = 2 * baseline_T
   train cap = 600s
```

Optional diagnostics can still be useful, but should be labeled as confounded:

```text
halved visible_T pause run: keeps internal_T near baseline, but changes context
fixed-step run: isolates per-step quality, but ignores the leaderboard constraint
same-visible-token run: isolates sample efficiency, but ignores wall-clock
```

These diagnostics can explain a result, but they should not replace the
wall-clock-matched comparison.

## What To Measure

For each run, report:

```text
validation BPB
validation mode / tokens / windows / uncertainty when available
training wall-clock time
eval wall-clock time
visible tokens/documents processed
artifact size
depth / width / parameter count
visible sequence length
internal sequence length
pause RoPE mode
```

Visible tokens processed is crucial, but it is a derived statistic, not a target
to match. Pause mode changes the relationship between step count and useful
language-model examples seen.

## Evaluation Discipline

Eval cost should match the decision being made. Most exploratory decisions
do not need a full validation pass; the leaderboard-style number is the only one
that deserves the slow path.

Use a tiered eval plan:

```text
mechanical smoke:
  decision = did it run and train at all?
  eval = none; read train_loss and runtime logs

rough comparison:
  decision = is variant A broadly competitive with B?
  eval = small-val, roughly 32K visible tokens / 16 windows
  target = 5-10s, with per-window SE if available

finalist check:
  decision = is this worth a full eval?
  eval = small-val, roughly 65-128K visible tokens / 32+ windows
  target = 20-30s, preferably post-quant / round-tripped

claim / submission:
  decision = is this the number we stand behind?
  eval = full intended scoring path on the quantized artifact
```

Treat early BPB numbers as provisional until they come from the same evaluation
path intended for a leaderboard-style claim. Fast eval is useful for iteration,
but it is allowed to be approximate only if it is clearly labeled.

A fast evaluation path that samples the wrong scored positions can produce a
plausible but wrong headline number. This starter implementation scores the
visible-aligned logits directly, but the general lesson applies: approximate
eval paths should not be trusted for claims. If the mechanism changes which
positions are scored, run the full/sliding-window path at least once before
calling the result real.

Cheap diagnostics often answer the next question faster than more eval:

- Train-loss shape in the first few hundred steps.
- Validation slope at each checkpoint, not just the endpoint.
- Per-window SE on small-val. If a BPB gap is less than about `5 * SE`, call it
  unresolved rather than a win.
- Init BPB for known recipes. If an exact fresh baseline is expected to start
  near a known value and it does not, debug input, target, eval, or position
  wiring before spending training time.
- Pre-quant versus post-quant BPB. A larger-than-usual quantization tax suggests
  a new module may have been missed by quantization/Hessian collection.

If small-val and quantized leaderboard-like eval disagree, treat the disagreement
as signal. It may point to quantization damage, dispatch mismatch, context-window
effects, pause-position alignment bugs, or an approximate eval path scoring the
wrong positions.

For a future zero-gated identity-at-init variant, `pause off` and `pause on`
should be bit-identical at initialization. That is not expected for the current
pure pause-replacement model, which deliberately predicts from the pause hidden
state instead of the original visible-token hidden state.

## Seed Variance

Single-seed results are screening signals, not proof. At this model scale, small
BPB differences can be the same size as ordinary seed variance. If a pause
variant appears to buy only about `0.005-0.01` BPB, one run cannot distinguish a
real effect from sampled noise.

Plan for:

```text
single seed:
  purpose = quick reject / smoke / gross signal

three seeds:
  purpose = support a claim or compare close variants
  report = per-seed BPB, mean, std, wall-clock, visible tokens seen
```

If compute only permits one seed, label the result as provisional. Do not make a
strong architecture claim from a single close win or close loss.

## Learning-Curve Shape

The 600s endpoint is the leaderboard-relevant number, but it is not the whole
diagnosis. Also inspect the learning curve near the wall-clock cutoff.

If a pause variant loses at 600s but its validation BPB is still dropping
quickly while the normal baseline has flattened, the interpretation is different:

```text
leaderboard result:
  pause lost under the current 600s constraint

diagnostic result:
  pause may be undertrained, too slow per useful update, or in need of different
  schedule/hyperparameters
```

For serious comparisons, log enough intermediate validation points to estimate
the late-run slope. Report whether the final window is still improving, flat, or
degrading. This does not excuse a worse 600s score, but it helps decide whether
to abandon the idea, make it smaller/faster, tune the schedule, or move it to a
non-record longer-run experiment.

## Why It Should Be Rule-Clean

The proposal should be legal in spirit if implemented as a pure wrapper:

- No validation access during training.
- No hidden side information.
- No tokenizer-level pause token.
- No corpus rewrite.
- No pause target.
- No emitted pause token.
- No change to BPB byte accounting.
- Test-time training, if used later, must remain score-first as usual.

The pause state can only attend backward under the normal causal mask:

```text
tau_i may see:     x0, tau0, ..., x_i
tau_i may not see: x_{i+1}, tau_{i+1}, ...
```

## Main Risks

The idea may simply be too compute-expensive per visible token. If a full-context
pause model sees too few visible tokens in 600 seconds, the BPB will likely lose
even if the architecture is interesting.

A half-context proxy may help debug throughput, but it changes the task. Treat
it as a diagnostic, not as the clean competition-relevant result.

Position encoding is another risk. The simplest version uses consecutive
internal positions:

```text
x0 at 0, tau0 at 1, x1 at 2, tau1 at 3, ...
```

That doubles visible-token spacing in RoPE space. If the model underperforms, it
may be because of this position geometry rather than because pause computation
is useless.

So the first real test should include two pause RoPE variants:

```text
interleaved RoPE:
  x_i   at position 2i
  tau_i at position 2i + 1

shared RoPE:
  x_i   at position i
  tau_i at position i
```

The shared-RoPE variant isolates "does the pause computation help?" from "did
doubling the visible-token RoPE stride break a tuned recipe?" The causal mask
must still follow internal sequence order, so `x_i` cannot attend to `tau_i`
even though they share a RoPE position, while `tau_i` can attend to `x_i`.

The SOTA stack also has many special paths: varlen attention, fused CE,
quantization, compression, and score-first TTT. A pause wrapper must update all
of them consistently, so the first proof should happen in the simpler starter
scripts.

## Identity-At-Init Question

One piece of feedback was that the pause wrapper should be a no-op at
initialization, so the modified model computes exactly the same function as the
normal baseline before learning decides to use the new mechanism. This is a
common adapter/residual-module trick:

```text
output = baseline_output + gate * pause_delta
gate init = 0
```

or:

```text
output = baseline_output + zero_init_pause_head(pause_state)
```

The reason is experimental hygiene. If the pause model starts from a very
different function, then an early loss or training-instability result confounds
two questions:

```text
did pause computation help?
did the architectural perturbation disrupt the tuned baseline recipe?
```

For our current pure pause replacement, bit-exact identity is not automatic. We
project only from `tau_i`, not from the visible-token hidden state, so the model
cannot reduce to the original baseline merely by setting `think_emb` to zero.
Also, in the fully interleaved architecture, later visible tokens can attend to
earlier pause tokens, so even the visible hidden states are not necessarily the
same as the baseline.

An identity-at-init variant would need to be a sidecar/gated design:

```text
1. preserve a baseline visible-token path
2. prevent visible-token states from depending on pause tokens, or compute the
   baseline path separately
3. add pause-derived logits or hidden-state deltas through a gate/head initialized
   to zero
```

That would be a valuable ablation because it isolates the mechanism more
cleanly. It is not the same as the pure pause-replacement architecture, and it
adds its own risks: a zero gate can delay learning in the pause branch, while a
separate pause head needs quantization/Hessian wiring in record stacks.

If that ablation adds any projection layers in the PyTorch path, use the
project's `CastedLinear`, not plain `nn.Linear`. The training scripts keep
linear weights in fp32 but run bf16 inference/autocast paths; `CastedLinear`
casts weights at matmul time. A plain `nn.Linear` can work in fp32 tests and
then fail during bf16 GPTQ/Hessian or inference collection.

## Porting Hazards

Score-first TTT should compose conceptually: tokens are still scored before any
SGD update, but the scored logits now come from pause-position hidden states.
The important detail is chunking. TTT chunks must start and end on visible-token
boundaries, so a visible token and its following pause slot are never split
across different adaptation chunks.

Varlen and fused attention need special care. After interleaving, document
segments are no longer just the original visible-token runs; each visible
document segment has an internal length of `2 * visible_len`. BOS/document
boundary masks, `cu_seqlens`, packed sequence metadata, and any custom fused
attention assumptions need to be audited in internal coordinates.

GPTQ should be mostly trivial for the pause embedding itself: `think_emb` is a
single vector and can be kept as fp16 passthrough. But avoid adding separate
pause-only heads or modules unless the quantization and Hessian-collection code
is updated too. Many record scripts filter parameters by names like `mlp` or
`attn`; a new unclassified parameter can be silently skipped or trigger a
`KeyError` in aggregation.

Any new PyTorch projection module should be `CastedLinear`. Do not use bare
`nn.Linear` for pause heads, gates with learned projections, or sidecar adapters
unless the dtype path is audited under bf16.

Eval dispatch needs a dedicated test. Training-time loss and eval-time scoring
must use the same visible-aligned logits for every scored position. A common
failure mode is `forward()` or an eval wrapper returning an auxiliary/dual loss
while `forward_logits()` scores a different tensor, which can inflate BPB without
obvious crashes. The starter PyTorch path has a regression test:

```text
tests/test_pause_forward_dispatch.py
```

It checks `model.eval(); model.forward_logits(input_ids)` against a manual
prefix-by-prefix loop over scored positions for normal, interleaved-pause, and
shared-RoPE-pause modes, and verifies `forward(input_ids, target_ids)` is just
CE over `forward_logits`.

Run this CPU smoke before any GPU run:

```bash
python3 -m unittest tests/test_pause_forward_dispatch.py
```

The smoke is intentionally small. It anchors the expected math on CPU: shape and
loss alignment, prefix-loop causality, tiny overfit, and quantized state-dict
roundtrip. If a later pod smoke fails in bf16, quantization, compilation, or
distributed dispatch, this gives a known-correct reference to compare against.

## Current Implementation State

The starter scripts now support an off-by-default first version:

```text
PAUSE_ENABLED=1
PAUSE_EVERY_N_TOKENS=1
PAUSE_ROPE_MODE=interleaved  # or shared
TRAIN_SEQ_LEN=<visible sequence length>
```

When enabled, they:

- Insert one learned `think_emb` after every visible embedding.
- Run the ordinary causal transformer over the interleaved sequence.
- Project logits only from pause hidden states.
- Support both interleaved and shared RoPE positions.
- Keep `model(input_ids, target_ids)` externally unchanged.
- Log visible and internal sequence/batch lengths.

## Open Questions At The Time

The questions we had before running anything:

- Is the wrapper causality/alignment argument sound?
- Is the shallower-pause-vs-shallower-normal comparison the right test?
- Are the wall-clock-matched controls complete enough?
- Do interleaved and shared RoPE cover the main position-encoding confound?
- Is there a simpler equivalent architecture that gets the same benefit?
- Is the idea likely to survive contact with TTT and the current SOTA stack?

The key uncertainty is not whether adding internal compute can help. It is
whether this particular internal compute slot gives a better BPB-per-wall-clock
tradeoff than simply using ordinary layers, width, recurrence, or TTT.
