# Coconut-style latent thinking step, trained end to end

Following Coconut (Hao et al., 2024, *Training Large Language Models to Reason in a Continuous Latent
Space*): before predicting, feed the model's final hidden state back in as the input embedding of one
extra position, run the stack again, and blend the resulting "thought" into the prediction.

1. Run the transformer on the sequence and take the final hidden state `h` at the last position.
2. Feed `RMSNorm(h)` in as the input embedding of one more position, re-run the stack over the
   extended sequence, and take the new last-position output `T1`. The extended sequence is one
   position longer than the training length, so the rotary position encoding takes its
   longer-sequence branch for that pass.
3. A single-head cross-attention module (`ThoughtAggregator` in [`train_gpt.py`](train_gpt.py))
   computes a correction from `h` and `T1`, and the prediction uses `h' = h + correction`. Its output
   projection starts at zero, so the module starts as an exact no-op.

Only the last position of each sequence is changed. With `NUM_THOUGHTS=0` the mechanism is off and the
script behaves as [`../curriculum-and-pmi/train_gpt_v1.py`](../curriculum-and-pmi/train_gpt_v1.py).

## The one logged run

[`train.log`](train.log): 8×H100, an 8192-token vocabulary, 11 layers with depth recurrence switched
on halfway through, one thinking step, seed 1337.

| | |
|---|---|
| Training | 2,290 steps in 588 s |
| Artifact | 16,408,963 bytes, which is over the 16 MB cap |
| Score after quantization | 1.6583 BPB |

The score is on the full validation split in non-overlapping 2048-token windows, not the challenge's
sliding-window score. The log's "± 0.0031" is a per-process batch standard error, which the code
itself calls an underestimate. The log holds two overlapping copies of the same run's output, so
most training and evaluation lines appear twice. [`thinking_full_v2.phase.json`](thinking_full_v2.phase.json) is the resource
record the run wrote.

## Reading the result

This was not a fair test of the idea, and the run was never submitted.

- **No matched control.** Our re-run of the same recipe without the mechanism reached 1.151 BPB
  ([`../curriculum-and-pmi/`](../curriculum-and-pmi/README.md)), but by our run notes that was on
  8×A100, not 8×H100, and it trained on 40 data shards where this run had 4. No run with the
  mechanism off was made under the same conditions.
- **Half the steps.** Each training step runs the stack twice, once more for the thought. The run
  got 2,290 steps, where the record recipe gets about 4,990 on 8×H100.
- **The training loss was distorted.** With the mechanism on, the loss is the usual cross-entropy
  averaged over all positions plus the cross-entropy of the thinking prediction at the last position
  of each sequence, with equal weight. That gives the last position of each 2048-token sequence about
  as much weight as all the other positions together, so the base model itself was trained on a
  different objective.
- **The mechanism touches one position in 2,048 at evaluation.** Each evaluation window is scored at
  every position, and only its last position uses the thinking step. The score is therefore almost
  entirely the base model's. The loss, the halved step count and the smaller data all count against
  it, and they were not separated.

Things that would make a fairer test, none of them tried: applying the step at every position,
fine-tuning it on top of an already trained base, and a control on the same hardware.

`train_gpt.py` is a modified copy of `train_gpt_v1.py`; its header names the upstream source.
