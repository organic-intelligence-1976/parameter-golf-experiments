# RunPod 4xH100 Pause Proxy

Date: 2026-04-30

This was the first distributed pause-token experiment attempt after the repo-level
CUDA smoke passed. True 8xH100 and 8xA100 RunPod capacity was unavailable, so
this is a 4xH100 proxy, not a leaderboard-quality comparison.

Common setup:

```text
hardware: 4x NVIDIA H100 80GB HBM3
image: runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
world_size: 4
train shards: 4 sp1024 shards
NUM_LAYERS: 9
MODEL_DIM: 512
TRAIN_BATCH_TOKENS: 524288
TRAIN_SEQ_LEN: 1024
VAL_MAX_TOKENS: 131072
VAL_LOSS_EVERY: 0
MAX_WALLCLOCK_SECONDS: 180
seed: 1337
```

Results:

| run | steps | step avg | visible tokens | approx 8B fraction | BPB | SE | artifact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9L normal | 1866 | 96.5 ms | 978,321,408 | 12.23% | 1.3112 | 0.02758 | 15,451,932 B |
| 9L pause, interleaved RoPE | 868 | 207.5 ms | 455,081,984 | 5.69% | 1.4798 | 0.02068 | 13,204,571 B |
| 9L pause, shared RoPE | 819 | 220.0 ms | 429,391,872 | 5.37% | 1.5169 | 0.02006 | 12,949,911 B |

Interpretation:

- Both pause variants were mechanically valid under DDP, quantized roundtrip,
  and small-val eval.
- The pause variants were roughly `2.1-2.3x` slower per step than the normal
  9-layer control in this proxy.
- Both pause variants were worse than the normal control on this short,
  single-seed, 4xH100, small-val comparison.
- Interleaved RoPE was slightly faster and better than shared RoPE here, but
  both are far behind the normal control.

This result should not be treated as the final answer for the idea. It used
4xH100 instead of 8xH100, only 180s per variant, a 4-shard training subset, and
small-val eval. But it is strong enough to make a full 8xH100 600s pause triad a
low priority unless we first change the pause design or find a much cheaper
variant.
