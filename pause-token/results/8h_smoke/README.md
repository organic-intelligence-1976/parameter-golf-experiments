# RunPod 8xH100 Pause Smoke, 2026-04-30 UTC

Purpose: verify that the no-recurrence 4096-vocab record base can run the internal pause-token wrapper on a real 8xH100 pod, including distributed training, small validation, GPTQ Hessian collection, quantization, deserialize, and roundtrip eval.

Provider/config:

- Provider: RunPod on-demand pod
- GPU: 8x NVIDIA H100 80GB HBM3
- Image: `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04`
- Runtime adjustment: upgraded pod torch to `2.8.0+cu128`; installed `flash_attn_3` from the `cu128_torch280` wheel index
- Dataset: `kevclark/parameter-golf`, `sp4096`, 4 train shards plus validation shard

Important setup finding:

- The first 9-layer smoke used default `VE_LAYERS=9,10` and DDP failed on the second train step because those layer indices are outside `NUM_LAYERS=9`, leaving value-embedding parameters unused.
- The code now fails fast when `VE_LAYERS` contains indices outside `NUM_LAYERS`.
- The successful smoke used `VE_LAYERS=7,8`.

Successful smoke command shape:

```text
NUM_LAYERS=9
XSA_LAST_N=9
VE_LAYERS=7,8
PAUSE_ENABLED=1
PAUSE_ROPE_MODE=shared
ITERATIONS=2
VAL_MAX_TOKENS=32768
VAL_BATCH_TOKENS=131072
SLIDING_WINDOW_ENABLED=0
GPTQ_ENABLED=1
GPTQ_CALIBRATION_BATCHES=1
```

Key results:

```text
model_params: 28,629,579
visible_seq_len: 2048
internal_seq_len: 4096
init small-val BPB: 3.6104
step 1 train_loss: 8.3348
step 1 small-val BPB: 3.7392
step 2 train_loss: 8.8506
step 2 small-val BPB: 11.9207
peak memory allocated: 41,380 MiB
visible_tokens_processed: 1,572,864
pre-quant post-EMA BPB: 3.55755509
GPTQ Hessians: 54 collected, 0 fallback
int6+brotli model bytes: 4,286,190
total submission bytes: 4,358,195
final int6 roundtrip BPB: 3.56367278
```

Interpretation:

This was a mechanical smoke, not a quality run. The very short two-step training trajectory is unstable and the mid-run BPB spike is not meaningful. The useful signal is that 8-GPU launch, dependency setup, data download, pause/shared forward and backward, small validation, GPTQ Hessian collection, quantization, deserialization, and final eval all ran to completion.
