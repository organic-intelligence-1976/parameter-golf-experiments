# 9L 8xH100 Pair: Normal vs Pause Shared

Run date: 2026-04-30 UTC
Repo commit: `7caccb0`

This is the first full 600s wall-clock pair run on an 8xH100 RunPod pod for the no-recurrence 9-layer record-base port. The comparison keeps the hardware, seed, data cache, validation limit, GPTQ settings, and wall-clock cap fixed, then toggles only the internal pause wrapper.

## Shared Setup

- Hardware: 8x NVIDIA H100 80GB HBM3
- Provider: RunPod on-demand
- Dataset repo: `kevclark/parameter-golf`
- Dataset variant: `sp4096`
- Downloaded train shards: 4
- Validation: `VAL_MAX_TOKENS=131072`
- Seed: `1337`
- Layers: 9
- Width: 512
- `VE_LAYERS=7,8`
- `XSA_LAST_N=9`
- `MAX_WALLCLOCK_SECONDS=600`
- `GPTQ_ENABLED=1`
- `GPTQ_CALIBRATION_BATCHES=8`
- `GPTQ_RESERVE_SECONDS=10`

Each train shard is nominally 100M tokens, so the local pod cache contained about 400M train tokens. The `visible_tokens_processed` numbers below are token-equivalent throughput under repeated sampling from those four shards, not unique full-dataset coverage. As rough scale: 5.52B visible tokens is 55.2 percent of a 10B-token export, or 69.0 percent of an 8B-token default download.

## Results

| variant | pause | internal T | params | stop step | train ms | visible tokens | tok/s | peak mem | pre-quant BPB | final int6 BPB | submission bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pair_9l_normal_600s` | off | 2048 | 28,629,067 | 7020 | 589,966 | 5,520,752,640 | 9.36M | 21,247 MiB | 1.12116013 | 1.13814696 | 13,327,575 |
| `pair_9l_pause_shared_600s` | shared RoPE | 4096 | 28,629,579 | 3325 | 590,011 | 2,614,886,400 | 4.43M | 41,379 MiB | 1.14613097 | 1.15651318 | 13,644,382 |

## Checkpoints

| step | normal BPB | pause/shared BPB |
| ---: | ---: | ---: |
| 0 | 3.6210 | 3.6299 |
| 1000 | 1.2678 | 1.2783 |
| 2000 | 1.2216 | 1.2090 |
| 3000 | 1.2003 | 1.1589 |
| final in-cap checkpoint | 1.1232 at step 7020 | 1.1459 at step 3325 |

## Immediate Read

This full-visible-context pause variant paid almost exactly a 2.1x wall-clock tax per visible token: 3325 pause steps versus 7020 normal steps in the same effective cap, with 4.43M versus 9.36M visible tokens/sec.

The pause/shared model was not competitive in this first 600s run. It ended 0.01837 BPB worse than the 9L normal control after int6 roundtrip, and 0.02497 BPB worse before quantization. The result does not yet disprove the mechanism because this was one seed, small-val only, and a full-context 4096-internal-token variant, but it strongly says that the current implementation/configuration does not buy back its compute cost.

One useful nuance: at the same visible step count, the pause model had a better checkpoint by step 3000 than the normal model had at step 3000. That is not enough for the competition objective, because the leaderboard constrains wall-clock time, but it suggests a compute-matched or lower-cost pause schedule could still be worth testing.

## Artifacts

*The raw logs and model files listed below are not included in this public copy.*

- `normal/pair_9l_normal_600s_stdout.txt`: concise run log
- `normal/pair_9l_normal_600s.txt`: run log with code snapshot
- `normal/pair_9l_normal_600s.int6.ptz`: quantized artifact
- `pause_shared/pair_9l_pause_shared_600s_stdout.txt`: concise run log
- `pause_shared/pair_9l_pause_shared_600s.txt`: run log with code snapshot
- `pause_shared/pair_9l_pause_shared_600s.int6.ptz`: quantized artifact

