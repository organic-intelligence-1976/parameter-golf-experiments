# Sparse Pause Night Runs

Run date: 2026-04-30 UTC
Repo commit: `72ecebc`

This batch tested whether cheaper internal pause schedules could recover enough wall-clock throughput to make the pause mechanism competition-relevant. It used the same record-base port and 8xH100 RunPod setup as the earlier 9L normal vs full-pause comparison, with the new `PAUSE_EVERY_N_TOKENS` implementation.

## Validation Before Runs

- Added sparse internal pause support for `PAUSE_EVERY_N_TOKENS > 1`.
- Local syntax check passed.
- Pod-side unit tests passed: 27 tests.
- Pod-side compiled CUDA forward passed for pause frequencies 1, 2, and 4 in both `shared` and `interleaved` RoPE modes.
- 8xH100 DDP smoke passed for `PAUSE_EVERY_N_TOKENS=2`, `PAUSE_ROPE_MODE=shared`.

## Shared Setup

- Hardware: 8x NVIDIA H100 80GB HBM3
- Provider: RunPod on-demand
- Dataset repo: `kevclark/parameter-golf`
- Dataset variant: `sp4096`
- Downloaded train shards: 4
- Validation: `VAL_MAX_TOKENS=131072`
- Seed: `1337`
- Width: 512
- `MAX_WALLCLOCK_SECONDS=600`
- `GPTQ_ENABLED=1`
- `GPTQ_CALIBRATION_BATCHES=8`
- `GPTQ_RESERVE_SECONDS=10`
- Sliding-window eval disabled; these are small-val screening results, not leaderboard eval.

The training cache again contained 4 nominal 100M-token shards. `visible_tokens_processed` is token-equivalent throughput under repeated sampling from that cache, not unique full-dataset coverage.

## Results

For context, the first two rows are from the previous 9L pair run on the same code family.

| variant | layers | pause every | internal T | params | stop step | visible tokens | tok/s | peak mem | pre-quant BPB | final int6 BPB | submission bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9L normal reference | 9 | off | 2048 | 28,629,067 | 7020 | 5,520,752,640 | 9.36M | 21,247 MiB | 1.12116013 | 1.13814696 | 13,327,575 |
| 9L full pause/shared | 9 | 1 | 4096 | 28,629,579 | 3325 | 2,614,886,400 | 4.43M | 41,379 MiB | 1.14613097 | 1.15651318 | 13,644,382 |
| 9L sparse pause/shared p2 | 9 | 2 | 3072 | 28,629,579 | 4581 | 3,602,644,992 | 6.11M | 30,112 MiB | 1.14735468 | 1.15937790 | 13,646,332 |
| 9L sparse pause/shared p4 | 9 | 4 | 2560 | 28,629,579 | 5492 | 4,319,084,544 | 7.32M | 25,341 MiB | 1.14152065 | 1.15557982 | 13,492,310 |
| 8L sparse pause/shared p4 | 8 | 4 | 2560 | 25,743,939 | 6110 | 4,805,099,520 | 8.14M | 22,707 MiB | 1.14861545 | 1.16508094 | 12,161,081 |

## Read

Sparse pauses reduced the compute tax, but did not produce a wall-clock win. The best sparse run was 9L p4, which reached 78 percent of normal 9L throughput and slightly improved over full-pause p1, but still ended 0.01743 BPB worse than the 9L normal reference after int6 roundtrip.

The 8L p4 layer-replacement attempt also failed. It improved throughput to 87 percent of the 9L normal reference and produced a much smaller artifact, but lost too much modeling quality: final int6 BPB was 1.16508.

The strongest conclusion from this batch is negative: the current pause-as-extra-internal-token design appears to help per visible optimization step in some places, but not enough per wall-clock second. Further frequency sweeps such as p8 are unlikely to rescue the mechanism because p4 already approaches normal throughput while remaining far behind in BPB.

## Next Experiment Recommendation

Do not spend more 8xH100 time on simple pause-frequency sweeps.

The next worthwhile direction would be a design-level change, not another frequency:

- either an identity-at-init pause formulation that can truly reduce to the baseline at initialization,
- or a cheaper mechanism that gives the model an internal update without increasing attention sequence length, such as a gated per-token MLP/adapter recurrence.

The exact identity-at-init version is nontrivial for this wrapper because visible tokens can attend to earlier pause slots under the standard causal mask, so a zero pause embedding or a gated logit head is not bit-identical to the baseline. That should be designed carefully before another run.

## Artifacts

*The raw logs and model files listed below are not included in this public copy.*

- `p2_shared/`: 9L `PAUSE_EVERY_N_TOKENS=2`, shared RoPE
- `p4_shared/`: 9L `PAUSE_EVERY_N_TOKENS=4`, shared RoPE
- `pause8l_p4_shared/`: 8L `PAUSE_EVERY_N_TOKENS=4`, shared RoPE
- `smoke/`: 8xH100 DDP sparse-pause smoke output

