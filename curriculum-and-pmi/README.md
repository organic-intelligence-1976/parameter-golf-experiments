# Sequence-length curriculum, and a narrow PMI-initialised embedding

Two smaller experiments, run on one harness, [`train_gpt_v1.py`](train_gpt_v1.py). All results are one
seed, scored after quantization on the full validation split in non-overlapping 2048-token windows
(the `quantized_smallval` line at the end of each log; "smallval" in that name refers to a small
evaluation batch, not to a sample). This is not the challenge's sliding-window score; for the one
model in this repository scored both ways, the sliding-window score is 0.02 BPB lower.

## Sequence-length curriculum

Train on short sequences for the first five minutes and on full-length sequences for the last five,
against ten minutes at full length. The weights are the same in both phases; depth recurrence is off
in the short phase and on throughout the long phase, where the flat run switches it on halfway.
1024-token vocabulary, 16,384-token batches.

| Run | BPB | Log |
|---|---|---|
| Flat, length 2048 throughout | 1.3127 | [`logs/X_flat_2048.txt`](logs/X_flat_2048.txt) |
| 256 then 2048 | 1.3510 | [`logs/Y256_curriculum__phase1.txt`](logs/Y256_curriculum__phase1.txt) |
| 512 then 2048 | 1.3484 | [`logs/Y512_curriculum__phase1.txt`](logs/Y512_curriculum__phase1.txt) |
| Second round: flat | 1.3341 | [`logs/X_flat_a100.txt`](logs/X_flat_a100.txt) |
| Second round: 256 then 2048 | 1.3678 | [`logs/Y256_fixed_phase1.txt`](logs/Y256_fixed_phase1.txt) |
| Second round: 512 then 2048 | 1.3643 | [`logs/Y512_fixed_phase1.txt`](logs/Y512_fixed_phase1.txt) |

In the first round the short-sequence phase got through far fewer steps than in the second; our run
notes put this down to recompilation when the evaluation length differed from the training length. The second round fixed that and ran on 8×A100 where the first ran
on 8×H100 (the phase-0 logs include the GPU listing). The curriculum was 0.03 to 0.04 BPB worse both
times. The configurations are in [`configs/`](configs/).

## Narrow PMI-initialised embedding

Initialise a narrow token embedding from the leading eigenvectors of the symmetrised bigram PMI
matrix. [`pmi_decomposition.py`](pmi_decomposition.py) reports how much of that matrix a rank-d
factorisation keeps (its output for the 1024-token vocabulary is in
[`results/pmi_sp1024_bigram.txt`](results/pmi_sp1024_bigram.txt)), and
[`extract_pmi_factors.py`](extract_pmi_factors.py) writes the factors used as the initial embedding.

| Run (8192-token vocabulary, ten minutes) | BPB | Artifact | Log |
|---|---|---|---|
| The base recipe, re-run on this harness | 1.1512 | 16,055,601 bytes | [`logs/Z_repro_pr1394.txt`](logs/Z_repro_pr1394.txt) |
| The same with a 64-wide PMI-initialised embedding | 1.2429 | 13,976,635 bytes | [`logs/Z_modA_candidate.txt`](logs/Z_modA_candidate.txt) |

The second run was 0.09 BPB worse with an artifact about 2 MB smaller. It changed two things at once,
the width of the embedding (512 to 64) and its initialisation, and no 64-wide run with random
initialisation was made, so the cost cannot be split between the two.

The base recipe is Kevin Clark's record `2026-04-05_SP8192_GPTQ-Embeddings_SDClip_Loop45x2`, whose
leaderboard score is 1.0856 (sliding-window, 8×H100, about 4,990 steps). Our re-run reached 1,805
steps, was scored without the sliding window, and by our run notes ran on 8×A100; it ended at 1.1512
and slightly over the 16 MB cap. We did not isolate how much of the gap each of those accounts for.

## Notes on the files

- `train_gpt_v1.py` changes more than the two experiments need; its header lists the changes. Some
  options were wired in and never compared on and off.
- The scripts and configurations were written for the original working tree. The PMI scripts look for
  the data folder one level above their own. The configurations were read by a launcher that is not
  included; it overrode some values (the logged flat run used `iterations: 50000`, not the 5000 in
  its configuration), and between phases it converted phase 0's saved weights into the file phase 1
  loads. The comment in `X_flat_2048.yaml` that its batch size matches the leaderboard's is wrong:
  leaderboard recipes use 786,432 tokens per step.
- The PMI factor file used by the second run above is not included;
  `extract_pmi_factors.py --variant sp8192 --d-star 64 --output <file>` regenerates it from the data.
- `results/*.phase.json` are the resource records each run wrote (steps, tokens seen, memory).
