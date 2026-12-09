# Small-Window Pause Sweep - 2026-04-30

This sweep used the current 9-layer record-base port on a 4xH100 RunPod proxy to compare pause densities at a smaller visible context window. The external visible sequence length was 1024 for every run; pause variants extended the internal sequence according to `pause_every_n_tokens`.

Common setup: sp4096, 9 layers, width 512, `TRAIN_BATCH_TOKENS=524288`, `VAL_MAX_TOKENS=131072`, 600s wall-clock cap, GPTQ int6 enabled, seed 1337, four train shards, no sliding-window eval.

Important implementation detail: sparse pause is not pure pause-only scoring at every token. It scores visible positions after a pause from the pause hidden state, and all other positions from the visible-token hidden state. Dense `p1` is the original pause-after-every-token form.

## Results

| Rank | Variant | Pause every | RoPE | Internal T | Steps | Visible tokens | Tok/s | Prequant BPB | Int6 BPB | Size MB |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | normal 9L |  |  | 1024 | 5694 | 2985295872 | 5059296 | 1.148540 | 1.159919 | 13.558 |
| 2 | pause p32_interleaved | 32 | interleaved | 1056 | 5426 | 2844786688 | 4821052 | 1.150275 | 1.161284 | 13.559 |
| 3 | pause p16_interleaved | 16 | interleaved | 1088 | 5283 | 2769813504 | 4693920 | 1.152718 | 1.163484 | 13.555 |
| 4 | pause p8_interleaved | 8 | interleaved | 1152 | 5091 | 2669150208 | 4523706 | 1.157312 | 1.167701 | 13.558 |
| 5 | pause p4_interleaved | 4 | interleaved | 1280 | 4586 | 2404384768 | 4074810 | 1.162377 | 1.171819 | 13.628 |
| 6 | pause p8_shared | 8 | shared | 1152 | 5002 | 2622488576 | 4444747 | 1.162147 | 1.172716 | 13.568 |
| 7 | pause p4_shared | 4 | shared | 1280 | 4496 | 2357198848 | 3994096 | 1.166170 | 1.175227 | 13.636 |
| 8 | pause p2_shared | 2 | shared | 1536 | 3828 | 2006974464 | 3400682 | 1.174879 | 1.182970 | 13.710 |
| 9 | pause p1_interleaved | 1 | interleaved | 2048 | 2897 | 1518862336 | 2573588 | 1.177870 | 1.185864 | 13.379 |
| 10 | pause p1_shared | 1 | shared | 2048 | 2846 | 1492123648 | 2528840 | 1.185355 | 1.193016 | 13.280 |

## Readout

- Among pause variants, `p32/interleaved` won on final int6 BPB: 1.161284. It also had the best pause prequant BPB: 1.150275.
- The no-pause 9L control still narrowly beat the best pause variant: 1.159919 int6 and 1.148540 prequant.
- Dense pause was not competitive in this smaller-window proxy. The sweep improved monotonically as pause density became sparser in the interleaved variants: p4 -> p8 -> p16 -> p32.
- Shared versus interleaved: interleaved beat shared at every density we tested in both modes (`p1`, `p4` and `p8`), so interleaved is the better default for sparse follow-ups in this code path.
- The result suggests that, at visible window 1024 and this batch setting, internal sequence overhead dominates. If pause helps, it is only worth testing in very sparse regimes or with a design that avoids extending attention length much.

## Next

The highest-ROI next experiment is not more dense-pause tuning. It is an 8xH100 confirmation with `normal 9L` versus `p32/interleaved`, using the same small-window config, plus a slightly larger small-val or repeated seed only if the gap remains around 0.001-0.002 BPB.
