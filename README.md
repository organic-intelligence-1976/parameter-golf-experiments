# parameter-golf-experiments

A few approaches tried in April 2026 for OpenAI's
[Parameter Golf challenge](https://github.com/openai/parameter-golf): train the best language model
that fits in a 16 MB artifact and trains in under 10 minutes on 8×H100, scored by validation bits per
byte (BPB, lower is better).

None of this was a record entry; one approach was submitted to the challenge's non-record track (see
below). These are exploratory runs with one seed each, and none of the differences below was tested
for significance. The pause-token runs were scored on a 131,072-token validation sample. The Coconut,
curriculum and PMI runs were scored on the full validation split in non-overlapping 2048-token
windows, which is not the challenge's sliding-window score. The linear combiner's base was scored
both ways: 1.267 is its sliding-window score, and its non-overlapping score is 0.02 BPB higher.
The repository keeps the code and what each run recorded, including the negative results.

| Approach | Folder | What the runs recorded |
|---|---|---|
| Internal pause tokens | [`pause-token/`](pause-token/) | No pause variant beat the no-pause control at the end of any run under the wall-clock cap |
| A Coconut-style latent "thinking" step, trained end to end | [`coconut-thinking/`](coconut-thinking/) | 1.658 BPB, far behind the base recipe; not a fair test of the idea |
| A small linear combiner fitted on a frozen base model | [`linear-combiner/`](linear-combiner/) | Equal to its base on the standard score; its own last-position measure gave inconsistent numbers, so no gain is shown |
| Sequence-length curriculum, and a narrow PMI-initialised embedding | [`curriculum-and-pmi/`](curriculum-and-pmi/) | Both worse than the plain recipe |

The first three are ways of giving a small model extra computation before it predicts.

## Internal pause tokens

Pause tokens were introduced by Goyal et al. (2023), *Think before you speak: Training Language
Models With Pause Tokens*, who insert learned pause tokens into the input. Here a learned pause vector
is inserted inside the model after every visible token (or after every Nth), and the next token is
predicted from the pause position (with sparse pauses, only at the positions that are followed by a
pause). The tokenizer, the targets and the scoring are unchanged; the pauses exist only inside the
forward pass.

- **Dense pauses, 8×H100, 600 s** (9-layer base, 4096-token vocabulary): the no-pause control ended
  at 1.1381 BPB and the pause model at 1.1565, which is 0.018 worse. The pause model processed
  visible tokens about 2.1 times more slowly. Its checkpoints at steps 2000 and 3000 were lower than
  the control's at the same steps, but the learning-rate schedule follows wall-clock time, so by
  step 3000 the pause run was near the end of its schedule and the control was not; that comparison
  does not show an advantage per step.
  [`pause-token/results/9l_pair/`](pause-token/results/9l_pair/README.md)
- **Sparse pauses, 8×H100, 600 s**: a pause every 2 tokens ended at 1.1594, every 4 tokens at 1.1556,
  and an 8-layer model with a pause every 4 tokens at 1.1651. These are compared with the 1.1381
  control of the earlier pair run; this batch had no control of its own.
  [`pause-token/results/sparse_night/`](pause-token/results/sparse_night/README.md)
- **Density sweep, 4×H100, 600 s, visible window 1024**: the control ended at 1.1599. The best pause
  variant, one pause every 32 tokens, ended at 1.1613; a gap of 0.0014 with one seed is a tie. With
  interleaved positions the score got steadily worse as pauses got denser, to 1.1859 for a pause
  after every token.
  [`pause-token/results/small_window/`](pause-token/results/small_window/README.md)

The recorded conclusion: in this form, pause tokens do not pay for their compute under a 10-minute
cap.

## Coconut-style latent step, trained end to end

Following Coconut (Hao et al., 2024), the model's final hidden state is fed back in as the input
embedding of one extra position, the stack is run again, and a small cross-attention module blends
that "thought" into the prediction at the last position. The module starts as an exact no-op.

One 8×H100 run reached 1.658 BPB ([`train.log`](coconut-thinking/train.log)). Our re-run of the base
recipe without the mechanism reached 1.151, but on different hardware, so the two are not a matched
pair. The artifact was 16.41 MB, over the cap, and the run was never submitted. The thinking step
changes the prediction at only the last position of each sequence, and the training loss gave that
one position about as much weight as all the others together. Each training step also ran the stack
twice, so the run got about half the usual number of steps. So the score mostly reflects the base
model, trained under a distorted loss for half as many steps. This was not a fair test of the idea; see
[`coconut-thinking/`](coconut-thinking/README.md).

## Linear combiner on a frozen base

Train a base model normally and freeze it. Then fit a 262,657-parameter linear map that combines the
base's last hidden state `h` with the hidden state `T1` from one extra latent step:
`h' = (1 + α)·h + M·T1 + β`, starting as an exact no-op. The map is fitted in under a second on cached
features (AdamW on a cross-entropy loss, 80 steps).

- On the challenge's standard score the entry equals its base model, 1.267 BPB: the combiner is not
  applied there, because applying it at every scored position was too expensive.
- A separate measure scores only the last position of each 2048-token chunk. In the logged run
  ([`train.log`](linear-combiner/train.log)) the fitted combiner scored 2.1397 BPB and the no-op
  combiner 2.1443, but the plain base path scored 1.2734 on the same positions. A no-op combiner
  should reproduce the base path exactly, and 1.27 is in line with the standard score, so the
  combiner path's numbers are the doubtful ones. The 0.005 difference between two of them is not
  evidence of a gain.

This was submitted to the challenge's non-record track in a pull request, which closed unmerged in
July 2026 when we deleted the fork it came from. The write-up submitted with it described the result more
favourably than the log supports; [`linear-combiner/`](linear-combiner/README.md) replaces it.

## Sequence-length curriculum, and a PMI-initialised embedding

Two smaller experiments on the same harness ([`curriculum-and-pmi/`](curriculum-and-pmi/README.md)):

- **Curriculum.** Training on short sequences for the first five minutes and full-length sequences
  for the last five was worse than training at full length throughout: 1.351 (256 then 2048) and
  1.348 (512 then 2048) against 1.313 on 8×H100, and 1.368 and 1.364 against 1.334 in a second round
  on 8×A100. These runs used a 1024-token vocabulary and small batches.
- **Narrow PMI-initialised embedding.** A 64-wide token embedding initialised from a low-rank
  factorisation of bigram PMI statistics made the artifact about 2 MB smaller and scored 1.243,
  against 1.151 for the same recipe with its usual 512-wide embedding. No 64-wide run with random
  initialisation was made, so the cost cannot be split between the narrower embedding and the
  initialisation.

## Others' use of these methods in the challenge

As of 2026-12-09, from a search of the challenge repository's pull requests and records, reading
titles and descriptions only. Code inside other entries was not read, and nothing outside that
repository was searched, so this is a statement about what that search found and no more.

- **Pause tokens.** The closest use we found is
  [#1589](https://github.com/openai/parameter-golf/pull/1589), which lists pause tokens among 30
  experiments: 4 learned dummy tokens every 64 positions, reported ahead of its baseline at matched
  steps. [#352](https://github.com/openai/parameter-golf/pull/352) overwrites the first positions of
  each sequence with 64 learnable "memory tokens", a more distant relative. We found no other entry
  that puts a pause after every token and predicts only from the pause positions.
- **A latent step fed back as a new input position.** We found no other entry that does this. The
  nearest widely used relative is depth recurrence (looping a block of layers), which many
  leaderboard records use.
- **A read-out fitted on a frozen, trained base.** We found no other entry that fits a map combining
  the base's hidden state with a latent-step state. The closest relatives we found: SLOT, used in
  many entries (for example [#1176](https://github.com/openai/parameter-golf/pull/1176), which cites
  Hu et al., 2025), freezes the trained model and optimises a small additive vector on the last hidden
  layer at evaluation time. [#1676](https://github.com/openai/parameter-golf/pull/1676) combines the
  hidden states of one block from three recurrence passes through a small learned correction that
  starts as a no-op and is trained with the model, and
  [#1704](https://github.com/openai/parameter-golf/pull/1704) adapts only a read-out correction at
  evaluation time.

## Where the code and data come from

Every training script here is a modified copy of a script from the challenge repository, which is
MIT-licensed. Each file's header names its source and says what was changed.

| File | Modified from |
|---|---|
| `pause-token/train_gpt.py` | the challenge's baseline `train_gpt.py` |
| `pause-token/record_base/train_gpt.py` | Kevin Clark's record `2026-04-01_Vocab4096_MLPMult4_WD085` |
| `curriculum-and-pmi/train_gpt_v1.py` | Kevin Clark's record `2026-04-05_SP8192_GPTQ-Embeddings_SDClip_Loop45x2` (`train_gpt_human.py`, pull request #1394) |
| `coconut-thinking/train_gpt.py`, `linear-combiner/train_gpt.py` | `train_gpt_v1.py` above |

`train_gpt_v1.py` and the two scripts built on it also take two options from other entries in the
challenge: a default `QK_GAIN_INIT` of 5.0, and an optional parallel residual in the style of GPT-J
(Wang & Komatsuzaki, 2021), which is off in every run here. The README of aryanbhosale's leaderboard
entry (#1334), which uses both, credits the first to bigbag (#1217) and the second to msisovic
(#1204) and MatoTeziTanka (#1289); dexhunter's entry (#1413) also uses the first, and Robby
Sneiderman's (#1412) the second.

The text is the challenge's FineWeb data. The 1024-token tokenizer and shards are the challenge's own
default download; the 4096- and 8192-token ones were Kevin Clark's export (`kevclark/parameter-golf`
on Hugging Face). The model files, the raw logs of the pause-token runs, the datasets and the
tokenizers are not included here.

Comments in the scripts use labels from the working notes: "Mod A" is the PMI-initialised embedding,
"Graft G1" and "Graft G3" are the two options above, and "H10" is the latent thinking step.

## License

MIT. [`LICENSE`](LICENSE) is the challenge repository's license text, unchanged, as its terms require
for the modified files; [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) is its notice for the code
it adapted from modded-nanogpt. The changes and notes in this repository are offered under the same
terms.
