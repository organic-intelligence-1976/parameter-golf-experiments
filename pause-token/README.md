# Internal pause tokens

Pause tokens were introduced by Goyal et al. (2023), *Think before you speak: Training Language
Models With Pause Tokens*, who insert learned pause tokens into the input. Here a learned pause vector
is inserted inside the model after every visible token (or every Nth), and the next token is
predicted from the pause position (with sparse pauses, only at the positions that are followed by a
pause). Nothing changes outside the forward pass: same tokenizer, same targets, same scoring.

Result in one line: no pause variant beat the no-pause control at the end of any run under the
wall-clock cap. The numbers are in the root [README](../README.md#internal-pause-tokens) and in
[`results/`](results/). Every result run is one seed, scored on a 131,072-token validation sample
(the two-step `8h_smoke` check used 32,768).

## Files

| Path | What it is |
|---|---|
| [`PAUSE_TOKEN_TRANSFORMER_EXPLAINER.md`](PAUSE_TOKEN_TRANSFORMER_EXPLAINER.md) | The idea, the planned test and the risks, written before any run |
| [`train_gpt.py`](train_gpt.py) | The pause wrapper on the challenge's baseline script |
| [`record_base/train_gpt.py`](record_base/train_gpt.py) | The pause wrapper on a stronger base, a record script by Kevin Clark; used for the 600-second runs |
| [`tests/`](tests/) | Unit tests of the forward pass with and without pauses |
| [`results/`](results/) | One folder per batch of runs: a README and, where one was written, a summary file |

## Reading the documents

The explainer and the result READMEs were written in the original working tree. They are kept as
written apart from small edits: cloud machine identifiers and a few working-process remarks were
removed. Where they name paths:

- `records/track_10min_16mb/2026-04-01_Vocab4096_MLPMult4_WD085/train_gpt.py` is
  [`record_base/train_gpt.py`](record_base/train_gpt.py) here. It was moved so that it does not sit at
  the path of the record it was modified from. Other paths under `records/` name folders of the
  challenge repository.
- The raw run logs and the model files they list are not included.
- "Repo commit" values refer to the working repository, which is not published.

## Running the tests

From this folder, with PyTorch, NumPy and sentencepiece installed:

```bash
python -m unittest discover -s tests
```
