# Leelo

A small transformer that picks chess moves (policy) and predicts who is winning (value), without
search. README.md has the commands; TODO.md has the backlog.

## Working here

- Run Python through `uv run`. Run `uv run pytest` before committing.
- For dashboard changes, run `npm run build` and `npm run lint` in `dashboard/`. It has no tests.
- `encoding.py` is the only place boards and moves are encoded. Data prep, training and play must
  all use it. If prepared data changes meaning, bump `DATA_FORMAT` there and `"format"` in the
  notebook's data cell.
- `data/` and `runs/` are not in Git. Never delete or overwrite them without asking.

## Training

- Training uses bf16 on a GPU and 32-bit on a CPU. bf16 was about 60 times slower on a CPU
  without bf16 support.
- A run resumes from `last.pt` in its `--out` folder. Use a new folder when any setting changes:
  the learning rate schedule depends on `--steps`.
- Never run two trainings into the same folder. They overwrite each other's checkpoints.
- Start long runs in the background, then confirm that `step 100` appears in the log. A running
  process or exit code 0 from a pipeline does not prove that training happened.
- Compare runs by validation loss only if they share the same `manifest.json` and `--n_val`.
  Otherwise, play both with the same `play.py` command.

## Data preparation

- Keep `batch_size=1000` in `prepare_data.py`. The default ran out of memory at 19 GB; this peaks
  near 6 GB for 2M positions.
- Keep the `os._exit(0)` at the end. Without it, the script sometimes hangs after saving.
- Do not use `IterableDataset.shuffle` or a stateful `filter` to pick rows. They mix the rows of
  one position, so the best move is lost.

## Google Colab

- The machine is temporary. Only `/content/drive/MyDrive` survives a reset.
- Datasets are in `MyDrive/leelo/data`, checkpoints in `MyDrive/leelo/runs`. Train from the local
  copy in `/content/leelo/data`, and write `--out` to Drive.
- Drive can only be connected from a notebook cell. If it is missing, ask the user to run it.

## Results

All use d=256, 10 layers, 8 heads and the 2M dataset (seed 42, `--n_val 20000`).

| Run | Batch x steps | p_loss | v_loss | top1 | legal_top1 |
|---|---|---|---|---|---|
| `full_2m_best_t1_d256_l10_h8` | 128 x 3,000 | 3.959 | 0.616 | 11.3% | 17.2% |

That model has not played Stockfish. It rates a missing queen as bad, but missed a free queen and
a mate in one.
