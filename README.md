# Leelo

## Preparing training data

The preparation script resolves the requested Hugging Face dataset revision to
an immutable commit SHA, shuffles the streamed dataset with a bounded buffer,
deduplicates sampled FENs, and writes encoded arrays in chunks. The manifest
records the commit, seed, shuffle-buffer size, label perspective, and output
checksums.

`--eval_perspective` selects the output label perspective; it defaults to
`side-to-move`, which converts White-relative evaluations. `auto` infers and
preserves the source perspective from its correlation with material.

```sh
uv run python prepare_data.py \
  --n 10000 \
  --min_depth 20 \
  --eval_perspective side-to-move \
  --seed 42 \
  --shuffle_buffer 50000 \
  --out data/baseline_10k
```

For an exactly repeatable preparation, pass the recorded
`dataset_revision` from `manifest.json` as `--revision`.
When changing perspective, regenerate the data and use a new training output
directory; checkpoints are tied to the data manifest.

## Strength evaluation

Stockfish can be installed locally under `tools/stockfish/`. This directory is
git-ignored. `play.py` looks there automatically, or accepts an explicit
`--stockfish` executable path.

```sh
uv run python play.py runs/d256_l8/last.pt \
  --elo 1500 --games 100 --seed 42 --openings data/openings.txt
```

## Training

For a small baseline, reserve 1,000 positions for validation:

```sh
uv run python train.py \
  --data data/baseline_10k \
  --out runs/baseline_10k_stm_d128_l4 \
  --d 128 --layers 4 --heads 4 \
  --batch 128 --steps 500 --warmup 50 \
  --n_val 1000 --eval_every 50 --ckpt_every 100 --seed 42
```

Validation logs include legal-move-masked policy loss and top-1 metrics.
`best.pt` tracks the minimum combined validation loss
(`policy_loss + value_w * value_loss`); `last.pt` and `final.pt` remain the
latest checkpoints.

## Local training dashboard

The UI is a React + TypeScript app. A local FastAPI service reads training logs
and checkpoints and runs model inference; nothing is uploaded.

Start the API from the project root:

```sh
uv run uvicorn dashboard_api:app --reload
```

In another terminal:

```sh
cd dashboard
npm run dev
```

Open the local URL printed by Vite. Runs under `runs/` are discovered
automatically. The dashboard plots validation policy/value losses and top-1
accuracy from each run's `log.csv`; select a checkpoint to evaluate a FEN or
move pieces on the board. The position score is the model's predicted value,
not a chess-engine search evaluation.

Build the frontend with `cd dashboard && npm run build`.
