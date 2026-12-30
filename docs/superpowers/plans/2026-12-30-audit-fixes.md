# Audit Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train on each position's best move with inputs that match play, reject outdated data, and fix the smaller audit findings.

**Architecture:** `prepare_data.py` picks the best row per position inside each dataset shard, then mixes shards with its own shuffle buffer. A `DATA_FORMAT` number in `encoding.py` is written to each manifest and checked by `train.py`, so old data cannot be used by accident. Everything else is a local fix in the file that owns the behaviour.

**Tech Stack:** Python 3.12+, PyTorch, `datasets` 5.2, `chess` 1.11, pytest, React 19 + TypeScript.

**Spec:** the audit of 2026-12-30, summarised here:

| # | Finding | Task |
|---|---|---|
| 1 | Random row kept per position; only 68% have the best move (sample of 1,023) | 2 |
| 2 | Outdated data is accepted, or crashes at the first validation | 2, 3 |
| 3 | En passant flag set in play when no capture is legal; never so in training data | 1 |
| 4 | Resuming after a crash leaves duplicate steps in `log.csv` | 4 |
| 5 | Dashboard shows a late reply beside a different position | 5 |
| 6 | Openings are not played from both sides | 6 |
| 7 | `--compile` is unused | 4 |
| 8 | `python-chess` is an empty wrapper around `chess` | 1 |
| 9 | README says data is written in chunks | 2 |

## Global Constraints

- Python `>=3.12`. No new runtime or dev dependencies; `chess` replaces `python-chess`.
- Value labels stay side-to-move relative. `log.csv` keeps its seven columns and no header.
- Existing checkpoints must still load with `load_model`.
- **Do not use `IterableDataset.filter` with state, or `IterableDataset.shuffle`, to pick rows.** In `datasets` 5.2.0 `shuffle` mixes shards before its buffer. Tested here: a per-row filter then shuffle stalled, and a batched one returned wrong rows (80,186 for 80,000 positions).
- Do not delete anything in `data/` or `runs/`. Do not start the 2M rebuild or a full training run; those are the user's (see "After merging").
- Run tests with `uv run pytest`. All 14 existing tests pass at the start.

## Review Focus

- Data prepared before this change (`data/full_2m`, and the Google Drive copy) looks valid: training and the notebook must reject it, not reuse it. Tasks 2, 3.
- A killed run can leave a half-written last log line: resuming must drop it, not glue the next row onto it. Task 4.
- A position whose best row is too shallow must be skipped, not replaced by a worse row. Task 2.
- Fewer positions than the shuffle buffer: all must still come out, once each. Task 2.
- A dashboard request that *fails* late must not show its error on the new position. Task 5 (manual check; the dashboard has no test runner).

---

### Task 1: En passant input matches the training data

**Files:**
- Modify: `encoding.py:23`, `pyproject.toml:10`, `uv.lock`
- Test: `tests/test_encoding.py`

**Interfaces:**
- Produces: `encode_board(board)`, same signature; the en passant bit is set only when an en passant capture is legal.

- [ ] **Step 1: Fix the existing test and add a failing one**

`test_en_passant_file_is_encoded` uses an impossible position. Change its FEN to `7k/8/8/8/3Pp3/8/8/K7 b - d3 0 1`. It still expects `flip` true and file d set. Then add:

```python
def test_en_passant_without_a_legal_capture_is_not_encoded():
    board = chess.Board()
    board.push_uci("e2e4")
    assert board.ep_square == chess.E3

    _, glob, _ = encode_board(board)

    assert not glob[4:].any()
```

- [ ] **Step 2: Run** `uv run pytest tests/test_encoding.py -v`. Expected: only the new test FAILS.
- [ ] **Step 3: Implement.** In `encode_board`, replace the `b.ep_square is not None` condition with `b.has_legal_en_passant()`.
- [ ] **Step 4: Swap the dependency:** `uv remove python-chess && uv add "chess>=1.11.2"`. Imports do not change.
- [ ] **Step 5: Run** `uv run pytest`. Expected: 15 passed.
- [ ] **Step 6: Commit** `encoding.py tests/test_encoding.py pyproject.toml uv.lock`: "Encode en passant only when a capture is legal".

---

### Task 2: Keep the best row for each position

**Files:**
- Modify: `encoding.py`, `prepare_data.py:48-128`, `README.md:5-9`, `leelo.ipynb` (cell 3)
- Test: `tests/test_prepare_data.py`

**Interfaces:**
- Produces: `encoding.DATA_FORMAT: int = 2`, and the manifest key `"format"` holding it.
- Produces: `prepare_data.best_rows(rows) -> Iterator[dict]` and `prepare_data.shuffled(streams, buffer_size: int, rng: random.Random) -> Iterator[dict]`.

In the source, rows for one position are next to each other, deepest and best first. This held for all 1,023 positions sampled.

- [ ] **Step 1: Write failing tests**

```python
def test_best_rows_keeps_first_row_of_each_position():
    rows = [{"fen": "a", "line": "best"}, {"fen": "a", "line": "worse"},
            {"fen": "b", "line": "best"}]
    assert list(best_rows(rows)) == [rows[0], rows[2]]


@pytest.mark.parametrize("buffer_size", [3, 100])
def test_shuffled_yields_every_row_once_and_repeats_with_seed(buffer_size):
    def run():
        streams = [iter(range(0, 10)), iter(range(10, 15))]
        return list(shuffled(streams, buffer_size, random.Random(17)))

    assert sorted(run()) == list(range(15))
    assert run() != list(range(15))
    assert run() == run()
```

Update `test_main_shuffles_stream_and_records_resolved_revision`:
- Replace `FakeDataset` with one that has `num_shards = 2` and `shard(self, num_shards, index)`, which returns `rows[:4]` for index 0 and `rows[4:]` for index 1 (four positions, two rows each, so no position is split).
- Build `rows` so each position has its real row followed by a second row with a different legal move and `"cp": 0`. Start `rows` with a fourth position (after `e2e4 e7e5 g1f3`) whose first row has depth `"12"` and second row depth `"24"`.
- Set `--n 10` and keep `positions == 3`. This proves the shallow position is skipped and the run ends cleanly when rows run out.
- Assert `manifest["format"] == DATA_FORMAT`.
- Assert that the set of saved `policy.npy` values equals the set of `move_index` values for the three first-row moves.

- [ ] **Step 2: Run** `uv run pytest tests/test_prepare_data.py -v`. Expected: FAIL on importing `best_rows`.
- [ ] **Step 3: Implement**

`best_rows` is `itertools.groupby` on `"fen"`, yielding the first of each group. The tests do not fix the shuffle algorithm, so use this one:

```python
def shuffled(streams, buffer_size, rng):
    """Mix streams at random through a bounded buffer."""
    streams, buffer = list(streams), []
    while streams:
        stream = rng.choice(streams)
        try:
            row = next(stream)
        except StopIteration:
            streams.remove(stream)
            continue
        if len(buffer) < buffer_size:
            buffer.append(row)
            continue
        i = rng.randrange(buffer_size)
        yield buffer[i]
        buffer[i] = row
    rng.shuffle(buffer)
    yield from buffer
```

In `main`, drop `.shuffle(...)`. Loop over `shuffled(...)`, giving it one `best_rows(ds.shard(ds.num_shards, i))` per shard, `a.shuffle_buffer` and `random.Random(a.seed)`. Keep the `seen` set, since a position can recur elsewhere. Add `"format": DATA_FORMAT` to the manifest and set `"sampling"` to `"best row per FEN; shards mixed through a shuffle buffer"`.

- [ ] **Step 4: Run** `uv run pytest`. Expected: 18 passed.
- [ ] **Step 5: Update docs and notebook.** README: say that the first (deepest, best) row per position is kept, and that arrays are held in memory and saved once at the end. Notebook cell 3: add `"format": 2` to `expected`, so the old Drive copy is rebuilt. Change only that line, and check that `git diff --stat leelo.ipynb` shows a one-line change.
- [ ] **Step 6: Try the real dataset** in the background, with output to a new folder:
  `uv run python prepare_data.py --n 10000 --seed 42 --shuffle_buffer 5000 --out data/baseline_10k`
  Expected: `saved 10,000 positions`. Stop the run above 5 GB of memory (this machine has 8 GB).

  **This is a gate.** While planning, all 20 shards read at once gave no row within a 7-minute limit; the cause was not found. The logic was only proven on a local 4-shard dataset. If no `10,000 positions` line appears within 15 minutes, or memory passes 5 GB, open only 4 shards, chosen with `rng.sample(range(ds.num_shards), min(4, ds.num_shards))`, and try again. One shard holds about 57M rows, so 4 are enough for 2M positions. If that also fails, stop and report the timings to the user.
- [ ] **Step 7: Commit** `encoding.py prepare_data.py tests/test_prepare_data.py README.md leelo.ipynb`: "Train on the best move for each position".

---

### Task 3: Reject unusable data before training

**Files:**
- Modify: `train.py:62-93` and `train.py:136-221`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `encoding.DATA_FORMAT`.
- Produces: `check_manifest(manifest: dict) -> None` and `legal_masks_for(tokens, glob, policy) -> torch.Tensor` (bool, N x 4096; inputs are CPU tensors). Both raise `ValueError`.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("manifest", [{}, {"format": 1}, {"eval_perspective": "side-to-move"}])
def test_check_manifest_rejects_old_data(manifest):
    with pytest.raises(ValueError, match="prepare_data.py"):
        check_manifest(manifest)


def test_check_manifest_accepts_current_data():
    check_manifest({"format": DATA_FORMAT})


def test_legal_masks_reject_illegal_target():
    tokens, glob, _ = encode_board(chess.Board())
    t, g = torch.from_numpy(tokens)[None], torch.from_numpy(glob)[None]
    legal = chess.E2 * 64 + chess.E4

    assert legal_masks_for(t, g, torch.tensor([legal]))[0, legal]
    with pytest.raises(ValueError, match="not a legal action"):
        legal_masks_for(t, g, torch.tensor([0]))
```

Remove the `pytest.raises` block from `test_legal_policy_metrics_ignore_high_scoring_illegal_moves`, because that check moves.

- [ ] **Step 2: Run** `uv run pytest tests/test_train.py -v`. Expected: FAIL on importing `check_manifest`.
- [ ] **Step 3: Implement.** The `check_manifest` message tells the user to re-run `prepare_data.py`. Move the legality check from `legal_policy_metrics` into `legal_masks_for`. In `main`, make `manifest.json` required (drop the `os.path.exists` branch), call `check_manifest` right after loading it, and build the masks once after the checksum loop and before the model. Delete the lazy `legal_val_masks` setup and its `nonlocal`.
- [ ] **Step 4: Run** `uv run pytest`. Expected: 23 passed.
- [ ] **Step 5: Check against real old data:** `uv run python train.py --data data/full_2m --out "$(mktemp -d)" --steps 1`. Expected: `ValueError` naming `prepare_data.py`, before any `params:` line.
- [ ] **Step 6: Commit** `train.py tests/test_train.py`: "Reject outdated training data before training".

---

### Task 4: Clean log on resume

**Files:**
- Modify: `train.py` (`Config`, `main`)
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `DATA_FORMAT`; `main()` reading `sys.argv`.
- Produces: `trim_log(path: str, step: int) -> None`, which keeps only complete lines whose first field is at most `step`. A missing file is fine.

- [ ] **Step 1: Write failing tests**

```python
def test_trim_log_drops_later_and_half_written_lines(tmp_path):
    log = tmp_path / "log.csv"
    trim_log(str(log), 10)
    assert not log.exists()

    log.write_text("5,1,1\n10,1,1\n15,1,1\n1")
    trim_log(str(log), 10)
    assert log.read_text() == "5,1,1\n10,1,1\n"


def test_resume_continues_log_without_duplicates(tmp_path, monkeypatch):
    data, out = tmp_path / "data", tmp_path / "run"
    data.mkdir()
    tokens, glob, _ = encode_board(chess.Board())
    np.save(data / "tokens.npy", np.repeat(tokens[None], 16, 0))
    np.save(data / "glob.npy", np.repeat(glob[None], 16, 0))
    np.save(data / "policy.npy", np.full(16, chess.E2 * 64 + chess.E4, np.int16))
    np.save(data / "value.npy", np.full(16, 0.5, np.float32))
    (data / "manifest.json").write_text(json.dumps({"format": DATA_FORMAT}))

    def run(steps):
        monkeypatch.setattr("sys.argv", [
            "train.py", "--data", str(data), "--out", str(out), "--d", "32",
            "--layers", "1", "--heads", "4", "--batch", "4", "--n_val", "4",
            "--steps", str(steps), "--warmup", "1", "--eval_every", "2",
            "--ckpt_every", "4"])
        train.main()

    run(4)
    with (out / "log.csv").open("a") as log:
        log.write("6,9,9,9,9,9,9\n")  # validated, then killed before the checkpoint
    run(8)

    steps = [int(row.split(",")[0]) for row in (out / "log.csv").read_text().splitlines()]
    assert steps == [2, 4, 6, 8]
    assert torch.load(out / "last.pt", weights_only=True)["step"] == 8
```

- [ ] **Step 2: Run** `uv run pytest tests/test_train.py -v`. Expected: FAIL on importing `trim_log`.
- [ ] **Step 3: Implement.** Write the kept lines to `path + ".tmp"`, then `os.replace`, as `save` does. Call it just before `log.csv` is opened, for fresh runs too (`step` is 0, so old lines go). Open the log in a `with` block around the training loop, so it is closed when `main` returns.
- [ ] **Step 4: Remove `compile`** from `Config`, delete the `torch.compile` line, and rename `raw` to `model` throughout `main`.
- [ ] **Step 5: Run** `uv run pytest`. Expected: 25 passed.
- [ ] **Step 6: Commit** `train.py tests/test_train.py`: "Trim log on resume and drop unused compile option".

---

### Task 5: Ignore late dashboard replies

**Files:**
- Modify: `dashboard/src/App.tsx`

**Interfaces:** none used by other tasks.

- [ ] **Step 1: Implement.** Add `const requestId = useRef(0)` and `clearEvaluation(): void`, which increments `requestId.current`, sets `evaluation` to null and sets `evaluating` to false. Call it in place of `setEvaluation(null)` in the run select, checkpoint select, `makeMove`, `loadFen` and `resetBoard`. In `evaluatePosition`, take `const id = ++requestId.current` at the start. Skip every state update after an `await`, including those in `catch` and `finally`, when `id !== requestId.current`.
- [ ] **Step 2: Run** `cd dashboard && npm run build && npm run lint`. Expected: both exit 0 with no warnings.
- [ ] **Step 3: Check in a browser.** Add a temporary `time.sleep(3)` to `evaluate` in `dashboard_api.py`. Start the API and `npm run dev`. Click Evaluate, then move a piece within 3 seconds. Expected: the spinner stops at once and no score appears later. Repeat with a temporary `raise HTTPException(500, "late")` after the sleep: no error banner appears. Remove both edits and check that `git diff dashboard_api.py` is empty.
- [ ] **Step 4: Commit** `dashboard/src/App.tsx`: "Ignore evaluations for a position no longer shown".

---

### Task 6: Play each opening from both sides

**Files:**
- Modify: `play.py:37-68`, `TODO.md:3`
- Test: Create `tests/test_play.py`

**Interfaces:**
- Produces: `opening_schedule(openings: list[str], games: int, seed: int) -> list[str]`, one FEN per game.

- [ ] **Step 1: Write the failing test**

```python
from play import opening_schedule


def test_each_opening_is_played_twice_in_a_row():
    schedule = opening_schedule(["a", "b", "c"], 8, seed=1)

    assert schedule[0::2] == schedule[1::2]
    assert set(schedule[:6]) == {"a", "b", "c"}
    assert schedule[6] == schedule[0]
    assert schedule == opening_schedule(["a", "b", "c"], 8, seed=1)
    assert len(opening_schedule(["a"], 3, seed=1)) == 3
```

- [ ] **Step 2: Run** `uv run pytest tests/test_play.py -v`. Expected: FAIL on importing `opening_schedule`.
- [ ] **Step 3: Implement.** Shuffle a copy of the list once with `random.Random(seed)`, then use index `(i // 2) % len(openings)`. In `main`, default `openings` to `[chess.STARTING_FEN]` and loop over the schedule, which removes the `if openings` branch. Colours already swap every game.
- [ ] **Step 4: Run** `uv run pytest`. Expected: 26 passed.
- [ ] **Step 5: Play two real games:**
  `uv run python play.py runs/full_2m_d256_l10_h8_b128_s3000_seed42/last.pt --elo 1350 --games 2 --openings data/openings.txt`
  Expected: two `game` lines with opposite `net_white`, then a score line.
- [ ] **Step 6: Tick the codebase review item in `TODO.md` and commit** `play.py tests/test_play.py TODO.md`: "Play each opening from both sides".

---

## After merging (for the user)

1. Rebuild the 2M dataset with the notebook's settings. This replaces `data/full_2m`.
2. Retrain into a **new** `--out` folder. Old checkpoints are tied to the old data and will refuse to resume.
3. Compare old and new models with the same `play.py` command. Do not compare validation loss, because the validation answers change too.
4. `runs/baseline_10k_d128_l4` and `runs/smoke` were probably trained on White-relative scores, so their dashboard scores are likely backwards for Black. Delete them if you no longer need them.
