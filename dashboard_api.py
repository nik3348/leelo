import csv
import math
import pickle
from functools import lru_cache
from pathlib import Path

import chess
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from encoding import best_legal_move, encode_board
from model import ChessNet, load_model

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"

app = FastAPI(title="Leelo dashboard API")
torch.set_num_threads(1)


class EvaluateRequest(BaseModel):
    run: str
    checkpoint: str
    fen: str


def _run_path(run: str) -> Path:
    path = (RUNS_DIR / run).resolve()
    if path.parent != RUNS_DIR.resolve() or not path.is_dir():
        raise HTTPException(status_code=404, detail="Run not found")
    return path


def _read_metrics(path: Path) -> list[dict[str, float]]:
    metrics = []
    if not path.exists():
        return metrics
    with path.open(newline="") as stream:
        for row in csv.reader(stream):
            try:
                step, policy_loss, top1, value_loss = map(float, row[:4])
            except (ValueError, TypeError):
                continue
            if not all(map(math.isfinite, (step, policy_loss, top1, value_loss))):
                continue  # a diverged run logs nan, which JSON cannot carry
            metrics.append({
                "step": step,
                "policy_loss": policy_loss,
                "top1": top1,
                "value_loss": value_loss,
            })
    return metrics


@lru_cache(maxsize=1)
def _model_for(path: Path, modified_ns: int) -> ChessNet:
    """modified_ns is only a cache key: it reloads a checkpoint that training has overwritten."""
    try:
        return load_model(path)
    except (EOFError, KeyError, OSError, RuntimeError, TypeError, ValueError, pickle.UnpicklingError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not load checkpoint: {exc}"
        ) from exc


@app.get("/api/runs")
def runs():
    if not RUNS_DIR.exists():
        return []
    result = []
    for path in sorted(RUNS_DIR.iterdir()):
        if not path.is_dir():
            continue
        checkpoints = sorted(
            item.name for item in path.glob("*.pt") if item.is_file()
        )
        if checkpoints or (path / "log.csv").exists():
            result.append({
                "name": path.name,
                "checkpoints": checkpoints,
                "metrics": _read_metrics(path / "log.csv"),
            })
    return result


@app.post("/api/evaluate")
def evaluate(request: EvaluateRequest):
    run_dir = _run_path(request.run)
    checkpoint = Path(request.checkpoint)
    if checkpoint.name != request.checkpoint or checkpoint.suffix != ".pt":
        raise HTTPException(status_code=400, detail="Invalid checkpoint name")
    checkpoint_path = run_dir / checkpoint.name
    if not checkpoint_path.is_file():
        raise HTTPException(status_code=404, detail="Checkpoint not found")
    try:
        board = chess.Board(request.fen)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid FEN: {exc}") from exc

    tokens, glob, flipped = encode_board(board)
    model = _model_for(checkpoint_path, checkpoint_path.stat().st_mtime_ns)
    with torch.inference_mode():
        logits, value_logit = model(
            torch.from_numpy(tokens)[None],
            torch.from_numpy(glob)[None],
        )
    probability = torch.sigmoid(value_logit.float()).item()
    best_move = best_legal_move(board, logits[0], flipped)

    return {
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "win_probability_for_side_to_move": probability,
        "win_probability_for_white": probability if board.turn else 1 - probability,
        "best_move": board.san(best_move) if best_move else None,
    }
