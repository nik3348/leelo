import csv
import math
from pathlib import Path

import chess
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from encoding import encode_board, move_index
from model import ChessNet

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
DEVICE = torch.device("cpu")

app = FastAPI(title="Leelo dashboard API")
_models: dict[Path, tuple[int, ChessNet]] = {}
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
            metrics.append({
                "step": step,
                "policy_loss": policy_loss,
                "top1": top1,
                "value_loss": value_loss,
            })
    return metrics


def _model_for(path: Path) -> ChessNet:
    try:
        modified = path.stat().st_mtime_ns
    except OSError as exc:
        raise HTTPException(status_code=404, detail="Checkpoint not found") from exc
    cached = _models.get(path)
    if cached and cached[0] == modified:
        return cached[1]

    try:
        state = torch.load(path, map_location=DEVICE, weights_only=True)
        config = state["cfg"]
        model = ChessNet(config["d"], config["layers"], config["heads"]).to(DEVICE)
        model.load_state_dict(state["model"])
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not load checkpoint: {exc}"
        ) from exc
    model.eval()
    _models[path] = (modified, model)
    return model


@app.get("/api/health")
def health():
    return {"status": "ok"}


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
    model = _model_for(checkpoint_path)
    with torch.inference_mode():
        logits, value_logit = model(
            torch.from_numpy(tokens)[None].to(DEVICE),
            torch.from_numpy(glob)[None].to(DEVICE),
        )
    probabilities = torch.sigmoid(value_logit.float()).item()
    best_move = None
    best_score = -math.inf
    for move in board.legal_moves:
        if move.promotion and move.promotion != chess.QUEEN:
            continue
        score = logits[0, move_index(move, flipped)].item()
        if score > best_score:
            best_move, best_score = move, score

    return {
        "fen": board.fen(),
        "side_to_move": "white" if board.turn == chess.WHITE else "black",
        "win_probability_for_side_to_move": probabilities,
        "win_probability_for_white": probabilities if board.turn else 1 - probabilities,
        "evaluation_cp_for_side_to_move": round(
            math.log(
                min(max(probabilities, 0.001), 0.999)
                / (1 - min(max(probabilities, 0.001), 0.999))
            ) / 0.00368208
        ),
        "best_move": board.san(best_move) if best_move else None,
    }
