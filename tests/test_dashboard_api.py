import csv

import chess
import pytest
import torch
from fastapi import HTTPException

import dashboard_api
from dashboard_api import EvaluateRequest
from model import ChessNet


def test_read_metrics_accepts_training_log_rows(tmp_path):
    log = tmp_path / "log.csv"
    with log.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([1000, 2.4, 0.31, 0.68])
        writer.writerow(["invalid", "row"])
        writer.writerow([2000, "nan", 0.0, "nan"])

    assert dashboard_api._read_metrics(log) == [
        {"step": 1000, "policy_loss": 2.4, "top1": 0.31, "value_loss": 0.68}
    ]


@pytest.mark.parametrize("content", [b"", b"garbage bytes"])
def test_damaged_checkpoint_is_a_clear_error(tmp_path, content):
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(content)

    with pytest.raises(HTTPException, match="Could not load checkpoint"):
        dashboard_api._model_for(checkpoint, 0)


def test_evaluate_returns_value_and_legal_policy_move(tmp_path, monkeypatch):
    run_dir = tmp_path / "sample"
    run_dir.mkdir()
    model = ChessNet(d=32, layers=1, heads=4)
    checkpoint = run_dir / "last.pt"
    torch.save({
        "cfg": {"d": 32, "layers": 1, "heads": 4},
        "model": model.state_dict(),
    }, checkpoint)
    monkeypatch.setattr(dashboard_api, "RUNS_DIR", tmp_path)

    result = dashboard_api.evaluate(EvaluateRequest(
        run="sample",
        checkpoint="last.pt",
        fen=chess.STARTING_FEN,
    ))

    assert 0 <= result["win_probability_for_side_to_move"] <= 1
    assert chess.Board().parse_san(result["best_move"]) in chess.Board().legal_moves
    assert result["side_to_move"] == "white"
