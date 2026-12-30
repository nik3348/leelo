import math

import chess
import numpy as np
import pytest
import torch

from encoding import DATA_FORMAT, encode_board, move_index
from train import (
    Config, check_manifest, checkpoint_best_loss, legal_action_mask, legal_masks_for,
    legal_policy_metrics,
)


def test_legal_action_mask_matches_play_move_selection():
    boards = [
        chess.Board(),
        chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
        chess.Board("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1"),
        chess.Board("7k/8/8/8/3Pp3/8/8/K7 b - d3 0 1"),
        chess.Board("7k/P7/8/8/8/8/8/7K w - - 0 1"),
    ]

    for board in boards:
        tokens, glob, flip = encode_board(board)
        mask = legal_action_mask(tokens, glob)
        expected = {
            move_index(move, flip)
            for move in board.legal_moves
            if not move.promotion or move.promotion == chess.QUEEN
        }

        assert set(np.flatnonzero(mask)) == expected


def test_legal_policy_metrics_ignore_high_scoring_illegal_moves():
    logits = torch.tensor([[10.0, 2.0, -5.0]])
    targets = torch.tensor([1])
    legal_masks = torch.tensor([[False, True, True]])

    loss, top1 = legal_policy_metrics(logits, targets, legal_masks)

    assert top1 == 1
    assert loss < 0.01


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


def test_best_loss_is_reused_only_for_same_value_weight():
    checkpoint = {"best_value_w": 2.0, "best_val_loss": 1.5}

    assert checkpoint_best_loss(checkpoint, Config(value_w=2.0)) == 1.5
    assert math.isinf(checkpoint_best_loss(checkpoint, Config(value_w=1.0)))
