import math

import chess
import numpy as np
import pytest
import torch

from encoding import encode_board, move_index
from train import Config, checkpoint_best_loss, legal_action_mask, legal_policy_metrics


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

    with pytest.raises(ValueError, match="not a legal action"):
        legal_policy_metrics(logits, torch.tensor([0]), legal_masks)


def test_best_loss_is_reused_only_for_same_value_weight():
    checkpoint = {"best_value_w": 2.0, "best_val_loss": 1.5}

    assert checkpoint_best_loss(checkpoint, Config(value_w=2.0)) == 1.5
    assert math.isinf(checkpoint_best_loss(checkpoint, Config(value_w=1.0)))
