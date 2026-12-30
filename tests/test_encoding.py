import chess
import numpy as np

from encoding import encode_board, move_index


def test_initial_position_is_side_to_move_relative():
    board = chess.Board()

    tokens, glob, flip = encode_board(board)

    assert tokens.shape == (64,)
    assert glob.shape == (12,)
    assert not flip
    np.testing.assert_array_equal(tokens[:16], np.array([
        4, 2, 3, 5, 6, 3, 2, 4,
        1, 1, 1, 1, 1, 1, 1, 1,
    ], dtype=np.uint8))


def test_black_to_move_is_mirrored_and_uses_absolute_castling_rights():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1")

    tokens, glob, flip = encode_board(board)

    assert flip
    assert tokens.shape == (64,)
    np.testing.assert_array_equal(glob[:4], np.array([1, 1, 1, 1], dtype=np.uint8))

    for move in board.legal_moves:
        assert 0 <= move_index(move, flip) < 4096


def test_en_passant_file_is_encoded():
    board = chess.Board("7k/8/8/8/3Pp3/8/8/K7 b - d3 0 1")

    _, glob, flip = encode_board(board)

    assert flip
    np.testing.assert_array_equal(glob[4:], np.array([
        0, 0, 0, 1, 0, 0, 0, 0,
    ], dtype=np.uint8))


def test_en_passant_without_a_legal_capture_is_not_encoded():
    board = chess.Board()
    board.push_uci("e2e4")
    assert board.ep_square == chess.E3

    _, glob, _ = encode_board(board)

    assert not glob[4:].any()


def test_move_index_uses_side_to_move_frame():
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")

    _, _, flip = encode_board(board)
    assert move_index(move, flip) == chess.E2 * 64 + chess.E4

    black_board = chess.Board("7k/8/3p4/8/8/8/8/K7 b - - 0 1")
    _, _, black_flip = encode_board(black_board)
    move = chess.Move.from_uci("d6d5")
    assert move_index(move, black_flip) == (
        (chess.D6 ^ 56) * 64 + (chess.D5 ^ 56)
    )
