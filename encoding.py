"""Single source of truth for board -> tensor encoding (used by data prep, training, play)."""
import chess
import numpy as np

# Bump when prepared data changes meaning; train.py rejects other versions.
DATA_FORMAT = 2


def encode_board(board: chess.Board):
    """Returns (tokens[64] uint8, glob[12] uint8, flip).

    The board is always seen from the side to move's perspective (mirrored if Black to move).
    tokens: 0 empty, 1-6 own P,N,B,R,Q,K, 7-12 opponent P,N,B,R,Q,K.
    glob:   [own K-side castle, own Q-side, opp K-side, opp Q-side, en-passant file one-hot x8]
    """
    flip = board.turn == chess.BLACK
    b = board.mirror() if flip else board
    tokens = np.zeros(64, np.uint8)
    for sq, p in b.piece_map().items():
        tokens[sq] = p.piece_type + (0 if p.color == chess.WHITE else 6)
    g = np.zeros(12, np.uint8)
    g[0] = b.has_kingside_castling_rights(chess.WHITE)
    g[1] = b.has_queenside_castling_rights(chess.WHITE)
    g[2] = b.has_kingside_castling_rights(chess.BLACK)
    g[3] = b.has_queenside_castling_rights(chess.BLACK)
    if b.has_legal_en_passant():  # python-chess sets ep_square after every double push
        g[4 + chess.square_file(b.ep_square)] = 1
    return tokens, g, flip


def move_index(move: chess.Move, flip: bool) -> int:
    """from*64+to in the side-to-move frame. Promotions collapse to queen (see play.py)."""
    f, t = move.from_square, move.to_square
    if flip:
        f ^= 56
        t ^= 56
    return f * 64 + t


def legal_moves(board: chess.Board):
    """Legal moves the policy head can express: it has no underpromotion, so queen only."""
    return (m for m in board.legal_moves if m.promotion in (None, chess.QUEEN))


def best_legal_move(board: chess.Board, logits, flip: bool):
    """Highest-scoring legal move for a 4096-vector of policy logits, or None if there is none."""
    return max(legal_moves(board), key=lambda m: logits[move_index(m, flip)], default=None)
