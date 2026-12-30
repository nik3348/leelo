import chess

from play import game_over, opening_schedule


def test_game_continues_until_a_position_really_repeats():
    board = chess.Board("7k/8/6K1/8/8/8/8/Q7 b - - 0 1")
    for uci in "h8g8 a1b1 g8h8 b1a1 h8g8 a1b1 g8h8".split():
        board.push_uci(uci)
    assert not game_over(board)  # White could repeat, but also has mate in one

    mate = board.copy()
    mate.push_uci("b1b8")
    assert game_over(mate) and mate.result() == "1-0"

    board.push_uci("b1a1")
    assert game_over(board)


def test_each_opening_is_played_twice_in_a_row():
    schedule = opening_schedule(["a", "b", "c"], 8, seed=1)

    assert schedule[0::2] == schedule[1::2]
    assert set(schedule[:6]) == {"a", "b", "c"}
    assert schedule[6] == schedule[0]
    assert schedule == opening_schedule(["a", "b", "c"], 8, seed=1)
    assert len(opening_schedule(["a"], 3, seed=1)) == 3
