from play import opening_schedule


def test_each_opening_is_played_twice_in_a_row():
    schedule = opening_schedule(["a", "b", "c"], 8, seed=1)

    assert schedule[0::2] == schedule[1::2]
    assert set(schedule[:6]) == {"a", "b", "c"}
    assert schedule[6] == schedule[0]
    assert schedule == opening_schedule(["a", "b", "c"], 8, seed=1)
    assert len(opening_schedule(["a"], 3, seed=1)) == 3
