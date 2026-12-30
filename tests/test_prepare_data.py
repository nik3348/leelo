import json
import random

import chess
import numpy as np
import pytest

import prepare_data
from encoding import DATA_FORMAT, move_index
from prepare_data import best_rows, meets_min_depth, row_targets, shuffled


def test_meets_min_depth_handles_dataset_string_depth():
    assert meets_min_depth({"depth": "36"}, 20)
    assert not meets_min_depth({"depth": "12"}, 20)
    assert not meets_min_depth({"depth": None}, 20)
    assert not meets_min_depth({"depth": "unknown"}, 20)


def test_row_targets_encodes_valid_white_evaluation():
    board = chess.Board("7k/8/8/8/8/8/4K3/6R1 w - - 0 1")
    move = next(iter(board.legal_moves))
    target = row_targets({
        "fen": board.fen(),
        "line": move.uci(),
        "depth": "24",
        "cp": 100,
        "mate": None,
    }, 20)

    assert target is not None
    assert target[0] == board.fen()
    assert target[4] > 0.5


def test_row_targets_converts_white_evaluation_for_black_to_move():
    board = chess.Board("7k/8/8/8/8/8/4K3/6R1 b - - 0 1")
    row = {
        "fen": board.fen(),
        "line": next(iter(board.legal_moves)).uci(),
        "depth": "24",
        "cp": 100,
        "mate": None,
    }

    assert row_targets(row, 20)[4] < 0.5


def test_row_targets_normalizes_castling_uci_aliases():
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
    for uci, destination in (("e1g1", chess.G1), ("e1h1", chess.G1),
                             ("e1c1", chess.C1), ("e1a1", chess.C1)):
        target = row_targets({
            "fen": board.fen(),
            "line": uci,
            "depth": "24",
            "cp": 100,
            "mate": None,
        }, 20)

        assert target is not None
        assert target[3] == chess.E1 * 64 + destination


def test_row_targets_skips_underpromotion():
    row = {"fen": "7k/P7/8/8/8/8/8/7K w - - 0 1", "depth": "24", "cp": 100, "mate": None}

    assert row_targets({**row, "line": "a7a8q"}, 20) is not None
    assert row_targets({**row, "line": "a7a8n"}, 20) is None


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


def test_main_keeps_best_moves_and_records_resolved_revision(tmp_path, monkeypatch):
    board = chess.Board()
    boards = [board.copy()]
    for uci in ("e2e4", "e7e5", "g1f3"):
        board.push_uci(uci)
        boards.append(board.copy())

    def row(position, line, depth, cp):
        return {"fen": position.fen(), "line": line, "depth": depth, "cp": cp, "mate": None}

    # The last position's best row is too shallow, so its deeper worse row must not be used.
    rows = [
        row(boards[3], "b8c6", "12", 100), row(boards[3], "g8f6", "24", 0),
        row(boards[0], "e2e4", "24", 100), row(boards[0], "a2a3", "24", 0),
        row(boards[1], "c7c5", "24", 100), row(boards[1], "a7a6", "24", 0),
        row(boards[2], "g1f3", "24", 100), row(boards[2], "h2h3", "24", 0),
    ]
    expected_policy = sorted([
        move_index(chess.Move.from_uci("e2e4"), False),
        move_index(chess.Move.from_uci("c7c5"), True),
        move_index(chess.Move.from_uci("g1f3"), False),
    ])

    class FakeDataset:
        num_shards = 2

        def shard(self, num_shards, index):
            assert num_shards == 2
            return rows[:4] if index == 0 else rows[4:]

    class FakeHub:
        def dataset_info(self, dataset, revision):
            assert dataset == "example/chess"
            assert revision == "main"
            return type("Info", (), {"sha": "immutable-sha"})()

    monkeypatch.setattr(prepare_data, "HfApi", FakeHub)
    monkeypatch.setattr(prepare_data, "load_dataset", lambda *args, **kwargs: FakeDataset())
    monkeypatch.setattr(
        "sys.argv",
        [
            "prepare_data.py", "--n", "10", "--out", str(tmp_path),
            "--dataset", "example/chess", "--shuffle_buffer", "8", "--seed", "17",
        ],
    )

    prepare_data.main()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["format"] == DATA_FORMAT
    assert manifest["dataset_revision"] == "immutable-sha"
    assert manifest["seed"] == 17
    assert manifest["shuffle_buffer"] == 8
    assert manifest["positions"] == 3
    assert manifest["eval_perspective"] == "side-to-move"
    assert np.load(tmp_path / "tokens.npy").shape == (3, 64)
    assert np.load(tmp_path / "value.npy").shape == (3,)
    assert sorted(np.load(tmp_path / "policy.npy").tolist()) == expected_policy
    assert not list(tmp_path.glob(".prepare-*"))
