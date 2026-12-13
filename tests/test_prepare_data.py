import json

import chess
import numpy as np

import prepare_data
from prepare_data import meets_min_depth, row_targets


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
    assert target[5] is True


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


def test_resolve_eval_perspective_matches_output_transform():
    values = np.array([0.8, 0.8], dtype=np.float32)
    white_to_move = np.array([True, False])

    white, convert = prepare_data.resolve_eval_perspective("white", 0.4, 0.2)
    assert white == "white"
    np.testing.assert_array_equal(
        prepare_data.convert_eval_values(values, white_to_move, convert), values
    )

    side_to_move, convert = prepare_data.resolve_eval_perspective("side-to-move", 0.4, 0.2)
    assert side_to_move == "side-to-move"
    np.testing.assert_allclose(
        prepare_data.convert_eval_values(values, white_to_move, convert), [0.8, 0.2]
    )

    assert prepare_data.resolve_eval_perspective("auto", 0.4, 0.2) == ("white", False)
    assert prepare_data.resolve_eval_perspective("auto", 0.2, 0.4) == (
        "side-to-move",
        False,
    )


def test_main_shuffles_stream_and_records_resolved_revision(tmp_path, monkeypatch):
    board = chess.Board()
    boards = [board.copy()]
    for uci in ("e2e4", "e7e5"):
        board.push_uci(uci)
        boards.append(board.copy())
    rows = [
        {
            "fen": position.fen(),
            "line": next(iter(position.legal_moves)).uci(),
            "depth": "24",
            "cp": 100 if position.turn == chess.WHITE else -100,
            "mate": None,
        }
        for position in boards
    ]
    rows.insert(1, rows[0])

    class FakeDataset:
        def shuffle(self, seed, buffer_size):
            assert seed == 17
            assert buffer_size == 8
            return rows

    class FakeHub:
        def dataset_info(self, dataset, revision):
            assert dataset == "example/chess"
            assert revision == "main"
            return type("Info", (), {"sha": "immutable-sha"})()

    monkeypatch.setattr(prepare_data, "HfApi", FakeHub)
    monkeypatch.setattr(prepare_data, "load_dataset", lambda *args, **kwargs: FakeDataset())
    monkeypatch.setattr(prepare_data.time, "sleep", lambda _: None)
    monkeypatch.setattr(
        "sys.argv",
        [
            "prepare_data.py", "--n", "3", "--out", str(tmp_path),
            "--dataset", "example/chess", "--shuffle_buffer", "8", "--seed", "17",
        ],
    )

    prepare_data.main()

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["dataset_revision"] == "immutable-sha"
    assert manifest["seed"] == 17
    assert manifest["shuffle_buffer"] == 8
    assert manifest["positions"] == 3
    assert manifest["eval_perspective_requested"] == "side-to-move"
    assert np.load(tmp_path / "tokens.npy").shape == (3, 64)
    assert np.load(tmp_path / "value.npy").shape == (3,)
    assert not list(tmp_path.glob(".prepare-*"))
