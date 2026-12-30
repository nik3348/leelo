"""Stream, shuffle, and encode Lichess evaluated positions into .npy arrays."""
import argparse
import hashlib
import json
import os
import random
import tempfile
from itertools import groupby
from operator import itemgetter

import chess
import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi

from encoding import DATA_FORMAT, encode_board, legal_moves, move_index


def winprob(cp, mate):
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    return 1.0 / (1.0 + np.exp(-0.00368208 * cp))


def meets_min_depth(row, min_depth):
    try:
        return int(row.get("depth") or 0) >= min_depth
    except (TypeError, ValueError):
        return False


def row_targets(row, min_depth):
    if not meets_min_depth(row, min_depth):
        return None
    cp, mate = row.get("cp"), row.get("mate")
    if cp is None and mate is None:
        return None
    try:
        board = chess.Board(row["fen"])
        move = board.parse_uci(row["line"].split()[0])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if move not in legal_moves(board):  # also skips underpromotions
        return None
    tokens, glob, flipped = encode_board(board)
    value = np.float32(winprob(cp, mate))  # source evaluations are White-relative
    return row["fen"], tokens, glob, move_index(move, flipped), 1 - value if flipped else value


def best_rows(rows):
    """The source lists each position's rows together, deepest and best move first."""
    for _, group in groupby(rows, key=itemgetter("fen")):
        yield next(group)


def shuffled(streams, buffer_size, rng):
    """Mix streams at random through a bounded buffer."""
    streams, buffer = list(streams), []
    while streams:
        stream = rng.choice(streams)
        try:
            row = next(stream)
        except StopIteration:
            streams.remove(stream)
            continue
        if len(buffer) < buffer_size:
            buffer.append(row)
            continue
        i = rng.randrange(buffer_size)
        yield buffer[i]
        buffer[i] = row
    rng.shuffle(buffer)
    yield from buffer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2_000_000)
    ap.add_argument("--out", default="data")
    ap.add_argument("--dataset", default="Lichess/chess-position-evaluations")
    ap.add_argument("--revision", default="main", help="Dataset branch, tag, or commit")
    ap.add_argument("--min_depth", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle_buffer", type=int, default=25_000)
    a = ap.parse_args()
    if a.n <= 0 or a.min_depth < 0 or a.shuffle_buffer <= 0:
        ap.error("--n and --shuffle_buffer must be positive; --min_depth must be non-negative")
    os.makedirs(a.out, exist_ok=True)

    dataset_revision = HfApi().dataset_info(a.dataset, revision=a.revision).sha
    ds = load_dataset(
        a.dataset,
        revision=dataset_revision,
        split="train",
        streaming=True,
        batch_size=1000,  # default is a whole 1M-row group per shard, which needs over 19 GB
    )
    # Pick rows per shard before mixing: IterableDataset.shuffle interleaves shards,
    # which would separate the rows of one position.
    shards = [best_rows(ds.shard(ds.num_shards, i)) for i in range(ds.num_shards)]
    rows = shuffled(shards, a.shuffle_buffer, random.Random(a.seed))

    arrays = {
        "tokens.npy": np.empty((a.n, 64), np.uint8),
        "glob.npy": np.empty((a.n, 12), np.uint8),
        "policy.npy": np.empty(a.n, np.int16),
        "value.npy": np.empty(a.n, np.float32),
    }
    seen = set()
    count = 0
    for row in rows:
        target = row_targets(row, a.min_depth)
        if target is None:
            continue
        fen, *encoded = target
        if fen in seen:
            continue
        seen.add(fen)
        for array, item in zip(arrays.values(), encoded):
            array[count] = item
        count += 1
        if count % 10_000 == 0:
            print(f"{count:,} positions", flush=True)
        if count >= a.n:
            break

    if count == 0:
        ap.error("No valid positions found; check the dataset, depth, and line fields")

    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=a.out) as staging:
        hashes = {}
        for name, array in arrays.items():
            path = os.path.join(staging, name)
            np.save(path, array[:count])
            with open(path, "rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()

        manifest = {
            "format": DATA_FORMAT,
            "dataset": a.dataset,
            "dataset_revision": dataset_revision,
            "dataset_revision_requested": a.revision,
            "min_depth": a.min_depth,
            "positions": count,
            "eval_perspective": "side-to-move",
            "seed": a.seed,
            "shuffle_buffer": a.shuffle_buffer,
            "sampling": "best row per FEN; shards mixed through a shuffle buffer",
            "hashes": hashes,
        }
        manifest_path = os.path.join(staging, "manifest.json")
        with open(manifest_path, "w") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")

        for name in arrays:
            os.replace(os.path.join(staging, name), os.path.join(a.out, name))
        os.replace(manifest_path, os.path.join(a.out, "manifest.json"))
    print(f"saved {count:,} positions to {a.out}", flush=True)


if __name__ == "__main__":
    main()
    # Everything is saved; the open Parquet streams can deadlock a normal interpreter shutdown.
    os._exit(0)
