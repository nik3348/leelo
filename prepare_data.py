"""Stream, shuffle, and encode Lichess evaluated positions into .npy arrays."""
import argparse
import hashlib
import json
import os
import tempfile
import time

import chess
import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi

from encoding import encode_board, move_index

VAL = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9}
WRITE_CHUNK = 65_536


def winprob(cp, mate):
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    return 1.0 / (1.0 + np.exp(-0.00368208 * cp))


def material_white(board):
    return sum(VAL.get(p.piece_type, 0) * (1 if p.color else -1) for p in board.piece_map().values())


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
        move = chess.Move.from_uci(row["line"].split()[0])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if move not in board.legal_moves:
        return None
    tokens, glob, flipped = encode_board(board)
    return (
        row["fen"],
        tokens,
        glob,
        move_index(move, flipped),
        winprob(cp, mate),
        not flipped,
        material_white(board),
    )


def correlation(x, y):
    count = 0
    sum_x = sum_y = sum_xx = sum_yy = sum_xy = 0.0
    for start in range(0, len(x), WRITE_CHUNK):
        xv = np.asarray(x[start:start + WRITE_CHUNK], dtype=np.float64)
        yv = np.asarray(y[start:start + WRITE_CHUNK], dtype=np.float64)
        count += len(xv)
        sum_x += xv.sum()
        sum_y += yv.sum()
        sum_xx += np.dot(xv, xv)
        sum_yy += np.dot(yv, yv)
        sum_xy += np.dot(xv, yv)
    cov = sum_xy - sum_x * sum_y / count
    var_x = sum_xx - sum_x * sum_x / count
    var_y = sum_yy - sum_y * sum_y / count
    return float(cov / np.sqrt(var_x * var_y)) if var_x > 0 and var_y > 0 else 0.0


def resolve_eval_perspective(requested, correlation_white, correlation_side_to_move):
    if requested == "auto":
        inferred = "white" if correlation_white > correlation_side_to_move else "side-to-move"
        return inferred, False
    return requested, requested == "side-to-move"


def convert_eval_values(values, white_to_move, convert_to_side_to_move):
    if convert_to_side_to_move:
        return np.where(white_to_move, values, 1 - values)
    return values


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2_000_000)
    ap.add_argument("--out", default="data")
    ap.add_argument("--dataset", default="Lichess/chess-position-evaluations")
    ap.add_argument("--revision", default="main", help="Dataset branch, tag, or commit")
    ap.add_argument("--min_depth", type=int, default=20)
    ap.add_argument("--eval_perspective", choices=("auto", "white", "side-to-move"),
                    default="side-to-move")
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
    ).shuffle(seed=a.seed, buffer_size=a.shuffle_buffer)

    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=a.out) as staging:
        staging = os.path.abspath(staging)
        raw_tokens = np.lib.format.open_memmap(
            os.path.join(staging, "raw_tokens.npy"), mode="w+", dtype=np.uint8,
            shape=(a.n, 64),
        )
        raw_glob = np.lib.format.open_memmap(
            os.path.join(staging, "raw_glob.npy"), mode="w+", dtype=np.uint8,
            shape=(a.n, 12),
        )
        raw_policy = np.lib.format.open_memmap(
            os.path.join(staging, "raw_policy.npy"), mode="w+", dtype=np.int16,
            shape=(a.n,),
        )
        raw_value = np.lib.format.open_memmap(
            os.path.join(staging, "raw_value.npy"), mode="w+", dtype=np.float32,
            shape=(a.n,),
        )
        white_to_move = np.lib.format.open_memmap(
            os.path.join(staging, "white_to_move.npy"), mode="w+", dtype=np.bool_,
            shape=(a.n,),
        )
        material = np.lib.format.open_memmap(
            os.path.join(staging, "material.npy"), mode="w+", dtype=np.float32,
            shape=(a.n,),
        )

        seen = set()
        count = 0
        for row in ds:
            target = row_targets(row, a.min_depth)
            if target is None:
                continue
            fen, tokens, glob, policy, value, is_white_to_move, white_material = target
            if fen in seen:
                continue
            seen.add(fen)
            raw_tokens[count] = tokens
            raw_glob[count] = glob
            raw_policy[count] = policy
            raw_value[count] = value
            white_to_move[count] = is_white_to_move
            material[count] = white_material
            count += 1
            if count % 10_000 == 0:
                print(f"{count:,} positions", flush=True)
            if count >= a.n:
                break

        # Give remote Parquet I/O callbacks time to finish before interpreter shutdown.
        time.sleep(10)

        for array in (raw_tokens, raw_glob, raw_policy, raw_value, white_to_move, material):
            array.flush()
        del raw_tokens, raw_glob, raw_policy, raw_value, white_to_move, material

        if count == 0:
            ap.error("No valid positions found; check the dataset, depth, and line fields")

        raw_tokens = np.load(os.path.join(staging, "raw_tokens.npy"), mmap_mode="r")
        raw_glob = np.load(os.path.join(staging, "raw_glob.npy"), mmap_mode="r")
        raw_policy = np.load(os.path.join(staging, "raw_policy.npy"), mmap_mode="r")
        raw_value = np.load(os.path.join(staging, "raw_value.npy"), mmap_mode="r")
        white_to_move = np.load(os.path.join(staging, "white_to_move.npy"), mmap_mode="r")
        material = np.load(os.path.join(staging, "material.npy"), mmap_mode="r")

        white_logit = np.log(
            np.clip(raw_value[:count], 1e-3, 1 - 1e-3)
            / (1 - np.clip(raw_value[:count], 1e-3, 1 - 1e-3))
        )
        material_stm = np.where(white_to_move[:count], material[:count], -material[:count])
        c_white = correlation(white_logit, material[:count])
        c_stm = correlation(white_logit, material_stm)
        perspective, convert_to_side_to_move = resolve_eval_perspective(
            a.eval_perspective, c_white, c_stm
        )
        print(
            f"eval perspective={perspective}; material correlation "
            f"white={c_white:.3f}, side-to-move={c_stm:.3f}",
            flush=True,
        )

        final_arrays = {}
        shapes = {
            "tokens.npy": (count, 64),
            "glob.npy": (count, 12),
            "policy.npy": (count,),
            "value.npy": (count,),
        }
        dtypes = {
            "tokens.npy": np.uint8,
            "glob.npy": np.uint8,
            "policy.npy": np.int16,
            "value.npy": np.float32,
        }
        for name, shape in shapes.items():
            final_arrays[name] = np.lib.format.open_memmap(
                os.path.join(staging, name), mode="w+", dtype=dtypes[name], shape=shape
            )

        for start in range(0, count, WRITE_CHUNK):
            end = min(start + WRITE_CHUNK, count)
            final_arrays["tokens.npy"][start:end] = raw_tokens[start:end]
            final_arrays["glob.npy"][start:end] = raw_glob[start:end]
            final_arrays["policy.npy"][start:end] = raw_policy[start:end]
            values = raw_value[start:end]
            turns = white_to_move[start:end]
            final_arrays["value.npy"][start:end] = convert_eval_values(
                values, turns, convert_to_side_to_move
            )
        for array in final_arrays.values():
            array.flush()
        del final_arrays

        hashes = {
            name: sha256_file(os.path.join(staging, name))
            for name in shapes
        }
        manifest = {
            "dataset": a.dataset,
            "dataset_revision": dataset_revision,
            "dataset_revision_requested": a.revision,
            "min_depth": a.min_depth,
            "positions": count,
            "eval_perspective": perspective,
            "eval_perspective_requested": a.eval_perspective,
            "correlation_white": c_white,
            "correlation_side_to_move": c_stm,
            "seed": a.seed,
            "shuffle_buffer": a.shuffle_buffer,
            "sampling": "huggingface streaming shuffle buffer; unique FENs",
            "hashes": hashes,
        }
        manifest_path = os.path.join(staging, "manifest.json")
        with open(manifest_path, "w") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.write("\n")

        for name in shapes:
            os.replace(os.path.join(staging, name), os.path.join(a.out, name))
        os.replace(manifest_path, os.path.join(a.out, "manifest.json"))
    print(f"saved {count:,} positions to {a.out}", flush=True)


if __name__ == "__main__":
    main()
