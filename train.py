"""Config-driven, resumable trainer. Override any field: python train.py --d=384 --layers=12 --out=runs/big"""
import argparse, hashlib, json, math, os, queue, threading, time
from dataclasses import dataclass, fields, asdict
import chess
import numpy as np
import torch
import torch.nn.functional as F
from encoding import DATA_FORMAT, legal_moves, move_index
from model import ChessNet


@dataclass
class Config:
    data: str = "data"
    out: str = "runs/d256_l8"
    d: int = 256
    layers: int = 8
    heads: int = 8
    batch: int = 512
    steps: int = 50_000
    lr: float = 6e-4
    wd: float = 0.01
    warmup: int = 500
    value_w: float = 1.0
    n_val: int = 20_000
    eval_every: int = 1000
    ckpt_every: int = 1000
    seed: int = 0


def legal_action_mask(tokens, glob):
    board = chess.Board(None)
    for square, encoded_piece in enumerate(tokens):
        token = int(encoded_piece)
        if token == 0:
            continue
        if token > 12:
            raise ValueError(f"Invalid encoded piece token: {token}")
        color = token <= 6
        piece_type = token if color else token - 6
        board.set_piece_at(square, chess.Piece(piece_type, color))

    board.castling_rights = 0
    for index, square in enumerate((chess.H1, chess.A1, chess.H8, chess.A8)):
        if int(glob[index]):
            board.castling_rights |= chess.BB_SQUARES[square]
    ep_files = np.flatnonzero(np.asarray(glob)[4:12])
    if len(ep_files) > 1:
        raise ValueError("Encoded position has multiple en-passant files")
    if len(ep_files) == 1:
        board.ep_square = chess.square(int(ep_files[0]), 5)

    mask = np.zeros(4096, dtype=np.bool_)
    for move in legal_moves(board):
        mask[move_index(move, False)] = True
    if not mask.any():
        raise ValueError("Encoded position has no legal policy moves")
    return mask


def legal_masks_for(tokens, glob, policy):
    masks = torch.from_numpy(np.stack([
        legal_action_mask(t.numpy(), g.numpy()) for t, g in zip(tokens, glob)
    ]))
    if not masks.gather(1, policy.long().unsqueeze(1)).all().item():
        raise ValueError("Validation policy target is not a legal action")
    return masks


def legal_policy_metrics(logits, targets, legal_masks):
    legal_logits = logits.float().masked_fill(~legal_masks, -torch.inf)
    loss = F.cross_entropy(legal_logits, targets.long(), reduction="sum").item()
    top1 = (legal_logits.argmax(-1) == targets.long()).sum().item()
    return loss, top1


def checkpoint_best_loss(sd, cfg):
    if sd.get("best_value_w") != cfg.value_w:
        return math.inf
    return sd.get("best_val_loss", math.inf)


def check_manifest(manifest):
    if manifest.get("format") != DATA_FORMAT:
        raise ValueError(
            f"Data format is {manifest.get('format')}, expected {DATA_FORMAT}. "
            "Re-run prepare_data.py to rebuild it."
        )


def validate_checkpoint(sd, cfg, manifest):
    old_cfg = sd.get("cfg", {})
    incompatible = {
        key: (old_cfg.get(key), getattr(cfg, key))
        for key in ("d", "layers", "heads", "n_val")
        if key in old_cfg and old_cfg[key] != getattr(cfg, key)
    }
    if incompatible:
        raise ValueError(
            f"Checkpoint does not match current arguments: {incompatible}"
        )
    old_manifest = sd.get("data_manifest")
    if old_manifest is not None and old_manifest != manifest:
        raise ValueError(
            "Checkpoint was trained on different data. "
            "Use a matching --data directory or a new --out directory."
        )


def trim_log(path, step):
    """Drop rows past `step`, and any half-written last line, left by an interrupted run."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        kept = [line for line in f if line.endswith("\n") and int(line.split(",")[0]) <= step]
    with open(path + ".tmp", "w") as f:
        f.writelines(kept)
    os.replace(path + ".tmp", path)


def parse():
    ap = argparse.ArgumentParser()
    for f in fields(Config):
        ap.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    return Config(**vars(ap.parse_args()))


def prefetch(arrs, n_train, batch, start, seed):
    q = queue.Queue(maxsize=8)

    def work():
        s = start
        while True:
            idx = np.sort(np.random.default_rng(seed * 1_000_003 + s).integers(0, n_train, batch))
            q.put(tuple(torch.from_numpy(np.ascontiguousarray(a[idx])) for a in arrs))
            s += 1

    threading.Thread(target=work, daemon=True).start()
    return q


def main():
    cfg = parse()
    if cfg.n_val <= 0:
        raise ValueError("--n_val must be positive")
    if cfg.batch <= 0 or cfg.steps < 0 or cfg.warmup < 0:
        raise ValueError("--batch and --warmup must be positive/non-negative and --steps must be non-negative")
    torch.manual_seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg.out, exist_ok=True)

    def autocast():
        # CPUs without bf16 support run it many times slower than 32-bit.
        return torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda")

    arrs = [np.load(f"{cfg.data}/{n}.npy", mmap_mode="r") for n in ("tokens", "glob", "policy", "value")]
    lengths = [len(a) for a in arrs]
    if len(set(lengths)) != 1:
        raise ValueError(f"Array lengths differ: {dict(zip(('tokens', 'glob', 'policy', 'value'), lengths))}")
    n_train = len(arrs[0]) - cfg.n_val
    if n_train <= 0:
        raise ValueError(
            f"Not enough positions ({len(arrs[0])}) for n_val={cfg.n_val}; "
            "use a smaller --n_val or prepare more data"
        )
    val = [torch.from_numpy(np.array(a[n_train:], copy=True)) for a in arrs]

    with open(f"{cfg.data}/manifest.json") as f:
        manifest = json.load(f)
    check_manifest(manifest)
    for name, expected in manifest.get("hashes", {}).items():
        path = f"{cfg.data}/{name}"
        if not os.path.exists(path):
            raise ValueError(f"Manifest references missing data file: {path}")
        with open(path, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(
                f"Data file failed manifest checksum: {path}. "
                "Re-run prepare_data.py or use the matching manifest."
            )
    legal_val_masks = legal_masks_for(*val[:3])

    model = ChessNet(cfg.d, cfg.layers, cfg.heads).to(dev)
    if dev == "cuda":
        model.compile()  # in place, so checkpoint keys stay the same
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M  device: {dev}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd, betas=(0.9, 0.95))
    step, ck = 0, f"{cfg.out}/last.pt"
    best_ck = f"{cfg.out}/best.pt"
    best_val_loss = math.inf
    if os.path.exists(ck):
        sd = torch.load(ck, map_location=dev, weights_only=True)
        validate_checkpoint(sd, cfg, manifest)
        model.load_state_dict(sd["model"]); opt.load_state_dict(sd["opt"]); step = sd["step"]
        best_val_loss = checkpoint_best_loss(sd, cfg)
        print("resumed from step", step)
    if os.path.exists(best_ck):
        best_sd = torch.load(best_ck, map_location=dev, weights_only=True)
        validate_checkpoint(best_sd, cfg, manifest)
        best_val_loss = min(best_val_loss, checkpoint_best_loss(best_sd, cfg))

    def lr_at(s):
        if s < cfg.warmup:
            return cfg.lr * (s + 1) / cfg.warmup
        p = (s - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    def save(path):
        torch.save({
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "step": step,
            "cfg": asdict(cfg),
            "data_manifest": manifest,
            "best_val_loss": best_val_loss,
            "best_value_w": cfg.value_w,
        }, path + ".tmp")
        os.replace(path + ".tmp", path)

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot = {
            "p_loss": 0., "top1": 0., "v_loss": 0.,
            "legal_p_loss": 0., "legal_top1": 0.,
        }
        n = len(val[0])
        for i in range(0, n, 1024):
            t, g, p, v = (x[i:i + 1024].to(dev) for x in val)
            with autocast():
                lg, vl = model(t, g)
            b = len(t)
            tot["p_loss"] += F.cross_entropy(lg.float(), p.long(), reduction="sum").item()
            tot["top1"] += (lg.argmax(-1) == p.long()).sum().item()
            tot["v_loss"] += F.binary_cross_entropy_with_logits(vl.float(), v, reduction="sum").item()
            legal_loss, legal_top1 = legal_policy_metrics(
                lg, p, legal_val_masks[i:i + b].to(dev)
            )
            tot["legal_p_loss"] += legal_loss
            tot["legal_top1"] += legal_top1
        model.train()
        return {k: x / n for k, x in tot.items()}

    q = prefetch(arrs, n_train, cfg.batch, step, cfg.seed)
    log_path = f"{cfg.out}/log.csv"
    trim_log(log_path, step)
    t0 = time.time()
    with open(log_path, "a") as log:
        while step < cfg.steps:
            for gp in opt.param_groups:
                gp["lr"] = lr_at(step)
            t, g, p, v = (x.to(dev, non_blocking=True) for x in q.get())
            with autocast():
                lg, vl = model(t, g)
            lp = F.cross_entropy(lg.float(), p.long())
            lv = F.binary_cross_entropy_with_logits(vl.float(), v)
            loss = lp + cfg.value_w * lv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 100 == 0:
                print(f"step {step} p_loss {lp.item():.3f} v_loss {lv.item():.3f} {time.time()-t0:.0f}s", flush=True)
            if step % cfg.eval_every == 0 or step == cfg.steps:
                m = evaluate()
                m["val_loss"] = m["p_loss"] + cfg.value_w * m["v_loss"]
                print("VAL", step, {k: round(x, 4) for k, x in m.items()}, flush=True)
                log.write(
                    f"{step},{m['p_loss']},{m['top1']},{m['v_loss']},"
                    f"{m['legal_p_loss']},{m['legal_top1']},{m['val_loss']}\n"
                ); log.flush()
                if m["val_loss"] < best_val_loss:
                    best_val_loss = m["val_loss"]
                    save(best_ck)
            if step % cfg.ckpt_every == 0 or step == cfg.steps:
                save(ck)


if __name__ == "__main__":
    main()