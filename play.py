"""Searchless strength test: net plays argmax-legal-move vs Stockfish (UCI_Elo limited).
Usage: uv run play.py runs/d256_l8/last.pt --elo 1500 --games 20
Stockfish can be installed from PATH, /usr/games/stockfish, or tools/stockfish/.
"""
import argparse, math, shutil
from pathlib import Path
import chess, chess.engine
import torch
from encoding import encode_board, move_index
from model import ChessNet


@torch.no_grad()
def pick_move(model, board, dev):
    t, g, flip = encode_board(board)
    logits, _ = model(torch.from_numpy(t)[None].to(dev), torch.from_numpy(g)[None].to(dev))
    logits = logits[0].float().cpu().numpy()
    best, bs = None, -1e18
    for m in board.legal_moves:
        if m.promotion and m.promotion != chess.QUEEN:
            continue  # policy head has no underpromotion; always promote to queen
        s = logits[move_index(m, flip)]
        if s > bs:
            best, bs = m, s
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--elo", type=int, default=1500)
    ap.add_argument("--games", type=int, default=20); ap.add_argument("--max_plies", type=int, default=300)
    ap.add_argument("--sf_time", type=float, default=0.05)
    ap.add_argument("--stockfish", help="Path to Stockfish executable")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--openings", help="Optional text file containing one FEN per line")
    a = ap.parse_args()
    if a.games <= 0 or a.max_plies <= 0 or a.sf_time <= 0:
        ap.error("--games and --max_plies must be positive and --sf_time must be > 0")
    openings = None
    if a.openings:
        with open(a.openings) as f:
            openings = [line.strip() for line in f if line.strip()]
        if not openings:
            ap.error("--openings contained no FENs")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sd = torch.load(a.ckpt, map_location=dev, weights_only=True)
    c = sd["cfg"]
    model = ChessNet(c["d"], c["layers"], c["heads"]).to(dev)
    model.load_state_dict(sd["model"]); model.eval()

    bundled_stockfish = (
        Path(__file__).resolve().parent
        / "tools/stockfish/stockfish/stockfish-linux-x86-64-universal"
    )
    stockfish = a.stockfish or shutil.which("stockfish")
    if stockfish is None and bundled_stockfish.is_file():
        stockfish = str(bundled_stockfish)
    if stockfish is None and shutil.which("/usr/games/stockfish"):
        stockfish = "/usr/games/stockfish"
    if stockfish is None:
        ap.error("Stockfish not found; install it (apt-get install stockfish) or add it to PATH")

    sf = chess.engine.SimpleEngine.popen_uci(stockfish)
    try:
        sf.configure({"UCI_LimitStrength": True, "UCI_Elo": a.elo})
        score = wins = draws = losses = 0.0
        rng = __import__("random").Random(a.seed)
        for i in range(a.games):
            net_white = i % 2 == 0
            if openings:
                fen = openings[rng.randrange(len(openings))]
                board = chess.Board(fen)
            else:
                board = chess.Board()
            while not board.is_game_over(claim_draw=True) and board.ply() < a.max_plies:
                if (board.turn == chess.WHITE) == net_white:
                    board.push(pick_move(model, board, dev))
                else:
                    board.push(sf.play(board, chess.engine.Limit(time=a.sf_time)).move)
            res = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
            s = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
            net_score = s if net_white else 1 - s
            score += net_score
            wins += net_score == 1.0
            draws += net_score == 0.5
            losses += net_score == 0.0
            print(f"game {i+1} net_white={net_white} result={res} running_score={score}/{i+1}", flush=True)
    finally:
        sf.quit()
    p = min(max(score / a.games, 0.01), 0.99)
    z = 1.96
    low = min(max(p - z * math.sqrt(p * (1 - p) / a.games), 0.01), 0.99)
    high = min(max(p + z * math.sqrt(p * (1 - p) / a.games), 0.01), 0.99)
    elo = a.elo + 400 * math.log10(p / (1 - p))
    elo_low = a.elo + 400 * math.log10(low / (1 - low))
    elo_high = a.elo + 400 * math.log10(high / (1 - high))
    print(f"record W-D-L={wins:.0f}-{draws:.0f}-{losses:.0f}")
    print(f"score {score}/{a.games} ({p:.1%}); Elo vs SF({a.elo}): {elo:.0f} "
          f"(95% score interval: {elo_low:.0f}-{elo_high:.0f})")


if __name__ == "__main__":
    main()