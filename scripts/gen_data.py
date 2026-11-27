"""Generate training games labelled by Stockfish.

Each game starts from an opening of the course book (chess_hw/openings.txt.gz), then
is played out. At every position we record Stockfish's best move (the label). The move
actually played is a random legal move with probability --eps (varied, imperfect
positions); otherwise Stockfish's move, except in a fraction --model_frac of the games
where a model (--policy) plays one side or both sides, exactly like play.py does
(top-1/2/3 legal, else random). Model-vs-model games give the kind of positions the
tournament produces; model-vs-Stockfish games cover what YOUR model reaches (DAgger).

Output: JSONL, one game per line: {"moves": [...], "labels": [...], "start": k}
  labels[i] = Stockfish best move after moves[:i]; positions i < start are the opening.

Usage (from the repo root):
  uv run gen_data.py --n_games 1500 --workers 8 --policy base_model --model_frac 0.7 \
                     --out data/round1.jsonl
  uv run gen_data.py --n_games 1000 --workers 8 --policy sft_model --model_frac 1.0 \
                     --out data/round2.jsonl          # optional 2nd round, on YOUR model
"""
import argparse, gzip, json, os, random, re, shutil, sys, time
import multiprocessing as mp

import chess
import chess.engine

UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
MAX_PLIES = 250


def _parse_line(line, min_len):
    """Accepts UCI ('e2e4 e7e5 ...') or SAN ('1. e4 e5 2. Nf3 ...') move lists."""
    board, ok = chess.Board(), []
    for t in re.split(r"[\s,;]+", line.strip()):
        if not t or re.match(r"^\d+\.+$", t):
            continue
        t = re.sub(r"^\d+\.+", "", t)
        try:
            mv = chess.Move.from_uci(t) if UCI_RE.match(t) else board.parse_san(t)
        except ValueError:
            break
        if mv not in board.legal_moves:
            break
        board.push(mv)
        ok.append(mv.uci())
    return ok if len(ok) >= min_len else None


def load_openings(path, min_len=4):
    openings = []
    with gzip.open(path, "rt") as f:
        for line in f:
            o = _parse_line(line, min_len)
            if o:
                openings.append(o)
    return openings


# ---------------------------------------------------------------- worker state
_W = {}


def _init_worker(args):
    _W["args"] = args
    eng = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    try:
        eng.configure({"Threads": 1, "Hash": 16})
    except Exception:
        pass
    _W["engine"] = eng
    _W["policy"] = None
    if args.policy:
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, os.getcwd())
        from chess_hw import load_model, ChessTokenizer
        model = load_model(args.policy, device="cpu")
        model.eval()
        _W["policy"] = (model, ChessTokenizer(), {})


def _tok_id(tok, cache, uci):
    if uci not in cache:
        try:
            cache[uci] = tok.encode([uci])[-1]
        except Exception:
            cache[uci] = None
    return cache[uci]


def _model_move(board, moves):
    """Same rule as play.py: greedy, try top-3, else random legal."""
    import torch
    model, tok, cache = _W["policy"]
    with torch.no_grad():
        ids = torch.tensor([tok.encode(moves)])
        logits = model(ids)[0, -1]
    legal = {}
    for mv in board.legal_moves:
        i = _tok_id(tok, cache, mv.uci())
        if i is not None:
            legal[i] = mv
    for i in torch.topk(logits, 3).indices.tolist():
        if i in legal:
            return legal[i]
    return random.choice(list(board.legal_moves))


def _play_game(job):
    seed, opening, model_color = job
    rng = random.Random(seed)
    args, eng = _W["args"], _W["engine"]
    board = chess.Board()
    for t in opening:
        board.push_uci(t)
    moves, labels = list(opening), [None] * len(opening)
    limit = chess.engine.Limit(depth=args.depth)
    while not board.is_game_over(claim_draw=True) and len(moves) < MAX_PLIES:
        best = eng.play(board, limit).move
        labels.append(best.uci())
        is_model = model_color == "both" or (model_color is not None and board.turn == model_color)
        if rng.random() < args.eps:
            mv = rng.choice(list(board.legal_moves))
        elif is_model:
            mv = _model_move(board, moves)
        else:
            mv = best
        board.push(mv)
        moves.append(mv.uci())
    return {"moves": moves, "labels": labels, "start": len(opening),
            "result": board.result(claim_draw=True)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_games", type=int, default=2000)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--depth", type=int, default=8, help="Stockfish label depth")
    p.add_argument("--eps", type=float, default=0.1, help="prob. of a random move")
    p.add_argument("--policy", default=None, help="model dir playing one side (optional)")
    p.add_argument("--model_frac", type=float, default=0.0,
                   help="fraction of games where the --policy model plays")
    p.add_argument("--both_frac", type=float, default=0.5,
                   help="among those, fraction where it plays BOTH sides (tournament-like positions)")
    p.add_argument("--openings", default="chess_hw/openings.txt.gz")
    p.add_argument("--stockfish", default=shutil.which("stockfish") or "stockfish")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--out", default="data/round1.jsonl")
    args = p.parse_args()

    if args.model_frac > 0 and not args.policy:
        sys.exit("--model_frac > 0 needs --policy <model dir>")
    openings = load_openings(args.openings)
    print(f"{len(openings)} openings loaded from {args.openings}")
    if not openings:
        sys.exit("Could not parse any opening; check the file format.")

    rng = random.Random(args.seed)
    jobs = []
    for g in range(args.n_games):
        color = None
        if rng.random() < args.model_frac:
            color = "both" if rng.random() < args.both_frac else rng.choice([chess.WHITE, chess.BLACK])
        jobs.append((args.seed * 100003 + g, rng.choice(openings), color))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0, n_pos = time.time(), 0
    with mp.get_context("spawn").Pool(args.workers, _init_worker, (args,)) as pool, \
            open(args.out, "w") as f:
        for k, game in enumerate(pool.imap_unordered(_play_game, jobs, chunksize=4), 1):
            f.write(json.dumps(game) + "\n")
            n_pos += len(game["moves"]) - game["start"]
            if k % 50 == 0 or k == len(jobs):
                el = time.time() - t0
                print(f"{k}/{len(jobs)} games, {n_pos} positions, "
                      f"{el/60:.1f} min, ETA {el/k*(len(jobs)-k)/60:.1f} min", flush=True)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
