"""Head-to-head: model A vs model B with the official play rules (greedy, top-3, else random).

Each opening is played twice (A as white, then A as black).
Usage (repo root):
  uv run h2h.py --a grpo_model --b base_model --n_openings 50
"""
import argparse, os, sys, time

sys.path.insert(0, os.getcwd())
import chess  # noqa: E402
from chess_hw import load_model  # noqa: E402
from chess_hw.play import ModelPlayer  # noqa: E402
from chess_hw.match import load_openings, select_openings, play_game, score_for  # noqa: E402


def result_of(rec):
    for k in ("result", "outcome"):
        if hasattr(rec, k):
            return getattr(rec, k)
        if isinstance(rec, dict) and k in rec:
            return rec[k]
    raise SystemExit(f"Cannot read the game result from {rec!r}; paste this to Claude.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", default="base_model")
    p.add_argument("--n_openings", type=int, default=50)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    A = ModelPlayer(load_model(args.a, device="cpu"), name=args.a)
    B = ModelPlayer(load_model(args.b, device="cpu"), name=args.b)
    book = load_openings()
    ids = select_openings(args.seed, args.n_openings)
    w = d = l = 0
    t0 = time.time()
    for k, i in enumerate(ids, 1):
        for a_white in (True, False):
            rec = play_game(A, B, book[i], i) if a_white else play_game(B, A, book[i], i)
            s = score_for(result_of(rec), chess.WHITE if a_white else chess.BLACK)
            w += s == 1.0; d += s == 0.5; l += s == 0.0
        if k % 10 == 0:
            print(f"{k}/{len(ids)} openings: {args.a} W {w} D {d} L {l}  "
                  f"score {(w + 0.5 * d) / (w + d + l):.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    n = w + d + l
    print(f"\n{args.a} vs {args.b}: W {w} D {d} L {l}  score {(w + 0.5 * d) / n:.3f} over {n} games")


if __name__ == "__main__":
    main()
