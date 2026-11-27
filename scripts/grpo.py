"""GRPO on chess positions, starting from the distilled model.

For each position (a move history taken from the generated games), the policy samples
--group moves. Each sampled move gets a reward:
    illegal move              -> --illegal_reward (default -1)
    checkmate                 -> 1
    draw (stalemate, ...)     -> 0.5
    otherwise                 -> win probability for the mover, from Stockfish's evaluation
                                 of the position after the move: 1 / (1 + exp(-cp / 400))
Advantage = (reward - group mean) / (group std + 1e-6)   (GRPO: no value network)
Loss      = -mean(advantage * log pi(move | history)) + beta * KL(pi || pi_ref)
pi_ref is a frozen copy of the starting model (your distilled model).

Usage (from the repo root):
  uv run grpo.py --init sft_kl03 --data data/round1.jsonl --out grpo_model --steps 300
Checkpoints are saved every --save_every steps (grpo_model_step100, ...) so you can
evaluate an earlier one if a later one gets worse.
"""
import argparse, json, math, os, random, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from chess_hw import load_model, save_model, ChessTokenizer  # noqa: E402

MAX_TOKENS = 256


def load_positions(paths):
    pos = []
    for path in paths:
        with open(path) as f:
            for line in f:
                try:
                    g = json.loads(line)
                except json.JSONDecodeError:
                    continue
                moves = g["moves"][: MAX_TOKENS - 2]
                for i in range(g["start"], len(moves)):
                    pos.append(moves[:i])
    return pos


class Rewarder:
    def __init__(self, path, n, depth, illegal):
        self.engines = []
        for _ in range(n):
            e = chess.engine.SimpleEngine.popen_uci(path)
            try:
                e.configure({"Threads": 1, "Hash": 16})
            except Exception:
                pass
            self.engines.append(e)
        self.limit = chess.engine.Limit(depth=depth)
        self.illegal = illegal
        self.pool = ThreadPoolExecutor(n)

    def _score(self, engine, history, uci):
        board = chess.Board()
        for m in history:
            board.push_uci(m)
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            return self.illegal
        if mv not in board.legal_moves:
            return self.illegal
        mover = board.turn
        board.push(mv)
        if board.is_checkmate():
            return 1.0
        if board.is_game_over(claim_draw=True):
            return 0.5
        info = engine.analyse(board, self.limit)
        if "score" not in info:
            return 0.5
        cp = info["score"].pov(mover).score(mate_score=10000)
        return 1.0 / (1.0 + math.exp(-max(-4000, min(4000, cp)) / 400.0))

    def _chunk(self, k, jobs):
        return [self._score(self.engines[k], h, u) for h, u in jobs]

    def __call__(self, jobs):
        n = len(self.engines)
        chunks = [jobs[k::n] for k in range(n)]
        outs = list(self.pool.map(self._chunk, range(n), chunks))
        res = [None] * len(jobs)
        for k, out in enumerate(outs):
            res[k::n] = out
        return res

    def close(self):
        for e in self.engines:
            e.quit()


def last_logits(model, tok, histories, device):
    seqs = [tok.encode(h) for h in histories]          # [BOS, m1..mn]; predict at index n
    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    for b, s in enumerate(seqs):
        x[b, : len(s)] = torch.tensor(s)
    idx = torch.tensor([len(s) - 1 for s in seqs], device=device)
    logits = model(x.to(device)).float()
    return logits[torch.arange(len(seqs), device=device), idx]   # (B, V)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True, help="start model (your distilled model)")
    p.add_argument("--ref", default=None, help="KL reference (default: --init)")
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", default="grpo_model")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch_positions", type=int, default=32)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.05, help="KL weight")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--depth", type=int, default=6, help="Stockfish depth for rewards")
    p.add_argument("--illegal_reward", type=float, default=-1.0)
    p.add_argument("--engines", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--stockfish", default=shutil.which("stockfish") or "stockfish")
    p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = p.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)

    tok = ChessTokenizer()
    if len(tok.encode(["e2e4"])) != 2:
        sys.exit("tok.encode(['e2e4']) should be [BOS, move]; adapt last_logits().")
    model = load_model(args.init, device=args.device); model.train()
    ref = load_model(args.ref or args.init, device=args.device); ref.eval()
    for q in ref.parameters():
        q.requires_grad_(False)

    # id -> uci for every token that encodes a move (all queen/knight-geometry moves + promotions)
    id2uci = {}
    files, sqs = "abcdefgh", [f + r for f in "abcdefgh" for r in "12345678"]
    cands = set()
    for a in sqs:
        for b in sqs:
            df, dr = abs(ord(a[0]) - ord(b[0])), abs(int(a[1]) - int(b[1]))
            if a != b and (df == 0 or dr == 0 or df == dr or {df, dr} == {1, 2}):
                cands.add(a + b)
                if dr == 1 and df <= 1 and (a[1], b[1]) in (("7", "8"), ("2", "1")):
                    cands.update(a + b + q for q in "qrbn")
    for u in cands:
        try:
            id2uci.setdefault(tok.encode([u])[-1], u)
        except Exception:
            pass
    positions = load_positions(args.data)
    print(f"{len(positions)} positions, {len(id2uci)} move tokens")

    rewarder = Rewarder(args.stockfish, args.engines, args.depth, args.illegal_reward)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    t0, log = time.time(), {"r": 0, "legal": 0, "kl": 0, "greedy_legal": 0, "n": 0}
    try:
        for step in range(1, args.steps + 1):
            hist = random.sample(positions, args.batch_positions)
            logits = last_logits(model, tok, hist, args.device) / args.temperature
            logp = F.log_softmax(logits, -1)
            with torch.no_grad():
                acts = torch.multinomial(logp.exp(), args.group, replacement=True)  # (B, G)
                greedy = logits.argmax(-1).tolist()
            # rewards (cache duplicates within a position)
            jobs, keys = [], {}
            for b, h in enumerate(hist):
                for a in acts[b].tolist() + [greedy[b]]:
                    if (b, a) not in keys:
                        keys[(b, a)] = len(jobs)
                        jobs.append((h, id2uci.get(a, "0000")))
            scores = rewarder(jobs)
            R = torch.tensor([[scores[keys[(b, a)]] for a in acts[b].tolist()]
                              for b in range(len(hist))], device=args.device)
            A = (R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-6)

            pg = -(A * logp.gather(1, acts)).mean()
            ref_logp = F.log_softmax(last_logits(ref, tok, hist, args.device) / args.temperature, -1)
            kl = (logp.exp() * (logp - ref_logp)).sum(-1).mean()
            loss = pg + args.beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            log["r"] += R.mean().item(); log["legal"] += (R > args.illegal_reward).float().mean().item()
            log["kl"] += kl.item(); log["n"] += 1
            log["greedy_legal"] += sum(scores[keys[(b, greedy[b])]] > args.illegal_reward
                                       for b in range(len(hist))) / len(hist)
            if step % 10 == 0:
                n = log["n"]
                print(f"step {step}/{args.steps} reward {log['r']/n:.3f} sample_legal {log['legal']/n:.3f} "
                      f"greedy_legal {log['greedy_legal']/n:.3f} kl {log['kl']/n:.4f} "
                      f"({(time.time()-t0)/60:.1f} min)", flush=True)
                log = {k: 0 for k in log}
            if step % args.save_every == 0 and step < args.steps:
                save_model(model, f"{args.out}_step{step}")
        save_model(model, args.out)
        print("saved", args.out)
    finally:
        rewarder.close()


if __name__ == "__main__":
    main()
