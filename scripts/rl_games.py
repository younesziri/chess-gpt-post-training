"""Game-level RL (GRPO over full games) against model opponents. Runs well on a GPU.

Each iteration plays --openings book openings x --group games each, in parallel:
  - the policy (your model) plays one colour, sampling its moves among LEGAL moves
    (temperature --temperature);
  - the opponent (one of --opponents, e.g. base_model) plays exactly like play.py:
    greedy, top-1/2/3 if legal, else a random legal move.
Reward per game, from the policy's side: win 1, draw 0.5 (incl. the 250-ply cap), loss 0.
Advantage = reward - mean reward of the games from the same opening (GRPO group baseline),
divided by the group std. Every policy move of a game gets its game's advantage.
Loss = -mean(A * log pi_full(move | history)) + beta * KL(pi || pi_ref), where pi_full is
the unmasked softmax, so raising a legal move's probability also raises legality.

Usage (repo root):
  python rl_games.py --init base_model --opponents engine:1 engine:2 engine:3 base_model \
                     --iters 60 --out rl_model
The log line after each iteration shows the score vs each opponent: it IS a running
evaluation against base. Checkpoints every --save_every iterations.
"""
import argparse, gzip, os, random, re, sys, time

import chess
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from chess_hw import load_model, save_model, ChessTokenizer  # noqa: E402

MAX_PLIES = 250
UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")


def load_openings(path, min_len=4):
    out = []
    with gzip.open(path, "rt") as f:
        for line in f:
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
                board.push(mv); ok.append(mv.uci())
            if len(ok) >= min_len:
                out.append(ok)
    return out


def move_vocab(tok):
    sqs = [f + r for f in "abcdefgh" for r in "12345678"]
    m2i = {}
    for a in sqs:
        for b in sqs:
            df, dr = abs(ord(a[0]) - ord(b[0])), abs(int(a[1]) - int(b[1]))
            if a == b or not (df == 0 or dr == 0 or df == dr or {df, dr} == {1, 2}):
                continue
            cands = [a + b]
            if dr == 1 and df <= 1 and (a[1], b[1]) in (("7", "8"), ("2", "1")):
                cands += [a + b + q for q in "qrbn"]
            for u in cands:
                try:
                    m2i[u] = tok.encode([u])[-1]
                except Exception:
                    pass
    return m2i


def batch_last_logits(model, tok, histories, device):
    seqs = [tok.encode(h) for h in histories]
    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    for b, s in enumerate(seqs):
        x[b, : len(s)] = torch.tensor(s)
    idx = torch.tensor([len(s) - 1 for s in seqs], device=device)
    return model(x.to(device)).float()[torch.arange(len(seqs), device=device), idx]


@torch.no_grad()
def play_batch(policy, opponents, tok, m2i, openings, args, device):
    """Returns list of games: dict(moves, start, color, result, opp)."""
    games = []
    for op in random.choices(openings, k=args.openings):
        color = random.choice([chess.WHITE, chess.BLACK])
        opp = random.randrange(len(opponents))
        for _ in range(args.group):
            b = chess.Board()
            for m in op:
                b.push_uci(m)
            games.append(dict(board=b, moves=list(op), start=len(op), color=color, opp=opp))
    active = list(range(len(games)))
    while active:
        # policy to move
        pol = [g for g in active if games[g]["board"].turn == games[g]["color"]]
        if pol:
            logits = batch_last_logits(policy, tok, [games[g]["moves"] for g in pol], device)
            for k, g in enumerate(pol):
                b = games[g]["board"]
                legal = [(m2i[mv.uci()], mv) for mv in b.legal_moves if mv.uci() in m2i]
                ids = torch.tensor([i for i, _ in legal], device=device)
                p = F.softmax(logits[k, ids] / args.temperature, -1)
                mv = legal[torch.multinomial(p, 1).item()][1]
                b.push(mv); games[g]["moves"].append(mv.uci())
        # opponents to move (grouped per opponent model)
        for o, (kind, opp_model) in enumerate(opponents):
            idx = [g for g in active if games[g]["board"].turn != games[g]["color"]
                   and games[g]["opp"] == o and not games[g]["board"].is_game_over(claim_draw=True)]
            if not idx:
                continue
            if kind == "engine":
                for g in idx:
                    b = games[g]["board"]
                    mv = opp_model.best_move(b) or random.choice(list(b.legal_moves))
                    b.push(mv); games[g]["moves"].append(mv.uci())
                continue
            logits = batch_last_logits(opp_model, tok, [games[g]["moves"] for g in idx], device)
            top3 = logits.topk(3, -1).indices.tolist()
            for k, g in enumerate(idx):
                b = games[g]["board"]
                legal = {m2i.get(mv.uci()): mv for mv in b.legal_moves}
                mv = next((legal[i] for i in top3[k] if i in legal), None) or random.choice(list(b.legal_moves))
                b.push(mv); games[g]["moves"].append(mv.uci())
        active = [g for g in active if not games[g]["board"].is_game_over(claim_draw=True)
                  and len(games[g]["moves"]) < MAX_PLIES]
    for g in games:
        b = g["board"]
        if b.is_checkmate():
            g["result"] = 0.0 if b.turn == g["color"] else 1.0   # side to move is mated
        else:
            g["result"] = 0.5
        del g["board"]
    return games


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True)
    p.add_argument("--ref", default=None, help="KL reference (default: --init)")
    p.add_argument("--opponents", nargs="+", default=["base_model"],
                   help="model dirs and/or engine:1 engine:2 engine:3 (course engine levels)")
    p.add_argument("--out", default="rl_model")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--openings", type=int, default=16, help="openings per iteration")
    p.add_argument("--group", type=int, default=4, help="games per opening")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.1, help="KL weight")
    p.add_argument("--minibatch", type=int, default=16, help="games per backward pass")
    p.add_argument("--save_every", type=int, default=20)
    p.add_argument("--book", default="chess_hw/openings.txt.gz")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = p.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)
    dev = args.device

    tok = ChessTokenizer()
    if len(tok.encode(["e2e4"])) != 2:
        sys.exit("tok.encode(['e2e4']) should be [BOS, move].")
    m2i = move_vocab(tok)
    openings = load_openings(args.book)
    print(f"{len(openings)} openings, {len(m2i)} move tokens, device {dev}")

    policy = load_model(args.init, device=dev)
    ref = load_model(args.ref or args.init, device=dev).eval()
    opps = []
    for o in args.opponents:
        if o.startswith("engine:"):
            from chess_hw.engine import Engine
            opps.append(("engine", Engine(level=int(o.split(":")[1]))))
        else:
            m = load_model(o, device=dev).eval()
            for q in m.parameters():
                q.requires_grad_(False)
            opps.append(("model", m))
    for q in ref.parameters():
        q.requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)

    t0 = time.time()
    for it in range(1, args.iters + 1):
        policy.eval()
        games = play_batch(policy, opps, tok, m2i, openings, args, dev)
        R = torch.tensor([g["result"] for g in games]).view(args.openings, args.group)
        A = ((R - R.mean(1, keepdim=True)) / (R.std(1, keepdim=True) + 1e-6)).view(-1).tolist()

        policy.train()
        opt.zero_grad(set_to_none=True)
        n_moves = sum(len(range(g["start"], len(g["moves"])))  for g in games) / 2
        kl_tot = 0.0
        for s in range(0, len(games), args.minibatch):
            chunk = list(range(s, min(s + args.minibatch, len(games))))
            seqs = [tok.encode(games[g]["moves"][:-1]) if len(games[g]["moves"]) > games[g]["start"]
                    else None for g in chunk]
            chunk = [g for g, q in zip(chunk, seqs) if q is not None]
            seqs = [q for q in seqs if q is not None]
            if not seqs:
                continue
            T = max(len(q) for q in seqs)
            x = torch.zeros(len(seqs), T, dtype=torch.long)
            for b, q in enumerate(seqs):
                x[b, : len(q)] = torch.tensor(q)
            x = x.to(dev)
            logp = F.log_softmax(policy(x).float(), -1)
            with torch.no_grad():
                ref_logp = F.log_softmax(ref(x).float(), -1)
            rows, cols, acts, adv = [], [], [], []
            for b, g in enumerate(chunk):
                gm = games[g]
                for i in range(gm["start"], len(gm["moves"])):
                    mover = chess.WHITE if i % 2 == 0 else chess.BLACK
                    if mover == gm["color"] and gm["moves"][i] in m2i:
                        rows.append(b); cols.append(i); acts.append(m2i[gm["moves"][i]]); adv.append(A[g])
            if not rows:
                continue
            rows_t, cols_t = torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)
            lp = logp[rows_t, cols_t]                                   # (N, V)
            pg = -(torch.tensor(adv, device=dev) * lp.gather(1, torch.tensor(acts, device=dev)[:, None])[:, 0]).sum()
            kl = (lp.exp() * (lp - ref_logp[rows_t, cols_t])).sum(-1).sum()
            loss = (pg + args.beta * kl) / max(1.0, n_moves)
            loss.backward()
            kl_tot += kl.item()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        per_opp = {}
        for g in games:
            per_opp.setdefault(args.opponents[g["opp"]], []).append(g["result"])
        msg = " | ".join(f"vs {k}: {sum(v)/len(v):.3f} ({len(v)})" for k, v in per_opp.items())
        print(f"iter {it}/{args.iters} {msg} | kl/move {kl_tot/max(1,n_moves):.4f} "
              f"| {(time.time()-t0)/60:.1f} min", flush=True)
        if it % args.save_every == 0 and it < args.iters:
            save_model(policy, f"{args.out}_it{it}")
    save_model(policy, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
