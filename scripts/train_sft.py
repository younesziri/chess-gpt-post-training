"""Distil Stockfish into the chess GPT (SFT) while pushing probability mass onto legal moves.

Loss at every non-opening position i of a game:
    CE(logits_i, stockfish_best_i)  +  lam_legal * ( -log P(legal move | history) )
One forward pass per game gives the predictions for all its positions (causal model);
games are right-padded, and padded positions are masked out of the loss.

Usage (from the repo root):
  uv run train_sft.py --data data/round1.jsonl --init base_model --out sft_model
  uv run train_sft.py --data data/round1.jsonl data/round2.jsonl --init sft_model --out sft_model2
"""
import argparse, json, math, os, random, sys, time

import chess
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())
from chess_hw import load_model, save_model, ChessTokenizer  # noqa: E402

MAX_TOKENS = 256


def build_examples(paths, tok):
    """-> list of (input_ids[T], targets[T] (-1 = ignore), legal_ids list[T])."""
    probe = tok.encode(["e2e4"])
    if len(probe) != 2:
        sys.exit(f"tok.encode(['e2e4']) returned {probe}: expected [BOS, move]. Adapt build_examples.")
    cache = {}

    def tid(u):
        if u not in cache:
            try:
                cache[u] = tok.encode([u])[-1]
            except Exception:
                cache[u] = None
        return cache[u]

    examples, skipped = [], 0
    for path in paths:
        with open(path) as f:
            for line in f:
                try:
                    g = json.loads(line)
                except json.JSONDecodeError:      # e.g. last line cut by Ctrl-C
                    continue
                moves = g["moves"][: MAX_TOKENS - 1]
                ids = tok.encode(moves)            # [BOS, m1..mn]; position i predicts move i
                n = len(moves)
                targets, legal = [-1] * n, [None] * n
                board = chess.Board()
                for i in range(n):
                    if i >= g["start"] and g["labels"][i] is not None:
                        t = tid(g["labels"][i])
                        lids = [x for x in (tid(m.uci()) for m in board.legal_moves) if x is not None]
                        if t is not None and lids:
                            targets[i], legal[i] = t, lids
                        else:
                            skipped += 1
                    board.push_uci(moves[i])
                if any(t >= 0 for t in targets):
                    examples.append((ids[:n], targets, legal))
    print(f"{len(examples)} games, {sum(sum(t >= 0 for t in e[1]) for e in examples)} positions"
          f" ({skipped} skipped)")
    return examples


def collate(batch, vocab, device):
    T = max(len(e[0]) for e in batch)
    B = len(batch)
    x = torch.zeros(B, T, dtype=torch.long)
    y = torch.full((B, T), -1, dtype=torch.long)
    legal = torch.zeros(B, T, vocab, dtype=torch.bool)
    for b, (ids, tg, lg) in enumerate(batch):
        x[b, : len(ids)] = torch.tensor(ids)
        y[b, : len(tg)] = torch.tensor(tg)
        for i, l in enumerate(lg):
            if l:
                legal[b, i, l] = True
    return x.to(device), y.to(device), legal.to(device)


def step_loss(model, x, y, legal, lam_legal, ref=None, kl=0.0):
    logits = model(x).float()                      # (B, T, V)
    mask = y >= 0
    lg, tg, lm = logits[mask], y[mask], legal[mask]
    ce = F.cross_entropy(lg, tg)
    logp = F.log_softmax(lg, -1)
    legal_logp = torch.logsumexp(logp.masked_fill(~lm, -1e9), -1)
    loss = ce + lam_legal * (-legal_logp.mean())
    if ref is not None and kl > 0:                 # KL(ref || model): stay close to the base model
        with torch.no_grad():
            ref_logp = F.log_softmax(ref(x).float()[mask], -1)
        loss = loss + kl * (ref_logp.exp() * (ref_logp - logp)).sum(-1).mean()
    with torch.no_grad():
        top1 = lg.argmax(-1)
        acc = (top1 == tg).float().mean().item()
        top1_legal = lm.gather(1, top1[:, None]).float().mean().item()
        top3 = lg.topk(3, -1).indices
        any3_legal = lm.gather(1, top3).any(-1).float().mean().item()
    return loss, dict(ce=ce.item(), acc=acc, top1_legal=top1_legal, top3_legal=any3_legal)


def evaluate(model, examples, args, vocab, device):
    model.eval()
    tot, n = {}, 0
    with torch.no_grad():
        for k in range(0, len(examples), args.batch_size):
            x, y, legal = collate(examples[k:k + args.batch_size], vocab, device)
            _, m = step_loss(model, x, y, legal, args.lam_legal)
            for kk, v in m.items():
                tot[kk] = tot.get(kk, 0) + v
            n += 1
    model.train()
    return {k: round(v / n, 4) for k, v in tot.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--init", default="base_model")
    p.add_argument("--out", default="sft_model")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--lam_legal", type=float, default=1.0)
    p.add_argument("--kl", type=float, default=0.0,
                   help="weight of KL(ref || model); >0 keeps more of the base model's play")
    p.add_argument("--ref", default="base_model")
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = p.parse_args()
    random.seed(args.seed); torch.manual_seed(args.seed)

    tok = ChessTokenizer()
    model = load_model(args.init, device=args.device)
    model.train()
    ref = None
    if args.kl > 0:
        ref = load_model(args.ref, device=args.device)
        ref.eval()
        for q in ref.parameters():
            q.requires_grad_(False)
    with torch.no_grad():
        vocab = model(torch.tensor([tok.encode(["e2e4"])], device=args.device)).shape[-1]

    ex = build_examples(args.data, tok)
    random.shuffle(ex)
    n_val = max(1, int(len(ex) * args.val_frac))
    val, train = ex[:n_val], ex[n_val:]
    print("val before training:", evaluate(model, val, args, vocab, args.device))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(train) / args.batch_size)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))

    best, step, t0 = None, 0, time.time()
    for ep in range(args.epochs):
        random.shuffle(train)
        for k in range(0, len(train), args.batch_size):
            x, y, legal = collate(train[k:k + args.batch_size], vocab, args.device)
            loss, m = step_loss(model, x, y, legal, args.lam_legal, ref, args.kl)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step}/{steps} loss {loss.item():.3f} acc {m['acc']:.3f} "
                      f"top1_legal {m['top1_legal']:.3f} ({(time.time()-t0)/60:.1f} min)", flush=True)
        v = evaluate(model, val, args, vocab, args.device)
        print(f"== epoch {ep} val:", v, flush=True)
        if best is None or v["acc"] > best:
            best = v["acc"]
            save_model(model, args.out)
            print("saved", args.out)


if __name__ == "__main__":
    main()
