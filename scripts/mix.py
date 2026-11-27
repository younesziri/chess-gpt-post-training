"""Weight interpolation (WiSE-FT): out = alpha * A + (1 - alpha) * B.

Usage (repo root):
  uv run mix.py --a grpo_model --b base_model --alpha 0.7 --out mix07
"""
import argparse, os, sys

import torch

sys.path.insert(0, os.getcwd())
from chess_hw import load_model, save_model  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--a", required=True)
p.add_argument("--b", default="base_model")
p.add_argument("--alpha", type=float, default=0.7, help="weight of model A")
p.add_argument("--out", required=True)
args = p.parse_args()

A = load_model(args.a, device="cpu")
B = load_model(args.b, device="cpu")
sb = B.state_dict()
mixed = {k: (args.alpha * v.float() + (1 - args.alpha) * sb[k].float()).to(v.dtype)
         if torch.is_floating_point(v) else v
         for k, v in A.state_dict().items()}
A.load_state_dict(mixed)
save_model(A, args.out)
print(f"saved {args.out} = {args.alpha} * {args.a} + {1 - args.alpha:.2f} * {args.b}")
