# Post-training a tiny chess GPT: Stockfish distillation, then GRPO

A 946k-parameter GPT that plays chess from the move list alone, post-trained to play better. Supervised distillation from Stockfish barely helped; reinforcement learning (GRPO, with Stockfish as the reward) did. This repo contains my training scripts, the results of every variant I tried, and what I learned from the ones that failed.

**Headline:** on the course's held-out evaluation openings, the score against the reference engine went from **0.088 (base) to 0.132**. On my own 300-game evaluation, the best run reaches 0.162, but it plays slightly worse than the base model head to head (0.415).

## The task

This started as the post-training homework of the *Foundations of Large Language Models* course (MVA, ENS Paris-Saclay, 2026). The course provides the model, the inference code and the evaluation: [nathanael-fijalkow/chess-post-training](https://huggingface.co/spaces/nathanael-fijalkow/chess-post-training). Only the weights can be changed.

- **Model:** GPT-style, 4 layers, 946,816 parameters, pre-trained on 940k Lichess games to predict the next move. Vocabulary: 1,968 UCI moves plus special tokens.
- **Input:** `[BOS] e2e4 e7e5 g1f3 ...`, the full move history. **The model never sees the board**: it has to track the position internally, and an illegal move is an error in that internal state.
- **Decoding (fixed):** greedy. If the top move is illegal, try the 2nd, then the 3rd; if all three are illegal, play a random legal move.
- **Evaluation:** games against a deterministic alpha-beta engine at depth 1, 2 and 3, from 8-ply book openings, each played with both colours. Score per level = (wins + 0.5 × draws) / games; the metric is the mean over the three levels.

## Method

### 1. Data: games labelled by Stockfish (`gen_data.py`)
Games from the course's opening book. In 70% of them the base model plays one side or both sides (so the positions look like the ones it actually reaches); otherwise Stockfish plays. 10% of moves are random, for variety. Every position is labelled with Stockfish's best move.

I generated three rounds: 1,200 games labelled at depth 8, then 5,000 and 3,000 games at depth 10. The final model uses the first two (6,200 games) for distillation, and positions from the first round (about 99,000) for GRPO. Adding the third round didn't help (see the variants table below).

### 2. Distillation (`train_sft.py`)
Cross-entropy towards Stockfish's move, plus a legality term, −log P(legal move), which pushes probability mass onto legal moves because three illegal guesses in a row trigger a random move. Optional KL penalty to the base model.

### 3. GRPO on positions (`grpo.py`)
Starting from the distilled model, for each position sampled from the generated games:
- the policy samples **8 moves**;
- **reward**: −1 for an illegal move, 1 for a checkmate, 0.5 for a draw, otherwise Stockfish's win probability for the mover after the move, 1 / (1 + e^(−cp/400)), at depth 8;
- **advantage**: reward minus the group mean, divided by the group standard deviation (no value network);
- **loss**: −A · log π(move) + β · KL(π ‖ π_SFT).

Best run: β = 0.05, learning rate 2e-5, 32 positions per step, 600 steps. About 5 minutes on a laptop with 4 Stockfish processes.

## Results

### Engine score (levels 1–3)

300 games per model (50 openings × 2 colours × 3 levels, seed 1):

| Model | Level 1 | Level 2 | Level 3 | **Mean** | Legal on first try |
|---|---|---|---|---|---|
| Base | 0.135 | 0.080 | 0.050 | 0.088 | 87.1% |
| GRPO, 400 steps, Stockfish depth 6 | 0.160 | 0.105 | 0.055 | 0.107 | 90.0% |
| GRPO, depth 8, checkpoint at 400 steps | 0.175 | 0.120 | 0.040 | 0.112 | 90.1% |
| **GRPO, depth 8, 600 steps** | **0.245** | **0.165** | **0.075** | **0.162** | 89.5% |

On the course's held-out openings, the 600-step model scores **0.132** (base 0.088). The gap with my 0.162 is a reminder of how noisy these numbers are: with about 100 games per level, the standard error of the mean is around ±0.02, and the choice of openings matters.

### Earlier variants (120 games each, seed 0, so only good for rough comparisons)

| Variant | Mean score |
|---|---|
| Base | 0.075 |
| Distillation, lr 1e-3 (with or without KL to base) | 0.050 – 0.067 |
| Distillation, lr 1e-4 | 0.092 |
| Distillation, lr 1e-4, all three rounds (9,200 games instead of 6,200) | 0.075 |
| Course's on-policy legality script, course engine as teacher (1 round) | 0.113 |
| GRPO from that model | 0.125 |
| Weight averaging of GRPO and base (α = 0.5 / 0.7) | 0.083 / 0.092 |

### Head to head against the base model (official decoding rules, 100 games)

| Model | Score vs base |
|---|---|
| Distillation, lr 1e-4 | 0.465 |
| GRPO, 400 steps (depth 6) | 0.456 (160 games) |
| GRPO, depth 8, 600 steps | 0.415 |
| Course script + engine teacher | 0.420 |
| GRPO on top of the course script | 0.365 |

![Score against the engine vs score against the base model](results/tradeoff.png)

Every post-trained model sits below the dashed line: none beats the base model head to head. The variants that gained the most against the engine (the final GRPO run, and GRPO on top of the course script) are also the ones that lost the most against base. Most of the other points overlap within one standard error.

## What I learned

- **Copying Stockfish doesn't work for a model this small.** Agreement with Stockfish stayed around 0.22 whatever the amount of data. Stockfish's moves come from deep search that a 4-layer model inferring the board from a move list can't reproduce, so it copies the surface of the moves, not the reasoning.
- **The learning rate mattered more than anything else in distillation.** At 1e-3, held-out agreement with Stockfish *dropped* below the base model's after the first epoch: the pre-trained board tracking was being damaged. At 1e-4 the model improved slightly.
- **RL with a dense reward worked where game-level RL didn't.** RL on full games against the engine gave almost no signal: the model lost nearly every game, so all games in a group had the same reward and zero advantage. Scoring every sampled move with Stockfish gives a signal even in lost games, because a blunder scores worse than a reasonable move, and blunders are exactly what loses against a shallow engine.
- **There is a trade-off between beating the engine and beating the base model.** Every step that raised the engine score lowered the score against the base model, as the KL to the starting model grew. Training against the course engine, either as a teacher or as an RL opponent, made this worse.
- **Weight averaging with the base model didn't buy back the lost strength.** It lost the engine gains without recovering the head-to-head score.
- **Evaluation noise is large.** The same model's score moved by about 0.01–0.03 between sets of openings, and my best local result (0.162) came out at 0.132 on the held-out openings. I only trusted differences that showed up at every level and on 300 games.

## Next steps

- **Fix the trade-off with full-game RL against a league of opponents** (base model, my own snapshots, the engine), combining the game result with the per-move Stockfish reward, so that the model can't improve against one opponent by getting worse against another.
- **An on-policy distillation round (DAgger):** let the GRPO model play, label its own positions with Stockfish, retrain.
- **Probe the model's implicit board state:** train linear probes on the hidden states to read off the position, and test whether post-training improves this internal "world model" or only the move choice.
- **Compare GRPO with PPO** under the same budget, and try a KL schedule instead of a fixed β.
- **Better evaluation:** more openings, confidence intervals, and a fixed set of opponents for head-to-head games.

## Reproducing

These scripts run from the root of the course repo, which provides the model, tokenizer, engine and evaluation code (not included here). You also need [Stockfish](https://stockfishchess.org/) on your PATH.

```bash
git clone https://huggingface.co/spaces/nathanael-fijalkow/chess-post-training
cp scripts/*.py chess-post-training/
cd chess-post-training
uv sync && uv add python-chess

# 1. data
uv run gen_data.py --n_games 1200 --workers 7 --policy base_model --model_frac 0.7 --out data/round1.jsonl
uv run gen_data.py --n_games 5000 --depth 10 --workers 7 --policy base_model --model_frac 0.7 --seed 2 --out data/round2.jsonl

# 2. distillation
uv run train_sft.py --data data/round1.jsonl data/round2.jsonl --init base_model --out sft_lr1e4 --kl 0 --lr 1e-4 --lam_legal 3 --epochs 2

# 3. GRPO
uv run grpo.py --init sft_lr1e4 --data data/round1.jsonl --out grpo_v2 --beta 0.05 --depth 8 --steps 600 --engines 4 --seed 1

# evaluation
uv run evaluate.py --model grpo_v2 --levels 1 2 3 --n_openings 50 --seed 1
uv run h2h.py --a grpo_v2 --b base_model --n_openings 50
```

## Files

```
scripts/    my training and evaluation scripts (run from the course repo root)
results/    every evaluation in the tables above (CSV) and the trade-off plot
```

| Script | What it does |
|---|---|
| `gen_data.py` | Plays games from book openings (base model, Stockfish, random moves) and labels every position with Stockfish's best move |
| `train_sft.py` | Distillation: cross-entropy on Stockfish's moves + legality loss + optional KL to a reference model |
| `grpo.py` | GRPO on positions, with Stockfish-scored rewards and a KL penalty |
| `rl_games.py` | GRPO on full games against model or engine opponents (the version that didn't get enough signal) |
| `h2h.py` | Head-to-head match between two models with the official decoding rules |
| `mix.py` | Weight interpolation between two models |

`results/engine_eval.csv` has the per-level scores and legality rates of every model; `results/head_to_head.csv` has the matches against the base model. `results/plot_tradeoff.py` draws the figure (needs matplotlib).
