"""Run matched activation experiments from the project root."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from model import LM, FUNCTIONS, CONTEXT

CORPORA = ("tiny", "wiki", "ptb")
SEEDS = (17, 43, 89, 101, 131)
BATCH = 32
EPOCHS = 3
CHECKS = (0, 32, 64, 128, 192, 256, 320, 384)


def blocks(corpus, split):
    ids = torch.from_numpy(np.load(f"data/{corpus}-{split}.npy")).long()
    return ids.unfold(0, CONTEXT+1, CONTEXT)


def batches(train, seed):
    rng = torch.Generator().manual_seed(seed + 10000)
    for _ in range(EPOCHS):
        for indices in torch.randperm(len(train), generator=rng).split(BATCH):
            yield train[indices]


def lr(step):
    if step <= 20:
        return 0.003 * step / 20
    return 0.0003 + 0.00135 * (1 + math.cos(math.pi * (step-20) / (CHECKS[-1]-20)))


def loss(model, batch):
    logits = model(batch[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1),
                           reduction="none").view(-1, CONTEXT)


@torch.no_grad()
def evaluate(model, valid):
    model.eval()
    scores = torch.cat([loss(model, x).mean(dim=1) for x in valid.split(BATCH)])
    model.train()
    return scores.numpy()


def run(task):
    corpus, name, seed, out, threads = task
    torch.set_num_threads(threads)
    key = f"{corpus}-{name}-{seed}"
    path = out / f"{key}.csv"
    if all(path.with_suffix(ext).is_file() for ext in (".csv", ".pt", ".npy")):
        return
    train, valid = blocks(corpus, "train"), blocks(corpus, "validation")
    assert len(train) == 4096 and len(valid) == 256 and len(train)*EPOCHS == CHECKS[-1]*BATCH
    torch.manual_seed(seed)
    model = LM(name)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr(1), betas=(0.9, 0.95), weight_decay=0.01)
    rows = []
    start = time.monotonic()

    def measure(step, recent=None):
        scores = evaluate(model, valid)
        nll = float(scores.mean(dtype=np.float64))
        if not math.isfinite(nll):
            raise ValueError(f"{key} diverged at {step}")
        rows.append(dict(corpus=corpus, activation=name, seed=seed, params=params, step=step,
                         tokens=step*CONTEXT*BATCH, train_nll=recent, val_nll=nll,
                         ppl=math.exp(nll), seconds=time.monotonic()-start))
        if step == CHECKS[-1]:
            np.save(out / f"{key}.npy", scores)
            torch.save(model.state_dict(), out / f"{key}.pt")

    measure(0)
    recent = []
    for step, batch in enumerate(batches(train, seed), 1):
        opt.param_groups[0]["lr"] = lr(step)
        opt.zero_grad(set_to_none=True)
        nll = loss(model, batch).mean()
        recent.append(nll.item())
        nll.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in CHECKS:
            measure(step, sum(recent) / len(recent))
            recent = []
    with path.with_suffix(".tmp").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".tmp").replace(path)
    print(f"{key}  PPL {rows[-1]['ppl']:.3f}  {rows[-1]['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results/runs"))
    parser.add_argument("--corpora", nargs="+", choices=CORPORA, default=CORPORA)
    parser.add_argument("--activations", nargs="+", choices=FUNCTIONS, default=list(FUNCTIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tasks = [(c, a, s, args.out, args.threads) for s in args.seeds
             for c in args.corpora for a in args.activations]
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(run, tasks))
