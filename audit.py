"""Rescore checkpoints and compare their probabilities with count models."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import LM, FUNCTIONS, CONTEXT, VOCAB
from train import CORPORA, SEEDS, CHECKS, blocks


def bigram(train, valid):
    """Posterior mean bigram with 10 pseudocounts from a smoothed unigram."""
    def pairs(x):
        x = x.numpy()
        return x[:, :-1].flatten(), x[:, 1:].flatten()
    x, y = pairs(train)
    freq = np.bincount(y, minlength=VOCAB) + 1
    base = freq / freq.sum()
    counts = np.bincount(x*VOCAB + y, minlength=VOCAB**2).reshape(VOCAB, VOCAB)
    u, v = pairs(valid)
    p = (counts[u, v] + 10*base[v]) / (counts.sum(axis=1)[u] + 10)
    return base[v], p, counts[u, v] > 0


def ppl(p):
    return math.exp(-np.log(p).mean())


@torch.inference_mode()
def verify_checkpoint(path, name, valid):
    model = LM(name)
    model.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=True))
    model.eval()
    losses = []
    for x in valid.split(16):
        logp = F.log_softmax(model(x[:, :-1]), dim=-1)
        losses.append(-logp.gather(-1, x[:, 1:, None]).squeeze(-1).double())
    scores = torch.cat(losses).numpy()
    recorded = np.load(path.with_suffix(".npy"))
    np.testing.assert_allclose(scores.mean(1), recorded, atol=1e-5, rtol=1e-5)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert int(rows[-1]["step"]) == CHECKS[-1]
    assert recorded.shape == (16384//CONTEXT,)
    assert math.isclose(math.exp(recorded.mean(dtype=float)), float(rows[-1]["ppl"]))
    return np.exp(-scores.ravel())


def save(path, rows):
    with path.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main(root, verify):
    torch.set_num_threads(1)
    assert json.loads(Path("data/manifest.json").read_text()) == json.loads(Path("data/reference.json").read_text())
    checks, diagnostics = [], []
    for corpus in CORPORA:
        train, valid = (blocks(corpus, s) for s in ("train", "validation"))
        train_set = {tuple(row) for row in train[:,1:].tolist()}
        overlap = sum(tuple(row) in train_set for row in valid[:,1:].tolist())
        uni, bi, seen = bigram(train, valid)
        checks.append(dict(corpus=corpus, duplicate_aligned_blocks=overlap, unigram_ppl=ppl(uni),
                           bigram_ppl=ppl(bi), seen_count=seen.sum(), unseen_count=(~seen).sum()))
        print(checks[-1], flush=True)
        if verify:
            for name in FUNCTIONS:
                for seed in SEEDS:
                    path = root / f"{corpus}-{name}-{seed}.csv"
                    p = verify_checkpoint(path, name, valid)
                    gain = np.log(p) - np.log(bi)
                    diagnostics.append(dict(corpus=corpus, activation=name, seed=seed,
                                            model_ppl=ppl(p), mixture_ppl=ppl((p+bi)/2),
                                            seen_gain=gain[seen].mean(), unseen_gain=gain[~seen].mean()))
            print(f"{corpus} checkpoint scores verified", flush=True)
    save(root.parent / "baselines.csv", checks)
    if verify:
        save(root.parent / "diagnostics.csv", diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--checkpoints", action="store_true")
    args = parser.parse_args()
    main(args.runs, args.checkpoints)
