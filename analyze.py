"""Aggregate the full grid. Build vector figures and LaTeX tables from measured scores."""
import csv
import math
import os
from pathlib import Path
import statistics

os.environ.setdefault("XDG_CACHE_HOME", str(Path("tmp/cache").resolve()))
os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib").resolve()))
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from train import CORPORA, SEEDS, CHECKS, FUNCTIONS

OUT = Path("results")
FIG = Path("report/figures")
LABELS = ["TinyStories", "WikiText-2", "Penn Treebank"]
PAIRS = [("GEGLU", "GELU"), ("SwiGLU", "SiLU"), ("ReGLU", "ReLU"), ("SwiGLU", "GEGLU")]
COLORS = ["#006b70", "#b94715", "#5950a2", "#23364c"]
mpl.rcParams.update({"font.size": 9, "text.color": "#20334b", "axes.labelcolor": "#20334b",
                     "xtick.color": "#34475c", "ytick.color": "#34475c", "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.spines.bottom": False, "xtick.major.size": 0, "ytick.major.size": 0})


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_grid():
    logs, summary, grid = [], [], {}
    for c in CORPORA:
        for a in FUNCTIONS:
            curves = []
            for s in SEEDS:
                with (OUT / f"runs/{c}-{a}-{s}.csv").open() as f:
                    rows = list(csv.DictReader(f))
                assert tuple(int(r["step"]) for r in rows) == CHECKS
                for r in rows:
                    assert (r["corpus"], r["activation"], int(r["seed"])) == (c, a, s)
                    assert int(r["params"]) == 326592
                    assert math.isclose(math.exp(float(r["val_nll"])), float(r["ppl"]))
                logs.extend(rows)
                curves.append([float(r["ppl"]) for r in rows])
            grid[c, a] = np.array(curves)
            y = grid[c, a][:, -1]
            summary.append(dict(corpus=c, activation=a, mean=y.mean(), sd=statistics.stdev(y),
                                median=np.median(y), minimum=y.min(), maximum=y.max()))
    save("curves.csv", logs)
    save("summary.csv", summary)
    return grid


def paired(grid):
    rows, final = [], []
    for c in CORPORA:
        for a, b in PAIRS:
            delta = 100*(grid[c,a]/grid[c,b]-1)
            for j, step in enumerate(CHECKS):
                vals = delta[:,j]
                rows.append(dict(corpus=c, model=a, reference=b, step=step,
                                 mean_pct=vals.mean(), sd_pct=vals.std(ddof=1),
                                 median_pct=np.median(vals), wins=int((vals<0).sum()),
                                 **{f"seed_{s}": v for s,v in zip(SEEDS,vals)}))
            final.append(rows[-1])
    save("paired_curves.csv", rows)
    save("paired_final.csv", final)


def tables(grid):
    def line(label, cells):
        return " & ".join([label, *cells]) + r" \\" + "\n"
    table = ""
    for a in FUNCTIONS:
        cells = []
        for c in CORPORA:
            y = grid[c,a][:,-1]
            best = min(grid[c,b][:,-1].mean() for b in FUNCTIONS)
            val = f"{y.mean():.2f}"
            if y.mean() == best:
                val = r"\textbf{" + val + "}"
            cells.append(val + r" $\pm$ " + f"{y.std(ddof=1):.2f}")
        table += line(a, cells)
    (FIG/"scores.tex").write_text(table)
    # Check whether gating changes the ranking of the two smooth functions.
    comparison = []
    for c in CORPORA:
        for i, seed in enumerate(SEEDS):
            plain = grid[c, "SiLU"][i, -1] - grid[c, "GELU"][i, -1]
            gated = grid[c, "SwiGLU"][i, -1] - grid[c, "GEGLU"][i, -1]
            comparison.append(dict(corpus=c, seed=seed, silu_minus_gelu=plain,
                                   swiglu_minus_geglu=gated,
                                   reversed_order=int(plain * gated < 0)))
    save("activation_order.csv", comparison)

    # Export the same paired changes used in the paper to a PGFPlots table.
    with (FIG / "steps.dat").open("w") as out:
        print("step", *CORPORA, file=out)
        for j, step in enumerate(CHECKS[1:], 1):
            values = [100*(grid[c,"GEGLU"][:,j]/grid[c,"GELU"][:,j]-1).mean()
                      for c in CORPORA]
            print(step, *values, file=out)

    table = ""
    for a, b in PAIRS:
        cells = []
        for c in CORPORA:
            y = grid[c,a][:,-1] / grid[c,b][:,-1] - 1
            cells.append(rf"\({100*y.mean():+.1f}\%\) ({sum(y<0)}/5)")
        table += line(f"{a} vs. {b}", cells)
    (FIG/"comparisons.tex").write_text(table)
    with (OUT/"diagnostics.csv").open() as f:
        diag = list(csv.DictReader(f))
    with (OUT/"baselines.csv").open() as f:
        refs = {r["corpus"]:r for r in csv.DictReader(f)}
    table = ""
    for c, label in zip(CORPORA, LABELS):
        r = refs[c]
        d = [row for row in diag if row["corpus"] == c and row["activation"] == "GELU"]
        assert len(d) == len(SEEDS)
        avg = lambda col: statistics.mean(float(row[col]) for row in d)
        table += line(label, [f"{float(r['bigram_ppl']):.2f}", f"{avg('model_ppl'):.2f}",
                             f"{avg('mixture_ppl'):.2f}"])
    (FIG/"bigram.tex").write_text(table)


def plots(grid):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.14), sharey=True)
    for ax, c, title in zip(axes, CORPORA, LABELS):
        ax.set_title(title, fontsize=10, weight="bold", pad=6)
        ax.grid(axis="y", color="#e4e9ea", lw=.7)
        ax.axhline(0,color="#667681",lw=.9)
        for i, (a,b) in enumerate(PAIRS[:3]):
            y = 100*(grid[c,a]/grid[c,b]-1).mean(axis=0)
            ax.plot(CHECKS[1:], y[1:], marker=["o","s","^"][i], ms=3.5, lw=1.6,
                    color=COLORS[i], label=f"{a} vs {b}")
        ax.set_xticks([32, 128, 256, 384])
        ax.set_xlabel("Training step", fontsize=8)
        ax.set_yticks([-10, -5, 0, 5])
        ax.yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:g}%"))
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, frameon=False, loc="lower center",
               fontsize=8.5, bbox_to_anchor=(.5,-.012))
    fig.subplots_adjust(left=.08, right=.99, bottom=.33, top=.85, wspace=.10)
    fig.savefig(FIG/"trajectory.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(7, 2.0), sharey=True, sharex=True)
    limit = max(abs(100*(grid[c,a][:,-1]/grid[c,b][:,-1]-1)).max()
                for c in CORPORA for a,b in PAIRS)
    for ax, c, title in zip(axes, CORPORA, LABELS):
        ax.set_title(title, fontsize=10, weight="bold", pad=6)
        ax.axvline(0, color="#6d7985", lw=1)
        ax.set_xlim(-limit-1, max(11, limit*.6))
        ax.set_ylim(-.55,3.55)
        ax.set_yticks([3,2,1,0], [f"{a} vs {b}" for a,b in PAIRS], fontsize=8)
        ax.set_xticks([-20, -10, 0, 10])
        ax.xaxis.set_major_formatter(mpl.ticker.StrMethodFormatter("{x:g}%"))
        ax.tick_params(axis="x", labelsize=8)
        for i,(a,b) in enumerate(PAIRS):
            y = 3-i
            delta = 100*(grid[c,a][:,-1]/grid[c,b][:,-1]-1)
            ax.axhline(y, color="#dfe4e7", lw=.7, zorder=0)
            ax.scatter(delta, y+np.linspace(-.22,.22,len(delta)), color=COLORS[i], s=17, alpha=.57, lw=0)
            ax.scatter(delta.mean(),y,color=COLORS[i],marker="D",edgecolor="white",s=36,lw=.7,zorder=4)
    fig.subplots_adjust(left=.168, right=.99, top=.84, bottom=.16, wspace=.23)
    fig.savefig(FIG/"pairs.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    data = read_grid()
    paired(data)
    plots(data)
    tables(data)
