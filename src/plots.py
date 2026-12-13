"""Figures from a folder of results files (one platform).

    python src/plots.py --results experiments/results/wulver --out report/figures

Writes three figures as PNG, plus a CSV table holding every plotted value (the table view
of the figures):
  loss_vs_size.png      mean loss against non-embedding parameters N, one panel per budget,
                        one line per precision
  penalty_vs_logN.png   quantization penalty (mean loss at 8-bit or 4-bit minus mean loss at
                        16-bit, same checkpoint) against log10 N, one panel per budget
  memory_vs_loss.png    peak inference memory against mean loss, one panel per budget
  plotted_values.csv    budget, model, N, step, precision, mean loss, penalty, memory
  design.png            design schematic: N against training tokens D, the three
                        constant-compute lines C = 6ND and the checkpoint used for each model
                        (needs no results)
  d_histogram.png       histogram of the per-document differences d = 4-bit loss of A minus
                        4-bit loss of B at the budget of the verdict; written only when the
                        folder holds verdict.json (from src/analysis.py) naming A and B

The figures are descriptive. They do not compute or change the verdict, which comes only
from src/analysis.py. Configurations without a results file are left out of the figures and
listed on standard output.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from matching import BUDGETS as BUDGET_FACTOR, MODELS, N, TOKENS_PER_STEP, checkpoints, compute  # noqa: E402

BUDGETS = ["C0", "C0/4", "C0/16"]
PRECISIONS = ["fp16", "int8", "int4"]
LABEL = {"fp16": "16-bit", "int8": "8-bit", "int4": "4-bit"}
# Categorical slots 1-3 of the reference palette (validated: CVD and normal-vision separation
# pass; contrast below 3:1 for two slots, so every series also has its own marker and a
# legend, and plotted_values.csv is the table view).
COLOR = {"fp16": "#257de0", "int8": "#f47230", "int4": "#00b894"}
MARKER = {"fp16": "o", "int8": "s", "int4": "^"}
SIZE = {"fp16": 5, "int8": 8, "int4": 11}
LINE = {"fp16": 1.5, "int8": 2, "int4": 2.5}
ZORDER = {"fp16": 3, "int8": 2, "int4": 1}
TEXT, GRID = "#191919", "#e6e6e6"
DPI = 300   # print resolution


def load(results):
    """{(budget, model, precision): result dict} for every file present; list of missing."""
    found, missing = {}, []
    for b in BUDGETS:
        for m, s in checkpoints(b).items():
            for p in PRECISIONS:
                f = Path(results) / f"{m}_step{s}_{p}.json"
                if f.exists():
                    r = json.loads(f.read_text())
                    if not math.isfinite(r.get("mean_loss", float("nan"))):
                        raise ValueError(f"{f}: mean loss is not finite")
                    found[(b, m, p)] = r
                else:
                    missing.append(f.name)
    return found, missing


def rows(found):
    """One row per configuration present, with the penalty against 16-bit where available."""
    out = []
    for b in BUDGETS:
        steps = checkpoints(b)
        for m in MODELS:
            base = found.get((b, m, "fp16"))
            for p in PRECISIONS:
                r = found.get((b, m, p))
                if r is None:
                    continue
                pen = r["mean_loss"] - base["mean_loss"] if (base and p != "fp16") else None
                mem = (r.get("peak_memory_gb") or {}).get("inference")
                out.append({"budget": b, "model": m, "N": N[m], "step": steps[m], "precision": p,
                            "mean_loss": r["mean_loss"], "penalty": pen, "inference_memory_gb": mem})
    return out


def _style(ax, title):
    ax.set_title(title, color=TEXT, fontsize=11)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=TEXT, labelsize=9)


def _panels(ylabel):
    fig, axes = plt.subplots(1, len(BUDGETS), figsize=(8.5, 3.6), sharey=True, constrained_layout=True)
    axes[0].set_ylabel(ylabel, color=TEXT)
    return fig, axes


def _legend(fig, axes):
    handles, labels = [], []
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    if handles:
        fig.legend(handles, labels, loc="outside upper right", frameon=False, fontsize=9)


def plot_loss_vs_size(table, path):
    fig, axes = _panels("mean loss (nats per token)")
    for ax, b in zip(axes, BUDGETS):
        for p in PRECISIONS:
            pts = [(r["N"], r["mean_loss"]) for r in table if r["budget"] == b and r["precision"] == p]
            if pts:
                x, y = zip(*pts)
                # nested marker sizes, 16-bit drawn on top: the three lines nearly coincide
                ax.plot(x, y, color=COLOR[p], marker=MARKER[p], markersize=SIZE[p], linewidth=LINE[p],
                        label=LABEL[p], zorder=ZORDER[p])
        ax.set_xscale("log")
        ax.set_xlabel("non-embedding parameters N", color=TEXT)
        _style(ax, f"budget {b}")
    _legend(fig, axes)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_penalty(table, path):
    fig, axes = _panels("penalty vs 16-bit (nats per token)")
    for ax, b in zip(axes, BUDGETS):
        ax.axhline(0, color="#999999", linewidth=1)
        for p in ("int8", "int4"):
            pts = [(math.log10(r["N"]), r["penalty"]) for r in table
                   if r["budget"] == b and r["precision"] == p and r["penalty"] is not None]
            if pts:
                x, y = zip(*pts)
                ax.plot(x, y, color=COLOR[p], marker=MARKER[p], markersize=8, linewidth=2, label=LABEL[p])
        ax.set_xlabel("log10 N", color=TEXT)
        _style(ax, f"budget {b}")
    _legend(fig, axes)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_memory(table, path):
    fig, axes = _panels("mean loss (nats per token)")
    for ax, b in zip(axes, BUDGETS):
        for p in PRECISIONS:
            pts = [(r["inference_memory_gb"], r["mean_loss"], r["model"]) for r in table
                   if r["budget"] == b and r["precision"] == p and r["inference_memory_gb"] is not None]
            if pts:
                x, y, names = zip(*pts)
                ax.scatter(x, y, color=COLOR[p], marker=MARKER[p], s=64, edgecolors="white",
                           linewidths=2, label=LABEL[p], zorder=3)
                if p == "fp16":
                    for xi, yi, n in zip(x, y, names):
                        ax.annotate(n.replace("pythia-", ""), (xi, yi), textcoords="offset points",
                                    xytext=(0, 9), ha="center", va="bottom", fontsize=8, color="#666666", zorder=5,
                                    bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"))
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("peak memory (GB, log scale)", color=TEXT)
        _style(ax, f"budget {b}")
    _legend(fig, axes)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def write_table(table, path):
    keys = ["budget", "model", "N", "step", "precision", "mean_loss", "penalty", "inference_memory_gb"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)


def plot_design(path):
    """N against D on log axes, with C = 6ND fixed along each budget's line."""
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    c0 = compute(MODELS[0], checkpoints("C0")[MODELS[0]])
    dash = {"C0": "-", "C0/4": "--", "C0/16": ":"}
    shade = {"C0": "#191919", "C0/4": "#555555", "C0/16": "#888888"}
    d_lo, d_hi = 5e7, 6e11
    for b in BUDGETS:
        c = c0 / BUDGET_FACTOR[b]
        ax.plot([d_lo, d_hi], [c / (6 * d_lo), c / (6 * d_hi)], dash[b], color=shade[b], linewidth=1.2,
                label=f"{b}: C = {c:.1e} FLOPs", zorder=1)
        for m, step in checkpoints(b).items():
            ax.plot(step * TOKENS_PER_STEP, N[m], marker="o", markersize=6, color=shade[b], zorder=3,
                    markeredgecolor="white", markeredgewidth=0.8)
            if b == "C0":
                ax.annotate(f"{m.replace('pythia-', '')}, step {step:,}", (step * TOKENS_PER_STEP, N[m]),
                            textcoords="offset points", xytext=(7, 3), fontsize=8, color="#444444")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(d_lo, d_hi)
    ax.set_ylim(8e6, 6e9)
    ax.set_xlabel("training tokens seen D (step x 2,097,152)", color=TEXT)
    ax.set_ylabel("non-embedding parameters N", color=TEXT)
    _style(ax, "compute-matched checkpoints")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def d_values(results):
    """(budget, A, B, d) from verdict.json in the folder, or None when there is none."""
    f = Path(results) / "verdict.json"
    if not f.exists():
        return None
    v = json.loads(f.read_text())[-1]
    if not v.get("B"):
        return None
    steps = checkpoints(v["budget"])
    la, lb = (json.loads((Path(results) / f"{m}_step{steps[m]}_int4.json").read_text())["losses"]
              for m in (v["A"], v["B"]))
    return v["budget"], v["A"], v["B"], [a - b for a, b in zip(la, lb)]


def plot_d_histogram(dv, path):
    budget, a, b, d = dv
    fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
    ax.hist(d, bins=40, color=COLOR["int4"], edgecolor="white", linewidth=0.5)
    ax.axvline(0, color=TEXT, linewidth=1.2)
    ax.annotate("d = 0", (0, 1), xycoords=("data", "axes fraction"), xytext=(-4, -4),
                textcoords="offset points", ha="right", va="top", fontsize=8, color=TEXT)
    mean = sum(d) / len(d)
    ax.axvline(mean, color="#666666", linewidth=1, linestyle="--")
    ax.annotate(f"mean {mean:+.4f}", (mean, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                textcoords="offset points", ha="left", va="top", fontsize=8, color="#444444")
    ax.set_xlabel(f"d = 4-bit loss of {a} - 4-bit loss of {b} (nats per token)", color=TEXT)
    ax.set_ylabel("articles", color=TEXT)
    _style(ax, f"budget {budget}, {len(d):,} articles")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def make_all(results, out):
    found, missing = load(results)
    if not found:
        raise FileNotFoundError(f"no results files in {results}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = rows(found)
    plot_loss_vs_size(table, out / "loss_vs_size.png")
    plot_penalty(table, out / "penalty_vs_logN.png")
    plot_memory(table, out / "memory_vs_loss.png")
    write_table(table, out / "plotted_values.csv")
    plot_design(out / "design.png")
    dv = d_values(results)
    if dv is not None:
        plot_d_histogram(dv, out / "d_histogram.png")
    return table, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="folder of results files of one platform")
    ap.add_argument("--out", required=True, help="folder for the figures and the table")
    args = ap.parse_args()
    table, missing = make_all(args.results, args.out)
    print(f"plotted {len(table)} configurations into {args.out}")
    for name in missing:
        print(f"missing: {name}")


if __name__ == "__main__":
    main()
