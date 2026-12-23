"""Draw the write-up's charts from the logged results.

Run: uv run --no-project --with matplotlib python scripts/bench/make_charts.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = Path("docs/results/data")
OUT = Path("docs/blog/img")
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894"]
EPOCHS = ["#84b9f3", "#338ced", "#0f4a96"]
NAMES = {"gsm8k": "GSM8K (math)", "humaneval": "HumanEval (code)", "mtbench": "MT-Bench (chat)"}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=1)


def line(ax, xs, ys, color, label):
    ax.plot(xs, ys, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=label)


def save(fig, name):
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def training():
    epochs = json.loads((DATA / "v0-val-metrics.json").read_text())
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, m in enumerate(epochs):
        ys = [100 * m[f"full_acc_{k}_epoch"] for k in range(7)]
        line(ax, range(1, 8), ys, EPOCHS[i], f"Epoch {i + 1}")
    style(ax)
    ax.set(ylim=(0, 70), xlabel="Draft tokens in a row", ylabel="All correct (%)")
    ax.set_title("Most of the training gain came by epoch 2", loc="left", weight="bold")
    ax.legend(frameon=False)
    save(fig, "training.png")


def acceptance(rows):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, ds in enumerate(NAMES):
        row = rows["eagle3-sched", ds, 1]
        ys = [100 * a for a in row["acceptance_per_pos"]]
        line(ax, range(1, len(ys) + 1), ys, SERIES[i], NAMES[ds])
        ax.annotate(
            f"{ys[0]:.0f}%",
            (1, ys[0]),
            xytext=(-12, 0),
            textcoords="offset points",
            ha="right",
            va="center",
        )
    style(ax)
    ax.set(ylim=(0, 80), xlim=(0.6, 4.2), xticks=[1, 2, 3, 4])
    ax.set(xlabel="Draft position", ylabel="Accepted (%)")
    ax.set_title("Chat text is harder to draft than math or code", loc="left", weight="bold")
    ax.legend(frameon=False)
    save(fig, "acceptance.png")


def speedup(rows):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharey=True)
    batches = [1, 4, 16]
    methods = [("eagle3-sched", "This EAGLE-3 head"), ("dflash", "DFlash2")]
    for ax, ds in zip(axes, NAMES, strict=True):
        for i, (method, label) in enumerate(methods):
            ys = [
                rows[method, ds, b]["output_tok_s"] / rows["baseline", ds, b]["output_tok_s"]
                for b in batches
            ]
            xs = [x + (i - 0.5) * 0.36 for x in range(3)]
            ax.bar(xs, ys, width=0.33, color=SERIES[i], label=label)
            for x, y in zip(xs, ys, strict=True):
                ax.text(x, y + 0.03, f"{y:.2f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(1, color=MUTED, lw=1.5, dashes=(4, 2.7))
        style(ax)
        ax.set_title(NAMES[ds], loc="left", fontsize=11)
        ax.set_xticks(range(3), [str(b) for b in batches])
        ax.set(xlabel="Requests at once", ylim=(0, 2.6))
    axes[0].set_ylabel("Speedup (dashed line: plain decoding, 1.00)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.06, 1.0))
    fig.suptitle(
        "Speedup over plain decoding on a DGX Spark", x=0.07, y=1.05, ha="left", weight="bold"
    )
    fig.subplots_adjust(wspace=0.08, top=0.84)
    save(fig, "speedup.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = {}
    for text in (DATA / "spark-m4.jsonl").read_text().splitlines():
        r = json.loads(text)
        rows[r["method_label"], r["dataset"], r["batch_size"]] = r
    training()
    acceptance(rows)
    if all(("dflash", ds, b) in rows for ds in NAMES for b in (1, 4, 16)):
        speedup(rows)
    else:
        print("speedup.png skipped: DFlash2 cells are missing")


if __name__ == "__main__":
    main()
