"""
Component 2 figures and LaTeX macros from component_2/results/summary.json.

    C:\\anaconda3\\python.exe report/scripts/component2_plot.py

Writes report/generated/component2_seeds.pdf (paired per-seed validation accuracy),
report/generated/component2_fit.pdf (train vs validation accuracy, the memorisation gap)
and report/generated/component2.tex (numbers used in the report text and tables).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

REPORT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = REPORT_DIR.parent
SUMMARY = REPO_ROOT / "component_2" / "results" / "summary.json"
OUT_DIR = REPORT_DIR / "generated"

SSL_COLOR = "#2a78d6"
SUP_COLOR = "#eb6834"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SSL_NAME = "SSL encoder (frozen) + linear layer"
SUP_NAME = "Same network trained from scratch"


def load():
    summary = json.loads(SUMMARY.read_text())
    rows = summary["per_seed"]
    seeds = [r["seed"] for r in rows]
    ssl_val = np.array([r["ssl_frozen_probe"]["best_val_acc"] for r in rows]) * 100
    sup_val = np.array([r["supervised_scratch"]["best_val_acc"] for r in rows]) * 100
    ssl_tr = np.array([r["ssl_frozen_probe"]["final_train_acc"] for r in rows]) * 100
    sup_tr = np.array([r["supervised_scratch"]["final_train_acc"] for r in rows]) * 100
    return summary, seeds, ssl_val, sup_val, ssl_tr, sup_tr


def style():
    sns.set_theme(context="paper", style="whitegrid", font="serif",
                  rc={"axes.edgecolor": GRID, "grid.color": GRID, "grid.linewidth": 0.6,
                      "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
                      "text.color": INK, "axes.titlesize": 10, "axes.labelsize": 9,
                      "legend.fontsize": 8, "legend.frameon": False})


def plot_seeds(seeds, ssl_val, sup_val, val_size, path):
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    x = np.arange(len(seeds))
    for i in x:
        ax.plot([i, i], [sup_val[i], ssl_val[i]], color=GRID, lw=2, zorder=1)
        ax.text(i + 0.09, (sup_val[i] + ssl_val[i]) / 2,
                f"+{ssl_val[i] - sup_val[i]:.1f}", color=INK_2, fontsize=7, va="center")
    ax.scatter(x, ssl_val, s=46, color=SSL_COLOR, edgecolor="white", lw=1.5, zorder=3,
               label=SSL_NAME)
    ax.scatter(x, sup_val, s=46, color=SUP_COLOR, edgecolor="white", lw=1.5, zorder=3,
               marker="s", label=SUP_NAME)
    ax.axhline(100 / 50, color=INK_2, lw=0.8, ls=":", zorder=0)
    ax.text(len(seeds) - 0.55, 100 / 50 + 0.8, "random guess (2%)", color=INK_2, fontsize=7,
            ha="right")
    ax.set_xticks(x, [f"split {s}" for s in seeds])
    ax.set_xlim(-0.4, len(seeds) - 0.4)
    ax.set_ylim(0, 42)
    ax.set_ylabel(f"validation accuracy (%)\n{val_size} pictures per split")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, handletextpad=0.3)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_fit(ssl_val, sup_val, ssl_tr, sup_tr, path):
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    names = [SSL_NAME, SUP_NAME]
    train = [ssl_tr.mean(), sup_tr.mean()]
    val = [ssl_val.mean(), sup_val.mean()]
    colors = [SSL_COLOR, SUP_COLOR]
    y = np.arange(2)
    h = 0.34
    for i in y:
        ax.barh(i - h / 2 - 0.02, train[i], height=h, color=colors[i], alpha=0.35,
                edgecolor="white", lw=2)
        ax.barh(i + h / 2 + 0.02, val[i], height=h, color=colors[i], edgecolor="white", lw=2)
        ax.text(train[i] + 1, i - h / 2 - 0.02, f"training {train[i]:.1f}%", va="center",
                fontsize=8, color=INK)
        ax.text(val[i] + 1, i + h / 2 + 0.02, f"validation {val[i]:.1f}%", va="center",
                fontsize=8, color=INK)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("accuracy against folder labels (%), mean of 5 splits")
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, left=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def macros(summary, ssl_val, sup_val, ssl_tr, sup_tr):
    s = summary["setup"]
    first = summary["per_seed"][0]["ssl_frozen_probe"]
    diff = ssl_val - sup_val
    values = {
        "CTwoSSLMean": f"{ssl_val.mean():.2f}", "CTwoSSLStd": f"{ssl_val.std(ddof=1):.2f}",
        "CTwoSupMean": f"{sup_val.mean():.2f}", "CTwoSupStd": f"{sup_val.std(ddof=1):.2f}",
        "CTwoDiffMean": f"{diff.mean():.2f}", "CTwoDiffStd": f"{diff.std(ddof=1):.2f}",
        "CTwoDiffMin": f"{diff.min():.2f}", "CTwoDiffMax": f"{diff.max():.2f}",
        "CTwoRatio": f"{ssl_val.mean() / sup_val.mean():.1f}",
        "CTwoSSLTrain": f"{ssl_tr.mean():.1f}", "CTwoSupTrain": f"{sup_tr.mean():.1f}",
        "CTwoSSLGap": f"{ssl_tr.mean() - ssl_val.mean():.1f}",
        "CTwoSupGap": f"{sup_tr.mean() - sup_val.mean():.1f}",
        "CTwoTrainSize": str(first["train_size"]), "CTwoValSize": str(first["val_size"]),
        "CTwoOnePic": f"{100 / first['val_size']:.2f}",
        "CTwoEncoder": first["experiment"].replace("_", "\\_"),
        "CTwoImageSize": str(s["image_size"]),
        "CTwoProbeEpochs": str(s["probe"]["epochs"]),
        "CTwoSupEpochs": str(s["baseline"]["epochs"]),
        "CTwoProbeTime": f"{np.median([r['ssl_frozen_probe']['elapsed'] for r in summary['per_seed']]):.1f}",
        "CTwoSupTime": f"{np.median([r['supervised_scratch']['elapsed'] for r in summary['per_seed']]):.0f}",
    }
    lines = ["% generated by report/scripts/component2_plot.py -- do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in values.items()]
    rows = []
    for r, a, b in zip(summary["per_seed"], ssl_val, sup_val):
        rows.append(f"{r['seed']} & {a:.2f} & {b:.2f} & {a - b:+.2f} \\\\")
    lines.append("\\newcommand{\\CTwoSeedRows}{%\n" + "\n".join(rows) + "}")
    (OUT_DIR / "component2.tex").write_text("\n".join(lines) + "\n")
    return values


def main():
    OUT_DIR.mkdir(exist_ok=True)
    summary, seeds, ssl_val, sup_val, ssl_tr, sup_tr = load()
    style()
    val_size = summary["per_seed"][0]["ssl_frozen_probe"]["val_size"]
    plot_seeds(seeds, ssl_val, sup_val, val_size, OUT_DIR / "component2_seeds.pdf")
    plot_fit(ssl_val, sup_val, ssl_tr, sup_tr, OUT_DIR / "component2_fit.pdf")
    print(json.dumps(macros(summary, ssl_val, sup_val, ssl_tr, sup_tr), indent=2))


if __name__ == "__main__":
    main()
