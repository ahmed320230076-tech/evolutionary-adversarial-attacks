"""Figures drawn from the saved CSV files only. Nothing is recomputed here."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {
    "GA": "#257de0",
    "Two-phase GA": "#123f7a",
    "Random-sign": "#f47230",
    "SimBA": "#00b894",
    "SimBA + shrink": "#00755e",
    "GP": "#f2a600",
}
MARKER = {"GA": "o", "Two-phase GA": "v", "Random-sign": "s", "SimBA": "^", "GP": "D"}
BASE, ENS = "Baseline MLP", "Soft-voting ensemble"
SHORT = {BASE: "Baseline MLP", ENS: "Ensemble", "Hard-voting ensemble": "Hard vote"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#8bbcf0", "#257de0", "#0d3b73"])
DIVERGING = LinearSegmentedColormap.from_list("bluered", ["#257de0", "#f0f0ee", "#ec4647"])

STYLE = {
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.dpi": 160,
}


def _save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _grid(ax, axis="y") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _n_images(out: Path) -> int:
    """How many images were attacked, so that titles stay true for any settings."""
    return int(pd.read_csv(out / "main.csv").n.iloc[0])


def _value_bar(ax, pos, value, low, high, **bar) -> None:
    """A bar with its value written above the whisker from low to high (none if they are equal)."""
    ax.bar(pos, value, **bar)
    if high > low:
        yerr = [[max(value - low, 0)], [max(high - value, 0)]]  # a mean can round past its range
        ax.errorbar(pos, value, yerr=yerr, color=INK, capsize=3, linewidth=1)
    ax.annotate(
        f"{value:.2f}",
        (pos, max(value, high)),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
    )


def attack_success(out: Path, fig_dir: Path) -> None:
    """Success and size of the change together: an attack can buy one with the other."""
    df = pd.read_csv(out / "main.csv")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9.2, 6.6), sharex=True)
    attacks = ["GA", "Two-phase GA", "Random-sign", "SimBA", "SimBA + shrink", "GP"]
    width = 0.15
    for j, attack in enumerate(attacks):
        for x, target in enumerate((BASE, ENS)):
            g = df[(df.attack == attack) & (df.target == target)].sort_values("seed")
            first, l2 = g.iloc[0], g.mean_l2
            pos = x + (j - 2.5) * width
            bar = {"width": width - 0.02, "color": COLOR[attack]}
            label = attack if x == 0 else None
            _value_bar(top, pos, first.asr, first.ci_low, first.ci_high, label=label, **bar)
            _value_bar(bottom, pos, l2.mean(), l2.min(), l2.max(), **bar)
    top.set_ylim(0, 1.12)
    top.set_yticks(np.arange(0, 1.01, 0.2))
    top.set_ylabel("share of images fooled")
    top.set_title(
        f"Attack success on {_n_images(out)} images (one run each, 95% Wilson interval)", pad=28
    )
    top.legend(ncol=6, loc="lower left", bbox_to_anchor=(0, 1.0), columnspacing=1.0)
    bottom.set_ylim(0, 1.14 * df[df.target.isin((BASE, ENS))].mean_l2.max())
    bottom.set_ylabel("L2 of the change")
    bottom.set_title("Size of the change on images fooled (mean of seeds, whiskers: min to max)")
    bottom.set_xticks([0, 1], ["Baseline MLP", "Soft-voting ensemble"])
    for ax in (top, bottom):
        ax.tick_params(axis="x", length=0)
        _grid(ax)
    fig.tight_layout()
    _save(fig, fig_dir / "attack_success.png")


def queries(out: Path, fig_dir: Path) -> None:
    df = pd.read_csv(out / "budget.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for ax, target in zip(axes, (BASE, ENS)):
        for attack in ("GA", "Two-phase GA", "Random-sign", "SimBA"):
            g = df[(df.attack == attack) & (df.target == target)]
            ax.plot(g.queries, g.asr_mean, color=COLOR[attack], linewidth=2, label=attack)
            ax.fill_between(
                g.queries, g.asr_min, g.asr_max, color=COLOR[attack], alpha=0.18, linewidth=0
            )
            mark = g.queries.isin([30, 90, 300, 900, g.queries.max()])
            ax.plot(
                g.queries[mark],
                g.asr_mean[mark],
                MARKER[attack],
                color=COLOR[attack],
                markersize=6,
            )
        ax.set_xscale("log")
        ax.set_title(SHORT[target] if target == BASE else "Soft-voting ensemble")
        ax.set_xlabel("queries spent per image (log scale)")
        _grid(ax)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("share of images fooled")
    axes[0].legend(loc="upper left")
    fig.suptitle(
        "Success against queries (line: mean of seeds, band: min to max)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    _save(fig, fig_dir / "queries.png")


def transfer(out: Path, fig_dir: Path) -> None:
    df = pd.read_csv(out / "transfer.csv")
    sets = list(dict.fromkeys(df.adversarial_set))
    models = list(dict.fromkeys(df.model))
    table = df.pivot(index="adversarial_set", columns="model", values="accuracy")
    table = table.loc[sets, models]
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    fooled = 1 - table.values
    im = ax.imshow(fooled, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(models)), [SHORT.get(m, m) for m in models], rotation=35, ha="right")
    labels = [s.replace("Soft-voting ensemble", "Ensemble").replace("->", "on") for s in sets]
    labels = [s.replace(" (no target)", "") for s in labels]
    ax.set_yticks(range(len(sets)), labels)
    ax.tick_params(length=0)
    for i in range(len(sets)):
        for j in range(len(models)):
            v = fooled[i, j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="white" if v > 0.5 else INK,
            )
    ax.set_xticks(np.arange(-0.5, len(models)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(sets)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("model being tested")
    ax.set_ylabel("adversarial images (attack and the model it was aimed at)")
    ax.set_title(f"Transfer: share of the {_n_images(out)} images each model gets wrong")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="share wrong")
    _save(fig, fig_dir / "transfer.png")


def examples(out: Path, fig_dir: Path) -> None:
    df = pd.read_csv(out / "examples.csv")
    images = list(dict.fromkeys(df.image))
    pixels = [f"p{j}" for j in range(64)]
    columns = ["original", "GA", "SimBA", "GP"]
    fig, axes = plt.subplots(len(images), 7, figsize=(9, 1.55 * len(images)), squeeze=False)
    for r, image in enumerate(images):
        g = df[df.image == image].set_index("kind")
        x = g.loc["original", pixels].to_numpy(float)
        for c, kind in enumerate(columns):
            adv = g.loc[kind, pixels].to_numpy(float)
            col = 0 if c == 0 else 2 * c - 1
            ax = axes[r, col]
            ax.imshow(adv.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
            ax.set_xlabel(f"read as {int(g.loc[kind, 'predicted'])}", fontsize=8.5, labelpad=2)
            if c:
                diff = axes[r, col + 1]
                im = diff.imshow((adv - x).reshape(8, 8), cmap=DIVERGING, vmin=-0.25, vmax=0.25)
                diff.set_xlabel(f"L2 {np.linalg.norm(adv - x):.2f}", fontsize=8.5, labelpad=2)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(True)
        ax.spines[:].set_color(GRID)
    heads = ["original", "GA", "GA change", "SimBA", "SimBA change", "GP", "GP change"]
    for ax, head in zip(axes[0], heads):
        ax.set_title(head, loc="center", fontsize=10)
    fig.subplots_adjust(hspace=0.3, wspace=0.12)
    bar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.035, pad=0.06)
    bar.set_label("pixel change (blue: lighter, red: darker)")
    _save(fig, fig_dir / "examples.png")


def epsilon(out: Path, fig_dir: Path) -> None:
    df = pd.read_csv(out / "epsilon.csv")
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    titles = {
        "GA": "GA",
        "Two-phase GA": "Two-phase GA",
        "SimBA": "SimBA",
        "GP": "GP (evolved at 0.25)",
    }
    for ax, attack in zip(axes, titles):
        for target, color, marker in ((BASE, "#257de0", "o"), (ENS, "#f47230", "s")):
            g = df[(df.attack == attack) & (df.target == target)].groupby("eps").asr
            mean = g.mean()
            ax.plot(mean.index, mean, marker=marker, color=color, linewidth=2, label=SHORT[target])
            ax.fill_between(mean.index, g.min(), g.max(), color=color, alpha=0.18, linewidth=0)
        ax.set_title(titles[attack])
        ax.set_xlabel("eps (max pixel change)")
        _grid(ax)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("share of images fooled")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    _save(fig, fig_dir / "epsilon.png")


def knn_defense(out: Path, fig_dir: Path) -> None:
    knn = pd.read_csv(out / "knn.csv")
    defense = pd.read_csv(out / "defense.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)

    attacks = ["GA", "Two-phase GA", "GA, no L2 term", "Random-sign", "SimBA", "Nearest-class"]
    values = [knn[knn.attack == a].asr.mean() for a in attacks]
    colors = [COLOR.get(a.split(",")[0], "#6a4ce2") for a in attacks]
    bars = axes[0].bar(range(6), values, 0.7, color=colors)
    bars[2].set_hatch("///")
    bars[2].set_edgecolor("white")
    for x, v in enumerate(values):
        axes[0].text(x, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    names = ["GA", "Two-phase\nGA", "GA\nno L2", "Random\nsign", "SimBA", "Nearest\nclass*"]
    axes[0].set_xticks(range(6), names)
    axes[0].set_title("Attacks on k-NN (* uses training data)")
    axes[0].set_ylabel("share of images fooled")

    for x, attack in enumerate(("GA", "Two-phase GA", "Random-sign", "SimBA")):
        for k, model, alpha in ((-1, "before", 1.0), (1, "after", 0.45)):
            v = defense[(defense.attack == attack) & (defense.model == model)].asr.mean()
            pos = x + k * 0.2
            axes[1].bar(pos, v, 0.38, color=COLOR[attack], alpha=alpha)
            axes[1].text(pos, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5)
    axes[1].set_xticks(range(4), ["GA", "Two-phase\nGA", "Random\nsign", "SimBA"])
    axes[1].set_title("Baseline MLP before (solid), after (pale) hardening")
    for ax in axes:
        ax.tick_params(axis="x", length=0)
        _grid(ax)
    axes[0].set_ylim(0, 1.1)
    fig.tight_layout()
    _save(fig, fig_dir / "knn_defense.png")


def make_figures(out: Path) -> None:
    fig_dir = Path(out) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for draw in (attack_success, queries, transfer, examples, epsilon, knn_defense):
            draw(Path(out), fig_dir)
    print(f"figures written to {fig_dir.name}/")
