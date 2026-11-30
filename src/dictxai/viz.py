"""Plotting helpers

"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from dictxai.data import CLASS_NAMES

ACCENT = "#2a78d6"
MUTED = "#c3c2b7"
INK = "#52514e"


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 10,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 9,
        }
    )


def plot_samples(
    images: np.ndarray, labels: np.ndarray, n_per_class: int = 8, seed: int = 0
) -> Figure:
    """Random examples, one row per class."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(
        len(CLASS_NAMES),
        n_per_class,
        figsize=(1.1 * n_per_class + 1.5, 1.1 * len(CLASS_NAMES)),
        squeeze=False,
        layout="constrained",
    )
    for class_id, row in enumerate(axes):
        candidates = np.flatnonzero(labels == class_id)
        chosen = rng.choice(candidates, size=min(n_per_class, len(candidates)), replace=False)
        for column, ax in enumerate(row):
            ax.axis("off")
            if column < len(chosen):
                ax.imshow(images[chosen[column]])
        row[0].text(
            -0.15,
            0.5,
            CLASS_NAMES[class_id],
            transform=row[0].transAxes,
            ha="right",
            va="center",
        )
    return fig


def plot_class_distribution(labels: np.ndarray, title: str = "Images per class") -> Figure:
    counts = np.bincount(labels, minlength=len(CLASS_NAMES))
    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    bars = ax.barh([CLASS_NAMES[i] for i in order], counts[order], color=ACCENT, height=0.7)
    ax.bar_label(bars, padding=3, color=INK)
    ax.set_title(title, loc="left")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    return fig


def plot_class_mean_std(images: np.ndarray, labels: np.ndarray) -> Figure:
    """Pixelwise mean image (top) and channel-averaged std (bottom) per class."""
    means, stds = [], []
    for class_id in range(len(CLASS_NAMES)):
        subset = images[labels == class_id].astype(np.float32) / 255.0
        means.append(subset.mean(axis=0))
        stds.append(subset.std(axis=0).mean(axis=-1))
    vmax = max(std.max() for std in stds)

    fig, axes = plt.subplots(
        2, len(CLASS_NAMES), figsize=(1.6 * len(CLASS_NAMES), 3.8), layout="constrained"
    )
    for class_id, (mean, std) in enumerate(zip(means, stds)):
        axes[0, class_id].imshow(mean)
        axes[0, class_id].set_title(CLASS_NAMES[class_id], fontsize=8)
        heat = axes[1, class_id].imshow(std, cmap="Blues", vmin=0, vmax=vmax)
    for ax in axes.flat:
        ax.axis("off")
    fig.colorbar(heat, ax=axes[1], shrink=0.8, label="pixel std")
    return fig


def plot_color_by_class(images: np.ndarray, labels: np.ndarray) -> Figure:
    """Distribution of each image's mean R, G and B value, per class."""
    image_means = images.mean(axis=(1, 2)) / 255.0
    positions = np.arange(len(CLASS_NAMES))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, layout="constrained")
    for channel, (ax, name) in enumerate(zip(axes, ("Red", "Green", "Blue"))):
        ax.boxplot(
            [image_means[labels == c, channel] for c in positions],
            positions=positions,
            orientation="horizontal",
            widths=0.6,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": ACCENT, "edgecolor": ACCENT, "alpha": 0.6},
            medianprops={"color": "black"},
            whiskerprops={"color": INK},
            capprops={"color": INK},
        )
        overall = np.median(image_means[:, channel])
        ax.axvline(overall, color=MUTED, linestyle="--", zorder=0)
        ax.set_title(f"{name}: mean intensity per image", loc="left")
    axes[0].set_yticks(positions, CLASS_NAMES)
    axes[0].invert_yaxis()
    return fig


def plot_embedding_by_class(embedding: np.ndarray, labels: np.ndarray) -> Figure:
    """2D embedding as small multiples: one class highlighted per panel."""
    fig, axes = plt.subplots(
        2, 4, figsize=(11, 5.5), sharex=True, sharey=True, layout="constrained"
    )
    for class_id, ax in enumerate(axes.flat):
        mask = labels == class_id
        ax.scatter(*embedding[~mask].T, s=3, color=MUTED, alpha=0.35, linewidths=0)
        ax.scatter(*embedding[mask].T, s=4, color=ACCENT, alpha=0.6, linewidths=0)
        ax.set_title(CLASS_NAMES[class_id], loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    return fig


def plot_history(history: pd.DataFrame, best_epoch: int) -> Figure:
    """Loss and val metrics per epoch. `history` has the columns of `history.csv`."""
    fig, (loss_ax, score_ax) = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    panels = (
        (loss_ax, "Loss", (("train_loss", "train"), ("val_loss", "val"))),
        (
            score_ax,
            "Validation scores",
            (("val_accuracy", "accuracy"), ("val_balanced_accuracy", "balanced accuracy")),
        ),
    )
    for ax, title, series in panels:
        styles = ({"color": MUTED, "marker": "s"}, {"color": ACCENT, "marker": "o"})
        for (column, label), style in zip(series, styles):
            ax.plot(history["epoch"], history[column], label=label, lw=2, ms=4, **style)
        ax.axvline(best_epoch, color=INK, linestyle=":", lw=1, label="saved checkpoint")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("epoch")
        ax.set_title(title, loc="left")
        ax.legend(frameon=False)
    return fig


def plot_confusion_matrix(labels: np.ndarray, predictions: np.ndarray) -> Figure:
    """Rows are true classes. Color is the share of the row, numbers are image counts."""
    n = len(CLASS_NAMES)
    counts = np.zeros((n, n), dtype=int)
    np.add.at(counts, (labels, predictions), 1)
    shares = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7.5, 6), layout="constrained")
    heat = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for row, column in zip(*np.nonzero(counts)):
        color = "white" if shares[row, column] > 0.5 else "black"
        ax.text(column, row, counts[row, column], ha="center", va="center", color=color)
    ax.set_xticks(range(n), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(n), CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(heat, ax=ax, shrink=0.8, label="share of true class")
    return fig


def plot_predictions(
    images: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    indices: np.ndarray,
    columns: int = 6,
) -> Figure:
    """Show the images at `indices` with true class, predicted class and its probability."""
    if len(indices) == 0:
        raise ValueError("no images to show")
    rows = int(np.ceil(len(indices) / columns))
    fig, axes = plt.subplots(
        rows, columns, figsize=(2.1 * columns, 2.5 * rows), squeeze=False, layout="constrained"
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, indices):
        predicted = int(probabilities[index].argmax())
        ax.imshow(images[index])
        ax.set_title(
            f"#{index}\ntrue: {CLASS_NAMES[labels[index]]}\n"
            f"pred: {CLASS_NAMES[predicted]} ({probabilities[index, predicted]:.2f})",
            fontsize=7,
        )
    return fig
