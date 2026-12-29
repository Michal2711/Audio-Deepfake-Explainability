"""Draw the README figures from the tables in docs/results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
FIGURES = ROOT / "docs" / "figures"

SURFACE, INK, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
DETECTORS = {"SONICS": "#338ced", "ArtifactNet": "#e76624"}
SIGNED = LinearSegmentedColormap.from_list("signed", ["#84b9f3", "#338ced", "#383838", "#eb6263", "#f6b0b0"])
SOURCES = {"REAL": "Real", "ElevenLabs": "ElevenLabs", "SUNO": "SUNO", "SUNO_PRO": "SUNO PRO", "UDIO": "UDIO"}
PROCESSING = {
    "loudness": "Loudness −14 LUFS", "mp3": "MP3 192 kb/s", "reverb": "Reverb",
    "noise": "Noise, 30 dB SNR", "resampling": "Resampling 22 kHz",
}


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "font.size": 11, "axes.titlesize": 12, "axes.titlelocation": "left",
        "axes.titlepad": 12, "xtick.major.size": 0, "ytick.major.size": 0,
    })


def hz(value: int) -> str:
    return f"{value / 1000:g}k" if value >= 1000 else str(value)


def bands(table: pd.DataFrame) -> pd.Series:
    return table["low_hz"].map(hz) + "–" + table["high_hz"].map(hz)


def save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def share_bars(ax: plt.Axes, counts: dict[str, list[tuple[int, int]]], labels: list[str], title: str) -> None:
    y = np.arange(len(labels))
    for offset, (detector, pairs) in zip((-0.19, 0.19), counts.items()):
        shares = [100 * k / n for k, n in pairs]
        ax.barh(y + offset, shares, height=0.33, color=DETECTORS[detector], label=detector)
        for yi, share, (k, n) in zip(y + offset, shares, pairs):
            ax.text(share + 1.5, yi, f"{k}/{n}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, labels, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title)


def detection() -> None:
    table = pd.read_csv(RESULTS / "predictions.csv").dropna()
    table["fake"] = table["p_fake"] >= 0.5
    table["correct"] = table["fake"] == (table["source"] != "REAL")
    correct: dict[str, list[tuple[int, int]]] = {}
    flipped: dict[str, list[tuple[int, int]]] = {}
    for detector in DETECTORS:
        rows = table[table["detector"] == detector]
        original = rows[rows["audio"] == "original"].set_index(["source", "track"])
        correct[detector] = [(int(original.loc[s, "correct"].sum()), len(original.loc[s])) for s in SOURCES]
        flipped[detector] = []
        for audio in PROCESSING:
            changed = rows[rows["audio"] == audio].set_index(["source", "track"])
            both = original[["fake"]].join(changed[["fake"]], rsuffix="_after", how="inner")
            flipped[detector].append((int((both["fake"] != both["fake_after"]).sum()), len(both)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.42})
    share_bars(axes[0], correct, list(SOURCES.values()), "Tracks classified correctly")
    share_bars(axes[1], flipped, list(PROCESSING.values()), "Decisions flipped by processing the audio")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.115, 1.07), ncol=2,
               frameon=False, labelcolor=INK)
    save(fig, "detection.png")


def heatmap(ax: plt.Axes, values: pd.DataFrame, limit: float, title: str) -> matplotlib.image.AxesImage:
    image = ax.imshow(values, cmap=SIGNED, vmin=-limit, vmax=limit, aspect="auto")
    for (row, col), value in np.ndenumerate(values.to_numpy()):
        dark_ink = abs(value) > 0.6 * limit
        ax.text(col, row, "0" if abs(value) < 0.005 else f"{value:+.2f}".replace("-", "−"), ha="center", va="center",
                fontsize=9.5, color=SURFACE if dark_ink else INK)
    ax.set_xticks(range(values.shape[1]), values.columns)
    ax.set_yticks(range(values.shape[0]), values.index, color=INK)
    ax.set_xticks(np.arange(-0.5, values.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, values.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title)
    return image


def signed_bar(fig: plt.Figure, image: matplotlib.image.AxesImage, axes: list[plt.Axes], limit: float) -> None:
    bar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02, ticks=[-limit, 0, limit])
    bar.ax.set_yticklabels([f"sounds real\n(−{limit:.2f})", "no effect", f"sounds fake\n(+{limit:.2f})"], color=INK)
    bar.outline.set_visible(False)


def frequency_bands() -> None:
    table = pd.read_csv(RESULTS / "frequency_bands.csv")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), gridspec_kw={"hspace": 0.42})
    limit = 0.65
    for ax, detector in zip(axes, DETECTORS):
        rows = table[table["detector"] == detector]
        means = rows.pivot_table(index="source", columns="low_hz", values="delta").loc[list(SOURCES)]
        names = dict(zip(rows["low_hz"], bands(rows)))
        means = means.rename(index=SOURCES, columns=names)
        image = heatmap(ax, means, limit, detector)
    axes[1].set_xlabel("Frequency band turned down (Hz)")
    signed_bar(fig, image, list(axes), limit)
    save(fig, "frequency_bands.png")


def stems() -> None:
    table = pd.read_csv(RESULTS / "audiolime.csv")
    columns = {"other": "Residual", "vocals": "Vocals", "drums": "Drums", "bass": "Bass"}
    means = table.groupby("source")[list(columns)].mean().loc[list(SOURCES)].rename(index=SOURCES, columns=columns)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    signed_bar(fig, heatmap(ax, means, 0.2, "Mean influence of each stem on SONICS"), [ax], 0.2)
    save(fig, "stems.png")


def occlusion(source: str = "UDIO", track: int = 7) -> None:
    table = pd.read_csv(RESULTS / "occlusion.csv")
    rows = table[(table["source"] == source) & (table["track"] == track)]
    grid = rows.pivot(index="low_hz", columns="start_s", values="delta")
    names = dict(zip(rows["low_hz"], bands(rows)))
    # Windows are equally long; the last one overlaps its neighbour to reach the end of the track.
    edges = np.append(grid.columns.to_numpy(), rows["end_s"].max())
    limit = float(rows["delta"].abs().max())
    fig, ax = plt.subplots(figsize=(11, 4.2))
    image = ax.pcolormesh(edges, np.arange(len(grid) + 1), grid, cmap=SIGNED, vmin=-limit, vmax=limit,
                          edgecolors=SURFACE, linewidth=1)
    ax.set_yticks(np.arange(len(grid)) + 0.5, [names[low] for low in grid.index])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hidden band (Hz)")
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"One {SOURCES[source]} track, P(fake) = {rows['p_baseline'].iloc[0]:.2f}")
    signed_bar(fig, image, [ax], limit)
    save(fig, "occlusion.png")


if __name__ == "__main__":
    style()
    detection()
    frequency_bands()
    stems()
    occlusion()
