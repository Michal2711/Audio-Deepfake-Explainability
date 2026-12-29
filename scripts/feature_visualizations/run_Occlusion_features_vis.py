"""
Visualization of occlusion results: relationship between window importance and physical features.
The core of loading the config and reading the structure is preserved; visualizations have been redesigned.
"""
from __future__ import annotations
import json
import re
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[0]
SOURCES = ["REAL", "ElevenLabs", "SUNO", "SUNO_PRO", "UDIO"]
GEN = [s for s in SOURCES if s != "REAL"]


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Visualization of occlusion features")
    ap.add_argument("--config", default=str(ROOT / "configs" / "Spec_occlusion_configs" / "occlusion_features_vis.yaml"),
                    help="Path to YAML file")
    return ap.parse_args()


def load_occlusion_dataframe(json_path: Path) -> pd.DataFrame:
    """Flattens the structure model->track->window_results into a table with one row per window."""
    data = json.load(open(json_path, "r", encoding="utf-8"))
    rows: list[dict] = []
    for source, tracks in data.items():
        for track, rec in tracks.items():
            base = float(rec.get("baseline_pred", np.nan))
            for w in rec.get("window_results", []):
                row = {
                    "source": source, "track": track,
                    "patch_idx": w.get("patch_idx"),
                    "t_start_sec": w.get("t_start_sec"), "t_end_sec": w.get("t_end_sec"),
                    "freq_hz_start": w.get("freq_hz_start"), "freq_hz_end": w.get("freq_hz_end"),
                    "baseline_pred": base,
                    "importance": float(w.get("importance", np.nan)),
                }
                feats = w.get("features", {})
                if isinstance(feats, dict):
                    for k, v in feats.items():
                        row[k] = float(v) if isinstance(v, (int, float)) else np.nan
                rows.append(row)
    df = pd.DataFrame(rows)
    # Normalized time position in track (0=start, 1=end) and absolute importance
    df["t_mid_sec"] = (df["t_start_sec"] + df["t_end_sec"]) / 2
    tot = df.groupby(["source", "track"])["t_end_sec"].transform("max")
    df["t_norm"] = df["t_mid_sec"] / tot
    df["abs_importance"] = df["importance"].abs()
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    meta = {"source", "track", "patch_idx", "t_start_sec", "t_end_sec", "freq_hz_start",
            "freq_hz_end", "baseline_pred", "importance", "abs_importance", "t_mid_sec", "t_norm"}
    return [c for c in df.columns if c not in meta and pd.api.types.is_numeric_dtype(df[c])]


# ----------------------------- style -----------------------------
def set_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.titleweight": "bold"})

PALETTE = {"REAL": "#4C72B0", "ElevenLabs": "#DD8452", "SUNO": "#55A868",
           "SUNO_PRO": "#C44E52", "UDIO": "#8172B3"}


# ----------------------------- 1. Correlation Heatmap -----------------------------
def plot_corr_heatmap(df: pd.DataFrame, feats: list[str], out: Path) -> None:
    """rho Spearmana (importance vs feature) per source — main image 'which feature controls the decision'."""
    srcs = [s for s in SOURCES if s in df["source"].unique()]
    mat = np.full((len(feats), len(srcs)), np.nan)
    ann = np.empty_like(mat, dtype=object)
    for j, s in enumerate(srcs):
        sub = df[df["source"] == s]
        for i, f in enumerate(feats):
            x, y = sub["importance"].values, sub[f].values
            m = ~(np.isnan(x) | np.isnan(y))
            if m.sum() >= 5:
                rho, p = spearmanr(x[m], y[m])
                mat[i, j] = rho
                ann[i, j] = f"{rho:+.2f}" + ("*" if p < 0.05 else "")
            else:
                ann[i, j] = ""
    fig, ax = plt.subplots(figsize=(1.6 * len(srcs) + 3, 0.5 * len(feats) + 2))
    sns.heatmap(mat, xticklabels=srcs, yticklabels=feats, annot=ann, fmt="",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1, linewidths=0.5,
                cbar_kws={"label": "rho (importance vs feature)"}, ax=ax)
    ax.set_title("Correlation of window importance with physical features\n(* p<0.05)")
    plt.tight_layout(); fig.savefig(out / "01_corr_heatmap.png"); plt.close(fig)


# ----------------------------- 2. Importance per source -----------------------------
def plot_importance_by_source(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    order = [s for s in SOURCES if s in df["source"].unique()]
    sns.violinplot(data=df, x="source", y="importance", order=order, hue="source",
                   palette=PALETTE, inner="quartile", cut=0, legend=False, ax=ax)
    ax.axhline(0, color="k", lw=1, ls="--", alpha=0.6)
    ax.set_title("Distribution of window importance by source\n(>0: removing the window decreases P(Fake) = the window carried evidence of synthesis)")
    ax.set_xlabel(""); ax.set_ylabel("importance (baseline - occluded)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout(); fig.savefig(out / "02_importance_by_source.png"); plt.close(fig)


# ----------------------------- 3. Decisive windows vs background -----------------------------
def plot_decisive_vs_rest(df: pd.DataFrame, feats: list[str], out: Path, top_q: float = 0.75) -> None:
    """Compare features of windows with high |importance| (upper quartile) vs the rest, per feature."""
    d = df.copy()
    thr = d.groupby("source")["abs_importance"].transform(lambda x: x.quantile(top_q))
    d["grupa"] = np.where(d["abs_importance"] >= thr, "decisive", "background")
    n = len(feats); cols = 3; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows))
    for ax, f in zip(np.ravel(axes), feats):
        sns.boxplot(data=d, x="grupa", y=f, order=["background", "decisive"], hue="grupa",
                    palette={"background": "#B0B0B0", "decisive": "#C44E52"}, showfliers=False, legend=False, ax=ax)
        # test roznicy
        a = d[d.grupa == "decisive"][f].dropna(); b = d[d.grupa == "background"][f].dropna()
        if len(a) > 5 and len(b) > 5:
            from scipy.stats import mannwhitneyu
            _, p = mannwhitneyu(a, b)
            ax.set_title(f"{f}  (p={p:.1e})", fontsize=11)
        else:
            ax.set_title(f, fontsize=11)
        ax.set_xlabel(""); ax.set_ylabel("")
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle("Decisive windows (top quartile |importance|) vs background", y=1.01, fontweight="bold")
    plt.tight_layout(); fig.savefig(out / "03_decisive_vs_rest.png", bbox_inches="tight"); plt.close(fig)

def plot_decisive_vs_rest_v2(
    df: pd.DataFrame,
    feats: list[str],
    out: Path,
    importance_threshold: float = 0.3,
) -> None:
    """
    Compare features of windows with high |importance| (above threshold) vs the rest, per feature.
    """
    d = df.copy()
    d["grupa"] = np.where(
        d["abs_importance"] > importance_threshold,
        "decisive",
        "background",
    )
    print(
        d["grupa"]
        .value_counts(dropna=False)
        .rename_axis("grupa")
        .reset_index(name="n_okien")
    )
    print(
        d.groupby(["source", "grupa"], dropna=False)
        .size()
        .rename("n_okien")
        .reset_index()
        .assign(
            udzial=lambda x: x["n_okien"] / x.groupby("source")["n_okien"].transform("sum")
        )
    )
    n = len(feats)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(5 * cols, 3.6 * rows),
        squeeze=False,
    )
    for ax, feature in zip(axes.ravel(), feats):
        sns.boxplot(
            data=d,
            x="grupa",
            y=feature,
            order=["background", "decisive"],
            hue="grupa",
            palette={
                "background": "#B0B0B0",
                "decisive": "#C44E52",
            },
            showfliers=False,
            legend=False,
            ax=ax,
        )
        decisive = d.loc[d["grupa"] == "decisive", feature].dropna()
        background = d.loc[d["grupa"] == "background", feature].dropna()
        if len(decisive) > 5 and len(background) > 5:
            from scipy.stats import mannwhitneyu
            _, p_value = mannwhitneyu(
                decisive,
                background,
                alternative="two-sided",
            )
            ax.set_title(
                f"{feature}\n"
                f"n decisive={len(decisive)}, "
                f"n background={len(background)}, "
                f"p={p_value:.1e}",
                fontsize=11,
            )
        else:
            ax.set_title(
                f"{feature}\n"
                f"Za mało obserwacji: "
                f"decisive={len(decisive)}, "
                f"background={len(background)}",
                fontsize=11,
            )
        ax.set_xlabel("")
        ax.set_ylabel("")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(
        f"Decisive windows: |importance| > {importance_threshold}",
        y=1.01,
        fontweight="bold",
    )
    plt.tight_layout()
    filename = (
        f"03_v2_decisive_vs_rest_threshold_{importance_threshold:.2f}"
        .replace(".", "_")
        + ".png"
    )
    fig.savefig(
        out / filename,
        bbox_inches="tight",
        dpi=200,
    )
    plt.close(fig)

# ----------------------------- 4. Scatter one feature -----------------------------
def plot_scatter_feature(df: pd.DataFrame, feature: str, out: Path) -> None:
    scatter_dir = out / "scatter"
    scatter_dir.mkdir(parents=True, exist_ok=True)
    g = sns.lmplot(data=df, x=feature, y="importance", hue="source", col="source",
                   col_order=[s for s in SOURCES if s in df["source"].unique()],
                   palette=PALETTE, height=3.4, aspect=0.9, col_wrap=3,
                   scatter_kws={"s": 22, "alpha": 0.6}, line_kws={"lw": 2}, ci=None,
                   facet_kws={"sharex": True, "sharey": True})
    for ax, s in zip(g.axes.ravel(), [s for s in SOURCES if s in df["source"].unique()]):
        sub = df[df["source"] == s]
        m = ~(sub[feature].isna() | sub["importance"].isna())
        if m.sum() >= 5:
            rho, p = spearmanr(sub[feature][m], sub["importance"][m])
            ax.set_title(f"{s}  rho={rho:+.2f}{'*' if p<0.05 else ''}")
        ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.5)
    g.fig.suptitle(f"Importance vs {feature}", y=1.02, fontweight="bold")
    g.savefig(scatter_dir / f"04_scatter_{feature}.png"); plt.close(g.fig)


# ----------------------------- 5. Temporal profile -----------------------------
def plot_temporal_profile(df: pd.DataFrame, out: Path, n_bins: int = 10) -> None:
    """Average |importance| along the normalized position in the track, per source (location in time)."""
    d = df.copy()
    d["bin"] = pd.cut(d["t_norm"], bins=np.linspace(0, 1, n_bins + 1), labels=False, include_lowest=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for s in [s for s in SOURCES if s in d["source"].unique()]:
        g = d[d.source == s].groupby("bin")["abs_importance"].mean()
        ax.plot((g.index + 0.5) / n_bins, g.values, marker="o", label=s, color=PALETTE.get(s))
    ax.set_xlabel("normalized position in the track (0=start, 1=end)")
    ax.set_ylabel("average |importance|")
    ax.set_title("Temporal profile of importance\n(flat = spread out, peak = localized)")
    ax.legend(fontsize=10, ncol=2)
    plt.tight_layout(); fig.savefig(out / "05_temporal_profile.png"); plt.close(fig)


# ----------------------------- Correlation table -----------------------------
def save_corr_table(df: pd.DataFrame, feats: list[str], out: Path) -> None:
    recs = []
    for f in feats:
        for scope, sub in [("ALL_GEN", df[df.source != "REAL"])] + [(s, df[df.source == s]) for s in SOURCES if s in df.source.unique()]:
            x, y = sub["importance"].values, sub[f].values
            m = ~(np.isnan(x) | np.isnan(y))
            if m.sum() >= 5:
                rho, p = spearmanr(x[m], y[m])
                recs.append({"feature": f, "scope": scope, "rho": round(rho, 3), "p": round(p, 4), "n": int(m.sum())})
    pd.DataFrame(recs).to_csv(out / "corr_importance_features.csv", index=False)


# ----------------------------- 6. Paired lines: importance (top) + feature (bottom) -----------------------------
def plot_importance_feature_lines(df: pd.DataFrame, feats: list[str], out: Path,
                                  only_baseline_above: float = 0.3, dpi: int = 300) -> None:
    """One figure per (track x band x feature): two stacked panels on a shared time axis.
    Top  = window importance line (dark red).
    Bottom = feature value line (steel blue).
    Files: lines/<source>/<track>/<band>/<feature>.jpg   (band pominięte, gdy pełne pasmo)
    """
    sns.set_theme(style="whitegrid")
    line_dir = out / "lines"

    def _is_full_band(lo, hi) -> bool:
        return (lo is None) or (hi is None) or (float(hi) - float(lo) >= 7900)

    for (source, track), g_track in df.groupby(["source", "track"]):
        if only_baseline_above is not None and g_track["baseline_pred"].iloc[0] < only_baseline_above:
            continue

        bands = sorted(
            {(row["freq_hz_start"], row["freq_hz_end"]) for _, row in g_track.iterrows()},
            key=lambda b: (float(b[0]) if b[0] is not None else -1),
        )

        for (lo, hi) in bands:
            g = g_track[(g_track["freq_hz_start"] == lo) & (g_track["freq_hz_end"] == hi)]
            g = g.sort_values("t_mid_sec")
            if len(g) < 2:
                continue

            full_band = _is_full_band(lo, hi)
            band_tag = "" if full_band else f"{int(float(lo))}-{int(float(hi))}Hz"
            band_dir = line_dir / source / track.replace("/", "_")
            if not full_band:
                band_dir = band_dir / band_tag
            band_dir.mkdir(parents=True, exist_ok=True)

            t = g["t_mid_sec"].values
            imp = g["importance"].values
            base = float(g["baseline_pred"].iloc[0])

            for f in feats:
                if f not in g or g[f].isna().all():
                    continue
                fig, axes = plt.subplots(
                    2, 1, figsize=(9.5, 8.0), sharex=True, squeeze=False,
                    gridspec_kw={"height_ratios": [1, 1.25], "hspace": 0.18},
                )
                fig.subplots_adjust(left=0.10, right=0.97, top=0.90, bottom=0.10)
                ax_top, ax_bottom = axes[0, 0], axes[1, 0]

                band_suffix = "" if full_band else f"  ({band_tag})"

                # --- TOP: importance ---
                ax_top.axhline(y=0.0, color="black", linestyle="-", linewidth=1.6, alpha=0.85)
                ax_top.plot(t, imp, "o-", linewidth=2.4, markersize=5.5,
                            color="darkred", alpha=0.9, label="Window Importance")
                ax_top.fill_between(t, 0, imp, where=(imp >= 0), color="darkred", alpha=0.12)
                ax_top.fill_between(t, 0, imp, where=(imp < 0), color="steelblue", alpha=0.12)
                j = int(np.nanargmax(np.abs(imp)))
                ax_top.scatter([t[j]], [imp[j]], color="black", zorder=5, s=55,
                               label="Most decisive window")
                ax_top.set_ylabel("Importance (baseline - occluded)", fontsize=11, fontweight="bold")
                ax_top.set_title(f"{source}  |  {track[:58]}{band_suffix}",
                                 fontsize=13, fontweight="bold", pad=10)
                ax_top.grid(True, alpha=0.25, linestyle="--")
                ax_top.legend(loc="upper right", fontsize=8, frameon=True)

                # --- BOTTOM: feature value ---
                feat_label = f.replace("_", " ").title()
                ax_bottom.plot(t, g[f].values, "o-", linewidth=2.4, markersize=5.5,
                               color="steelblue", alpha=0.85, label=feat_label)
                ax_bottom.axvspan(t[j] - 0.4, t[j] + 0.4, color="black", alpha=0.07)
                ax_bottom.set_ylabel("Feature Value", fontsize=11, fontweight="bold")
                ax_bottom.set_xlabel("Time [s] (window center)", fontsize=10)
                ax_bottom.grid(True, alpha=0.25, linestyle="--")
                ax_bottom.legend(loc="upper right", fontsize=8, frameon=True)

                m = ~(np.isnan(imp) | g[f].isna().values)
                if m.sum() >= 3:
                    rho, _ = spearmanr(imp[m], g[f].values[m])
                    ax_bottom.text(0.99, 0.04, f"Spearman rho = {rho:+.2f}",
                                   transform=ax_bottom.transAxes, ha="right", va="bottom",
                                   fontsize=9.5, bbox=dict(facecolor="white", edgecolor="lightgray",
                                                           boxstyle="round,pad=0.30", alpha=0.95))

                fig.suptitle(f"{feat_label} vs Importance{band_suffix}  |  baseline P(Fake) = {base:.2f}",
                             fontsize=15, fontweight="bold", y=0.965)
                safe = re.sub(r"[^a-zA-Z0-9_]", "_", f)
                fig.savefig(band_dir / f"{safe}.jpg", dpi=dpi, bbox_inches="tight", facecolor="white")
                plt.close(fig)

    print("Saved paired line plots to:", line_dir)

def main() -> None:
    args = parse_args()
    cfg = load_yaml(Path(args.config)) if Path(args.config).exists() else {}
    ds = cfg.get("dataset", {}); oc = cfg.get("output", {}); an = cfg.get("analysis", {})

    json_path = Path(ds.get("json_path", ROOT / "spectrogram_results_occlusion.json"))
    out = Path(oc.get("result_path", ROOT / "viz"))
    out.mkdir(parents=True, exist_ok=True)
    thr = float(an.get("baseline_threshold", 0.3))

    set_style()
    df = load_occlusion_dataframe(json_path)
    df = df[df["baseline_pred"] >= thr].copy()
    feats = an.get("features") or feature_columns(df)
    print(f"Loaded {len(df)} windows (baseline>={thr}); features: {feats}")

    plots = set(an.get("plots") or ["corr_heatmap", "importance_by_source", "decisive_vs_rest",
                                    "temporal_profile", "scatter", "corr_table", "lines"])
    if "corr_heatmap" in plots:      plot_corr_heatmap(df, feats, out)
    if "importance_by_source" in plots: plot_importance_by_source(df, out)
    if "decisive_vs_rest" in plots:  plot_decisive_vs_rest(df, feats, out)
    if "decisive_vs_rest_v2" in plots: plot_decisive_vs_rest_v2(df, feats, out, importance_threshold=0.25)
    if "temporal_profile" in plots:  plot_temporal_profile(df, out)
    if "scatter" in plots:           plot_scatter_feature(df, an.get("scatter_feature", "flatness_min"), out)
    if "corr_table" in plots:        save_corr_table(df, feats, out)
    if "lines" in plots:             plot_importance_feature_lines(df, feats, out, only_baseline_above=thr)
    print("Saved data to:", out)


if __name__ == "__main__":
    main()