import json
from unittest import result
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import sys
import argparse
from pathlib import Path
from collections import defaultdict
import re

import yaml

import matplotlib; matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

PROFESSIONAL_COLORS = {
    'REAL': '#1f77b4',
    'ElevenLabs': '#ff7f0e',
    'SUNO': '#2ca02c',
    'SUNO_PRO': '#d62728',
    'UDIO': '#9467bd'
}

BOX_FILL_COLORS = {
    'REAL': '#aec7e8',
    'ElevenLabs': '#ffbb78',
    'SUNO': '#98df8a',
    'SUNO_PRO': '#ff9896',
    'UDIO': '#c5b0d5'
}

SIGN_COLORS = {
    'positive': '#2ca02c',
    'negative': '#d62728'
}

def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
    
def parse_args():
    ap = argparse.ArgumentParser(
        description="Visualize FBP feature importance results"
    )
    ap.add_argument(
        "--config",
        default=str(ROOT / "configs" / "occlusion_features_vis.yaml"),
        help="Path to the YAML configuration file",
    )
    return ap.parse_args()

def setup_professional_style():
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica']
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 13
    plt.rcParams['xtick.labelsize'] = 11
    plt.rcParams['ytick.labelsize'] = 11
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.titlesize'] = 16
    
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['grid.linestyle'] = '--'
    plt.rcParams['grid.linewidth'] = 0.5
    
    plt.rcParams['axes.linewidth'] = 1.5
    plt.rcParams['xtick.major.width'] = 1.5
    plt.rcParams['ytick.major.width'] = 1.5
    
    sns.set_palette("husl")

def safe_reindex_fill(df, index_col, target_idx):
    df_sorted = df.sort_values(index_col)
    df_reidx = df_sorted.set_index(index_col).reindex(target_idx, method='ffill')
    df_final = df_reidx.ffill().reset_index()
    df_final.rename(columns={'index': index_col}, inplace=True)
    return df_final

_POS_STRONG     = '#ff6b35'
_POS_MEDIUM     = '#e8943a'
_NEG_STRONG     = '#2ecc71'
_NEG_MEDIUM     = '#27ae60'
_NEAR_ZERO      = '#8899aa'


def plot_delta_vs_profile(
    summary: dict,
    out_dir: Path,
    dev_key: str,
    dev_label: str,
    spearman_key: str,
    skip: tuple[str, ...] = ("REAL",),
    near_zero_thr: float = 0.05,
    bar_color: tuple[float, float, float] = (0.27, 0.45, 0.77),
    line_color: str = "firebrick",
) -> None:
    """Per generator: słupki Δp (z błędem i wyszarzeniem pasm ~zerowych) + linia
    odchylenia deskryptora od REAL, z podpisem korelacji Spearmana w tytule.

    summary:       zawartość fbp_band_profile.json (dict {model: {...}}).
    dev_key:       klucz odchylenia w rekordzie pasma, np. 'flatness_dev_vs_real',
                   'energy_dev_vs_real', 'dynamics_floor_dev_vs_real'.
    dev_label:     etykieta osi prawej / linii.
    spearman_key:  klucz wartości ρ w rekordzie modelu.
    near_zero_thr: |Δp| poniżej tej wartości -> słupek wyszarzony (pasmo nieaktywne).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    for model_name, d in summary.items():
        if model_name in skip:
            continue

        bands = d.get("bands", [])
        if not bands:
            continue

        labels = [f'{int(b["low"])}-{int(b["high"])}' for b in bands]
        dp = np.array([b.get("delta_p", np.nan) for b in bands], dtype=float)
        dp_std = np.array([b.get("delta_p_std", 0.0) for b in bands], dtype=float)
        dev = np.array([b.get(dev_key, np.nan) for b in bands], dtype=float)
        x = np.arange(len(labels))

        colors = [(*bar_color, 0.85 if abs(v) >= near_zero_thr else 0.22) for v in dp]

        fig, ax1 = plt.subplots(figsize=(9, 5))
        ax1.bar(
            x, dp,
            yerr=dp_std if np.any(dp_std > 0) else None,
            capsize=3, error_kw={"elinewidth": 1, "alpha": 0.6},
            color=colors,
        )
        ax1.axhline(0, color="black", lw=0.8)
        ax1.set_ylabel("Δp (istotność pasma, FBP)")
        ax1.set_xlabel("Pasmo [Hz]")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=45)

        ax2 = ax1.twinx()
        ax2.plot(x, dev, "o-", color=line_color, linewidth=2, markersize=6)
        ax2.set_ylabel(dev_label)

        rho = d.get(spearman_key, float("nan"))
        ax1.set_title(f"{model_name} | Spearman(Δp, {dev_label}) = {rho:.2f}")

        fig.tight_layout()
        fig.savefig(out_dir / f"{model_name}__delta_vs_{dev_key}.png", dpi=200)
        plt.close(fig)

def plot_spearman_summary(summary: dict, out_dir: Path, skip: tuple[str, ...] = ("REAL",)) -> None:
    """Zbiorczy wykres zgodności FBP ↔ profil obiektywny dla wszystkich generatorów."""
    out_dir.mkdir(parents=True, exist_ok=True)
    models = [m for m in summary if m not in skip]
    flat = [summary[m].get("spearman_dp_vs_flatness_dev", np.nan) for m in models]
    en = [summary[m].get("spearman_dp_vs_energy_dev", np.nan) for m in models]
    x = np.arange(len(models)); w = 0.38

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w / 2, flat, w, label="Δp vs Δflatness", color="firebrick", alpha=0.85)
    ax.bar(x + w / 2, en, w, label="Δp vs Δenergy", color="steelblue", alpha=0.85)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=45)
    ax.set_ylabel("Spearman ρ"); ax.set_ylim(-1, 1); ax.legend()
    ax.set_title("Zgodność FBP ↔ profil obiektywny (per generator)")
    fig.tight_layout()
    fig.savefig(out_dir / "spearman_summary.png", dpi=200)
    plt.close(fig)

def main():
    args = parse_args()
    cfg = load_yaml(Path(args.config))

    profile_path = Path(cfg["profile"]["profile_path"])
    out_dir = Path(cfg["output"]["result_path"])
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(profile_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    print(f"Modele: {list(summary.keys())}")

    plot_delta_vs_profile(summary, out_dir,
                          dev_key="flatness_dev_vs_real",
                          dev_label="Δflatness vs REAL",
                          spearman_key="spearman_dp_vs_flatness_dev")
    plot_delta_vs_profile(summary, out_dir,
                          dev_key="energy_dev_vs_real",
                          dev_label="Δenergy vs REAL",
                          spearman_key="spearman_dp_vs_energy_dev")
    plot_delta_vs_profile(summary, out_dir,
                      dev_key="dynamics_floor_dev_vs_real",
                      dev_label="Δfloor (cisza) vs REAL",
                      spearman_key="spearman_dp_vs_floor_dev")
    plot_spearman_summary(summary, out_dir)

    print("Saved visualizations to:", out_dir)


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()