# compare_fbp_results_across_runs.py

import json
import argparse
from pathlib import Path
from typing import Sequence, Dict, Any
import re
import yaml
import numpy as np
import pandas as pd
import sys
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

def setup_professional_style():
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica"]
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["xtick.labelsize"] = 11
    plt.rcParams["ytick.labelsize"] = 11
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["figure.titlesize"] = 16

    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.5

    plt.rcParams["axes.linewidth"] = 1.5
    plt.rcParams["xtick.major.width"] = 1.5
    plt.rcParams["ytick.major.width"] = 1.5

    sns.set_palette("husl")

PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#ff9896",
    "#98df8a",
    "#c5b0d5",
    "#c49c94",
    "#f7b6d2",
]

def try_num(s: str) -> int:
    if isinstance(s, bytes):
        s = s.decode("utf-8", errors="ignore")
    match = re.match(r"^(\d+)", s)
    return int(match.group(1)) if match else 999999

def extract_run_label(file_path: str) -> str:
    path = Path(file_path)
    name = str(path).lower()

    if "default" in name:
        if "att_0.0" in name:
            return "Default (att 0.0)"
        if "att_0.1" in name:
            return "Default (att 0.1)"
        if "att_0.25" in name:
            return "Default (att 0.25)"
        if "att_0.5" in name:
            return "Default (att 0.5)"
        if "att_0.75" in name:
            return "Default (att 0.75)"
    elif "high_resolution" in name:
        if "att_0.0" in name:
            return "High Res (att 0.0)"
        if "att_0.1" in name:
            return "High Res (att 0.1)"
        if "att_0.25" in name:
            return "High Res (att 0.25)"
        if "att_0.5" in name:
            return "High Res (att 0.5)"
        if "att_0.75" in name:
            return "High Res (att 0.75)"
    else:
        return path.parent.name if path.parent.name != "." else path.stem[:20]

    if "minus14" not in name and "minus23" not in name:
        return "Original"
    elif "base" in name and "minus14" in name:
        return "m14_base"
    elif "base" in name and "minus23" in name:
        return "m23_base"
    elif "mp3_192" in name and "minus14" in name:
        return "m14_mp3_192"
    elif "mp3_192" in name and "minus23" in name:
        return "m23_mp3_192"
    elif "noise_snr30" in name and "minus14" in name:
        return "m14_noise_snr30"
    elif "noise_snr30" in name and "minus23" in name:
        return "m23_noise_snr30"
    elif "resample22k" in name and "minus14" in name:
        return "m14_resample_22k"
    elif "resample22k" in name and "minus23" in name:
        return "m23_resample22k"
    elif "reverb_room" in name and "minus14" in name:
        return "m14_reverb_room"
    elif "reverb_room" in name and "minus23" in name:
        return "m23_reverb_room"
    else:
        return path.parent.name if path.parent.name != "." else path.stem[:20]

def load_single_fbp_root(fbp_root: Path, run_label: str) -> pd.DataFrame:
    rows = []

    bands_root = fbp_root / "bands"
    if not bands_root.exists():
        print(f"[ERROR] Bands directory not found: {bands_root}")
        return pd.DataFrame()

    for model_dir in sorted(bands_root.iterdir()):
        if not model_dir.is_dir():
            continue
        model_name = model_dir.name

        track_dirs = [d for d in model_dir.iterdir() if d.is_dir()]
        for track_dir in track_dirs:
            if not track_dir.is_dir():
                continue
            track_stem = track_dir.name

            for component_dir in track_dir.iterdir():
                if not component_dir.is_dir():
                    continue
                component = component_dir.name

                meta_path = component_dir / f"{track_stem}_bands_metadata.json"
                if not meta_path.exists():

                    continue

                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)

                bands = meta.get("bands", [])
                if not bands:
                    continue

                for band_idx, band in enumerate(bands):
                    low = float(band["low"])
                    high = float(band["high"])
                    importance = float(band["importance"])
                    abs_importance = float(band["abs_importance"])
                    btype = band.get("type", "unknown")
                    comp_from_meta = band.get("component", component)

                    rows.append(
                        {
                            "data_source": model_name,
                            "track_stem": track_stem,
                            "track_index": try_num(track_stem),
                            "component": comp_from_meta,
                            "band_index": band_idx,
                            "low_freq": low,
                            "high_freq": high,
                            "band_center": 0.5 * (low + high),
                            "importance": importance,
                            "abs_importance": abs_importance,
                            "band_type": btype,
                            "run": run_label,
                        }
                    )

    df = pd.DataFrame(rows)
    return df

def load_fbp_bands_for_runs(fbp_roots: Sequence[str]) -> tuple[pd.DataFrame, str]:
    dfs = []
    runs_labels = ""

    for p in fbp_roots:
        fbp_root = Path(p)
        run_label = extract_run_label(p)
        runs_labels += f"{run_label}_"

        print(f"📂 Loading FBP bands from: {fbp_root} (run: {run_label})")
        df_run = load_single_fbp_root(fbp_root, run_label)
        if df_run.empty:
            print(f"[WARN] No data loaded from {fbp_root}")
            continue

        dfs.append(df_run)
        print(f"✅ Loaded {len(df_run)} band rows from {fbp_root}")

    if not dfs:
        raise ValueError("No FBP data loaded from any run!")

    df_all = pd.concat(dfs, ignore_index=True)

    key_cols = ["data_source", "track_stem", "component", "low_freq", "high_freq"]
    keys_per_run = [
        df.groupby(key_cols).size() > 0 for _, df in df_all.groupby("run")
    ]

    common_mask = keys_per_run[0].reindex(keys_per_run[0].index).fillna(False)
    for mask in keys_per_run[1:]:
        common_mask &= mask.reindex(common_mask.index).fillna(False)

    idx = df_all.set_index(key_cols).index
    common_idx = common_mask[common_mask].index
    df_common = df_all[idx.isin(common_idx)].copy()

    df_common = df_common.sort_values(
        ["data_source", "component", "band_center", "run"]
    ).reset_index(drop=True)

    print(
        f"✅ Common FBP data: {len(df_common)} rows across "
        f"{df_common['data_source'].nunique()} sources"
    )
    print(f"   Runs: {sorted(df_common['run'].unique())}")

    return df_common, runs_labels.strip("_")

def plot_fbp_band_importances(df_common: pd.DataFrame, output_dir: Path | None = None):
    setup_professional_style()
    sns.set_theme(style="whitegrid")

    run_names = sorted(df_common["run"].unique())
    legend_runs = " vs ".join(run_names)

    providers = sorted(df_common["data_source"].unique())

    for prov in providers:
        dprov = df_common[df_common["data_source"] == prov].copy()
        if dprov.empty:
            continue

        tracks = sorted(dprov["track_stem"].unique(), key=try_num)
        idx_pos = {t: i for i, t in enumerate(tracks)}
        dprov["file_index"] = dprov["track_stem"].map(idx_pos)

        dprov["band_label"] = (
            dprov["low_freq"].astype(int).astype(str)
            + "-"
            + dprov["high_freq"].astype(int).astype(str)
            + " Hz"
        )

        bands_order = (
            dprov[["band_label", "low_freq"]]
            .drop_duplicates()
            .sort_values("low_freq")["band_label"]
            .tolist()
        )
        if not bands_order:
            continue

        g = sns.FacetGrid(
            dprov,
            col="band_label",
            col_order=bands_order,
            hue="run",
            height=3.2,
            aspect=1.4,
            col_wrap=3,
            sharey=False,
            palette="husl",
            legend_out=False,
        )

        g.map_dataframe(
            sns.lineplot,
            x="file_index",
            y="importance",
            legend=False,
            linewidth=1.5,
            alpha=0.8,
        )

        g.map_dataframe(
            sns.scatterplot,
            x="file_index",
            y="importance",
            legend=False,
            s=90,             
            alpha=0.9,
            edgecolor="white",
            linewidth=0.8,
        )

        g.set_axis_labels("file index", "importance")
        g.set_titles(col_template="{col_name}")
        g.fig.suptitle(
            f"{prov}: FBP band importance vs file index ({legend_runs})",
            y=1.02,
            fontsize=12,
        )

        handles, labels = g.axes.flat[0].get_legend_handles_labels()
        g.fig.legend(
            handles,
            labels,
            title="Run",
            loc="upper left",
            bbox_to_anchor=(0.82, 0.85),
            frameon=True,
            fancybox=True,
            shadow=False,
            fontsize=10,
        )

        short_labels = [t[:18] + "..." if len(t) > 18 else t for t in tracks]
        index_text = "\n".join(f"{i:2d}: {lab}" for i, lab in enumerate(short_labels))
        g.fig.text(
            0.82,
            0.45,
            f"File Mapping:\n{index_text}",
            fontsize=8.8,
            va="top",
            ha="left",
            bbox=dict(
                facecolor="white",
                edgecolor="#d1d5db",
                boxstyle="round,pad=0.4",
                alpha=0.95,
            ),
        )

        g.fig.subplots_adjust(right=0.78)
        plt.subplots_adjust(bottom=0.05)

        if output_dir:
            outfile = output_dir / f"{prov}_fbp_band_importances_by_track.png"
            plt.savefig(outfile, dpi=300, bbox_inches="tight", facecolor="white")
            print(f"💾 Saved: {outfile}")

        plt.close()

def main():
    parser = argparse.ArgumentParser(
        description="FBP band importance – runs comparison (FacetGrid style)"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config.yaml (with list of FBP roots in 'files')",
    )
    args = parser.parse_args()

    with open(Path(args.config), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    fbp_roots = config.get("files", [])
    if not fbp_roots:
        print("❌ No FBP roots specified in config['files']!")
        return

    df_common, runs_labels = load_fbp_bands_for_runs(fbp_roots)

    output_cfg = config.get("output", {})
    output_dir = (
        Path(output_cfg.get("result_path", "results/FBP/Runs_comparison")) / runs_labels
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_fbp_band_importances(df_common, output_dir)
    print(f"✅ All FBP plots saved to {output_dir}")


if __name__ == "__main__":
    main()
