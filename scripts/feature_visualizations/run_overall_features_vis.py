import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import re
import yaml

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

def load_yaml(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

PROFESSIONAL_COLORS = {
    "REAL": "#1f77b4",
    "ElevenLabs": "#ff7f0e",
    "SUNO": "#2ca02c",
    "SUNO_PRO": "#d62728",
    "UDIO": "#9467bd",
}

BOX_FILL_COLORS = {
    "REAL": "#aec7e8",
    "ElevenLabs": "#ffbb78",
    "SUNO": "#98df8a",
    "SUNO_PRO": "#ff9896",
    "UDIO": "#c5b0d5",
}

CORRECTNESS_COLORS = {
    "correct": "#2ca02c",
    "incorrect": "#d62728",
}

OUTCOME_COLORS = {
    "TP": "#2ca02c",
    "TN": "#1f77b4",
    "FP": "#ff7f0e",
    "FN": "#d62728",
}

def try_num(s):
    if isinstance(s, bytes):
        s = s.decode('utf-8', errors='ignore')
    match = re.match(r'^(\d+)', s)
    return int(match.group(1)) if match else 999999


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

def flatten_feature(feat_dict, prefix=''):
    result = {}

    for key, val in feat_dict.items():
        col_name = f"{prefix}_{key}" if prefix else key

        if isinstance(val, dict):
            stats_keys = {"min", "mean", "std", "max"}
            if stats_keys.intersection(val.keys()):
                for stat_name, stat_val in val.items():
                    result[f"{col_name}_{stat_name}"] = (
                        float(stat_val) if isinstance(stat_val, (int, float)) else np.nan
                    )
            else:
                nested = flatten_feature(val, prefix=col_name)
                result.update(nested)

        elif isinstance(val, list):
            if len(val) > 0 and all(isinstance(x, (int, float)) for x in val):
                result[f"{col_name}_mean"] = float(np.mean(val))
                result[f"{col_name}_min"] = float(np.min(val))
                result[f"{col_name}_max"] = float(np.max(val))
                result[f"{col_name}_std"] = float(np.std(val)) if len(val) > 1 else 0.0
            else:
                pass

        elif isinstance(val, (int, float)):
            result[col_name] = float(val)
        elif isinstance(val, bool):
            result[col_name] = val
        elif isinstance(val, str):
            result[col_name] = val

    return result

def load_fulltrack_features(json_path: Path):
    """
    Structure features.json:
    {
      "ElevenLabs": {
        "track_key": {
          "type": "full_track",
          "segments": {
            "segment_id": "full_track",
            "features": { "mix": {...} },
            "segment_meta": {
              "model": "ElevenLabs",
              "track_stem": "...",
              ...
            }
          }
        },
        ...
      },
      "REAL": {...},
      "SUNO": {...},
      ...
    }
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []

    type_mapping = {
        "ElevenLabs": "GENERATED",
        "REAL": "REAL",
        "SUNO": "GENERATED",
        "SUNO_PRO": "GENERATED",
        "UDIO": "GENERATED",
    }

    for model_name, tracks_dict in data.items():
        for track_key, track_data in tracks_dict.items():
            if not isinstance(track_data, dict) or "segments" not in track_data:
                continue

            segments = track_data.get("segments", {})
            features = segments.get("features", {})
            mix = features.get("mix", {})
            segment_meta = segments.get("segment_meta", {})

            track_stem = segment_meta.get("track_stem", track_key)

            row = {
                "model": model_name,
                "track_id": track_key,
                "track_stem": track_stem,
                "data_type": type_mapping.get(model_name, model_name),
            }

            flattened_mix = flatten_feature(mix)
            row.update(flattened_mix)
            rows.append(row)

    df = pd.DataFrame(rows)

    if df.empty:
        print("⚠️ Warning: no features loaded from full-track JSON!")
        return df, []

    exclude_cols = {"model", "track_id", "track_stem", "data_type"}
    feature_cols = [
        c
        for c in df.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    print("\n" + "=" * 80)
    print("✅ Full-track features loaded")
    print(f" • Models: {sorted(df['model'].unique().tolist())}")
    print(f" • Total tracks: {len(df)}")
    print(f" • Total numeric features: {len(feature_cols)}")
    print(f" • Sample features: {feature_cols[:10]}")
    print("=" * 80 + "\n")

    return df, feature_cols

def load_predictions(json_path: Path):
    """
    Structure predictions.json:
    {
      "ElevenLabs": {
        "track_key": {
          "file_path": "...",
          "model": "ElevenLabs",
          "track_stem": "...",
          "prediction": 0.98,
          "predicted_class": "Fake" | "Real",
          "track_source": "Fake" | "Real"
        },
        ...
      },
      "REAL": {...},
      ...
    }
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []

    for model_name, tracks_dict in data.items():
        for track_key, info in tracks_dict.items():
            if not isinstance(info, dict):
                continue

            track_stem = info.get("track_stem", track_key)
            pred_score = info.get("prediction", np.nan)
            pred_class = info.get("predicted_class", None)
            true_source = info.get("track_source", None)

            true_label = true_source  # Real/Fake
            pred_label = pred_class

            if true_label is None or pred_label is None:
                outcome = "unknown"
                is_correct = False
            else:
                is_correct = (true_label == pred_label)
                if true_label == "Fake" and pred_label == "Fake":
                    outcome = "TP"
                elif true_label == "Fake" and pred_label == "Real":
                    outcome = "FN"
                elif true_label == "Real" and pred_label == "Fake":
                    outcome = "FP"
                else:
                    outcome = "TN"

            rows.append(
                {
                    "model": model_name,
                    "track_id": track_key,
                    "track_stem": track_stem,
                    "prediction_score": float(pred_score),
                    "pred_label": pred_label,
                    "true_label": true_label,
                    "is_correct": bool(is_correct),
                    "outcome": outcome,
                }
            )

    df = pd.DataFrame(rows)

    if df.empty:
        print("⚠️ Warning: no predictions loaded from JSON!")
        return df

    print("\n" + "=" * 80)
    print("✅ Predictions loaded")
    print(f" • Models: {sorted(df['model'].unique().tolist())}")
    print(f" • Total predictions: {len(df)}")
    print(
        f" • Outcomes counts:\n{df['outcome'].value_counts(dropna=False).to_string()}"
    )
    print("=" * 80 + "\n")

    return df

def merge_features_and_predictions(features_df, preds_df):
    merged = pd.merge(
        features_df,
        preds_df,
        on=["model", "track_stem"],
        how="inner",
        suffixes=("", "_pred"),
    )

    print("\n" + "=" * 80)
    print("✅ Merged features + predictions")
    print(f" • Merged rows: {len(merged)}")
    print(" • Columns sample:", merged.columns[:15].tolist())
    print("=" * 80 + "\n")

    return merged

def build_feature_groups(df, extra_exclude=None):
    if extra_exclude is None:
        extra_exclude = set()

    base_exclude = {
        "model",
        "track_id",
        "track_stem",
        "data_type",
        "prediction_score",
        "pred_label",
        "true_label",
        "is_correct",
        "outcome",
    }

    exclude_cols = base_exclude.union(extra_exclude)

    all_cols = [
        c
        for c in df.columns
        if c not in exclude_cols
        and pd.api.types.is_numeric_dtype(df[c])
        and df[c].notna().sum() > 0
    ]

    feature_groups = defaultdict(list)
    for col in all_cols:
        parts = col.split("_")
        if len(parts) > 1 and parts[-1] in ["min", "mean", "std", "max"]:
            base_name = "_".join(parts[:-1])
            stat = parts[-1]
        else:
            base_name = col
            stat = "single"
        feature_groups[base_name].append((col, stat))

    return feature_groups

from pathlib import Path



from pathlib import Path



def plot_predictions_and_features_grid_sorted_by_prediction(
    df_features: pd.DataFrame,
    output_dir: Path,
    model_order: list[str] | None = None,
    n_points: int = 10,
    dpi: int = 300,
):
    try:
        setup_professional_style()
    except NameError:
        pass

    sns.set_theme(style="whitegrid")

    outputdir = output_dir / "predictions_and_features_grid_sorted_by_prediction"
    outputdir.mkdir(parents=True, exist_ok=True)

    df = df_features.copy()

    if "track_stem" not in df.columns and "trackstem" in df.columns:
        df["track_stem"] = df["trackstem"]

    required_cols = {"model", "track_stem", "prediction_score"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Brakuje wymaganych kolumn: {sorted(missing)}")

    if model_order is None:
        model_order = ["REAL", "ElevenLabs", "SUNO", "SUNO_PRO", "UDIO"]

    available_models = set(df["model"].dropna().unique())
    models = [m for m in model_order if m in available_models]

    if not models:
        raise ValueError("Brak oczekiwanych modeli po normalizacji nazw.")

    feature_groups = build_feature_groups(df)

    def prepare_model_subset_sorted_by_prediction(
        df_model: pd.DataFrame, value_col: str, n_points: int
    ):
        order_df = (
            df_model[["track_stem", "prediction_score"]]
            .dropna(subset=["track_stem", "prediction_score"])
            .groupby("track_stem", as_index=False)["prediction_score"]
            .first()
            .sort_values(["prediction_score", "track_stem"], ascending=[True, True])
            .head(n_points)
            .reset_index(drop=True)
        )

        model_files = order_df["track_stem"].tolist()
        file_idx_map = {f: i for i, f in enumerate(model_files)}

        df_model = df_model[df_model["track_stem"].isin(model_files)].copy()
        df_model["file_index"] = df_model["track_stem"].map(file_idx_map)

        d_pred = (
            df_model[["file_index", "prediction_score"]]
            .dropna()
            .sort_values("file_index")
            .drop_duplicates(subset=["file_index"], keep="first")
            .set_index("file_index")
            .reindex(range(n_points))
            .reset_index()
            .rename(columns={"index": "file_index"})
        )

        d_col = (
            df_model[["file_index", value_col]]
            .dropna()
            .sort_values("file_index")
            .drop_duplicates(subset=["file_index"], keep="first")
            .set_index("file_index")
            .reindex(range(n_points))
            .reset_index()
            .rename(columns={"index": "file_index"})
        )

        return model_files, d_pred, d_col

    for feature_base, column_line in sorted(feature_groups.items()):
        feature_dir = outputdir / feature_base
        feature_dir.mkdir(parents=True, exist_ok=True)

        stat_order = ["min", "mean", "std", "max"]
        columns_sorted = sorted(
            column_line,
            key=lambda x: next((i for i, stat in enumerate(stat_order) if stat == x[1]), 999)
        )

        for col, stat in columns_sorted:
            if col not in df.columns:
                continue

            any_non_empty = False
            prepared = {}

            for model in models:
                df_model = df[df["model"] == model].copy()
                if df_model.empty:
                    continue

                model_files, d_pred, d_col = prepare_model_subset_sorted_by_prediction(
                    df_model, col, n_points
                )

                prepared[model] = {
                    "files": model_files,
                    "pred": d_pred,
                    "feat": d_col,
                }

                if not d_col[col].dropna().empty:
                    any_non_empty = True

            if not any_non_empty:
                continue

            ncols = len(models)
            x = np.arange(n_points)

            fig, axes = plt.subplots(
                2,
                ncols,
                figsize=(4.8 * ncols, 8.8),
                sharex=False,
                sharey="row",
                squeeze=False,
                gridspec_kw={"height_ratios": [1, 1.25]},
            )

            fig.subplots_adjust(
                left=0.06,
                right=0.99,
                top=0.90,
                bottom=0.26,
                wspace=0.18,
                hspace=0.22,
            )

            pred_min, pred_max = 0.0, 1.0

            feat_vals = []
            for model in models:
                if model in prepared:
                    vals = prepared[model]["feat"][col].dropna().values
                    if len(vals) > 0:
                        feat_vals.extend(vals.tolist())

            if feat_vals:
                feat_min = min(feat_vals)
                feat_max = max(feat_vals)
                if feat_min == feat_max:
                    margin = 1.0 if feat_min == 0 else abs(feat_min) * 0.1
                else:
                    margin = (feat_max - feat_min) * 0.08
                feat_ylim = (feat_min - margin, feat_max + margin)
            else:
                feat_ylim = (0, 1)

            for j, model in enumerate(models):
                ax_top = axes[0, j]
                ax_bottom = axes[1, j]

                if model not in prepared:
                    ax_top.set_visible(False)
                    ax_bottom.set_visible(False)
                    continue

                d_pred = prepared[model]["pred"]
                d_col = prepared[model]["feat"]
                model_files = prepared[model]["files"]

                ax_top.plot(
                    x,
                    d_pred["prediction_score"],
                    "o-",
                    linewidth=2.4,
                    markersize=5.5,
                    color="darkred",
                    alpha=0.9,
                    label="Prediction Score",
                )
                ax_top.axhline(y=0.5, color="black", linestyle="-", linewidth=1.6, alpha=0.85)
                ax_top.set_ylim(pred_min, pred_max)
                ax_top.set_xlim(-0.2, n_points - 0.8)
                ax_top.set_title(model, fontsize=13, fontweight="bold", pad=10)
                ax_top.grid(True, alpha=0.25, linestyle="--")

                if j == 0:
                    ax_top.set_ylabel("Prediction Score\n(P > 0.5 = Fake)", fontsize=11, fontweight="bold")
                else:
                    ax_top.set_ylabel("")

                ax_top.legend(loc="upper right", fontsize=8, frameon=True)

                ax_bottom.plot(
                    x,
                    d_col[col],
                    "o-",
                    linewidth=2.4,
                    markersize=5.5,
                    color="steelblue",
                    alpha=0.85,
                    label=col.replace("_", " ").title(),
                )
                ax_bottom.set_ylim(*feat_ylim)
                ax_bottom.set_xlim(-0.2, n_points - 0.8)
                ax_bottom.grid(True, alpha=0.25, linestyle="--")

                if j == 0:
                    ax_bottom.set_ylabel("Feature Value", fontsize=11, fontweight="bold")
                else:
                    ax_bottom.set_ylabel("")

                ax_bottom.set_xlabel("File Index (sorted by prediction)", fontsize=10)
                ax_bottom.set_xticks(x)
                ax_bottom.set_xticklabels([str(i) for i in x], fontsize=8)
                ax_bottom.legend(loc="upper right", fontsize=8, frameon=True)

                short_labels = []
                for i in range(n_points):
                    if i < len(model_files):
                        f = str(model_files[i])
                        label = f"{i}: {f[:18]}..." if len(f) > 18 else f"{i}: {f}"
                    else:
                        label = f"{i}: ---"
                    short_labels.append(label)

                bbox = ax_bottom.get_position()
                x_center = (bbox.x0 + bbox.x1) / 2

                fig.text(
                    x_center,
                    0.06,
                    "\n".join(short_labels),
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    bbox=dict(
                        facecolor="white",
                        edgecolor="lightgray",
                        boxstyle="round,pad=0.30",
                        alpha=0.95,
                    ),
                )

            fig.suptitle(
                f"{feature_base.replace('_', ' ').title()} - {stat.title()} vs Predictions (sorted ascending)",
                fontsize=16,
                fontweight="bold",
                y=0.97,
            )

            safe_col = re.sub(r"[^a-zA-Z0-9_]", "_", col)
            outfile = feature_dir / f"{safe_col}_all_models_sorted_by_prediction.jpg"
            plt.savefig(outfile, dpi=dpi, bbox_inches="tight", facecolor="white")
            plt.close()

            print(f"Saved: {outfile}")

MODEL_ORDER = ['ElevenLabs', 'REAL', 'SUNO', 'SUNO_PRO', 'UDIO']

TYPE_MAPPING = {
    'ElevenLabs': 'GENERATED',
    'REAL':       'REAL',
    'SUNO':       'GENERATED',
    'SUNO_PRO':   'GENERATED',
    'UDIO':       'GENERATED',
}

FEATURE_GROUPS_DEF = {
    'Signal_energy': [
        'rms_'
    ],
    'Frequency_spectrum': [
        'spectral_'
    ],
    'Fundamental_Frequency_Pitch': [
        'f0_', 'intonation_'
    ],
    'Jitter_Shimmer': [
        'jitter_', 'shimmer_'
    ],
    'Vocal_quality': [
        'hnr', 'voice_breaks', 'breath_count'
    ],
    'Rhythm_and_temporal_features': [
        'zero_crossing_rate', 'rhythm_'
    ]
}

_CORR_EXCLUDE = {
    'model', 'track', 'track_id', 'data_type', 'data_type_str',
    'component_name', 'component_type', 'component_key',
    'prediction_score', 'predicted_class',
    'vocals0_influence', 'drums0_influence', 'bass0_influence', 'other0_influence',
    'abs_importance', 'importance', 'component', 'track_stem',
    'low_freq', 'high_freq', 'band_type',
}

TBL_BG         = '#0e1117'
TBL_HEADER_BG  = '#1a1d27'
TBL_ROW_ALT_BG = '#13161f'
TBL_TEXT       = '#d0d0d0'
TBL_HEADER_TXT = '#7a8099'
TBL_POS_STRONG = '#ff6b35'
TBL_POS_MEDIUM = '#e8943a'
TBL_NEG_STRONG = '#2ecc71'
TBL_NEG_MEDIUM = '#27ae60'
TBL_NEAR_ZERO  = '#8899aa'

def _tbl_fmt_value(v):
    if pd.isna(v): return ''
    a = abs(v)
    if a == 0:     return '0'
    if a >= 1000:  return f'{v:,.0f}'
    if a >= 10:    return f'{v:.2f}'
    if a >= 1:     return f'{v:.3f}'
    if a >= 0.001: return f'{v:.4f}'
    return f'{v:.2e}'


def _tbl_fmt_pct(pct):
    if pd.isna(pct) or abs(pct) < 5: return ''
    sign = '+' if pct > 0 else ''
    return f'{sign}{pct:.0f}%'


def _tbl_pct_color(pct):
    if pd.isna(pct) or abs(pct) < 5: return TBL_NEAR_ZERO
    if pct > 0: return TBL_POS_STRONG if abs(pct) >= 30 else TBL_POS_MEDIUM
    return TBL_NEG_STRONG if abs(pct) >= 30 else TBL_NEG_MEDIUM


def parse_args():
    ap = argparse.ArgumentParser(
        description="Visualize full-track audio features vs model predictions."
    )
    ap.add_argument(
        "--config",
        default=(str(ROOT / "configs" / "Features_extraction" / "features_vis.yaml")),
        help="Path to the YAML configuration file."
    )
    return ap.parse_args()

def main():
    args = parse_args()
    config = load_yaml(Path(args.config))

    data_cfg = config.get("data", {})
    output_cfg = config.get("output", {})

    features_path = data_cfg.get("features_path", None)
    preds_path = data_cfg.get("predictions_path", None)
    output_root = output_cfg.get("result_path", None)

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"Features JSON:   {features_path}")
    print(f"Predictions JSON:{preds_path}")
    print(f"Output root:     {output_root}")
    print("=" * 70)

    features_df, _ = load_fulltrack_features(features_path)
    preds_df = load_predictions(preds_path)

    merged_df = merge_features_and_predictions(features_df, preds_df)

    plot_predictions_and_features_grid_sorted_by_prediction(merged_df, output_root)


if __name__ == "__main__":
    main()
