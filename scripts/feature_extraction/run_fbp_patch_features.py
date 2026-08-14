from __future__ import annotations
import sys
import csv
import json
from pathlib import Path
import argparse
from collections import defaultdict
from tqdm import tqdm
import yaml
import numpy as np
import librosa

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from band_profile import per_band_spectral_profile, spearman
from feature_extraction import extract_all_features
from feature_calculate import append_update_features

try:
    from scipy.stats import spearmanr
except ImportError:
    spearmanr = None

def load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
    
def parse_args():
    ap = argparse.ArgumentParser(
        description="Compute physical features for FBP bands"
    )
    ap.add_argument(
        "--config",
        default=str(ROOT / "configs" / "FBP_configs" / "fbp_band_features.yaml"),
        help="Path to the YAML configuration file",
    )
    return ap.parse_args()

def build_original_path_map(fbp_root: Path) -> dict[tuple[str, str], str]:
    """(folder, file_name) -> ścieżka oryginału, z fbp_results.json."""
    res = fbp_root / "fbp_results.json"
    mapping: dict[tuple[str, str], str] = {}
    if res.exists():
        with open(res, "r", encoding="utf-8") as f:
            data = json.load(f)
        for folder, files in data.items():
            for fname, d in files.items():
                if d.get("file_path"):
                    mapping[(folder, fname)] = d["file_path"]
    return mapping

def load_metadata_for_components(meta_path: Path, expected_components: str):
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return meta.get("bands", [])

def main():
    args = parse_args()
    cfg = load_yaml(Path(args.config))
    dataset_cfg, output_cfg = cfg.get("dataset", {}), cfg.get("output", {})
    audio_cfg, bands_cfg = cfg.get("audio", {}), cfg.get("fbp_bands", {})

    fbp_root = Path(dataset_cfg.get("fbp_result_path"))   # katalog z fbp_results.json i bands/
    base_path = Path(dataset_cfg.get("base_path"))        # NOWE: oryginalne audio (model/track.*)
    output_root = Path(output_cfg.get("result_path")) / output_cfg.get("experiment_name", "fbp_band_profile")
    output_root.mkdir(parents=True, exist_ok=True)

    sr = int(audio_cfg.get("samplerate", 16000))          # SPÓJNIE z eksperymentem FBP
    n_fft = int(audio_cfg.get("n_fft", 2048))
    hop_length = int(audio_cfg.get("hop_length", 512))
    components = set(bands_cfg.get("components", ["mixture"]))

    bands_root = fbp_root / "bands"
    if not bands_root.exists():
        print(f"[ERROR] Bands directory not found: {bands_root}")
        return
    orig_map = build_original_path_map(fbp_root)

    per_track: dict[tuple[str, str], list[dict]] = {}

    for model_dir in sorted(p for p in bands_root.iterdir() if p.is_dir()):
        model_name = model_dir.name
        for track_dir in tqdm(sorted(d for d in model_dir.iterdir() if d.is_dir()),
                              desc=model_name, unit="track"):
            track_stem = track_dir.name
            for component in components:
                meta_path = track_dir / component / f"{track_stem}_bands_metadata.json"
                if not meta_path.exists():
                    continue
                with open(meta_path, "r", encoding="utf-8") as f:
                    bands = json.load(f).get("bands", [])
                if not bands:
                    continue

                orig = orig_map.get((model_name, track_stem))
                if not orig or not Path(orig).exists():
                    cand = list(base_path.glob(f"{model_name}/{track_stem}.*"))
                    if not cand:
                        print(f"[WARN] Brak oryginału: {model_name}/{track_stem}")
                        continue
                    orig = str(cand[0])

                y, _ = librosa.load(orig, sr=sr, mono=True, duration=120)
                edges = [(float(b["low"]), float(b["high"])) for b in bands]
                profile = per_band_spectral_profile(y, sr, edges, n_fft=n_fft, hop_length=hop_length)

                per_track[(model_name, track_stem)] = [
                    {"low": e[0], "high": e[1],
                     "delta_p": float(b["importance"]),
                     "energy_fraction": profile[e]["energy_fraction"],
                     "flatness": profile[e]["flatness"],
                     "dynamics_floor": profile[e]["dynamics_floor"]}
                    for b, e in zip(bands, edges)
                ]

    # --- agregacja per model + odchylenie od REAL + Spearman ---
    per_model: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for (model_name, _), recs in per_track.items():
        for r in recs:
            bk = (r["low"], r["high"])
            for k in ("delta_p", "energy_fraction", "flatness", "dynamics_floor"):
                per_model[model_name][bk][k].append(r[k])

    def band_means(m: str) -> dict:
        return {bk: {k: float(np.nanmean(v)) for k, v in d.items()}
                for bk, d in per_model[m].items()}

    real = band_means("REAL") if "REAL" in per_model else {}

    summary: dict = {}
    for model_name in per_model:
        means = band_means(model_name)
        bks = sorted(means.keys())
        dp = [means[bk]["delta_p"] for bk in bks]
        flat_dev = [means[bk]["flatness"] - real.get(bk, {}).get("flatness", np.nan) for bk in bks]
        en_dev = [means[bk]["energy_fraction"] - real.get(bk, {}).get("energy_fraction", np.nan) for bk in bks]
        floor_dev = [means[bk]["dynamics_floor"] - real.get(bk, {}).get("dynamics_floor", np.nan) for bk in bks]
        summary[model_name] = {
            "bands": [{"low": bk[0], "high": bk[1],
                    "delta_p": means[bk]["delta_p"],
                    "delta_p_std": float(np.nanstd(per_model[model_name][bk]["delta_p"])),  # dla yerr
                    "energy_fraction": means[bk]["energy_fraction"],
                    "flatness": means[bk]["flatness"],
                    "dynamics_floor": means[bk]["dynamics_floor"],                  # DODANE
                    "flatness_dev_vs_real": flat_dev[i],
                    "energy_dev_vs_real": en_dev[i],
                    "dynamics_floor_dev_vs_real": floor_dev[i]}                     # DODANE
                    for i, bk in enumerate(bks)],
            "spearman_dp_vs_flatness_dev": spearman(dp, flat_dev),
            "spearman_dp_vs_energy_dev": spearman(dp, en_dev),
            "spearman_dp_vs_floor_dev": spearman(dp, floor_dev),                       # DODANE
        }

    out_path = output_root / "fbp_band_profile.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Saved:", out_path)

    real_feat: dict[tuple, dict[str, list]] = defaultdict(
        lambda: {"flatness": [], "energy_fraction": [], "dynamics_floor": []})
    for (model_name, _), recs in per_track.items():
        if model_name != "REAL":
            continue
        for r in recs:
            bk = (r["low"], r["high"])
            for k in ("flatness", "energy_fraction", "dynamics_floor"):
                real_feat[bk][k].append(r[k])
    real_mean = {bk: {k: float(np.nanmean(v)) for k, v in d.items()}
                 for bk, d in real_feat.items()}
 
    event_rows: list[dict] = []
    for (model_name, track_stem), recs in per_track.items():
        for r in recs:
            bk = (r["low"], r["high"])
            rm = real_mean.get(bk, {})
            event_rows.append({
                "source": model_name,
                "track": track_stem,
                "band": f"{int(bk[0])}-{int(bk[1])}Hz",
                "low": bk[0], "high": bk[1],
                "delta_p": r["delta_p"],
                "flatness": r["flatness"],
                "energy_fraction": r["energy_fraction"],
                "dynamics_floor": r["dynamics_floor"],
                "flatness_dev": r["flatness"] - rm.get("flatness", np.nan),
                "energy_dev": r["energy_fraction"] - rm.get("energy_fraction", np.nan),
                "floor_dev": r["dynamics_floor"] - rm.get("dynamics_floor", np.nan),
            })
 
    # zapis dlugiego CSV - do dalszej analizy korelacji per pasmo / per zrodlo
    ev_csv = output_root / "fbp_events_long.csv"
    fields = ["source", "track", "band", "low", "high", "delta_p",
              "flatness", "energy_fraction", "dynamics_floor",
              "flatness_dev", "energy_dev", "floor_dev"]
    with open(ev_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(event_rows)
    print("Saved:", ev_csv, f"({len(event_rows)} zdarzen)")
 
    # korelacje na zdarzeniach: globalnie (wszystkie zrodla generatywne, bez REAL)
    def corr(rows: list[dict], feat: str) -> tuple[float, float, int]:
        dp = np.array([x["delta_p"] for x in rows], float)
        fv = np.array([x[feat] for x in rows], float)
        mask = ~(np.isnan(dp) | np.isnan(fv))
        if mask.sum() < 3 or spearmanr is None:
            return float("nan"), float("nan"), int(mask.sum())
        rho, p = spearmanr(dp[mask], fv[mask])
        return float(rho), float(p), int(mask.sum())
 
    gen_rows = [r for r in event_rows if r["source"] != "REAL"]
    print("\n=== Korelacje na zdarzeniach (utwor x pasmo), zrodla generatywne ===")
    event_summary: dict = {"overall": {}, "per_band": {}}
    for feat in ("flatness_dev", "energy_dev", "floor_dev"):
        rho, p, n = corr(gen_rows, feat)
        event_summary["overall"][feat] = {"rho": rho, "p": p, "n": n}
        print(f"  dP vs {feat:<13} rho={rho:+.3f}  p={p:.3g}  n={n}")
 
    # korelacje per pasmo (czy zaleznosc rozni sie miedzy pasmami)
    bands_present = sorted({r["band"] for r in gen_rows},
                           key=lambda s: int(s.split("-")[0]))
    print("\n=== Per pasmo (dP vs flatness_dev) ===")
    for b in bands_present:
        sub = [r for r in gen_rows if r["band"] == b]
        rho, p, n = corr(sub, "flatness_dev")
        event_summary["per_band"].setdefault(b, {})["flatness_dev"] = {"rho": rho, "p": p, "n": n}
        star = " *" if not np.isnan(p) and p < 0.05 else ""
        print(f"  {b:<14} rho={rho:+.3f}  p={p:.3g}  n={n}{star}")
 
    ev_json = output_root / "fbp_events_correlations.json"
    with open(ev_json, "w", encoding="utf-8") as f:
        json.dump(event_summary, f, indent=2, ensure_ascii=False)
    print("\nSaved:", ev_json)


if __name__ == "__main__":
    main()