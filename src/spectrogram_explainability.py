# src/spectrogram_explainability.py
from __future__ import annotations

import json
import time
from functools import wraps
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

import numpy as np
import pandas as pd
import librosa
import librosa.display
import soundfile as sf

from band_profile import per_band_spectral_profile


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import seaborn as sns
from tqdm import tqdm
from typing import NamedTuple

class TimeAggregator:
    def __init__(self):
        self.global_stats = {}
        self.sample_stats = {}

    def record(self, name: str, elapsed: float):
        self.global_stats.setdefault(name, []).append(elapsed)
        self.sample_stats.setdefault(name, []).append(elapsed)

    def reset_sample(self):
        self.sample_stats = {}

    def summary(self, stats: dict[str, list[float]]):
        out = {}
        for name, values in stats.items():
            total = sum(values)
            count = len(values)
            avg = total / count if count > 0 else 0.0
            out[name] = {
                "total": total,
                "count": count,
                "avg": avg
            }
        return out

    def print_sample_summary(self):
        if not self.sample_stats:
            return
        print("\n⏱️ Sample timing summary:")
        for name, s in self.summary(self.sample_stats).items():
            print(f"  - {name}: total {s['total']:.2f}s, calls {s['count']}, avg {s['avg']:.3f}s")

    def print_global_summary(self):
        if not self.global_stats:
            return
        print("\n⏱️ Global timing summary:")
        for name, s in self.summary(self.global_stats).items():
            print(f"  - {name}: total {s['total']:.2f}s, calls {s['count']}, avg {s['avg']:.3f}s")

def timed(name: str):
    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            profiler = getattr(self, "profiler", None)
            start = time.time()
            try:
                return func(self, *args, **kwargs)
            finally:
                elapsed = time.time() - start
                if profiler is not None:
                    profiler.record(name, elapsed)
        return wrapper
    return decorator

class OcclusionResult(NamedTuple):
    importance_map: Optional[np.ndarray]
    spectrogram_db: np.ndarray
    baseline_pred: float
    y: np.ndarray
    S: np.ndarray
    patch_importances: Optional[list[dict]]

class RiseResult(NamedTuple):
    importance_map: Optional[np.ndarray]
    spectrogram_db: np.ndarray
    baseline_pred: float
    y: np.ndarray
    S: np.ndarray
    
class SpectrogramCheckpoint:
    """
        Manages checkpointing for spectrogram experiments
        Args:
            checkpoint_dir: Directory to store checkpoint and logs
    """
    
    def __init__(self, checkpoint_dir: str | Path):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_file = self.checkpoint_dir / "spectrogram_checkpoint.json"
        self.progress_log = self.checkpoint_dir / "spectrogram_progress.txt"
        
    def load_processed_files(self) -> set:
        """Load list of already processed files"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return set(data.get('processed_files', []))
        return set()
    
    def mark_as_processed(self, file_path: str):
        """Mark file as processed"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            data = {'processed_files': [], 'last_updated': None}
        
        if file_path not in data['processed_files']:
            data['processed_files'].append(file_path)
        
        data['last_updated'] = datetime.now().isoformat()
        
        with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        with open(self.progress_log, 'a', encoding='utf-8') as f:
            f.write(f"[PROCESSED] {datetime.now().isoformat()} | {file_path}\n")

def window_spectral_features(y_win: np.ndarray, sr: int,
                             n_fft: int = 2048, hop_length: int = 512) -> dict[str, float]:
    """Feature extraction for a single window of audio."""
    if len(y_win) < n_fft:
        y_win = np.pad(y_win, (0, n_fft - len(y_win)))
    S = np.abs(librosa.stft(y_win, n_fft=n_fft, hop_length=hop_length))
    rms = librosa.feature.rms(S=S)[0]
    flat = librosa.feature.spectral_flatness(S=S)[0]
    return {
        "rms_mean": float(np.mean(rms)), "rms_std": float(np.std(rms)),
        "rms_min": float(np.min(rms)),
        "centroid_mean": float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)[0])),
        "bandwidth_mean": float(np.mean(librosa.feature.spectral_bandwidth(S=S, sr=sr)[0])),
        "rolloff85_mean": float(np.mean(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0])),
        "rolloff99_mean": float(np.mean(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.99)[0])),
        "flatness_mean": float(np.mean(flat)), "flatness_min": float(np.min(flat)),
        "contrast_mean": float(np.mean(librosa.feature.spectral_contrast(S=S, sr=sr))),
        "zcr_mean": float(np.mean(librosa.feature.zero_crossing_rate(y_win)[0])),
        "onset_mean": float(np.mean(librosa.onset.onset_strength(y=y_win, sr=sr))),
    }

def window_band_features(y_win: np.ndarray, sr: int, band: tuple[float, float],
                         n_fft: int = 2048, hop_length: int = 512) -> dict[str, float]:
    """Feature extraction for a single window of audio in a specific frequency band."""
    prof = per_band_spectral_profile(y_win, sr, [band], n_fft=n_fft, hop_length=hop_length)[band]
    return {"energy_fraction": prof["energy_fraction"],
            "flatness": prof["flatness"], "dynamics_floor": prof["dynamics_floor"]}

def visualize_spectrogram_saliency(
    importance_map: np.ndarray,
    spectrogram_db: np.ndarray,
    output_path: str,
    title: str = "Spectrogram Saliency Map",
    sr: int = 44100,
    hop_length: int = 512,
    highlight_percent: float = 20.0,
    abs_threshold: float = None,
    spec_type: str = "mel"
):
    spec_type = spec_type.lower()
    if spec_type == 'stft':
        y_axis = 'hz'
        orig_title = "Original STFT Spectrogram"
        bin_label = "Frequency (Hz)"
    else:
        y_axis = 'mel'
        orig_title = "Original Mel Spectrogram"
        bin_label = "Mel Bin"

    if abs_threshold is not None:
        mask = np.abs(importance_map) >= abs_threshold
        maskinfo = f"|Δ pred| ≥ {abs_threshold:.2f}"
    else:
        pos_thr = np.percentile(importance_map, 100 - highlight_percent)
        neg_thr = np.percentile(importance_map, highlight_percent)
        mask = (importance_map >= pos_thr) | (importance_map <= neg_thr)
        maskinfo = f"Top ±{highlight_percent:.0f}%"

    filtered_map = np.full_like(importance_map, np.nan)
    filtered_map[mask] = importance_map[mask]

    alpha_mask = np.zeros_like(importance_map, dtype=float) + 0.25
    alpha_mask[mask] = 1.0

    # Common axis
    fig, axes = plt.subplots(4, 1, figsize=(18, 16), sharex=True, sharey=True)

    # 1. Original spectrogram
    img1 = librosa.display.specshow(
        spectrogram_db, sr=sr, hop_length=hop_length,
        x_axis='time', y_axis=y_axis, ax=axes[0], cmap='viridis'
    )
    axes[0].set_title(orig_title, fontsize=13, fontweight='bold')
    axes[0].set_ylabel(bin_label, fontsize=11)
    plt.colorbar(img1, ax=axes[0], format='%+2.0f dB')

    # 2. Full importance map
    fullmap_absmax = np.max(np.abs(importance_map))
    img2 = librosa.display.specshow(
        importance_map, sr=sr, hop_length=hop_length,
        x_axis='time', y_axis=y_axis, ax=axes[1],
        cmap='seismic', vmin=-fullmap_absmax, vmax=fullmap_absmax
    )
    axes[1].set_title('Full Importance (Δ Prediction)', fontsize=13, fontweight='bold')
    axes[1].set_ylabel(bin_label, fontsize=11)
    plt.colorbar(img2, ax=axes[1], label='Importance (Δ prediction)', orientation='vertical')

    # 3. Masked importance map
    img3 = librosa.display.specshow(
        filtered_map, sr=sr, hop_length=hop_length,
        x_axis='time', y_axis=y_axis, ax=axes[2],
        cmap='seismic', vmin=-fullmap_absmax, vmax=fullmap_absmax
    )
    axes[2].set_title(f'Highlighted Importance ({maskinfo})', fontsize=13, fontweight='bold')
    axes[2].set_ylabel(bin_label, fontsize=11)
    plt.colorbar(img3, ax=axes[2], label='Importance', orientation='vertical')

    # 4. Overlay: background spectrogram + importance with alpha
    scaled_alpha = 0.20 + 0.55 * (np.abs(importance_map) / (np.max(np.abs(importance_map)) + 1e-8))

    if abs_threshold is not None or highlight_percent is not None:
        is_core = mask
        alpha_mask = np.zeros_like(importance_map, dtype=float) + 0.20
        alpha_mask[is_core] = 0.65
    else:
        alpha_mask = scaled_alpha

    librosa.display.specshow(
        spectrogram_db, sr=sr, hop_length=hop_length,
        x_axis='time', y_axis=y_axis, ax=axes[3],
        cmap='gray', alpha=0.92
    )
    librosa.display.specshow(
        importance_map, sr=sr, hop_length=hop_length,
        x_axis='time', y_axis=y_axis, ax=axes[3],
        cmap='seismic', alpha=alpha_mask,
        vmin=-fullmap_absmax, vmax=fullmap_absmax
    )

    axes[3].set_title(
        f'Spectrogram + Saliency\nHighlighted: {maskinfo} (alpha=1 core, 0.25 background)',
        fontsize=13, fontweight='bold'
    )
    axes[3].set_ylabel(bin_label, fontsize=11)
    axes[3].set_xlabel('Time (s)', fontsize=11)

    # Statistics
    stats_text = (
        f"Mean: {importance_map.mean():.4f} | Max: {importance_map.max():.4f} | "
        f"Min: {importance_map.min():.4f}\n"
        f"{maskinfo} | Highlighted: {np.sum(mask)} ({100*np.mean(mask):.1f}%)"
    )
    axes[3].text(
        0.02, 0.94, stats_text, transform=axes[3].transAxes,
        fontsize=9, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7)
    )

    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Saved: {output_path}")


def append_update_spectrogram_results(
    new_results: dict,
    results_path: Path,
) -> None:
    """
    Structure:
    {
        "ModelA": {
            "file1": { ...result... },
            "file2": { ... }
        },
        "ModelB": { ... }
    }
    """
    merged: dict = {}

    if results_path.exists():
        try:
            with open(results_path, "r", encoding="utf-8") as f:
                merged = json.load(f)
        except Exception:
            print(f"⚠️ Warning: could not read existing spectrogram results from {results_path}")
            merged = {}

    for model_name, files_dict in new_results.items():
        if model_name not in merged:
            merged[model_name] = {}
        for file_key, data in files_dict.items():
            merged[model_name][file_key] = data

    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=4, ensure_ascii=False)

class SpectrogramExplainability:
    """Main class for spectrogram-based explainability experiments"""
    
    def __init__(
        self,
        predictor,
        sr: int = 44100,
        duration: int = 120,
        n_fft: int = 2048,
        hop_length: int = 512,
        win_length: int = 2048,
        n_mels: int = 128,
        n_iter: int = 256,
        spec_type: str = "mel",
        fmax: Optional[float] = None,
        top_n_windows: int = 5,
        method: str = "rise",  # "rise" or "occlusion"
        use_original_audio: bool = True,
        patch_time_frames: int = 2048,
        stride_time_frames: int = 2048,
        patch_freq_percent: float = 25.0,
        stride_freq_percent: float = 25.0,
        frequency_ranges_hz: Optional[list[list[float]]] = None,
        n_masks: int = 500,
        mask_probability: float = 0.5,
        checkpoint_dir: Optional[str | Path] = None,
        highlight_percent: float = 20.0,
        abs_threshold: float = 0.0
    ):
        self.predictor = predictor
        self.sr = sr
        self.duration = duration
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.n_iter = n_iter
        self.top_n_windows = top_n_windows
        self.method = method.lower()
        
        self.spec_type = spec_type.lower()
        if self.spec_type not in ["mel", "stft"]:
            raise ValueError(f"Unsupported spec_type: {spec_type}. Use 'mel' or 'stft'.")

        self.fmax = fmax if fmax is not None else sr // 2

        # Occlusion params
        self.patch_time_frames = patch_time_frames
        self.stride_time_frames = stride_time_frames
        self.patch_freq_percent = patch_freq_percent
        self.stride_freq_percent = stride_freq_percent
        self.use_original_audio = use_original_audio
        self.frequency_ranges_hz = frequency_ranges_hz
        
        # RISE params
        self.n_masks = n_masks
        self.mask_probability = mask_probability

        # visualization params
        self.highlight_percent = highlight_percent
        self.abs_threshold = abs_threshold
        
        self.checkpoint = None
        if checkpoint_dir:
            self.checkpoint = SpectrogramCheckpoint(checkpoint_dir)

        self.profiler = TimeAggregator()
    
    @timed("Predicting audio")
    def _predict_fn(self, waveform: np.ndarray, sr: int) -> float:
        """Wrapper for predictor"""
        prob = self.predictor.predict(waveform, sr)
        if prob is None:
            raise RuntimeError("Detector returned no valid prediction")
        return float(prob)
    
    @timed("Computing spectrogram")
    def _compute_spectrogram(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  
        """Return (S, S_db) for current spec_type"""
        if self.spec_type == "mel":
            S = librosa.feature.melspectrogram(
                y=y, 
                sr=self.sr, 
                n_mels=self.n_mels, 
                n_fft=self.n_fft, 
                hop_length=self.hop_length,
                win_length=self.win_length, 
                fmax=self.fmax
            )
            S_db = librosa.power_to_db(S, ref=np.max)
        else:
            S = librosa.stft(
                y, 
                n_fft=self.n_fft, 
                hop_length=self.hop_length, 
                win_length=self.win_length,
                window='hann',
                center=True
            )
            S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)
        
        return S, S_db
    
    @timed("Inverting spectrogram")
    def _invert_spectrogram(self, S: np.ndarray) -> np.ndarray:
        """Invert spectrogram to audio using current spec_type"""
        if self.spec_type == "mel":
            y_rec = librosa.feature.inverse.mel_to_audio(
                S, 
                sr=self.sr, 
                n_fft=self.n_fft, 
                hop_length=self.hop_length,
                win_length=self.win_length, 
                n_iter=self.n_iter
            )
        else:
            y_rec = librosa.istft(
                S, 
                hop_length=self.hop_length, 
                win_length=self.win_length,
                window='hann',
                center=True
            )
        return y_rec

    def _frequency_bins(self, n_freq: int) -> np.ndarray:
        """Centre frequency (Hz) of every spectrogram row."""
        if self.spec_type == "mel":
            return librosa.mel_frequencies(n_mels=n_freq, fmin=0, fmax=self.fmax)
        return librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)

    def _get_frequency_bin_ranges(self, n_freq: int) -> list[tuple[int, int, float, float, float, float]]:
        hz_bins = self._frequency_bins(n_freq)

        ranges = []
        for hz_start, hz_end in self.frequency_ranges_hz or []:
            if hz_start >= hz_end:
                continue

            f_start = int(np.searchsorted(hz_bins, hz_start, side="left"))
            f_end = int(np.searchsorted(hz_bins, hz_end, side="left"))

            f_start = max(0, min(f_start, n_freq - 1))
            f_end = max(f_start + 1, min(f_end, n_freq))

            real_hz_start = float(hz_bins[f_start])
            real_hz_end = float(hz_bins[f_end - 1])

            ranges.append((f_start, f_end, float(hz_start), float(hz_end), real_hz_start, real_hz_end))

        return ranges

    def _match_len(self, x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        if len(x) > len(ref): return x[:len(ref)]
        if len(x) < len(ref): return np.pad(x, (0, len(ref) - len(x)))
        return x

    def match_rms(self, ref: np.ndarray, x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
        r_ref = float(np.sqrt(np.mean(ref**2) + eps))
        r_x = float(np.sqrt(np.mean(x**2) + eps))
        if r_x < eps:
            return x
        return x * (r_ref / r_x)

    def _save_windows_for_group(
        self,
        y: np.ndarray,
        S: np.ndarray,
        patch_importances: list[dict],
        top_n: int,
        base_save_dir: Path,
        file_name: str,
        group_name: str,
        sort_reverse: bool,
        save_audio: bool = True
    ):
        save_dir = base_save_dir / group_name
        save_dir.mkdir(parents=True, exist_ok=True)

        sorted_patches = sorted(
            patch_importances,
            key=lambda p: abs(p["importance"]),
            reverse=sort_reverse
        )

        top_patches = sorted_patches[:top_n]

        metadata = {
            "file_name": file_name,
            "group": group_name,
            "top_n": int(len(top_patches)),
            "windows": []
        }

        pbar = tqdm(
            top_patches,
            desc=f"    Saving {group_name} ({file_name})",
            unit="win",
            ncols=100,
            leave=False
        )

        for rank, p in enumerate(pbar, 1):
            t_start = p["t_start"]
            t_end = p["t_end"]
            f_start = p["f_start"]
            f_end = p["f_end"]
            freq_hz_start = p["freq_hz_start"]
            freq_hz_end = p["freq_hz_end"]
            importance = float(p["importance"])
            abs_importance = float(abs(importance))

            window_frames = t_end - t_start
            window_samples = max(1, window_frames * self.hop_length)

            if self.use_original_audio:
                start_sample = int(t_start * self.hop_length)
                end_sample = int(start_sample + window_samples)
                end_sample = min(end_sample, len(y))

                y_window = y[start_sample:end_sample]

                if len(y_window) < window_samples:
                    y_window = np.pad(y_window, (0, window_samples - len(y_window)))

            if not self.use_original_audio and save_audio:
                masked_S = np.zeros_like(S)
                masked_S[f_start:f_end, t_start:t_end] = S[f_start:f_end, t_start:t_end]

                y_window_full = self._invert_spectrogram(masked_S)

                start_sample = int(t_start * self.hop_length)
                start_sample = max(0, start_sample)
                end_sample = int(start_sample + window_samples)
                end_sample = min(end_sample, len(y_window_full))

                y_window = y_window_full[start_sample:end_sample]
                if len(y_window_full) < window_samples:
                    y_window_full = np.pad(y_window_full, (0, window_samples - len(y_window_full)))

            importance_type = "POSITIVE" if importance > 0 else "NEGATIVE" if importance < 0 else "NEUTRAL"

            if save_audio:
                out_path = save_dir / (
                    f"{file_name}__{group_name}{rank}_patch_{importance_type}_"
                    f"{abs_importance:.3f}_t{t_start}-{t_end}_f{f_start}-{f_end}.wav"
                )
                sf.write(str(out_path), y_window, self.sr)

            metadata["windows"].append({
                "rank": int(rank),
                "t_start": int(t_start),
                "t_end": int(t_end),
                "f_start": int(f_start),
                "f_end": int(f_end),
                "start_time_sec": float(t_start * self.hop_length / self.sr),
                "end_time_sec": float(t_end * self.hop_length / self.sr),
                "freq_hz_start": float(freq_hz_start),
                "freq_hz_end": float(freq_hz_end),
                "importance": importance,
                "abs_importance": abs_importance,
                "type": importance_type
            })

        pbar.close()

        meta_path = save_dir / f"{file_name}__{group_name}_occlusion_patches_from_list.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    def _save_top_occlusion_patches_from_list(
        self,
        y: np.ndarray,
        S: np.ndarray,
        patch_importances: list[dict],
        top_n: int,
        save_dir: Path | str,
        file_name: str,
    ):
        base_save_dir = Path(save_dir)
        base_save_dir.mkdir(parents=True, exist_ok=True)

        # All patches
        self._save_windows_for_group(
            y=y,
            S=S,
            patch_importances=patch_importances,
            top_n=len(patch_importances),
            base_save_dir=base_save_dir,
            file_name=file_name,
            group_name="all",
            sort_reverse=True,
            save_audio=False
        )

        # Highest importance patches
        self._save_windows_for_group(
            y=y,
            S=S,
            patch_importances=patch_importances,
            top_n=top_n,
            base_save_dir=base_save_dir,
            file_name=file_name,
            group_name="best",
            sort_reverse=True,
            save_audio=True
        )

        # Lowest importance patches
        self._save_windows_for_group(
            y=y,
            S=S,
            patch_importances=patch_importances,
            top_n=top_n,
            base_save_dir=base_save_dir,
            file_name=file_name,
            group_name="worst",
            sort_reverse=False,
            save_audio=True
        )

        positives = [p for p in patch_importances if p["importance"] > 0]
        negatives = [p for p in patch_importances if p["importance"] < 0]

        positives_sorted = sorted(positives, key=lambda p: p["importance"], reverse=True)
        negatives_sorted = sorted(negatives, key=lambda p: p["importance"], reverse=False)

        top_pos = positives_sorted[:top_n]
        top_neg = negatives_sorted[:top_n]

        most_influential = top_pos + top_neg

        self._save_windows_for_group(
            y=y,
            S=S,
            patch_importances=most_influential,
            top_n=len(most_influential),
            base_save_dir=base_save_dir,
            file_name=file_name,
            group_name="most_influential",
            sort_reverse=False,
            save_audio=True
        )

    @timed("Computing occlusion map")
    def _compute_occlusion_map(
        self,
        audio_path: str,
        occlusion_value: float = 0.0,
        baseline_threshold: float = 0.3,
        verbose: bool = True
    ) -> OcclusionResult:
        """
            Generate occlusion-based saliency map for audio spectrogram.

            Supports two frequency modes:
            1) full frequency grid based on patch_freq_percent / stride_freq_percent
            2) explicit frequency ranges in Hz from self.frequency_ranges_hz
        """

        y, _ = librosa.load(audio_path, sr=self.sr, duration=self.duration, mono=True)

        S, S_db = self._compute_spectrogram(y)

        y_recon = self._match_len(self._invert_spectrogram(S), y)
        baseline_pred = self._predict_fn(y_recon, self.sr)

        if verbose:
            print(f" Baseline prediction: {baseline_pred:.4f}")

        if baseline_pred < baseline_threshold:
            if verbose:
                print(f" ⏭️ Baseline too low ({baseline_pred:.4f}), skipping...")
            return OcclusionResult(
                importance_map=None,
                spectrogram_db=S_db,
                baseline_pred=baseline_pred,
                patch_importances=None,
                y=y,
                S=S
            )

        n_freq, n_time = S.shape
        importance_map = np.zeros((n_freq, n_time), dtype=np.float32)
        count_map = np.zeros((n_freq, n_time), dtype=np.float32)

        t_patch = max(1, int(self.patch_time_frames))
        t_stride = max(1, int(self.stride_time_frames))

        patch_positions: list[dict] = []

        # -----------------------------------
        # Time positions
        # -----------------------------------
        time_starts = list(range(0, max(1, n_time - t_patch + 1), t_stride))
        if not time_starts:
            time_starts = [0]

        # Optional: ensure last window reaches the end if stride does not align perfectly
        last_possible_t = max(0, n_time - t_patch)
        if time_starts[-1] != last_possible_t:
            time_starts.append(last_possible_t)

        # -----------------------------------
        # Frequency positions
        # -----------------------------------
        if getattr(self, "frequency_ranges_hz", None):
            freq_ranges = self._get_frequency_bin_ranges(n_freq)

            if verbose:
                print(f" Using configured frequency ranges: {self.frequency_ranges_hz}")
                print(f" Resolved to {len(freq_ranges)} bin ranges")

            for t_start in time_starts:
                t_end = min(t_start + t_patch, n_time)

                for f_start, f_end, hz_start_req, hz_end_req, hz_start_real, hz_end_real in freq_ranges:
                    patch_positions.append({
                        "t_start": int(t_start),
                        "t_end": int(t_end),
                        "f_start": int(f_start),
                        "f_end": int(f_end),
                        "freq_hz_start": float(hz_start_req),
                        "freq_hz_end": float(hz_end_req),
                        "freq_hz_start_bin": float(hz_start_real),
                        "freq_hz_end_bin": float(hz_end_real),
                        "freq_range_source": "config"
                    })

            total_patches = len(patch_positions)

            if verbose:
                print(
                    f" Processing {total_patches} patches "
                    f"(t_patch={t_patch}, t_stride={t_stride}, "
                    f"freq_ranges={len(freq_ranges)})..."
                )

        else:
            patch_freq = int(round(self.patch_freq_percent / 100.0 * n_freq))
            stride_freq = int(round(self.stride_freq_percent / 100.0 * n_freq))
            patch_freq = max(1, patch_freq)
            stride_freq = max(1, stride_freq)

            freq_starts = list(range(0, max(1, n_freq - patch_freq + 1), stride_freq))
            if not freq_starts:
                freq_starts = [0]

            last_possible_f = max(0, n_freq - patch_freq)
            if freq_starts[-1] != last_possible_f:
                freq_starts.append(last_possible_f)

            hz_bins = self._frequency_bins(n_freq)

            for t_start in time_starts:
                t_end = min(t_start + t_patch, n_time)

                for f_start in freq_starts:
                    f_end = min(f_start + patch_freq, n_freq)
                    patch_positions.append({
                        "t_start": int(t_start),
                        "t_end": int(t_end),
                        "f_start": int(f_start),
                        "f_end": int(f_end),
                        "freq_hz_start": float(hz_bins[f_start]),
                        "freq_hz_end": float(hz_bins[f_end - 1]),
                        "freq_hz_start_bin": float(hz_bins[f_start]),
                        "freq_hz_end_bin": float(hz_bins[f_end - 1]),
                        "freq_range_source": "grid"
                    })

            total_patches = len(patch_positions)

            if verbose:
                print(
                    f" Processing {total_patches} patches "
                    f"(t_patch={t_patch}, t_stride={t_stride}, "
                    f"f_patch≈{patch_freq} bins ({self.patch_freq_percent:.1f}%), "
                    f"f_stride≈{stride_freq} bins ({self.stride_freq_percent:.1f}%))..."
                )

        pbar = tqdm(
            patch_positions,
            desc=f" {Path(audio_path).stem[:20]}",
            unit="patch",
            ncols=120,
            disable=not verbose,
            bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} '
                    '[{elapsed}<{remaining}, {rate_fmt}] {postfix}',
        )

        importance_values: list[float] = []
        patch_importances: list[dict] = []

        S_occluded = S.copy()
        file_name = Path(audio_path).stem

        for patch_idx, patch in enumerate(pbar):
            t_start = patch["t_start"]
            t_end = patch["t_end"]
            f_start = patch["f_start"]
            f_end = patch["f_end"]
            freq_hz_start = patch["freq_hz_start"]
            freq_hz_end = patch["freq_hz_end"]

            original_patch = S_occluded[f_start:f_end, t_start:t_end].copy()
            S_occluded[f_start:f_end, t_start:t_end] = occlusion_value

            y_occluded = self._invert_spectrogram(S_occluded)

            S_occluded[f_start:f_end, t_start:t_end] = original_patch

            if len(y_occluded) > len(y):
                y_occluded = y_occluded[:len(y)]
            elif len(y_occluded) < len(y):
                y_occluded = np.pad(y_occluded, (0, len(y) - len(y_occluded)))

            y_occluded = self.match_rms(y_recon, y_occluded)

            occluded_pred = self._predict_fn(y_occluded, self.sr)
            importance = float(baseline_pred - occluded_pred)
            importance_values.append(importance)

            t_start_sec = float(t_start * self.hop_length / self.sr)
            t_end_sec = float(t_end * self.hop_length / self.sr)

            i0, i1 = int(t_start_sec * self.sr), int(t_end_sec * self.sr)
            y_win = y[i0:i1]

            if self.frequency_ranges_hz is None or len(self.frequency_ranges_hz) == 1: # [0, 8000] - full range
                feats = window_spectral_features(y_win, self.sr)
            else:
                feats = window_band_features(y_win, self.sr, (freq_hz_start, freq_hz_end))

            patch_importances.append({
                "patch_idx": int(patch_idx),
                "file_name": file_name,
                "file_path": str(audio_path),
                "t_start": int(t_start),
                "t_end": int(t_end),
                "f_start": int(f_start),
                "f_end": int(f_end),
                "t_start_sec": t_start_sec,
                "t_end_sec": t_end_sec,
                "freq_hz_start": float(freq_hz_start),
                "freq_hz_end": float(freq_hz_end),
                "freq_range_source": patch.get("freq_range_source"),
                "baseline_pred": float(baseline_pred),
                "occluded_pred": float(occluded_pred),
                "importance": importance,
                "features": feats
            })

            importance_map[f_start:f_end, t_start:t_end] += importance
            count_map[f_start:f_end, t_start:t_end] += 1.0

            if len(importance_values) > 0:
                mean_imp = float(np.mean(importance_values[-10:]))
                pbar.set_postfix({
                    "imp": f"{importance:+.3f}",
                    "avg": f"{mean_imp:+.3f}"
                })

        pbar.close()

        importance_map = importance_map / (count_map + 1e-8)

        if verbose:
            covered = int(np.sum(count_map > 0))
            total_cells = int(count_map.size)
            print(
                f" ✅ Completed | Mean importance: {importance_map.mean():.4f}, "
                f"Max: {importance_map.max():.4f}, "
                f"Covered cells: {covered}/{total_cells} ({100.0 * covered / total_cells:.1f}%)"
            )

        return OcclusionResult(
            importance_map=importance_map,
            spectrogram_db=S_db,
            baseline_pred=baseline_pred,
            patch_importances=patch_importances,
            y=y,
            S=S
        )

    @timed("Computing RISE map")
    def _compute_rise_map(
        self,
        audio_path: str,
        baseline_threshold: float = 0.3,
        verbose: bool = True
    ) -> RiseResult:
        """
            RISE (Randomized Input Sampling for Explanation).
            Much faster than occlusion - uses random masks instead of sliding window.
        """
        
        y, _ = librosa.load(audio_path, sr=self.sr, duration=self.duration, mono=True)
        
        S, S_db = self._compute_spectrogram(y)
        
        baseline_pred = self._predict_fn(y, self.sr)
        if verbose:
            print(f"    Baseline prediction: {baseline_pred:.4f}")
        
        if baseline_pred < baseline_threshold:
            if verbose:
                print(f"    ⏭️  Baseline too low ({baseline_pred:.4f}), skipping...")
            return RiseResult(importance_map=None, spectrogram_db=S_db, baseline_pred=baseline_pred, y=y, S=S)
        
        n_freq, n_time = S.shape
        
        if verbose:
            print(f"    Processing {self.n_masks} random masks (RISE method)...")
            print(f"    Spectrogram shape: {n_freq} freq × {n_time} time")
        
        importance_map = np.zeros((n_freq, n_time))
        
        pbar = tqdm(
            range(self.n_masks),
            desc="    Masks",
            unit="mask",
            ncols=100,
            disable=not verbose,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
        )
        
        predictions = []
        
        for mask_idx in pbar:
            # Generate random binary mask
            mask = (np.random.rand(n_freq, n_time) > (1 - self.mask_probability)).astype(float)
            S_masked = S * mask
            
            # Reconstruct audio
            y_masked = self._invert_spectrogram(S_masked)
            
            if len(y_masked) > len(y):
                y_masked = y_masked[:len(y)]
            elif len(y_masked) < len(y):
                y_masked = np.pad(y_masked, (0, len(y) - len(y_masked)))
            
            masked_pred = self._predict_fn(y_masked, self.sr)
            predictions.append(masked_pred)
            
            # Accumulate: importance = mask × prediction
            # High prediction with this mask -> these regions are important
            importance_map += mask * masked_pred
            
            if len(predictions) > 0:
                recent_avg = np.mean(predictions[-10:])
                pbar.set_postfix({
                    'pred': f'{masked_pred:.3f}',
                    'avg': f'{recent_avg:.3f}'
                })
        
        pbar.close()
        
        # Normalize by number of times each cell was unmasked
        # Expected number of masks per cell = n_masks * mask_probability
        importance_map = importance_map / (self.n_masks * self.mask_probability + 1e-8)
        
        # Normalize to [0, 1] range
        importance_map = (importance_map - importance_map.min()) / (importance_map.max() - importance_map.min() + 1e-8)
        
        if verbose:
            print(f"    ✅ Completed | Mean importance: {importance_map.mean():.4f}, "
                f"Max: {importance_map.max():.4f}")
        
        return RiseResult(importance_map=importance_map, spectrogram_db=S_db, baseline_pred=baseline_pred, y=y, S=S)

    def process_audio_file(
        self,
        audio_path: str,
        output_dir: Path,
        baseline_threshold: float = 0.3,
        folder_name: str = ""
    ) -> Optional[Dict[str, Any]]:
        """
            Process single audio file.

            :param audio_path: Path to audio file
            :param output_dir: Output directory for visualizations
            :param baseline_threshold: Minimum baseline prediction to process
            :return: Dictionary with aggregate results + per-window results
        """

        if self.profiler:
            self.profiler.reset_sample()

        file_name = Path(audio_path).stem

        if self.checkpoint:
            processed = self.checkpoint.load_processed_files()
            if str(audio_path) in processed:
                print(f" ⏭️ Already processed, skipping...")
                return None

        if self.method == "rise":
            result = self._compute_rise_map(
                audio_path=audio_path,
                baseline_threshold=baseline_threshold,
                verbose=True
            )
        else:
            result = self._compute_occlusion_map(
                audio_path=audio_path,
                baseline_threshold=baseline_threshold,
                verbose=True
            )

        if result.importance_map is None:
            if self.checkpoint:
                self.checkpoint.mark_as_processed(str(audio_path))
            return None

        if folder_name:
            model_output_dir = output_dir / folder_name
            model_output_dir.mkdir(parents=True, exist_ok=True)
        else:
            model_output_dir = output_dir

        track_output_dir = model_output_dir / file_name
        track_output_dir.mkdir(parents=True, exist_ok=True)

        output_path = track_output_dir / f"saliency_{file_name}.png"
        method_name = "RISE" if self.method == "rise" else "Occlusion"

        visualize_spectrogram_saliency(
            importance_map=result.importance_map,
            spectrogram_db=result.spectrogram_db,
            output_path=str(output_path),
            title=f"{file_name} | {method_name} | Pred: {result.baseline_pred:.3f}",
            sr=self.sr,
            highlight_percent=self.highlight_percent,
            abs_threshold=self.abs_threshold,
            spec_type=self.spec_type
        )

        window_results = []

        if result.importance_map is not None and self.method == "occlusion":
            if result.y is not None and result.S is not None:
                y = result.y
                S = result.S
            else:
                y, _ = librosa.load(audio_path, sr=self.sr, duration=self.duration, mono=True)
                S, _ = self._compute_spectrogram(y)

            windows_dir = track_output_dir / "top_windows"
            windows_dir.mkdir(exist_ok=True)

            self._save_top_occlusion_patches_from_list(
                y=y,
                S=S,
                patch_importances=result.patch_importances,
                top_n=self.top_n_windows,
                save_dir=windows_dir,
                file_name=file_name,
            )

            for patch in (result.patch_importances or []):
                patch_row = dict(patch)
                patch_row["file_path"] = str(audio_path)
                patch_row["file_name"] = file_name
                patch_row["folder"] = folder_name
                patch_row["method"] = self.method
                window_results.append(patch_row)

        if self.checkpoint:
            self.checkpoint.mark_as_processed(str(audio_path))

        if self.profiler:
            self.profiler.print_sample_summary()

        return {
            "file_path": str(audio_path),
            "file_name": file_name,
            "folder": folder_name,
            "method": self.method,
            "baseline_pred": float(result.baseline_pred),
            "mean_importance": float(result.importance_map.mean()),
            "max_importance": float(result.importance_map.max()),
            "min_importance": float(result.importance_map.min()),
            "std_importance": float(result.importance_map.std()),
            "p90_importance": float(np.percentile(result.importance_map, 90)),
            "p10_importance": float(np.percentile(result.importance_map, 10)),
            "num_windows": int(len(window_results)),
            "window_results": window_results,
        }

    def run_experiment(
        self,
        base_path: str | Path,
        output_dir: str | Path,
        models_to_process: Optional[list] = None,
        max_samples_per_model: Optional[int] = None,
        baseline_threshold: float = 0.3,
        resume: bool = True,
        results_path: Optional[str | Path] = None
    ) -> pd.DataFrame:
        """
            Run spectrogram explainability experiment on dataset.

            :param base_path: Base path to dataset
            :param output_dir: Output directory
            :param models_to_process: List of model folders to process (None = all)
            :param max_samples_per_model: Max samples per model folder
            :param baseline_threshold: Minimum prediction threshold
            :param resume: Resume from checkpoint
            :return: DataFrame with aggregate per-file results
        """

        base_path = Path(base_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if results_path is None:
            results_path = output_dir / "spectrogram_explainability_results.json"
        results_path = Path(results_path)

        saliency_dir = output_dir / "saliency_maps"
        saliency_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 70)
        print("🔬 Spectrogram Occlusion Explainability Experiment")
        print("=" * 70)
        print(f"📁 Dataset: {base_path}")
        print(f"📊 Output: {output_dir}")
        print(f"🗺️ Saliency maps: {saliency_dir}")
        print(f"🔧 Method: {self.method.upper()}")
        print(f"💾 Checkpoint: {'Enabled' if self.checkpoint else 'Disabled'}")
        print("=" * 70 + "\n")

        aggregate_tmp_file = output_dir / "spectrogram_results_progress.csv"
        windows_tmp_file = output_dir / "spectrogram_window_results_progress.csv"

        prev_results = []
        if resume and aggregate_tmp_file.exists():
            prev_results = pd.read_csv(aggregate_tmp_file).to_dict("records")

        prev_window_results = []
        if resume and windows_tmp_file.exists():
            prev_window_results = pd.read_csv(windows_tmp_file).to_dict("records")

        results = prev_results
        window_results_all = prev_window_results

        tmp_save_freq = 1

        try:
            for folder in sorted(base_path.iterdir()):
                if not folder.is_dir():
                    continue

                if models_to_process and folder.name not in models_to_process:
                    continue

                print(f"\n📁 Processing folder: {folder.name}")

                audio_files = sorted(list(folder.glob("*.mp3")) + list(folder.glob("*.wav")))

                if max_samples_per_model:
                    audio_files = audio_files[:max_samples_per_model]

                print(f" Found {len(audio_files)} files")

                for idx, audio_file in enumerate(audio_files, 1):
                    print(f"\n 🎵 [{idx}/{len(audio_files)}] {audio_file.name}")

                    try:
                        result = self.process_audio_file(
                            audio_path=str(audio_file),
                            output_dir=saliency_dir,
                            baseline_threshold=baseline_threshold,
                            folder_name=folder.name
                        )
                    except Exception as e:
                        # Not checkpointed, so the next run retries this file.
                        print(f"❌ Skipping {audio_file.name}: {type(e).__name__}: {e}")
                        continue

                    if not result:
                        continue

                    window_rows = result.get("window_results", [])
                    results.append(result)

                    if window_rows:
                        window_results_all.extend(window_rows)

                    if results_path:
                        model_name = result["folder"]
                        file_key = result["file_name"]

                        json_result = dict(result)

                        wrapper = {
                            model_name: {
                                file_key: json_result
                            }
                        }

                        append_update_spectrogram_results(
                            new_results=wrapper,
                            results_path=results_path
                        )

                    if len(results) % tmp_save_freq == 0:
                        pd.DataFrame(results).to_csv(aggregate_tmp_file, index=False)

                        if window_results_all:
                            pd.DataFrame(window_results_all).to_csv(windows_tmp_file, index=False)
                        else:
                            pd.DataFrame().to_csv(windows_tmp_file, index=False)

                        print(f"🔄 Auto-saved progress to {aggregate_tmp_file}")
                        print(f"🔄 Auto-saved window progress to {windows_tmp_file}")

            if not results:
                print("\n⚠️ No results to save!")
                return pd.DataFrame()

            df = pd.DataFrame(results)

            print("\n" + "=" * 70)
            print("✅ Experiment completed!")
            print("=" * 70)
            print(f"📊 Processed files: {len(df)}")
            print(f"🗺️ Saliency maps: {saliency_dir}")
            print("=" * 70 + "\n")

            if self.profiler:
                self.profiler.print_global_summary()

            return df

        except Exception as e:
            print(f"\n\n❌ Critical error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()

            if results:
                pd.DataFrame(results).to_csv(aggregate_tmp_file, index=False)

            if window_results_all:
                pd.DataFrame(window_results_all).to_csv(windows_tmp_file, index=False)

            print(f"⚠️ Crash! Progress auto-saved to {aggregate_tmp_file}")
            print(f"⚠️ Crash! Window progress auto-saved to {windows_tmp_file}")
            raise

def visualize_aggregate_results(
    results_df: pd.DataFrame,
    output_dir: str | Path
):
    """
        Create aggregate visualizations from experiment results.

        :param results_df: DataFrame with aggregate per-file experiment results
        :param output_dir: Output directory for visualizations
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if results_df.empty:
        print("⚠️ Empty results, skipping visualizations")
        return

    required_cols = {"folder", "mean_importance", "max_importance", "baseline_pred"}
    missing_cols = required_cols - set(results_df.columns)
    if missing_cols:
        print(f"⚠️ Missing required columns for aggregate visualization: {sorted(missing_cols)}")
        return

    print("\n📊 Generating aggregate visualizations...")

    sns.set_theme(style="whitegrid", context="talk")

    # --------------------------------------------------
    # 1. Mean importance per model
    # --------------------------------------------------
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=results_df,
        x="folder",
        y="mean_importance",
        errorbar="sd"
    )
    plt.title("Mean Importance per Model Generator", fontsize=14, fontweight="bold")
    plt.xlabel("Model", fontsize=12)
    plt.ylabel("Mean Importance (Δ Prediction)", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "mean_importance_per_model.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(" ✅ mean_importance_per_model.png")

    # --------------------------------------------------
    # 2. Max importance per model
    # --------------------------------------------------
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=results_df,
        x="folder",
        y="max_importance",
        errorbar="sd"
    )
    plt.title("Max Importance per Model Generator", fontsize=14, fontweight="bold")
    plt.xlabel("Model", fontsize=12)
    plt.ylabel("Max Importance (Δ Prediction)", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "max_importance_per_model.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(" ✅ max_importance_per_model.png")

    # --------------------------------------------------
    # 3. Distribution of mean importance
    # --------------------------------------------------
    plt.figure(figsize=(14, 6))
    sns.boxplot(
        data=results_df,
        x="folder",
        y="mean_importance"
    )
    plt.title("Distribution of Mean Importance", fontsize=14, fontweight="bold")
    plt.xlabel("Model", fontsize=12)
    plt.ylabel("Mean Importance", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "importance_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(" ✅ importance_distribution.png")

    # --------------------------------------------------
    # 4. Correlation: baseline_pred vs mean_importance
    # --------------------------------------------------
    plt.figure(figsize=(10, 6))
    for folder in sorted(results_df["folder"].dropna().unique()):
        folder_df = results_df[results_df["folder"] == folder]
        plt.scatter(
            folder_df["baseline_pred"],
            folder_df["mean_importance"],
            label=folder,
            alpha=0.7,
            s=60
        )

    plt.xlabel("Baseline Prediction (Fake Probability)", fontsize=12)
    plt.ylabel("Mean Importance", fontsize=12)
    plt.title("Baseline Prediction vs Mean Importance", fontsize=14, fontweight="bold")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "prediction_vs_importance.png", dpi=300, bbox_inches="tight")
    plt.close()
    print(" ✅ prediction_vs_importance.png")

    # --------------------------------------------------
    # 5. Optional: Std importance per model
    # --------------------------------------------------
    if "std_importance" in results_df.columns:
        plt.figure(figsize=(12, 6))
        sns.barplot(
            data=results_df,
            x="folder",
            y="std_importance",
            errorbar="sd"
        )
        plt.title("Std Importance per Model Generator", fontsize=14, fontweight="bold")
        plt.xlabel("Model", fontsize=12)
        plt.ylabel("Std Importance", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "std_importance_per_model.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(" ✅ std_importance_per_model.png")

    # --------------------------------------------------
    # 6. Optional: Number of windows per file
    # --------------------------------------------------
    if "num_windows" in results_df.columns:
        plt.figure(figsize=(12, 6))
        sns.barplot(
            data=results_df,
            x="folder",
            y="num_windows",
            errorbar="sd"
        )
        plt.title("Number of Occlusion Windows per Model", fontsize=14, fontweight="bold")
        plt.xlabel("Model", fontsize=12)
        plt.ylabel("Number of windows", fontsize=12)
        plt.xticks(rotation=45, ha="right")
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / "num_windows_per_model.png", dpi=300, bbox_inches="tight")
        plt.close()
        print(" ✅ num_windows_per_model.png")

    # --------------------------------------------------
    # 7. Summary statistics
    # --------------------------------------------------
    agg_dict = {
        "mean_importance": ["mean", "std", "min", "max"],
        "max_importance": ["mean", "std", "min", "max"],
        "baseline_pred": ["mean", "std", "min", "max"],
    }

    optional_cols = ["min_importance", "std_importance", "p90_importance", "p10_importance", "num_windows"]
    for col in optional_cols:
        if col in results_df.columns:
            agg_dict[col] = ["mean", "std", "min", "max"]

    summary = results_df.groupby("folder").agg(agg_dict).round(4)
    summary.to_csv(output_dir / "summary_statistics.csv")
    print(" ✅ summary_statistics.csv")

    print(f"\n✅ Aggregate visualizations saved to: {output_dir}\n")