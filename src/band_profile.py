# src/band_profile.py
from __future__ import annotations
from typing import Sequence
import numpy as np
import librosa

Band = tuple[float, float]


def per_band_spectral_profile(audio, sr, bands, n_fft=2048, hop_length=512,
                              floor_pct: float = 5.0, eps: float = 1e-10):
    S = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    total = float(S.sum()) + eps
    out: dict = {}
    for low, high in bands:
        m = (freqs >= low) & (freqs < high)
        if not np.any(m):
            out[(low, high)] = {"energy_fraction": 0.0, "flatness": float("nan"),
                                "dynamics_floor": float("nan")}
            continue
        band = S[m, :]
        e_t = band.sum(axis=0)                       # energia pasma per ramka
        gm = np.exp(np.mean(np.log(band + eps), axis=0))
        am = np.mean(band + eps, axis=0)
        out[(low, high)] = {
            "energy_fraction": float(band.sum() / total),
            "flatness": float(np.mean(gm / am)),
            "dynamics_floor": float(np.percentile(e_t, floor_pct) / (e_t.mean() + eps)),
        }
    return out

def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(x) + 1)
    return ranks


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Korelacja rang Spearmana bez zależności od scipy (bez uśredniania remisów)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return float("nan")
    return float(np.corrcoef(_rankdata(a[mask]), _rankdata(b[mask]))[0, 1])