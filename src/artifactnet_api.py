# src/artifactnet_api.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import onnxruntime as ort

from detector_base import AudioDetector


@dataclass
class ChunkStats:
    n_total: int
    n_valid: int
    n_nan: int

    @property
    def nan_rate(self) -> float:
        return self.n_nan / self.n_total if self.n_total else 0.0

    def to_dict(self) -> Dict[str, float]:
        return {"nan_rate": self.nan_rate, "n_valid": float(self.n_valid), "n_total": float(self.n_total)}


class LocalArtifactNet(AudioDetector):
    """
    ArtifactNet v9.4 (ONNX) — P(AI) in [0,1]. Zgodny z protokolem oficjalnego runnera:
      44.1 kHz mono, chunki 4 s, sampling linspace (n = max(7, len//chunk)), agregacja MEDIANA.
      Normalizacja: np.clip(audio, -1, 1) (kanoniczna, z load_audio_mono). BEZ normalizacji RMS.
    Rozszerzenia wzgledem protokolu (udokumentowane): pomijanie chunkow NaN/Inf oraz twardy
    prog `max_nan_rate` — utwory powyzej progu zwracaja None (wyklucz z estymaty punktowej).
    """
    name = "ArtifactNet v9.4"
    input_sr = 44100

    def __init__(self, model_path: str, *,
                 chunk_seconds: float = 4.0,
                 n_chunks_min: int = 7,
                 max_nan_rate: float = 0.5,
                 clip_input: bool = True,
                 providers: Optional[List[str]] = None) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        self.chunk_size: int = int(chunk_seconds * self.input_sr)
        self.n_chunks_min = n_chunks_min
        self.max_nan_rate = max_nan_rate
        self.clip_input = clip_input
        self.sess = ort.InferenceSession(
            str(path), providers=providers or ort.get_available_providers()
        )
        self._input_name: str = self.sess.get_inputs()[0].name
        self._output_name: str = self.sess.get_outputs()[0].name

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs) -> "LocalArtifactNet":
        return cls(model_path=model_path, **kwargs)

    # ----------------------------------------------------------------- helpers
    def _prep(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=-1)
        if len(x) < self.chunk_size:
            x = np.pad(x, (0, self.chunk_size - len(x)))
        else:
            x = x[:self.chunk_size]
        if self.clip_input:
            x = np.clip(x, -1.0, 1.0)
        return x.reshape(1, -1)

    def predict_chunk(self, chunk: np.ndarray) -> float:
        """Pojedynczy chunk -> P(AI); NaN przy bledzie/niestabilnosci. Pod gain-sweep/diagnostyke."""
        try:
            out = self.sess.run([self._output_name], {self._input_name: self._prep(chunk)})[0]
            return float(np.asarray(out).reshape(-1)[0])
        except Exception:
            return float("nan")

    def _starts(self, n_samples: int) -> List[int]:
        if n_samples < self.chunk_size:
            return [0]
        n = max(self.n_chunks_min, n_samples // self.chunk_size)
        max_start = n_samples - self.chunk_size
        if max_start <= 0:
            return [0]
        return [int(s) for s in np.linspace(0, max_start, n)]

    def _to_input(self, audio_wave: np.ndarray, sr: int) -> np.ndarray:
        if audio_wave.ndim > 1:
            audio_wave = audio_wave.mean(axis=1)
        if sr != self.input_sr:
            audio_wave = librosa.resample(audio_wave, orig_sr=sr, target_sr=self.input_sr)
        return audio_wave

    # ------------------------------------------------------------------ public
    def predict_detailed(self, audio_wave: np.ndarray, sr: int) -> Tuple[Optional[float], Dict[str, float]]:
        wave = self._to_input(audio_wave, sr)
        starts = self._starts(len(wave))
        probs: List[float] = []
        n_nan = 0
        for s in starts:
            p = self.predict_chunk(wave[s:s + self.chunk_size])
            if np.isfinite(p):
                probs.append(p)
            else:
                n_nan += 1
        stats = ChunkStats(n_total=len(starts), n_valid=len(probs), n_nan=n_nan)
        if stats.n_total and stats.nan_rate > self.max_nan_rate:
            return None, stats.to_dict()           # wyklucz: zbyt wiele chunkow niestabilnych
        prob = float(np.median(probs)) if probs else None
        return prob, stats.to_dict()

    def predict(self, audio_wave: np.ndarray, sr: int) -> Optional[float]:
        prob, _ = self.predict_detailed(audio_wave, sr)
        return prob

    def predict_segments(self, audio_wave: np.ndarray, sr: int) -> List[float]:
        """Per-chunk P(AI) (bez NaN). Pod FBP / AudioLIME segmentowe."""
        wave = self._to_input(audio_wave, sr)
        out: List[float] = []
        for s in self._starts(len(wave)):
            p = self.predict_chunk(wave[s:s + self.chunk_size])
            if np.isfinite(p):
                out.append(p)
        return out