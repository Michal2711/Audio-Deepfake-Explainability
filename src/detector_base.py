# src/detector_base.py
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, ClassVar

import librosa
import numpy as np


class AudioDetector(ABC):
    """
    Unified interface for deepfake detectors. Input: mono float32; output: P(Fake/AI) in [0,1].
    None indicates that inference failed (e.g., the entire track is NaN) — not
    Each detector implements at least predict(); the rest have reasonable default implementations.
    """
    name: ClassVar[str] = "detector"
    input_sr: ClassVar[int] = 44100

    @abstractmethod
    def predict(self, audio_wave: np.ndarray, sr: int) -> Optional[float]:
        ...

    def predict_detailed(self, audio_wave: np.ndarray, sr: int) -> Tuple[Optional[float], Dict[str, float]]:
        """Returns (P, diagnostics). By default, no NaN (models without chunking, e.g., SONICS)."""
        return self.predict(audio_wave, sr), {"nan_rate": 0.0, "n_valid": 1.0, "n_total": 1.0}

    # --- z plikow ----------------------------------------------------------
    def predict_from_file(self, audio_path: Union[str, Path],
                          duration: Optional[float] = None) -> Optional[float]:
        y, _ = librosa.load(str(audio_path), sr=self.input_sr, duration=duration, mono=True)
        return self.predict(y, self.input_sr)

    def predict_detailed_from_file(self, audio_path: Union[str, Path],
                                   duration: Optional[float] = None
                                   ) -> Tuple[Optional[float], Dict[str, float]]:
        y, _ = librosa.load(str(audio_path), sr=self.input_sr, duration=duration, mono=True)
        return self.predict_detailed(y, self.input_sr)

    def predict_batch_from_files(self, audio_paths: List[Union[str, Path]], *,
                                 sr: Optional[int] = None,
                                 duration: Optional[float] = None,
                                 verbose: bool = False) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for i, p in enumerate(audio_paths):
            if verbose:
                print(f"   Predicting {i + 1}/{len(audio_paths)}: {Path(p).name}")
            out.append(self.predict_from_file(p, duration=duration))
        return out