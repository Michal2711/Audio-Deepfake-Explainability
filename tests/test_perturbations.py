"""Checks on synthetic audio with a fake detector: no model, network or GPU needed."""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from dsp_band_ops import FrequencyBandPerturbation, match_rms, smooth_band_keep_mask
from spectrogram_explainability import SpectrogramExplainability

SR = 16000


class LowBandDetector:
    """Says "fake" as long as the 1 kHz tone is audible; selected calls can fail."""

    def __init__(self, failing_calls: set[int] | None = None) -> None:
        self.failing_calls = failing_calls or set()
        self.calls = 0

    def predict(self, wave: np.ndarray, sr: int) -> float:
        self.calls += 1
        if self.calls in self.failing_calls:
            raise RuntimeError("API unavailable")
        spectrum = np.abs(np.fft.rfft(wave)) ** 2
        freqs = np.fft.rfftfreq(len(wave), 1 / sr)
        return float(spectrum[(freqs > 900) & (freqs < 1100)].sum() / (spectrum.sum() + 1e-12))


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    folder = tmp_path / "data" / "SUNO"
    folder.mkdir(parents=True)
    t = np.arange(8 * SR) / SR
    sf.write(folder / "track.wav", 0.4 * np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 6000 * t), SR)
    return tmp_path / "data"


def run_fbp(dataset: Path, out: Path, detector: LowBandDetector, checkpoint: bool = True) -> dict:
    fbp = FrequencyBandPerturbation(
        predictor=detector, preset="two", presets={"two": [(20, 4000), (4000, 8000)]}, sr=SR,
        checkpoint_dir=out / "checkpoints" if checkpoint else None,
    )
    fbp.run_experiment(dataset, out, results_path=out / "r.json")
    return json.loads((out / "r.json").read_text()) if (out / "r.json").exists() else {}


def test_mask_mutes_band_and_keeps_the_rest() -> None:
    mask = smooth_band_keep_mask(np.array([100.0, 1000.0, 5000.0]), 500, 2000, trans=50)
    assert mask.tolist() == [1.0, 0.0, 1.0]


def test_match_rms() -> None:
    ref = np.full(100, 0.5)
    assert np.allclose(match_rms(ref, ref * 0.1), ref, atol=1e-3)


@pytest.mark.parametrize("checkpoint", [True, False])
def test_fbp_finds_the_band_the_detector_uses(dataset: Path, tmp_path: Path, checkpoint: bool) -> None:
    low, high = run_fbp(dataset, tmp_path / "out", LowBandDetector(), checkpoint)["SUNO"]["track"]["bands"]
    assert low["importance"] > 0.8
    assert high["importance"] < 0.01


def test_fbp_retries_a_failed_call_instead_of_scoring_it_as_zero(dataset: Path, tmp_path: Path) -> None:
    clean = run_fbp(dataset, tmp_path / "a", LowBandDetector())
    retried = run_fbp(dataset, tmp_path / "b", LowBandDetector({4}))
    assert retried["SUNO"]["track"]["bands"] == clean["SUNO"]["track"]["bands"]


def test_fbp_failed_file_is_retried_on_the_next_run(dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert run_fbp(dataset, out, LowBandDetector(set(range(1, 100)))) == {}
    assert "track" in run_fbp(dataset, out, LowBandDetector())["SUNO"]


def test_unknown_preset_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown band preset"):
        FrequencyBandPerturbation(predictor=LowBandDetector(), preset="typo")


@pytest.mark.parametrize("ranges", [None, [[0, 4000], [4000, 8000]]])
def test_occlusion_finds_the_band_the_detector_uses(dataset: Path, tmp_path: Path, ranges: list | None) -> None:
    explainer = SpectrogramExplainability(
        predictor=LowBandDetector(), sr=SR, spec_type="stft", method="occlusion", patch_time_frames=128,
        stride_time_frames=128, patch_freq_percent=50, stride_freq_percent=50, frequency_ranges_hz=ranges,
    )
    explainer.run_experiment(dataset, tmp_path, results_path=tmp_path / "r.json")
    windows = json.loads((tmp_path / "r.json").read_text())["SUNO"]["track"]["window_results"]
    best = max(windows, key=lambda w: w["importance"])
    assert best["freq_hz_start"] <= 1000 <= best["freq_hz_end"]
