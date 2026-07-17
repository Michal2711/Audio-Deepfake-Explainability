# src/sonic_predictions.py
from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Optional
import json

from gradio_client import handle_file
import numpy as np
import pandas as pd
import tensorflow as tf
import soundfile as sf

import librosa
import re

# from sonics_api import predict_batch_from_files

def append_update_explanations(new_explanations: dict, explanations_path: Path):
    """
    Adds/update explanations in a JSON file with unified handling of
    full tracks and segments.
    - If entry exists and has non-empty component_influences - do not overwrite
    - If component_influences is empty or entry does not exist - overwrite/add

    :param new_explanations: new explanations dictionary
    :param explanations_path: path to the JSON file
    """

    def is_empty_component_influences(entry: dict) -> bool:
        ci = None
        if entry.get("type") == "full_track":
            ci = entry.get("explanations", {}).get('component_influences')
        elif entry.get("type") == "segment":
            segments = entry.get("segments", {})
            if not segments:
                return True
            for seg_data in segments.values():
                ci_seg = seg_data.get('explanations', {}).get('component_influences')
                if ci_seg is not None and len(ci_seg) > 0:
                    return False
            return True
        else:
            ci = entry.get('component_influences')
        return ci is None or ci == {} or len(ci) == 0

    merged = {}
    if explanations_path.exists():
        try:
            with open(explanations_path, 'r', encoding='utf-8') as f:
                merged = json.load(f)
        except Exception:
            print(f"⚠️ Warning: could not read existing explanations from {explanations_path}")


    for model_name, audio_items in new_explanations.items():
        if model_name not in merged:
            merged[model_name] = audio_items
        else:
            for audio_stem, explanation_data in audio_items.items():
                if audio_stem not in merged[model_name]:
                    merged[model_name][audio_stem] = explanation_data
                else:
                    existing_entry = merged[model_name][audio_stem]

                    if explanation_data.get("type") == "full_track":
                        if is_empty_component_influences(existing_entry):
                            merged[model_name][audio_stem] = explanation_data

                    elif explanation_data.get("type") == "segment":
                        if "segments" not in existing_entry:
                            merged[model_name][audio_stem] = explanation_data
                        else:

                            existing_segments = existing_entry.get("segments", {})
                            new_segments = explanation_data.get("segments", {})

                            for seg_id, seg_expl in new_segments.items():
                                if seg_id not in existing_segments or is_empty_component_influences(existing_segments[seg_id]):
                                    existing_segments[seg_id] = seg_expl

                            merged[model_name][audio_stem]["segments"] = existing_segments

    explanations_path.parent.mkdir(parents=True, exist_ok=True)

    with open(explanations_path, 'w', encoding='utf-8') as f:
        cleaned_data = convert_to_native(merged)
        json.dump(cleaned_data, f, indent=4, ensure_ascii=False)

def convert_to_native(obj):
    import numpy as np

    if isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native(i) for i in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    else:
        return obj

def to_native_dict(d):
    native = {}
    for k, v in d.items():
        if isinstance(v, (np.generic, np.ndarray)):
            native[k] = float(v)
        else:
            native[k] = v
    return native
def run_predictions(
        predictor,
        dataset_path='../../Data/FakeRealMusic',
        explanations_path='predictions.json',
        sample_rate=44100,
        threshold=0.5,
        duration: float | None = 120.0
):
    results = {}

    dataset_path = Path(dataset_path)

    for folder in dataset_path.iterdir():
        if not folder.is_dir():
            continue
        all_audio = list(folder.glob("*.mp3")) + list(folder.glob("*.wav"))
        if not all_audio:
            continue

        print(f"🔊 Processing: {folder.name}: {len(all_audio)} files")
        # probs = predict_batch_from_files(
        #     predictor,
        #     all_audio,
        #     verbose=True,
        #     sr=sample_rate,
        #     duration=duration
        # )

        folder_results = {}
        for i, audio_file in enumerate(all_audio):
            print(f"   Predicting {i + 1}/{len(all_audio)}: {audio_file.name}")
            prob, stats = predictor.predict_detailed_from_file(audio_file, duration=duration)
            safe_name = re.sub(r'[^a-zA-Z0-9_\-]', '_', Path(audio_file).stem)

            folder_results[safe_name] = {
                "file_path": str(audio_file),
                "model": folder.name,
                "track_stem": safe_name,
                "prediction": None if prob is None else float(prob),
                "predicted_class": None if prob is None else ("Fake" if prob > threshold else "Real"),
                "track_source": "Real" if folder.name.lower() == "real" else "Fake",
                "nan_rate": float(stats.get("nan_rate", 0.0)),
                "n_valid": stats.get("n_valid"),
                "n_total": stats.get("n_total"),
            }
        results[folder.name] = folder_results

    output_path = Path(explanations_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\n✅ Results saved in: {explanations_path}")