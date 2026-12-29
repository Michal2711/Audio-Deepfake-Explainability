"""Wyciąga z folderu results/ same liczby i pakuje je do małego ZIP-a.
 
Nie kopiuje obrazów, nagrań ani długich tablic. Niczego nie zmienia ani nie usuwa.
Uruchom w głównym folderze repozytorium:  python zbierz_wyniki.py
"""
from __future__ import annotations
 
import json
import sys
import zipfile
from pathlib import Path
from typing import Any
 
NAMES: set[str] = {
    "predictions.json", "explanations.json", "fbp_results.json", "spectrogram_results_occlusion.json",
    "failed_files.json", "fbp_band_profile.json", "fbp_events_correlations.json",
}
WINDOW_KEYS: tuple[str, ...] = (
    "t_start_sec", "t_end_sec", "freq_hz_start", "freq_hz_end", "baseline_pred", "occluded_pred", "importance",
)
MAX_LIST = 1000      # dłuższe listy pomijamy
MAX_FILE_MB = 40     # większe pliki po odchudzeniu pomijamy
 
 
def slim(value: Any) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "window_results" and isinstance(item, list):
                out[key] = {"columns": WINDOW_KEYS, "rows": [[slim(w.get(k)) for k in WINDOW_KEYS] for w in item]}
            else:
                out[key] = slim(item)
        return out
    if isinstance(value, list):
        return [slim(v) for v in value] if len(value) <= MAX_LIST else f"pominięto {len(value)} elementów"
    return value
 
 
def tracks(data: Any) -> list[dict[str, Any]]:
    return [t for files in data.values() if isinstance(files, dict) for t in files.values() if isinstance(t, dict)]
 
 
def check(name: str, data: Any) -> str:
    """Liczy predykcje równe dokładnie 0, czyli możliwe błędy zapisane jako wynik."""
    total = zero = zero_base = n = 0
    if name == "fbp_results.json":
        for track in tracks(data):
            n += 1
            base = {c: v.get("baseline_pred_mean") for c, v in track.get("components", {}).items()}
            zero_base += any(b == 0 for b in base.values())
            for band in track.get("bands", []):
                b = base.get(band.get("component", "mixture"))
                total += 1
                zero += bool(b) and band["importance"] == b
    elif name == "spectrogram_results_occlusion.json":
        for track in tracks(data):
            n += 1
            zero_base += track.get("baseline_pred") == 0
            for window in track.get("window_results") or []:
                total += 1
                zero += window.get("occluded_pred") == 0 and window.get("baseline_pred") != 0
    else:
        return ""
    return f"utworów {n}, pomiarów {total}, podejrzanych zer {zero}, utworów z zerową predykcją bazową {zero_base}"
 
 
def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    if not root.is_dir():
        sys.exit(f"Nie ma folderu {root.resolve()}. Podaj ścieżkę: python zbierz_wyniki.py <folder results>")
    out = Path("wyniki_male.zip")
    report: list[str] = []
    skipped: list[str] = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_LZMA) as z:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = path.relative_to(root)
            if path.parent.name == "configs" and path.suffix == ".yaml":
                z.write(path, rel)
                continue
            if path.name not in NAMES:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                result = check(path.name, data)
                text = json.dumps(slim(data), ensure_ascii=False, separators=(",", ":"))
            except (ValueError, KeyError, TypeError, AttributeError, MemoryError) as error:
                skipped.append(f"{rel}: {type(error).__name__}: {error}")
                continue
            if result:
                report.append(f"{rel.parent}\n    {result}")
                print(report[-1])
            if len(text) > MAX_FILE_MB * 1e6:
                skipped.append(f"{rel}: {len(text) / 1e6:.0f} MB po odchudzeniu")
                continue
            z.writestr(rel.as_posix(), text)
        summary = "\n".join([*report, "", "Pominięte:", *(skipped or ["nic"])])
        z.writestr("raport.txt", summary)
        env = root.resolve().parent / "sonics_req.txt"
        if env.is_file():
            z.write(env, env.name)
    Path("raport.txt").write_text(summary, encoding="utf-8")
    print("\nPominięte:", *(skipped or ["nic"]), sep="\n  ")
    print(f"\nGotowe: {out.resolve()} ({out.stat().st_size / 1e6:.1f} MB) oraz raport.txt")
 
 
if __name__ == "__main__":
    main()
 