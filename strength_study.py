"""Measure vocal attenuation and backing changes at three playback strengths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from audiofile import read_stereo
from evaluate import sha256_file
from pipeline import RATE, Separator, render_array

STRENGTHS = (0.50, 0.75, 1.00)
METRICS = (
    "backing_only_output_level_db",
    "backing_only_waveform_change_db",
    "voice_only_output_level_db",
    "mix_fitted_backing_level_db",
    "mix_fitted_residual_voice_level_db",
    "mix_unexplained_level_db",
)
POWER_FLOOR = 1e-8  # -80 dBFS RMS over the excerpt.


def dot(left, right):
    return float(np.einsum("ij,ij->", left, right, dtype=np.float64))


def power_db(output_power, reference_power):
    return float(10 * np.log10(max(output_power / reference_power, 1e-12)))


def fit_reference_stems(backing, voice, estimate, backing_energy, voice_energy):
    """Jointly fit both references to a vocal estimate across time and channels."""
    cross = dot(backing, voice)
    gram = np.array([[backing_energy, cross], [cross, voice_energy]])
    if (min(backing_energy, voice_energy) / voice.size < POWER_FLOOR
            or np.linalg.cond(gram) > 1e6):
        return None
    backing_gain, voice_gain = np.linalg.solve(gram, [dot(backing, estimate), dot(voice, estimate)])
    error = estimate - backing_gain * backing - voice_gain * voice
    return float(backing_gain), float(voice_gain), dot(error, error)


def predict(separator, audio, cache_dir, name):
    result, _ = render_array(separator, audio)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_dir, delete=False) as temp:
            np.save(temp, result)
        os.replace(temp.name, cache_dir / (name + ".npy"))
    return result


def evaluate_shard(job):
    model, group, cache = job
    separator = Separator(model)
    rows = []
    for index, track, mix_path, vocal_path in group:
        mix = read_stereo(mix_path)
        vocals = read_stereo(vocal_path)
        if mix.shape != vocals.shape:
            raise ValueError(f"Unaligned mixture and vocal file lengths: {track}")
        backing = mix - vocals
        folder = None if cache is None else cache / f"{index:03d}"
        backing_prediction = predict(separator, backing, folder, "backing")
        solo_prediction = predict(separator, vocals, folder, "vocals")
        mix_prediction = predict(separator, mix, folder, "mix")

        backing_energy = dot(backing, backing)
        voice_energy = dot(vocals, vocals)
        mix_energy = dot(mix, mix)
        false_positive_energy = dot(backing_prediction, backing_prediction)
        fit = fit_reference_stems(backing, vocals, mix_prediction, backing_energy, voice_energy)
        by_strength = {}
        for gain in STRENGTHS:
            scores = dict.fromkeys(METRICS, None)
            if backing_energy / backing.size >= POWER_FLOOR:
                altered = backing - gain * backing_prediction
                scores["backing_only_output_level_db"] = power_db(dot(altered, altered), backing_energy)
                scores["backing_only_waveform_change_db"] = power_db(
                    gain**2 * false_positive_energy, backing_energy)
            if voice_energy / vocals.size >= POWER_FLOOR:
                residual = vocals - gain * solo_prediction
                scores["voice_only_output_level_db"] = power_db(dot(residual, residual), voice_energy)
            if fit is not None and mix_energy / mix.size >= POWER_FLOOR:
                backing_gain, voice_gain, error_energy = fit
                scores["mix_fitted_backing_level_db"] = power_db((1 - gain * backing_gain)**2, 1)
                scores["mix_fitted_residual_voice_level_db"] = power_db((1 - gain * voice_gain)**2, 1)
                scores["mix_unexplained_level_db"] = power_db(gain**2 * error_energy, mix_energy)
            by_strength[str(round(100 * gain))] = scores
        rows.append({
            "index": index, "track": track, "frames": len(mix), "by_strength": by_strength,
            "estimated_vocal_projection_coefficients_backing_voice": None if fit is None else list(fit[:2]),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="prepare_musdb7.py test.json")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Optional output directory for per-source estimates")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    tracks = json.loads(args.manifest.read_text())["test"]
    if not tracks:
        parser.error("Empty test manifest")
    base = args.manifest.parent
    items = [(index, track.get("id", track["mix"]), base / track["mix"], base / track["vocals"])
             for index, track in enumerate(tracks)]
    if len({item[1] for item in items}) != len(items):
        parser.error("Duplicate test track id")
    workers = min(len(items), args.jobs)
    jobs = [(args.model, items[k::workers], args.cache) for k in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for part in pool.map(evaluate_shard, jobs) for row in part]
    rows.sort(key=lambda row: row["index"])

    summary = {}
    for strength in rows[0]["by_strength"]:
        summary[strength] = {}
        for metric in METRICS:
            values = [row["by_strength"][strength][metric] for row in rows]
            values = [value for value in values if value is not None]
            quartiles = np.percentile(values, [25, 50, 75]).tolist() if values else [None] * 3
            summary[strength][metric] = {
                "tracks": len(values), "p25": quartiles[0], "median": quartiles[1], "p75": quartiles[2],
            }
    result = {
        "test_excerpts": len(rows), "sample_rate_hz": RATE,
        "model_sha256": sha256_file(args.model), "manifest_sha256": sha256_file(args.manifest),
        "method": [
            "No training. One cold-start, latency-compensated frozen vocal prediction for each backing-only, vocal-only and mixed input.",
            "backing_only_output_level_db and voice_only_output_level_db compare processed stereo RMS with input RMS. A similar overall level can conceal changes of timbre.",
            "backing_only_waveform_change_db compares RMS of the subtracted estimate on isolated backing with original backing RMS. This changes exactly in proportion to subtraction strength for a given estimate.",
            "mix_fitted levels jointly fit the estimated voice to backing and vocal reference waveforms over the full stereo excerpt by least squares. They describe globally coherent amplitude gains. Individual instruments and local timbre can change independently. Signed estimate coefficients are recorded, and dB values use absolute gain magnitudes.",
            "mix_unexplained_level_db compares the RMS of the output left after removing both fitted contributions with dry mix RMS. It includes selective suppression and phase changes.",
            "Quartiles aggregate per-track dB. Exclude a reference below -80 dBFS RMS, and mixed projections with a Gram matrix condition number above 1e6. All gain measurements preserve absolute scaling.",
            "Source-only and mixed measurements capture different behavior because the separator depends on its input.",
        ],
        "summary": summary, "tracks": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
