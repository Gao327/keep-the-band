"""Paired, voice-matched evaluation of the two causal vocal postprocessors.

Use prepare_musdb7.py's test.json. Optionally reuse the exact frozen waveforms
from strength_study.py --cache, with its JSON as --cache-report. The optional
--stem-directory holds the original test/*.stem.mp4 for instrument diagnostics.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from audiofile import read_stereo
from evaluate import sha256_file
from pipeline import RATE, Separator, render_array
from strength_study import dot, fit_reference_stems, power_db
from stem import MODEL_SHA256


MODE_PAIRS = (("fixed", "local"), ("fixed", "profile"), ("local", "profile"))
LEVELS = (0.5, 0.75, 1.0)
STEMS = ("drums", "bass", "other")
ENERGY_FLOOR = 1e-16


def db_ratio(numerator, denominator):
    if numerator <= ENERGY_FLOOR or denominator <= ENERGY_FLOOR:
        return None
    return power_db(numerator, denominator)


def instrument_fitter(source, vocals, backing):
    # Extra original AAC streams are used only for secondary diagnostics.
    with TemporaryDirectory() as tmp:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise ValueError("FFmpeg required for the optional per-instrument diagnostics")
        args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source)]
        files = []
        for i, stem in enumerate(STEMS, start=1):
            path = Path(tmp) / (stem + ".wav")
            args.extend(["-map", f"0:a:{i}", "-ar", str(RATE), "-ac", "2",
                         "-c:a", "pcm_f32le", str(path)])
            files.append(path)
        subprocess.run(args, check=True)
        references = [read_stereo(path) for path in files]
    if any(s.shape != backing.shape for s in references):
        raise ValueError(f"Original stems differ in length from mixture: {source}")
    if np.max(np.abs(sum(references) - backing)) > 2e-6:
        raise ValueError(f"Original decoded stems do not reconstruct backing: {source}")
    references.append(vocals)
    active = [(name, s) for name, s in zip((*STEMS, "vocals"), references)
              if dot(s, s) / s.size >= 1e-8]
    if len(active) < 2 or active[-1][0] != "vocals":
        return None
    names = [name for name, _ in active]
    gram = np.array([[dot(s, t) for _, t in active] for _, s in active])
    if np.linalg.cond(gram) > 1e6:
        return None
    def fit(estimate):
        gains = np.linalg.solve(gram, [dot(s, estimate) for _, s in active])
        return {name: float(gain) for name, gain in zip(names, gains) if name != "vocals"}
    return fit


def measure(mix, vocals, backing, estimate, backing_estimate, instrument_fit):
    backing_energy = dot(backing, backing)
    vocal_energy = dot(vocals, vocals)
    fit = fit_reference_stems(backing, vocals, estimate, backing_energy, vocal_energy)
    if fit is None:
        raise ValueError("Degenerate reference for matching vocal levels")
    backing_coef, voice_coef, unexplained = fit
    if voice_coef <= 1e-6:
        raise ValueError("Nonpositive extracted vocal coefficient; cannot match by positive scaling")
    return {
        "fitted_voice": voice_coef,
        "fitted_backing": backing_coef,
        # Error relative to exactly the fitted coherent vocal at unity strength.
        "matched_target_error_power": backing_coef**2 * backing_energy + unexplained,
        "unexplained_power": unexplained,
        "raw_vocal_target_error_power": dot(estimate-vocals, estimate-vocals),
        "backing_only_removed_power": dot(backing_estimate, backing_estimate),
        "instrument_coefficients": instrument_fit(estimate) if instrument_fit else {},
    }


def compare(control, candidate, backing_energy, strength):
    # The offline counterfactual control matches the candidate's *signed* vocal coefficient
    # exactly. Do not clamp its gain at 1, and report how often the UI range is exceeded.
    scaled = strength * candidate["fitted_voice"] / control["fitted_voice"]
    s2 = strength**2
    c2 = scaled**2
    matched_voice = 1 - strength * candidate["fitted_voice"]
    assert abs(matched_voice - (1 - scaled * control["fitted_voice"])) < 1e-10
    error_control = c2 * control["matched_target_error_power"]
    error_candidate = s2 * candidate["matched_target_error_power"]
    result = {
        "control_strength_for_exact_match": scaled,
        "matched_target_sdr_improvement_db": db_ratio(error_control, error_candidate),
        "control_matched_target_sdr_db": db_ratio(backing_energy, error_control),
        "candidate_matched_target_sdr_db": db_ratio(backing_energy, error_candidate),
        "unexplained_error_reduction_db": db_ratio(c2 * control["unexplained_power"],
                                                  s2 * candidate["unexplained_power"]),
        "backing_only_error_reduction_db": db_ratio(c2 * control["backing_only_removed_power"],
                                                   s2 * candidate["backing_only_removed_power"]),
        "backing_fitted_gain_error_reduction_pp": 100 * (
            abs(scaled * control["fitted_backing"]) - abs(strength * candidate["fitted_backing"])),
    }
    for name, value in candidate["instrument_coefficients"].items():
        old = control["instrument_coefficients"][name]
        result[name + "_fitted_gain_error_reduction_pp"] = 100 * (abs(scaled * old) - abs(strength * value))
    return result


def validate_cache_reference(frozen, reference):
    if not np.allclose([frozen["fitted_backing"], frozen["fitted_voice"]],
                       reference["estimated_vocal_projection_coefficients_backing_voice"], rtol=1e-6, atol=1e-8):
        raise ValueError(f"Cached mix estimate does not match the reference for {reference['track']}")


def worker(args):
    from adaptive import process
    index, row, base, model, cache, reference, stem_directory = args
    mix = read_stereo(base / row["mix"])
    vocals = read_stereo(base / row["vocals"])
    backing = mix - vocals
    backing_energy = dot(backing, backing)
    if cache is not None:
        frozen_mix, frozen_backing = [np.load(cache / f"{index:03}" / (name + ".npy"))
                                      for name in ("mix", "backing")]
        for array in (frozen_mix, frozen_backing):
            if array.shape != mix.shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Invalid cached estimate for {row['id']}")
    else:
        separator = Separator(model)
        frozen_mix, _ = render_array(separator, mix)
        frozen_backing, _ = render_array(separator, backing)
    fit = instrument_fitter(stem_directory / (row["id"] + ".stem.mp4"),
                            vocals, backing) if stem_directory else None
    measures = {"fixed": measure(mix, vocals, backing, frozen_mix, frozen_backing, fit)}
    if reference is not None:
        validate_cache_reference(measures["fixed"], reference)
        before = measures["fixed"]["backing_only_removed_power"]
        expected = reference["by_strength"]["100"]["backing_only_waveform_change_db"]
        observed = power_db(before, backing_energy)
        if expected is None or abs(expected - observed) > 1e-4:
            raise ValueError(f"Backing-only estimate mismatch on {row['id']}")
    for mode, use_profile in (("local", False), ("profile", True)):
        estimate = process(mix, frozen_mix, profile=use_profile)
        backing_estimate = process(backing, frozen_backing, profile=use_profile)
        for result in (estimate, backing_estimate):
            if result.shape != mix.shape or not np.isfinite(result).all():
                raise ValueError(f"Invalid adaptive estimate for {row['id']}")
        measures[mode] = measure(mix, vocals, backing, estimate, backing_estimate, fit)
    nominal, comparisons = {}, {}
    for strength in LEVELS:
        label = str(round(100*strength))
        nominal[label] = {}
        comparisons[label] = {}
        for mode, m in measures.items():
            nominal[label][mode] = {
                "fitted_residual_voice_db": power_db((1-strength*m["fitted_voice"])**2, 1),
                "fitted_backing_output_db": power_db((1-strength*m["fitted_backing"])**2, 1),
                "sdr_to_requested_partial_mix_db": db_ratio(backing_energy,
                                                           strength**2*m["raw_vocal_target_error_power"]),
            }
        for first, second in MODE_PAIRS:
            comparisons[label][second+"_vs_"+first] = compare(measures[first], measures[second], backing_energy, strength)
    return {"index": index, "track": row["id"], "frames": len(mix),
            "nominal": nominal, "matched": comparisons, "measurements": measures}


def summary(rows):
    x = np.array([v for v in rows if v is not None], dtype=np.float64)
    if len(x) == 0:
        return {"n": 0}
    out = {"n": len(x), "p25": float(np.percentile(x, 25)),
           "median": float(np.median(x)), "p75": float(np.percentile(x, 75)),
           "positive": int((x > 1e-8).sum()), "negative": int((x < -1e-8).sum())}
    return out


def aggregate(results, field):
    collected = {}
    for row in results:
        for level, items in row[field].items():
            for mode, metrics in items.items():
                bucket = collected.setdefault(level, {}).setdefault(mode, {})
                for key, value in metrics.items():
                    bucket.setdefault(key, []).append(value)
    for items in collected.values():
        for metrics in items.values():
            for key, values in metrics.items():
                stats = summary(values)
                if key == "control_strength_for_exact_match":
                    stats["outside_unit_interval"] = sum(v is not None and not 0<=v<=1 for v in values)
                metrics[key] = stats
    return collected


def main():
    from adaptive import HEADER
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--model", type=Path, default=Path("models/vocals.onnx"))
    p.add_argument("--frozen-cache", type=Path)
    p.add_argument("--cache-report", type=Path)
    p.add_argument("--stem-directory", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if args.jobs < 1 or bool(args.frozen_cache) != bool(args.cache_report):
        p.error("Use at least one worker. Supply both --frozen-cache and --cache-report to reuse estimates.")
    manifest_sha = sha256_file(args.manifest)
    tracks = json.loads(args.manifest.read_text())["test"]
    if len(tracks) != 50 or len({r['id'] for r in tracks}) != 50:
        p.error("Expected all 50 distinct evaluation excerpts")
    if sha256_file(args.model) != MODEL_SHA256:
        p.error("Unexpected base model SHA-256")
    training = json.loads((Path(__file__).parent / "results/adaptive_training.json").read_text())
    weights_sha = sha256_file(HEADER)
    if training["model_sha256"] != MODEL_SHA256 or weights_sha != training["weights_sha256"]:
        p.error("Adaptive coefficient provenance does not match this model and header")
    test_hashes = {sha256_file(args.manifest.parent / row["mix"]) for row in tracks}
    if test_hashes.intersection(training["train_mixes"]):
        p.error("A frozen adaptive training mix appears in the test split")
    references = [None] * len(tracks)
    if args.cache_report:
        report = json.loads(args.cache_report.read_text())
        references = report["tracks"]
        if (report["model_sha256"] != MODEL_SHA256 or report["manifest_sha256"] != manifest_sha
                or [r["track"] for r in references] != [r["id"] for r in tracks]):
            p.error("Estimate cache reference does not match the model and evaluation manifest")
    jobs = [(i, row, args.manifest.parent, args.model, args.frozen_cache, reference, args.stem_directory)
            for i, (row, reference) in enumerate(zip(tracks, references))]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = []
        for row in pool.map(worker, jobs):
            rows.append(row)
            print(f"{len(rows)}/{len(jobs)} {row['track']}", flush=True)
    result = {
        "test_excerpts": len(rows), "sample_rate": RATE, "seconds": sum(r["frames"] for r in rows) / RATE,
        "model_sha256": MODEL_SHA256, "manifest_sha256": manifest_sha, "adaptive_weights_sha256": weights_sha,
        "method": [
            "All frozen and adaptive streams start cold at each clip. Each adaptive mode sees only the current mixture and causal frozen vocal estimate. Evaluation also replays the isolated real backing as an independent input.",
            "For each mode's estimated vocal U, jointly fit U=a*B+b*V+E to mixed-song aligned backing B and voice V (E orthogonal to both). These global coherent gains do not describe local timbre, singer identity, or absolute perceptual vocal suppression.",
            "Nominal levels report each real mode at the same displayed strength g. Partial target B+(1-g)*V measures ordinary reconstruction including suppression differences. All SDR numerators use the same true backing power within a song.",
            "For each ordered comparison (candidate j, control i), choose a separate diagnostic fixed gain t=g*b_j/b_i for the control on each song. The control and candidate then have the same signed fitted residual vocal 1-g*b_j on that MIXTURE. No gain fitting is used by the app; controls may exceed 100% and their frequency is reported.",
            "matched_target_sdr_improvement_db is 10*log10(control_error/candidate_error) relative to B+(1-g*b_j)*V on the mixture. Error includes leaked backing, nonlinear vocal distortion and other unexplained changes. unexplained_error_reduction_db omits the globally backing-coherent component.",
            "backing_fitted_gain_error_reduction_pp (and optional instrument fields) is control minus candidate absolute error in the fitted amplitude gain, in percentage points. Per-instrument coefficients are jointly fitted against active drums, bass, other, vocals; clips with ill-conditioned Gram matrix omit those fields. Exact matching uses the same backing+vocal fit for all comparisons.",
            "backing_only_error_reduction_db uses the same per-song matched control gain and measures error on a separate vocal-free playback of that song's summed instrumental reference. Input has changed, so this is not identical to in-mixture instrument preservation.",
            "Each reported delta is computed per song before aggregation. Positive improvement favors candidate. Full clips are ~6.8 seconds and the singer-profile module has only the history available inside the clip.",
            "The three displayed strengths scale the same estimated waveforms. The matched target error ratios are consequently identical across strengths; those rows are not independent experiments.",
        ],
        "nominal": aggregate(rows, "nominal"), "matched": aggregate(rows, "matched"), "tracks": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
