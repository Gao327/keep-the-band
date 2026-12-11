"""Compare causal vocal estimates on held-out, sample-aligned stereo recordings."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from pipeline import HOP, RATE, Separator, render_array


def energy(x):
    return float(np.einsum("ij,ij->", x, x, dtype=np.float64))


def sdr_db(reference_energy, error_energy):
    if reference_energy == 0:
        return None
    return float(-10 * np.log10(max(error_energy / reference_energy, 1e-12)))


def track_scores(mix, vocals, estimate):
    if mix.shape != vocals.shape or estimate.shape != mix.shape:
        raise ValueError("Expected sample-aligned, equal-length mixture and stems")
    if not np.isfinite(estimate).all():
        raise ValueError("Non-finite model output")
    backing = mix - vocals
    # Predicted backing = mix - estimate, so its error is vocals - estimate.
    error = vocals - estimate
    quiet_ref = quiet_err = 0.0
    quiet_frames = 0
    for start in range(0, len(mix), RATE // 10):
        region = slice(start, start + RATE // 10)
        v, a = vocals[region], backing[region]
        eu = energy(a)
        if energy(v) <= v.size * 1e-8 and eu >= a.size * 1e-6:
            quiet_ref += eu
            quiet_err += energy(error[region])
            quiet_frames += len(a)
    return {"accompaniment_sdr_db": sdr_db(energy(backing), energy(error)),
            "instrument_only_sdr_db": sdr_db(quiet_ref, quiet_err),
            "instrument_only_seconds": quiet_frames / RATE}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for data in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def training_inventory(head):
    if head is None:
        return {}, "no fitted head requested"
    inventory = {}
    with np.load(head, allow_pickle=False) as archive:
        for stem in ("mix", "vocals"):
            key = f"train_{stem}_sha256"
            if key in archive:
                values = np.asarray(archive[key]).reshape(-1)
                hashes = set()
                for raw in values:
                    value = raw.decode("ascii") if isinstance(raw, bytes) else str(raw)
                    if len(value) != 64 or any(c not in "0123456789abcdef" for c in value.lower()):
                        raise ValueError(f"Invalid SHA-256 metadata in {key}")
                    hashes.add(value.lower())
                if hashes:
                    inventory[stem] = hashes
    if not inventory:
        return {}, "training file identities unavailable"
    return inventory, "exact file hashes checked for " + ", ".join(sorted(inventory))


def paired_difference(a, b):
    return None if a is None or b is None else a - b


def measure_mode(sep, mix, vocals):
    estimate, times = render_array(sep, mix)
    scores = track_scores(mix, vocals, estimate)
    p95, p99 = np.percentile(times, [95, 99])
    scores.update({"p95_hop_ms": float(p95), "p99_hop_ms": float(p99),
                   "hops_over_budget": int(np.count_nonzero(times >= 1000 * HOP / RATE)),
                   "timed_hops": len(times), "graph_delay_samples": sep.delay_samples})
    return scores


def summarize(tracks, comparisons):
    summary = {}
    for pair in comparisons:
        summary[pair] = {}
        for metric in ("accompaniment_sdr_db", "instrument_only_sdr_db"):
            values = [row["paired_delta_db"][pair][metric] for row in tracks]
            valid = [v for v in values if v is not None]
            summary[pair][metric] = {
                "songs_scored": len(valid), "songs_improved": sum(v > 0 for v in valid),
                "median_paired_delta_db": float(np.median(valid)) if valid else None,
            }
    return summary


def evaluate(args):
    from audiofile import read_stereo

    manifest = args.manifest.resolve()
    entries = json.loads(manifest.read_text(encoding="utf-8")).get("test")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Manifest must contain a nonempty test list")
    inventory, provenance = training_inventory(args.head)
    training_hashes = set().union(*inventory.values())
    seen_mixes = set()
    seen_ids = set()
    protected = {manifest, args.model.resolve()}
    if args.head is not None:
        protected.add(args.head.resolve())
    inputs = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or not all(isinstance(entry.get(k), str) for k in ("mix", "vocals")):
            raise ValueError(f"Test entry {index} must have mix and vocals paths")
        paths = {k: (manifest.parent / entry[k]).resolve() for k in ("mix", "vocals")}
        protected.update(paths.values())
        digests = {k: sha256_file(path) for k, path in paths.items()}
        if training_hashes.intersection(digests.values()):
            raise ValueError(f"Test entry {index} matches a recording file used to train the head")
        track_id = entry.get("id", entry["mix"])
        if not isinstance(track_id, str) or track_id in seen_ids or digests["mix"] in seen_mixes:
            raise ValueError(f"Duplicate mixture, duplicate ID or invalid ID in test entry {index}")
        seen_mixes.add(digests["mix"])
        seen_ids.add(track_id)
        inputs.append((track_id, paths))
    if args.out is not None and args.out.resolve() in protected:
        raise ValueError("Choose a report path distinct from the inputs")

    models = {"baseline": Separator(args.model), "swap": Separator(args.model, swap=True)}
    comparisons = {"swap_minus_baseline": ("swap", "baseline")}
    if args.head is not None:
        models["identity"] = Separator(args.model, head="identity")
        models["learned"] = Separator(args.model, head=args.head)
        # Use the very same head fitted on the native branch; no refitting on swap.
        models["combined"] = Separator(args.model, swap=True, head=args.head)
        comparisons["learned_minus_identity"] = ("learned", "identity")
        comparisons["identity_minus_baseline"] = ("identity", "baseline")
        comparisons["combined_minus_baseline"] = ("combined", "baseline")
        comparisons["combined_minus_swap"] = ("combined", "swap")

    tracks = []
    names = list(models)
    for index, (track_id, paths) in enumerate(inputs):
        mix = read_stereo(paths["mix"])
        vocals = read_stereo(paths["vocals"])
        if vocals.shape != mix.shape:
            raise ValueError(f"{track_id}: stems must be time-aligned and equal in length")
        metrics = {}
        # Rotate execution order across songs for descriptive timing comparisons.
        offset = index % len(names)
        for mode in names[offset:] + names[:offset]:
            metrics[mode] = measure_mode(models[mode], mix, vocals)
        deltas = {pair: {key: paired_difference(metrics[a][key], metrics[b][key])
                         for key in ("accompaniment_sdr_db", "instrument_only_sdr_db")}
                  for pair, (a, b) in comparisons.items()}
        tracks.append({"id": track_id, "duration_s": len(mix) / RATE,
                       "modes": metrics, "paired_delta_db": deltas})
    return {"songs": len(tracks), "tracks": tracks, "paired_summary": summarize(tracks, comparisons),
            "head_training_overlap_check": provenance,
            "metrics": {"accompaniment": "Whole-song waveform SDR on mix minus vocals, no gain fitting; maximum 120 dB; silent target is null.",
                        "instrument_only": "Nonoverlapping 100 ms intervals, reference vocals RMS <= -80 dBFS and backing RMS >= -60 dBFS; null when absent.",
                        "timing": "Observed model-step wall time per hop, including initialization frames and flushing, excluding device I/O; these timings are descriptive.",
                        "hop_budget_ms": 1000 * HOP / RATE}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    payload = json.dumps(evaluate(args), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.out is None:
        print(payload, end="")
        return
    with tempfile.NamedTemporaryFile(dir=args.out.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        try:
            tmp.write(payload)
            tmp.close()
            os.replace(tmp.name, args.out)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
