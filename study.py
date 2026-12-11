"""Fit on the prepared MUSDB training excerpt subset, then compare on its test split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

from audiofile import read_stereo, write_stereo
from evaluate import evaluate, sha256_file, summarize
from pipeline import Separator, render_array


def estimate_training_shard(job):
    model, entries = job
    sep = Separator(model)
    for entry in entries:
        estimate, _ = render_array(sep, read_stereo(entry["mix"]))
        write_stereo(entry["estimate"], estimate)


def test_shard(job):
    model, head, manifest = job
    return evaluate(SimpleNamespace(model=model, head=head, manifest=manifest, out=None))


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="prepare_musdb7 output directory")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--run", required=True, type=Path, help="fresh output directory")
    parser.add_argument("--jobs", type=int, default=1, help="independent song processes")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    data = args.data.resolve()
    model = args.model.resolve()
    train_rows = json.loads((data / "train.json").read_text())["train"]
    test_rows = json.loads((data / "test.json").read_text())["test"]
    if not train_rows or not test_rows:
        parser.error("Both splits need at least one song")
    if not model.is_file():
        parser.error("Supply a local StemgenRT vocal model")
    run = args.run.resolve()
    if run.exists():
        parser.error("Choose a fresh run directory to keep previous results")
    train = []
    test = []
    seen_mixes = set()
    seen_refs = set()
    for split, rows in [(train, train_rows), (test, test_rows)]:
        for i, row in enumerate(rows):
            mix = (data / row["mix"]).resolve()
            vocals = (data / row["vocals"]).resolve()
            mix_hash, ref_hash = sha256_file(mix), sha256_file(vocals)
            if mix_hash in seen_mixes or ref_hash in seen_refs:
                raise ValueError(f"Repeated mixture or vocal reference: {mix.name}")
            seen_mixes.add(mix_hash)
            seen_refs.add(ref_hash)
            entry = {"mix": str(mix), "vocals": str(vocals)}
            if split is train:
                entry["estimate"] = str(run / f"train-{i:03d}.wav")
            else:
                entry["id"] = row.get("id", row["mix"])
            split.append(entry)
    order = {entry["id"]: i for i, entry in enumerate(test)}
    if len(order) != len(test):
        raise ValueError("Duplicate test IDs")
    run.mkdir(parents=True)
    train_manifest, head = run / "train.json", run / "head.npz"
    save_json(train_manifest, {"train": train})
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        jobs = min(len(train), args.jobs)
        list(pool.map(estimate_training_shard, [(model, train[i::jobs]) for i in range(jobs)]))
        # Same train-entry loader/metadata and regularisation as the standalone trainer.
        import subprocess
        import sys
        cmd = [sys.executable, str(Path(__file__).with_name("refiner.py")), "train",
               "--manifest", str(train_manifest), "--out", str(head)]
        subprocess.run(cmd, check=True)
        jobs = min(len(test), args.jobs)
        task_list = []
        for i in range(jobs):
            manifest = run / f"test-{i:02d}.json"
            save_json(manifest, {"test": test[i::jobs]})
            task_list.append((model, head, manifest))
        reports = list(pool.map(test_shard, task_list))
    report = reports[0].copy()
    tracks = [r for part in reports for r in part["tracks"]]
    tracks.sort(key=lambda row: order[row["id"]])
    report.update(songs=len(tracks), tracks=tracks, train_songs=len(train), parallel_workers=args.jobs,
                  paired_summary=summarize(tracks, report["paired_summary"]))
    save_json(run / "report.json", report)
    print(json.dumps(report["paired_summary"], indent=2))


if __name__ == "__main__":
    main()
