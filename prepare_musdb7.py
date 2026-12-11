"""Prepare the published MUSDB18 seven-second excerpts for the paired experiment."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from scipy.io import wavfile

RELEASE_URL = "https://github.com/sigsep/sigsep-mus-db/releases/tag/v0.4.0"
ARCHIVE_SHA256 = "365f66acffc57282e474a4c24b32afec3678258c50b8d45646ac849b0a287df3"
SUFFIX = ".stem.mp4"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def decode(ffmpeg, source, dest):
    # Streams 1-4 are drums, bass, other and vocals. Independent AAC streams
    # are not exactly additive with the separately encoded artistic mix.
    # Reconstructing the input from those four makes mix - vocals a reference.
    audio = ["-map_metadata", "-1", "-ar", "44100", "-ac", "2", "-c:a", "pcm_f32le"]
    subprocess.run([
        ffmpeg, "-hide_banner", "-loglevel", "error", "-n", "-i", str(source),
        "-filter_complex", "[0:a:1][0:a:2][0:a:3][0:a:4]amix=inputs=4:normalize=0:duration=shortest[m]",
        "-map", "[m]", *audio, str(dest / "mix.wav"),
        "-map", "0:a:4", *audio, str(dest / "vocals.wav")
    ], check=True)
    rate_mix, mix = wavfile.read(dest / "mix.wav", mmap=True)
    rate_vocal, vocal = wavfile.read(dest / "vocals.wav", mmap=True)
    if (rate_mix != 44100 or rate_mix != rate_vocal or mix.shape != vocal.shape
            or mix.ndim != 2 or mix.shape[1] != 2 or not len(mix)):
        raise ValueError(f"Unexpected decoded streams for {source.name}")
    return len(mix)


def prepare(archive_path, out, train_count=20, train_list=None):
    if digest(archive_path) != ARCHIVE_SHA256:
        raise ValueError(f"Expected MUSDB18-7-STEMS.zip from {RELEASE_URL}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Install FFmpeg and ensure the ffmpeg command is on PATH.")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Outputs become visible together; failed runs leave no half-built dataset.
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary, zipfile.ZipFile(archive_path) as archive:
        root = Path(temporary) / "prepared"
        root.mkdir()
        provenance = {"release": RELEASE_URL, "zip_sha256": ARCHIVE_SHA256,
                      "decoder": subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0],
                      "input_mix": "unit-gain sum of independently decoded streams 1, 2, 3, 4",
                      "reference_vocal": "stream 4", "tracks": {}}
        for split in ("train", "test"):
            members = sorted(name for name in archive.namelist()
                             if name.startswith(split + "/") and name.endswith(SUFFIX))
            if split == "train" and train_list is not None:
                titles = train_list.read_text(encoding="utf-8").splitlines()
                by_title = {Path(m).name.removesuffix(SUFFIX): m for m in members}
                if not titles or len(titles) != len(set(titles)) or set(titles) - by_title.keys():
                    raise ValueError("The training list must contain distinct titles from this archive's train split.")
                members = [by_title[title] for title in titles]
            elif split == "train":
                if not 1 <= train_count <= len(members):
                    raise ValueError(f"--train-count must be between 1 and {len(members)}")
                members = members[:train_count]
            items, names, inventory = [], [], []
            for i, member in enumerate(members):
                dest = root / split / f"{i:03d}"
                dest.mkdir(parents=True)
                source = Path(temporary) / "source.mp4"
                with archive.open(member) as src, source.open("wb") as target:
                    shutil.copyfileobj(src, target)
                frames = decode(ffmpeg, source, dest)
                title = Path(member).name.removesuffix(SUFFIX)
                names.append(title)
                entry = {s: str((dest / f"{s}.wav").relative_to(root)) for s in ("mix", "vocals")}
                if split == "train":
                    entry["estimate"] = str((dest / "estimate.wav").relative_to(root))
                entry["id"] = title
                items.append(entry)
                inventory.append({"name": title, "archive_entry": member, "frames": frames,
                                  "mix_sha256": digest(dest / "mix.wav"),
                                  "vocals_sha256": digest(dest / "vocals.wav")})
            save_json(root / f"{split}.json", {split: items})
            save_json(root / f"{split}-ids.json", names)
            provenance["tracks"][split] = inventory
        save_json(root / "inventory.json", provenance)
        root.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True, dest="archive")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    train = parser.add_mutually_exclusive_group()
    train.add_argument("--train-count", type=int, default=20,
                       help="first N train excerpts sorted by archive name; all test excerpts are used")
    train.add_argument("--train-list", type=Path,
                       help="one training title per line, in the desired order; all test excerpts are used")
    args = parser.parse_args()
    prepare(args.archive, args.out, args.train_count, args.train_list)
