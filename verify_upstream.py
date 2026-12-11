"""Verify the unmodified vocal branch against the upstream PyTorch reference."""

import argparse
import hashlib
import os
from pathlib import Path
from struct import unpack_from
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

from pipeline import Separator, render_array
from stem import REVISION


FIXTURE_URL = (
    "https://raw.githubusercontent.com/sweetspotsoundsystem/stemgen-rt/"
    f"{REVISION}/test/fixtures/independent-pytorch.bin"
)
FIXTURE_SIZE = 707_004
FIXTURE_SHA256 = "c50a65c6e11d12c8cc475a2c13b4e5f7b26be03247a600b3619724cbe15778f8"
FRAMES = (1, 127, 128, 129, 255, 256, 257, 16_521)
# Upstream test/source/CroppedModelParityTest.cpp, per-sample stem error.
MAX_STEM_ERROR = 1e-5


def check_identity(data):
    if len(data) != FIXTURE_SIZE or hashlib.sha256(data).hexdigest() != FIXTURE_SHA256:
        raise ValueError("Fixture size or SHA-256 differs from the pinned reference.")


def load_fixture(path, download=False):
    if path.exists() or not download:
        with path.open("rb") as source:
            data = source.read(FIXTURE_SIZE + 1)
        check_identity(data)
        return data

    with urlopen(FIXTURE_URL, timeout=60) as source:
        data = source.read(FIXTURE_SIZE + 1)
    check_identity(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(data)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            return load_fixture(path)
    return data


def reference_cases(data):
    if data[:8] != b"SGRTG001" or unpack_from("<I", data, 8)[0] != len(FRAMES):
        raise ValueError("Unexpected upstream reference header.")
    offset = 12
    for length in FRAMES:
        if unpack_from("<I", data, offset)[0] != length:
            raise ValueError("Unexpected reference case length.")
        offset += 4
        samples = np.frombuffer(data, dtype="<f4", count=10 * length, offset=offset)
        offset += samples.nbytes
        mix = samples[: 2 * length].reshape(2, length).T.copy()
        stems = samples[2 * length :].reshape(4, 2, length)
        yield mix, stems[2].T
    if offset != len(data):
        raise ValueError("Unexpected trailing reference data.")


def verify(model, data):
    separator = Separator(model)
    differences = []
    for mix, expected in reference_cases(data):
        vocals, _ = render_array(separator, mix)
        if vocals.shape != expected.shape:
            raise ValueError(f"Output shape mismatch for {len(mix)} frames.")
        error = float(np.max(np.abs(vocals - expected)))
        differences.append(error)
        print(f"{len(mix):>5} frames   maximum absolute vocal error {error:.8g}")
    if any(not np.isfinite(error) or error > MAX_STEM_ERROR for error in differences):
        raise ValueError(f"At least one reference exceeded upstream tolerance {MAX_STEM_ERROR:g}.")
    print(f"PASS {len(differences)} cases, maximum {max(differences):.8g}, tolerance {MAX_STEM_ERROR:g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Pinned upstream vocals.onnx")
    fixture = parser.add_mutually_exclusive_group()
    fixture.add_argument("--fixture", type=Path, help="Previously downloaded reference file")
    fixture.add_argument(
        "--fetch-fixture", type=Path, nargs="?", const=Path("independent-pytorch.bin"),
        metavar="FILE", help="Download the pinned reference file if missing",
    )
    args = parser.parse_args()
    path = args.fetch_fixture or args.fixture or Path("independent-pytorch.bin")
    try:
        verify(args.model, load_fixture(path, download=args.fetch_fixture is not None))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
