"""Local vocal-only inference with the upstream StemgenRT independent ONNX partition."""

from __future__ import annotations

import argparse
import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen


REVISION = "7d2d0c19d956f67259b8358c4127f991077e02b0"
MODEL_URL = (
    "https://media.githubusercontent.com/media/sweetspotsoundsystem/stemgen-rt/"
    f"{REVISION}/model/parallel/vocals.onnx"
)
MODEL_SHA256 = "f29a3d8fa596ce4672dd4dc77ccf224f2538389940264aad46ab8168311c2148"
MODEL_BYTES = 11_019_332
HOP = 128
RATE = 44_100

# model/parallel/manifest.json and cmake/QualifiedModelContract.cmake at REVISION.
STATES = {
    "vocals_audio_history": (1, 2, 896),
    "vocals_local_hidden": (2, 20, 96),
    "vocals_global_hidden": (2, 1, 192),
    "vocals_spectral_numerator_tail": (1, 1, 2, HOP),
}


def verify_model(data: bytes) -> None:
    if len(data) != MODEL_BYTES or hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError(
            "Expected the pinned 11,019,332-byte StemgenRT vocals.onnx partition "
            f"(SHA-256 {MODEL_SHA256}). A Git LFS pointer or combined model will not work."
        )


def fetch_model(path: Path) -> None:
    """Fetch only on explicit request; retain any existing mismatched local file."""
    if path.exists():
        verify_model(path.read_bytes())
        return
    with urlopen(MODEL_URL, timeout=90) as response:
        data = response.read(MODEL_BYTES + 1)
    verify_model(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(data)
            temp.flush()
            # Atomic no-clobber install even when concurrent fetches race.
            try:
                os.link(temp_path, path)
            except FileExistsError:
                verify_model(path.read_bytes())
        finally:
            temp_path.unlink(missing_ok=True)


class StemVocal:
    """Frame alignment is one hop, separate from capture/playback buffering."""

    delay_samples = HOP
    sample_rate = RATE
    hop_samples = HOP

    def __init__(self, model_path):
        import onnxruntime as ort

        ort.disable_telemetry_events()
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run: python stem.py fetch '{path}'")
        model_bytes = path.read_bytes()
        verify_model(model_bytes)
        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        options.add_session_config_entry("mlas.disable_kleidiai", "1")
        self.session = ort.InferenceSession(
            model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs = {"audio_chunk": (1, 2, HOP), **STATES}
        outputs = {"separated_chunk": (1, 1, 2, HOP)}
        outputs.update({f"next_{name}": shape for name, shape in STATES.items()})
        for nodes, expected in (
            (self.session.get_inputs(), inputs), (self.session.get_outputs(), outputs)
        ):
            signature = {node.name: (tuple(node.shape), node.type) for node in nodes}
            if signature != {name: (shape, "tensor(float)") for name, shape in expected.items()}:
                raise ValueError(f"Unexpected StemgenRT partition interface: {signature}")
        self.output_names = list(outputs)
        self.reset()

    def fork(self):
        """New, zeroed stream sharing this read-only ONNX session and its weights."""
        stream = object.__new__(type(self))
        stream.session = self.session
        stream.output_names = self.output_names
        stream.reset()
        return stream

    def reset(self):
        """Reset before a new song, after a device discontinuity, or after a failed step."""
        import numpy as np

        self.states = {name: np.zeros(shape, dtype=np.float32) for name, shape in STATES.items()}
        self.previous = np.zeros((HOP, 2), dtype=np.float32)
        self.ready = False

    def step(self, x):
        """Return (previous stereo input, estimated vocals), both shaped (128, 2).

        The first result after reset is a silent pre-roll. After the final real
        hop, supply one zero hop to recover the last valid result.
        """
        import numpy as np

        if x.shape != (HOP, 2) or x.dtype != np.float32:
            raise ValueError("Expected float32 stereo (128, 2) at 44,100 Hz")
        feed = {"audio_chunk": np.ascontiguousarray(x.T[None, :, :]), **self.states}
        wave, *next_states = self.session.run(self.output_names, feed)
        self.states = dict(zip(STATES, next_states))
        aligned = self.previous
        self.previous = x.copy()
        if not self.ready:
            self.ready = True
            return aligned, np.zeros_like(aligned)
        return aligned, np.ascontiguousarray(wave[0, 0].T)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch", help="download and check the upstream noncommercial weights")
    download.add_argument("path", type=Path, help="destination, e.g. models/vocals.onnx")
    args = parser.parse_args()
    try:
        fetch_model(args.path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Model download failed: {exc}\n")
    print(f"Verified {args.path} ({MODEL_SHA256})")
