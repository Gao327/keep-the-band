"""Experimental causal stereo residual filter for a *frozen* vocal separator.

An adaptation motivated by Li et al., arXiv:2609.12201. This small external
postfilter is our own regression model. The stereo-linked gate is deterministic.
Weights are fitted from aligned isolated vocals; an untrained head is identity.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np


HOP = 128
FFT = 512
BINS = FFT // 2 + 1
TAPS = 3
DELAY = FFT - HOP
# Half-sample offset avoids an exactly zero window sample. The four overlapping
# squared sine windows sum to 2, including during priming and end flushing.
WINDOW = np.sin(np.pi * (np.arange(FFT) + 0.5) / FFT).astype(np.float32)
FORMAT = "stereo-linked-refiner-v1"


class RefinerWeights:
    def __init__(self, coefficients, train_mix_sha256=(), train_vocals_sha256=()):
        coefficients = np.asarray(coefficients, dtype=np.complex64)
        if coefficients.shape != (BINS, TAPS * 2) or not np.isfinite(coefficients).all():
            raise ValueError("Invalid refiner coefficient array")
        self.coefficients = coefficients.copy()
        if len(train_mix_sha256) != len(train_vocals_sha256):
            raise ValueError("Training digest lists must have matching lengths")
        self.train_mix_sha256 = tuple(str(s) for s in train_mix_sha256)
        self.train_vocals_sha256 = tuple(str(s) for s in train_vocals_sha256)
        for digest in self.train_mix_sha256 + self.train_vocals_sha256:
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise ValueError("Invalid training file SHA-256")

    @classmethod
    def identity(cls):
        return cls(np.zeros((BINS, TAPS * 2), dtype=np.complex64))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["format"].item()) != FORMAT:
                raise ValueError("Unsupported refiner weights")
            return cls(archive["coefficients"], archive.get("train_mix_sha256", ()),
                       archive.get("train_vocals_sha256", ()))

    def save(self, path):
        target = Path(path)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            name = tmp.name
            try:
                provenance = {}
                if self.train_mix_sha256:
                    provenance["train_mix_sha256"] = np.asarray(self.train_mix_sha256, dtype="U64")
                    provenance["train_vocals_sha256"] = np.asarray(self.train_vocals_sha256, dtype="U64")
                np.savez(tmp, format=FORMAT, coefficients=self.coefficients, **provenance)
                tmp.flush()
            except BaseException:
                os.unlink(name)
                raise
        try:
            os.replace(name, target)
        finally:
            Path(name).unlink(missing_ok=True)


def _push(buffer, block):
    buffer[:-HOP] = buffer[HOP:]
    buffer[-HOP:] = block


def _spectrum(frame):
    return np.fft.rfft(frame * WINDOW[:, None], axis=0).astype(np.complex64)


class _Analysis:
    """Independent waveform and spectral history for one continuous stream."""
    def __init__(self):
        self.mix = np.zeros((FFT, 2), dtype=np.float32)
        self.vocal = np.zeros_like(self.mix)
        self.history = np.zeros((BINS, 2, TAPS * 2), dtype=np.complex64)

    def update(self, mixture, estimate):
        _push(self.mix, mixture)
        _push(self.vocal, estimate)
        vocal = _spectrum(self.vocal)
        backing = _spectrum(self.mix) - vocal
        self.history[:, :, 2:] = self.history[:, :, :-2]
        self.history[:, :, 0] = vocal
        self.history[:, :, 1] = backing
        # Channel-linked: exchanging left/right commutes with this refiner.
        # The residual is attenuated when one estimated source dominates a bin.
        power_v = np.sum(np.abs(vocal) ** 2, axis=1)
        power_b = np.sum(np.abs(backing) ** 2, axis=1)
        gate = 2 * np.sqrt(power_v) * np.sqrt(power_b) / (power_v + power_b + 1e-12)
        return vocal, self.history * gate[:, None, None]


class StreamingRefiner:
    """Process 128 aligned stereo samples at a time. Feed three zero hops to drain.

    Output is shifted by 384 samples relative to the input block sequence.
    Analysis uses only the current and past input blocks; block framing and
    hardware queues can also affect wall-clock latency.
    """
    delay_samples = DELAY

    def __init__(self, weights):
        self.weights = weights
        self.reset()

    def reset(self):
        self.analysis = _Analysis()
        self.overlap = np.zeros((FFT, 2), dtype=np.float32)

    def step(self, aligned_mix, estimated_vocal):
        if np.shape(aligned_mix) != (HOP, 2) or np.shape(estimated_vocal) != (HOP, 2):
            raise ValueError("Expected a pair of aligned stereo 128-sample blocks")
        vocal, features = self.analysis.update(aligned_mix, estimated_vocal)
        delta = np.einsum("fck,fk->fc", features, self.weights.coefficients)
        synthesis = np.fft.irfft(vocal + delta, n=FFT, axis=0).astype(np.float32)
        self.overlap += synthesis * (WINDOW * 0.5)[:, None]
        output = self.overlap[:HOP].copy()
        self.overlap[:-HOP] = self.overlap[HOP:]
        self.overlap[-HOP:] = 0
        return self.analysis.mix[:HOP].copy(), output


def _accumulate(gram, rhs, features, targets, weight):
    # Operands are batch × frequency × channel × feature. Accumulate in
    # complex128 to keep near-collinear vocal and backing features well behaved.
    x = np.asarray(features, dtype=np.complex128)
    y = np.asarray(targets, dtype=np.complex128)
    gram += weight * np.einsum("tfci,tfcj->fij", x.conj(), x, optimize=True)
    rhs += weight * np.einsum("tfci,tfc->fi", x.conj(), y, optimize=True)


def fit_weights(songs, ridge=0.01):
    """Fit one stereo-linked filter per bin on training songs, no GPU required.

    Each item is a (mixed stereo, sample-aligned frozen estimate, isolated
    vocal target) triple. Normalize each song by duration and mixture power.
    """
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive and finite")
    gram = np.zeros((BINS, TAPS * 2, TAPS * 2), dtype=np.complex128)
    rhs = np.zeros((BINS, TAPS * 2), dtype=np.complex128)
    used = 0
    for mix, vocal, target in songs:
        arrays = [np.asarray(x, dtype=np.float32) for x in (mix, vocal, target)]
        shape = arrays[0].shape
        if len(shape) != 2 or shape[1] != 2 or shape[0] == 0:
            raise ValueError("Expected nonempty stereo training audio")
        if any(x.shape != shape or not np.isfinite(x).all() for x in arrays):
            raise ValueError("All training inputs must be finite and sample-aligned")
        state = _Analysis()
        reference = np.zeros_like(state.mix)
        count = (shape[0] + HOP - 1) // HOP + DELAY // HOP
        energy = np.einsum("ij,ij->", arrays[0], arrays[0], dtype=np.float64) / arrays[0].size
        if energy <= 1e-12:
            raise ValueError("Training mixture is silent")
        scale = 1 / (count * max(energy, 1e-8))
        features = []
        targets = []
        for frame in range(count):
            pos = frame * HOP
            blocks = [audio[pos:pos + HOP] for audio in arrays]
            if len(blocks[0]) < HOP:
                pad = ((0, HOP - len(blocks[0])), (0, 0))
                blocks = [np.pad(b, pad) for b in blocks]
            base, regressors = state.update(blocks[0], blocks[1])
            _push(reference, blocks[2])
            features.append(regressors)
            targets.append(_spectrum(reference) - base)
            if len(features) == 32 or frame == count - 1:
                _accumulate(gram, rhs, features, targets, scale)
                features.clear()
                targets.clear()
        used += 1
    if not used:
        raise ValueError("No training songs")
    power = np.trace(gram, axis1=1, axis2=2).real / (TAPS * 2)
    penalty = ridge * np.maximum(power, 1e-8)
    gram += penalty[:, None, None] * np.eye(TAPS * 2)
    coefficients = np.linalg.solve(gram, rhs[..., None])[..., 0]
    return RefinerWeights(coefficients)


def _file_digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _manifest_songs(path, mix_digests, vocal_digests):
    from audiofile import read_stereo
    root = Path(path).resolve().parent
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or set(obj) != {"train"} or not isinstance(obj["train"], list):
        raise ValueError('Expected {"train":[{"mix": "...", "estimate": "...", "vocals": "..."}]}')
    seen = set()
    for row in obj["train"]:
        keys = ("mix", "estimate", "vocals")
        if not isinstance(row, dict) or set(row) != set(keys):
            raise ValueError("Each training entry needs mix, estimate and vocals")
        paths = [(root / row[k]).resolve() for k in keys]
        if len(set(paths)) != 3 or any(p in seen for p in paths):
            raise ValueError("Duplicate file in the training manifest")
        seen.update(paths)
        mix_digest, vocal_digest = _file_digest(paths[0]), _file_digest(paths[2])
        if mix_digest in mix_digests or vocal_digest in vocal_digests:
            raise ValueError("Duplicate mixture/reference audio in the training manifest")
        mix_digests.append(mix_digest)
        vocal_digests.append(vocal_digest)
        yield tuple(read_stereo(p) for p in paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    train = cmd.add_parser("train", help="fit from aligned TRAIN-only stereo song triples")
    train.add_argument("--manifest", required=True)
    train.add_argument("--out", required=True)
    train.add_argument("--ridge", type=float, default=0.01)
    args = parser.parse_args()
    mix_digests, vocal_digests = [], []
    weights = fit_weights(_manifest_songs(args.manifest, mix_digests, vocal_digests), args.ridge)
    RefinerWeights(weights.coefficients, mix_digests, vocal_digests).save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
