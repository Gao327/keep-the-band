"""Alignment, streaming causality, stereo symmetry and fit tests on synthetic signals."""
import tempfile
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from refiner import DELAY, HOP, RefinerWeights, StreamingRefiner, fit_weights


def render(mix, vocal, weights):
    model = StreamingRefiner(weights)
    times = []
    values = []
    for start in range(0, len(mix) + DELAY, HOP):
        mix_block = mix[start:start + HOP]
        vocal_block = vocal[start:start + HOP]
        pad = ((0, HOP - len(mix_block)), (0, 0))
        t, v = model.step(np.pad(mix_block, pad), np.pad(vocal_block, pad))
        times.append(t)
        values.append(v)
    return np.concatenate(times), np.concatenate(values)


class RefinerTests(unittest.TestCase):
    def test_identity_overlap_add_with_tail_and_reset(self):
        rng = np.random.default_rng(2)
        for length in (1, 127, 128, 129, 513, 1235):
            mix = rng.normal(size=(length, 2)).astype("f")
            voice = rng.normal(size=(length, 2)).astype("f")
            t, v = render(mix, voice, RefinerWeights.identity())
            sl = slice(DELAY, DELAY + length)
            np.testing.assert_array_equal(t[sl], mix)
            np.testing.assert_allclose(v[sl], voice, atol=6e-7, rtol=1e-6)
            np.testing.assert_allclose(v[:DELAY], 0, atol=5e-7)
        m = StreamingRefiner(RefinerWeights.identity())
        a = np.ones((HOP, 2), dtype="f")
        for _ in range(7):
            m.step(a, a)
        m.reset()
        _, v = m.step(a * 0, a * 0)
        np.testing.assert_array_equal(v, np.zeros_like(a))

    def test_causal_and_stereo_linked(self):
        rng = np.random.default_rng(3)
        w = RefinerWeights((rng.normal(size=(257, 6)) + 1j * rng.normal(size=(257, 6))) * 0.2)
        mix, voice = rng.normal(size=(2, HOP * 14, 2)).astype("f")
        _, orig = render(mix, voice, w)
        _, rev = render(mix[:, ::-1], voice[:, ::-1], w)
        np.testing.assert_allclose(rev, orig[:, ::-1], atol=1e-5)
        mix[HOP * 7:] *= -1
        voice[HOP * 7:] *= -1
        _, changed = render(mix, voice, w)
        np.testing.assert_array_equal(orig[:HOP * 7], changed[:HOP * 7])

    def test_fit_generalizes_known_correction_and_persistence(self):
        rng = np.random.default_rng(4)
        def example():
            v = rng.normal(size=(4096, 2)).astype("f") * 0.2
            return 2*v, v, 1.2*v
        weights = fit_weights([example(), example()])
        with tempfile.TemporaryDirectory() as tmp:
            fn = Path(tmp) / "head.npz"
            weights.save(fn)
            w = RefinerWeights.load(fn)
        mix, estimate, target = example()
        _, out = render(mix, estimate, w)
        refined = out[DELAY:DELAY + len(target)]
        self.assertLess(float(np.mean((refined-target)**2)), 0.1 * float(np.mean((estimate-target)**2)))
        with self.assertRaises(ValueError):
            fit_weights([])
        with self.assertRaises(ValueError):
            fit_weights([(mix, estimate[:-1], target)])

    def test_training_cli_records_exact_file_hashes(self):
        from audiofile import write_stereo
        rng = np.random.default_rng(9)
        mix = rng.normal(size=(641, 2)).astype("f") * .1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, samples in [("mix", mix), ("estimate", mix*.5), ("vocals", mix*.6)]:
                write_stereo(root / (key + ".wav"), samples)
            manifest = {"train": [{key: key + ".wav" for key in ("mix", "estimate", "vocals")}]}
            (root / "train.json").write_text(json.dumps(manifest))
            cli = Path(__file__).with_name("refiner.py").resolve()
            run = subprocess.run([sys.executable, str(cli), "train", "--manifest", "train.json",
                                  "--out", "head.npz"], cwd=root, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            weights = RefinerWeights.load(root / "head.npz")
            for key, recorded in [("mix", weights.train_mix_sha256),
                                  ("vocals", weights.train_vocals_sha256)]:
                self.assertEqual(recorded, (hashlib.sha256((root / (key + ".wav")).read_bytes()).hexdigest(),))


if __name__ == "__main__":
    unittest.main()
