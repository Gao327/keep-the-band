import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate import summarize, track_scores, training_inventory


class EvaluationTests(unittest.TestCase):
    def test_time_aligned_sdr_and_instrument_only_regions(self):
        # First 100 ms has one instrument and no vocals. Removing half of the
        # instrument there gives a 6.02 dB instrument-only SDR.
        backing = np.full((8820, 2), 0.4, np.float32)
        vocal = np.zeros_like(backing)
        vocal[4410:] = 0.2
        estimate = vocal.copy()
        estimate[:4410] = 0.2
        result = track_scores(backing + vocal, vocal, estimate)
        self.assertAlmostEqual(result["instrument_only_seconds"], 0.1)
        self.assertAlmostEqual(result["instrument_only_sdr_db"], 10 * np.log10(4), places=5)
        self.assertAlmostEqual(result["accompaniment_sdr_db"], 10 * np.log10(8), places=5)
        exact = track_scores(backing + vocal, vocal, vocal)
        self.assertEqual(exact["accompaniment_sdr_db"], 120.0)
        silent = track_scores(vocal, vocal, vocal)
        self.assertIsNone(silent["accompaniment_sdr_db"])
        self.assertIsNone(silent["instrument_only_sdr_db"])

    def test_songs_are_the_paired_units(self):
        tracks = [{"paired_delta_db": {"pair": {"accompaniment_sdr_db": x,
                                                "instrument_only_sdr_db": None}}}
                  for x in (12.0, -2.0, -1.0)]
        summary = summarize(tracks, ["pair"])["pair"]
        self.assertEqual(summary["accompaniment_sdr_db"], {
            "songs_scored": 3, "songs_improved": 1, "median_paired_delta_db": -1.0})
        self.assertEqual(summary["instrument_only_sdr_db"]["songs_scored"], 0)

    def test_digest_metadata_is_optional_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "head.npz"
            digest = hashlib.sha256(b"example").hexdigest()
            np.savez(path, train_mix_sha256=np.asarray([digest]))
            self.assertEqual(training_inventory(path)[0]["mix"], {digest})
            np.savez(path, train_mix_sha256=np.asarray(["malformed"]))
            with self.assertRaises(ValueError):
                training_inventory(path)


if __name__ == "__main__":
    unittest.main()
