import unittest

import numpy as np

from pipeline import HOP, Separator, render_array


class AsymmetricBranch:
    """One-hop lag and unequal channel response makes wrong TTA/state observable."""
    delay_samples = HOP

    def __init__(self, _):
        self.reset()

    def fork(self):
        return AsymmetricBranch(None)

    def reset(self):
        self.previous = np.zeros((HOP, 2), dtype=np.float32)

    def step(self, chunk):
        old = self.previous
        self.previous = chunk.copy()
        return old, old * np.array([0.25, 0.75], dtype=np.float32)


class PipelineTests(unittest.TestCase):
    def test_swap_and_matched_identity_on_partial_tail(self):
        x = np.random.default_rng(9).normal(size=(411, 2)).astype(np.float32)
        for head in (None, "identity"):
            sep = Separator(None, swap=True, head=head, branch_factory=AsymmetricBranch)
            v, _ = render_array(sep, x)
            np.testing.assert_allclose(v, x * 0.5, atol=3e-6)
            swapped, _ = render_array(sep, x[:, ::-1])
            np.testing.assert_allclose(swapped, v[:, ::-1], atol=3e-6)

    def test_live_and_offline_agree_after_alignment(self):
        x = np.random.default_rng(11).normal(size=(HOP * 4, 2)).astype(np.float32)
        sep = Separator(None, branch_factory=AsymmetricBranch)
        v, _ = render_array(sep, x)
        sep.reset()
        live = np.concatenate([sep.playback(x, 0.2), sep.playback(np.zeros_like(x[:HOP]), 0.2)])
        np.testing.assert_allclose(live[HOP:], x - 0.8 * v, atol=3e-6)


if __name__ == "__main__":
    unittest.main()
