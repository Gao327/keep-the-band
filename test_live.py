import unittest

from live import _Timeline


class LiveHandoffTests(unittest.TestCase):
    def test_delay_and_overload_do_not_play_stale_or_future_audio(self):
        timeline = _Timeline(2)
        played = []
        for sequence in range(6):
            index = timeline.capture(sequence)
            if sequence == 3:
                # Result 0 is already too late; block 1 never arrived.
                timeline.outputs.extend([(0, "late"), (2, "two")])
            played.append(timeline.output_due(index))
        self.assertEqual(played, [None, None, None, None, "two", None])
        self.assertEqual(timeline.played, 1)
        self.assertEqual(timeline.missed, 3)
        self.assertEqual([p[1] for p in timeline.inputs], [3, 4, 5])

    def test_input_xrun_discards_stale_state_and_waits_for_new_epoch(self):
        timeline = _Timeline(2)
        for sequence in range(3):
            timeline.capture(sequence)
            timeline.outputs.append((sequence, sequence))
            timeline.output_due(sequence)
        for sequence in range(3, 6):
            timeline.capture(sequence, discontinuity=(sequence == 3))
            timeline.outputs.append((sequence, sequence))
            self.assertEqual(timeline.output_due(sequence), 3 if sequence == 5 else None)
        self.assertEqual([p[0] for p in timeline.inputs], [1, 1, 1])
        self.assertEqual(timeline.missed, 0)


if __name__ == "__main__":
    unittest.main()
