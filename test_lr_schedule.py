"""Unit tests for adaptive per-frame learning rate schedules."""
import unittest

from pytti.lr_schedule import (
    LR_SCHEDULES,
    PlateauTracker,
    compute_lr_multiplier,
)


class LRScheduleTests(unittest.TestCase):
    def test_off_is_identity(self):
        for k in (0, 5, 19, 99):
            self.assertEqual(compute_lr_multiplier("Off", k, 100), 1.0)

    def test_cosine_endpoints_monotonic_and_budget_preserving(self):
        vals = [compute_lr_multiplier("Cosine decay", k, 20, peak_mult=1.8, floor_mult=0.2) for k in range(20)]
        self.assertAlmostEqual(vals[0], 1.8, places=6)
        self.assertAlmostEqual(vals[-1], 0.2, places=6)
        self.assertTrue(all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1)))
        # Cosine symmetry: average of 1.8 -> 0.2 is exactly 1.0
        self.assertAlmostEqual(sum(vals) / len(vals), 1.0, places=5)

    def test_warmup_cosine_shape(self):
        w = [compute_lr_multiplier("Warmup + Cosine", k, 100, peak_mult=1.8, floor_mult=0.2) for k in range(100)]
        self.assertLess(w[0], w[10])
        self.assertAlmostEqual(w[-1], 0.2, places=5)

    def test_plateau_adaptive_decays_on_stall_and_resets_next_frame(self):
        pt = PlateauTracker()
        # Improving loss: should stay at start_mult
        m0 = compute_lr_multiplier("Plateau adaptive", 0, 20, peak_mult=1.8, floor_mult=0.2, plateau_tracker=pt, loss_val=1.0)
        m1 = compute_lr_multiplier("Plateau adaptive", 1, 20, peak_mult=1.8, floor_mult=0.2, plateau_tracker=pt, loss_val=0.8)
        m2 = compute_lr_multiplier("Plateau adaptive", 2, 20, peak_mult=1.8, floor_mult=0.2, plateau_tracker=pt, loss_val=0.6)
        self.assertAlmostEqual(m0, 1.8, places=6)
        self.assertAlmostEqual(m2, 1.8, places=6)
        # Stalled loss: should decay below 1.8 but stay >= 0.2
        m_last = m2
        for k in range(3, 18):
            m_last = compute_lr_multiplier("Plateau adaptive", k, 20, peak_mult=1.8, floor_mult=0.2, plateau_tracker=pt, loss_val=0.6)
        self.assertLess(m_last, 1.2)
        self.assertGreaterEqual(m_last, 0.2)
        # New frame (step_idx == 0): resets back to start_mult!
        m_new = compute_lr_multiplier("Plateau adaptive", 0, 20, peak_mult=1.8, floor_mult=0.2, plateau_tracker=pt, loss_val=0.9)
        self.assertAlmostEqual(m_new, 1.8, places=6)

    def test_all_modes_positive_for_single_step(self):
        for mode in LR_SCHEDULES:
            m = compute_lr_multiplier(mode, 0, 1, peak_mult=1.8, floor_mult=0.2, plateau_tracker=PlateauTracker(), loss_val=0.5)
            self.assertGreater(m, 0.0, mode)


if __name__ == "__main__":
    unittest.main()
