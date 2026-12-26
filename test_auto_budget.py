"""Unit tests for mathematical auto optimal steps & cutouts."""
import unittest
import torch

from pytti.auto_budget import (
    compute_optimal_cutouts,
    compute_optimal_steps,
    estimate_initial_turnover,
    measure_warp_turnover,
)


class AutoBudgetTests(unittest.TestCase):
    def test_balanced_cutouts_portrait_1080x1920(self):
        # Light model (B/32) on 1080x1920 Balanced should land right around 64-72
        n_b32 = compute_optimal_cutouts(1080, 1920, sampling="Balanced", cut_pow=1.14, model_key="SigLIP2_ViT_B32")
        self.assertGreaterEqual(n_b32, 60)
        self.assertLessEqual(n_b32, 76)
        # Medium model (B/16) should land around 30-42
        n_b16 = compute_optimal_cutouts(1080, 1920, sampling="Balanced", cut_pow=1.14, model_key="SigLIP2_ViT_B")
        self.assertGreaterEqual(n_b16, 28)
        self.assertLessEqual(n_b16, 44)
        # Random needs more cuts than Balanced
        n_rand = compute_optimal_cutouts(1080, 1920, sampling="Random", cut_pow=1.14, model_key="SigLIP2_ViT_B32")
        self.assertGreater(n_rand, n_b32)
        # Higher cut_pow (smaller crops) needs >= cuts than lower cut_pow
        n_hi_pow = compute_optimal_cutouts(1080, 1920, sampling="Balanced", cut_pow=1.8, model_key="SigLIP2_ViT_B32")
        self.assertGreaterEqual(n_hi_pow, n_b32)

    def test_static_scene_converges_at_250_without_overfitting(self):
        done = 0
        chunks = 0
        while True:
            n, is_static, conv = compute_optimal_steps("off", 0.0, target_scene_steps=250, static_steps_done=done)
            self.assertTrue(is_static)
            if conv:
                self.assertEqual(n, 0)
                break
            done += n
            chunks += 1
            self.assertLessEqual(chunks, 20)
        self.assertEqual(done, 250)

    def test_animated_steps_scale_with_motion_speed(self):
        # Slow drift (1% turnover) -> ~3 steps/frame
        s_slow, st0, _ = compute_optimal_steps("3D", 0.01, target_scene_steps=250)
        self.assertFalse(st0)
        self.assertEqual(s_slow, 3)
        # Medium 3D zoom (7% turnover) -> ~18 steps/frame
        s_med, _, _ = compute_optimal_steps("3D", 0.072, target_scene_steps=250)
        self.assertEqual(s_med, 18)
        # Fast fly-through (20% turnover) -> 50 steps/frame
        s_fast, _, _ = compute_optimal_steps("3D", 0.20, target_scene_steps=250)
        self.assertEqual(s_fast, 50)
        self.assertLess(s_slow, s_med)
        self.assertLess(s_med, s_fast)

    def test_measure_warp_turnover_identity_vs_zoom(self):
        lin = torch.linspace(-1.0, 1.0, 32)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        id_grid = torch.stack((xx, yy), dim=-1)[None]
        self.assertAlmostEqual(measure_warp_turnover(grid=id_grid), 0.0, places=5)

        # 10% zoom-in grid (coordinates scaled by 0.90)
        zoom_grid = id_grid * 0.90
        f_zoom = measure_warp_turnover(grid=zoom_grid)
        self.assertGreater(f_zoom, 0.05)
        self.assertLess(f_zoom, 0.25)

    def test_estimate_initial_turnover(self):
        self.assertEqual(estimate_initial_turnover("off"), 0.0)
        f3d = estimate_initial_turnover("3D", {"translate_z_3d": "90"})
        self.assertGreater(f3d, 0.05)
        self.assertLess(f3d, 0.12)


if __name__ == "__main__":
    unittest.main()
