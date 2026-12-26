"""Unit tests for structured cutout sampling patterns and adaptive focus modes."""
import unittest
import torch

from pytti.cutout_sampling import (
    ADAPTIVE_FOCUS_MODES,
    CUTOUT_MODES,
    STRUCTURED_MODES,
    balanced_boxes,
    radial_transform,
    sample_structured_cutouts,
)


class CutoutSamplingTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_all_modes_shapes_finite_and_trilinear_grad(self):
        H, W, cutn, cut_size = 480, 270, 24, 64
        img = torch.rand(1, 3, H, W, device=self.device, requires_grad=True)
        for mode in STRUCTURED_MODES:
            torch.manual_seed(0)
            theta, size, offx, offy, scale_eff, skip_geom = sample_structured_cutouts(
                cutn, W, H, cut_size, 1.4, 0.25, "smear", self.device,
                mode=mode, input_img=img,
                overview=True, native_detail=True, temporal_step=3,
                aspect_jitter=0.2, radial_blend=0.5, spiral_angle=45.0,
            )
            self.assertEqual(theta.shape, (cutn, 2, 3), mode)
            self.assertEqual(size.shape, (cutn,), mode)
            self.assertEqual(scale_eff.shape, (cutn,), mode)
            self.assertTrue(torch.isfinite(theta).all(), mode)
            self.assertTrue((size >= 1).all(), mode)
            self.assertTrue((scale_eff > 0).all(), mode)
            if self.device.type == "cuda":
                from pytti.trilinear_cutout import trilinear_cutouts
                T = torch.zeros(cutn, 3, 3, device=self.device)
                T[:, 2, 2] = 1.0
                T[:, :2] = theta
                img_t = img.detach().clone().requires_grad_(True)
                cuts = trilinear_cutouts(img_t, T, scale_eff, 3, cut_size, "border")
                self.assertEqual(cuts.shape, (cutn, 3, cut_size, cut_size))
                self.assertTrue(torch.isfinite(cuts).all(), mode)
                cuts.square().mean().backward()
                self.assertTrue(torch.isfinite(img_t.grad).all(), mode)
                self.assertGreater(img_t.grad.abs().sum().item(), 0.0, mode)

    def test_overview_anchors_cover_full_frame(self):
        theta, size, offx, offy, scale_eff, _ = sample_structured_cutouts(
            16, 1080, 1920, 256, 1.5, 0.25, "smear", self.device,
            mode="Balanced", overview=True,
        )
        self.assertAlmostEqual(theta[0, 0, 0].item(), 1.0, places=5)
        self.assertAlmostEqual(theta[0, 1, 1].item(), 1.0, places=5)
        self.assertAlmostEqual(theta[0, 0, 2].item(), 0.0, places=5)
        self.assertAlmostEqual(theta[0, 1, 2].item(), 0.0, places=5)
        self.assertAlmostEqual(scale_eff[0].item(), 1920.0 / 256.0, places=4)
        self.assertGreater(theta[1, 0, 0].item(), 1.0)

    def test_native_detail_and_pyramid_reach_cut_size(self):
        torch.manual_seed(42)
        _, size_default, _, _, _, _ = sample_structured_cutouts(
            80, 1080, 1920, 256, 1.5, 0.25, "smear", self.device,
            mode="Balanced", native_detail=False,
        )
        torch.manual_seed(42)
        _, size_native, _, _, _, _ = sample_structured_cutouts(
            80, 1080, 1920, 256, 1.5, 0.25, "smear", self.device,
            mode="Balanced", native_detail=True,
        )
        torch.manual_seed(42)
        _, size_pyr, _, _, _, _ = sample_structured_cutouts(
            80, 1080, 1920, 256, 1.5, 0.25, "smear", self.device,
            mode="Multi-Tier Pyramid",
        )
        self.assertLess(size_native.min().item(), size_default.min().item())
        self.assertLessEqual(size_pyr.min().item(), 280.0)

    def test_symmetry_modes_pair_centers_and_flips(self):
        theta, size, offx, offy, _, skip = sample_structured_cutouts(
            22, 1080, 1920, 256, 1.4, 0.25, "smear", self.device,
            mode="Bilateral Mirror",
        )
        self.assertTrue(skip)
        # Anchors = 2, n_free = 20 -> pairs [2..12) and [12..22)
        torch.testing.assert_close(size[2:12], size[12:22])
        torch.testing.assert_close(offy[2:12], offy[12:22])
        torch.testing.assert_close(offx[2:12] + offx[12:22] + size[2:12], torch.full((10,), 1080.0, device=self.device))
        self.assertTrue((theta[2:12, 0, 0] > 0).all())
        self.assertTrue((theta[12:22, 0, 0] < 0).all())

        theta4, size4, offx4, offy4, _, skip4 = sample_structured_cutouts(
            22, 1080, 1920, 256, 1.4, 0.25, "smear", self.device,
            mode="Kaleidoscope 4-Way",
        )
        self.assertTrue(skip4)
        torch.testing.assert_close(size4[2:7], size4[17:22])
        self.assertTrue((theta4[17:22, 0, 0] < 0).all())
        self.assertTrue((theta4[17:22, 1, 1] < 0).all())

    def test_all_adaptive_focus_modes(self):
        H, W = 256, 192
        img = torch.rand(1, 3, H, W, device=self.device)
        # Put strong edges in top-left quadrant
        img[:, :, :H // 2, :W // 2] = (torch.arange(W // 2, device=self.device) % 2).float()
        grid = torch.zeros(1, H, W, 2, device=self.device)
        grid[..., 0] = torch.linspace(-1.2, 1.2, W, device=self.device)
        grid[..., 1] = torch.linspace(-1.2, 1.2, H, device=self.device)[:, None]
        depth = torch.linspace(0.0, 1.0, H, device=self.device)[:, None].expand(H, W)
        vis = torch.ones(H, W, device=self.device)
        vis[:, :W // 4] = 0.0

        for focus in ADAPTIVE_FOCUS_MODES:
            for mctx in (None, {"grid": grid, "depth": depth}, {"vis": vis, "depth": depth}):
                theta, size, offx, offy, scale_eff, _ = sample_structured_cutouts(
                    24, W, H, 64, 1.4, 0.25, "smear", self.device,
                    mode="Balanced", input_img=img,
                    adaptive_focus=focus, adaptive_strength=0.5, motion_ctx=mctx,
                )
                self.assertTrue(torch.isfinite(theta).all(), (focus, mctx is not None))
                self.assertTrue(torch.isfinite(scale_eff).all(), (focus, mctx is not None))

    def test_radial_balanced_defaults_backward_compatible(self):
        torch.manual_seed(77)
        s0, x0, y0 = balanced_boxes(32, 1080, 1920, 256, 1.49, 0.36, "smear", self.device)
        th0, s0, x0, y0 = radial_transform(s0, x0, y0, 1080, 1920, 0.36, "smear")

        torch.manual_seed(77)
        th1, s1, x1, y1, _, skip1 = sample_structured_cutouts(
            32, 1080, 1920, 256, 1.49, 0.36, "smear", self.device,
            mode="Radial Balanced",
        )
        self.assertTrue(skip1)
        torch.testing.assert_close(th1, th0, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s1, s0, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x1, x0, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(y1, y0, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
