"""Run from the PyTTI workspace with venv/bin/python -m unittest pytti.test_multiscale."""
import unittest

import torch

from .multiscale import _merge_scales, multiscale_gradient, nesterov_update


class MultiscaleTests(unittest.TestCase):
    def test_local_scale_agreement(self):
        # Two regions in one frame have opposite relationships with the
        # same broad signal. The third fluctuates around a zero local mean.
        broad = torch.ones(1, 3, 9, 18)
        fine = broad.clone()
        fine[..., 6:12] = -1
        fine[..., 12:] = torch.tensor([1., -1., 0., 1., -1., 0.])
        fixed = _merge_scales(fine, broad, 0)
        self.assertTrue(torch.equal(fixed, fine + broad))
        adaptive = _merge_scales(fine, broad, 1)
        self.assertTrue((adaptive[..., :5] > fixed[..., :5]).all())
        self.assertTrue((adaptive[..., 7:11] < fixed[..., 7:11]).all())
        torch.testing.assert_close(adaptive[..., 13:17], fixed[..., 13:17])
        torch.testing.assert_close(_merge_scales(fine, broad, .5), (fixed + adaptive) / 2)

    def test_adaptive_norm_and_channels(self):
        torch.manual_seed(38)
        for shape in ((2, 3, 83, 91), (1, 3, 321, 271)):
            g = torch.randn(shape)
            adaptive = multiscale_gradient(g, .6)
            self.assertFalse(torch.equal(adaptive, multiscale_gradient(g)))
            torch.testing.assert_close(adaptive.norm(), g.norm())
            torch.testing.assert_close(multiscale_gradient(g.flip(1), .6), adaptive.flip(1))
            self.assertTrue(torch.equal(multiscale_gradient(g*0, 1), g*0))
            self.assertTrue(torch.equal(multiscale_gradient(g, -1), multiscale_gradient(g)))
            self.assertTrue(torch.equal(multiscale_gradient(g, 2), multiscale_gradient(g, 1)))
            self.assertEqual(multiscale_gradient(g.half(), .6).dtype, torch.float16)

    def test_adaptive_combined_clip_only(self):
        z = torch.rand(1, 3, 81, 113, requires_grad=True)
        branch = z.view_as(z)
        a, b, tv = (torch.randn_like(z) for _ in range(3))
        branch.register_hook(lambda g: multiscale_gradient(g, .6))
        ((branch * a).sum() + (branch * b).sum() + (z * tv).sum()).backward()
        torch.testing.assert_close(z.grad, multiscale_gradient(a + b, .6) + tv)

    def test_gradient_budget(self):
        torch.manual_seed(13)
        for size in ((11, 12), (83, 91), (512, 704)):
            g = torch.randn(1, 3, *size)
            out = multiscale_gradient(g)
            torch.testing.assert_close(out.norm(), g.norm())
            self.assertGreater((out * g).sum(), 0)
            self.assertTrue(torch.equal(multiscale_gradient(g*0), g*0))

    def test_clip_branch_only(self):
        z = torch.rand(1, 3, 128, 92, requires_grad=True)
        clip_z = z.view_as(z)
        a, b = torch.randn_like(z), torch.randn_like(z)
        clip_z.register_hook(multiscale_gradient)
        ((clip_z * a).sum() + (z * b).sum()).backward()
        torch.testing.assert_close(z.grad, multiscale_gradient(a) + b)

    def test_replay(self):
        z = torch.rand(1, 3, 67, 83, requires_grad=True)
        clip_z = z.view_as(z)
        a, b = torch.randn_like(z), torch.randn_like(z)
        # Replay accumulates on the decoded image before filtering.
        accum = sum(torch.autograd.grad((clip_z * u).sum(), clip_z)[0] for u in (a, b))
        clip_z.register_hook(multiscale_gradient)
        (clip_z * accum).sum().backward()
        torch.testing.assert_close(z.grad, multiscale_gradient(a+b))

    def step(self, p, g, value):
        m, v = torch.zeros_like(p), torch.zeros_like(p)
        nesterov_update(p, g, m, v, .02, 1-.9**2, (1-.99)**.5, .9, .99, 1e-8, True, value)

    def test_bound_and_bias(self):
        p = torch.zeros(3, 13, 7)
        g = torch.randn_like(p)
        self.step(p, g, False)
        torch.testing.assert_close(p, -.02 * g / (g.abs() + 1e-8))
        self.assertLessEqual(float(p.abs().max()), .02)

    def test_ramp_edge_and_spike(self):
        p = torch.linspace(0, .5, 9).repeat(9, 1)
        p[:, 5:] += .5
        before = p.clone()
        self.step(p, torch.zeros_like(p), True)
        torch.testing.assert_close(p, before)
        p[2, 2] = .9
        self.step(p, torch.zeros_like(p), True)
        self.assertAlmostEqual(p[2, 2].item(), .88, places=6)
