"""Unit tests for multi-image inspiration mixer (scale matching + Subject/Style roles)."""
import tempfile
import os
import unittest
import torch
from PIL import Image

import pytti
from pytti.image_inspiration import (
    INSPIRATION_MODES,
    ImageInspirationPrompt,
    encode_inspiration_bank,
)


class _DummyPerceptor:
    def __init__(self, dim=64):
        self.dim = dim
        self.proj = torch.randn(3, dim)

    def encode_image(self, x):
        rgb = x.mean(dim=(-2, -1))
        return rgb @ self.proj.to(x.device)


class _DummyEmbedder:
    def __init__(self, dims=(64, 96)):
        self.perceptors = [_DummyPerceptor(d) for d in dims]
        self.cut_sizes = [64 for _ in dims]
        self.normalize = None


class ImageInspirationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p1 = os.path.join(self.tmp.name, "red.png")
        self.p2 = os.path.join(self.tmp.name, "blue.png")
        Image.new("RGB", (128, 128), (220, 40, 30)).save(self.p1)
        Image.new("RGB", (128, 128), (30, 80, 220)).save(self.p2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_encode_and_all_mix_modes_differentiable(self):
        emb = _DummyEmbedder(dims=(64, 96))
        g, m, ms, w, roles, paths = encode_inspiration_bank(
            emb,
            [
                {"path": self.p1, "weight": 1.0, "role": "subject"},
                {"path": self.p2, "weight": 2.0, "role": "style"},
            ],
            n_motifs=9,
            device=torch.device("cpu"),
        )
        self.assertEqual(len(paths), 2)
        self.assertEqual(roles, ["subject", "style"])
        self.assertEqual(tuple(g.shape), (2, 2, 96))
        self.assertEqual(tuple(m.shape), (2, 2, 9, 96))
        self.assertEqual(tuple(ms.shape), (2, 9))

        for mode in INSPIRATION_MODES:
            pr = ImageInspirationPrompt(
                g, m, ms, w, paths, roles=roles,
                mix_mode=mode, strength=1.2, diversity=0.6, scale_match=0.8,
            )
            # Exact PyTTI Prompt.input_axes = ('n', 'c', 'i') -> (cutn=80, perceptors=2, D=96)
            x = torch.randn(80, 2, 96, requires_grad=True)
            pos = torch.zeros(80, 2, 2)
            sz = torch.linspace(0.25, 0.95, 80).view(80, 1, 1).expand(80, 2, 2).clone()
            loss_w, loss_raw = pr(x, pos, sz, device=torch.device("cpu"))
            self.assertTrue(torch.isfinite(loss_w))
            self.assertAlmostEqual(float(loss_w), float(loss_raw) * 1.2, places=5)
            loss_w.backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_roles_shift_macro_vs_detail_weights(self):
        emb = _DummyEmbedder(dims=(64,))
        g, m, ms, w, roles, paths = encode_inspiration_bank(
            emb,
            [
                {"path": self.p1, "weight": 1.0, "role": "subject"},
                {"path": self.p2, "weight": 1.0, "role": "style"},
            ],
            n_motifs=6,
            device=torch.device("cpu"),
        )
        pr = ImageInspirationPrompt(g, m, ms, w, paths, roles=roles)
        # Cutout 0 = macro (0.90), Cutout 1 = detail (0.25)
        cut_scale = torch.tensor([[0.90, 0.25]])  # (P=1, C=2)
        w_pck = pr._role_scale_weights(cut_scale, torch.tensor([0.5, 0.5]))
        # Macro cutout favors Subject (image 0); detail cutout favors Style (image 1)
        self.assertGreater(float(w_pck[0, 0, 0]), float(w_pck[0, 0, 1]))
        self.assertGreater(float(w_pck[0, 1, 1]), float(w_pck[0, 1, 0]))

    def test_live_configure_and_morph_time_variation(self):
        emb = _DummyEmbedder(dims=(64,))
        g, m, ms, w, roles, paths = encode_inspiration_bank(
            emb,
            [{"path": self.p1, "weight": 1.0}, {"path": self.p2, "weight": 1.0}],
            n_motifs=6,
            device=torch.device("cpu"),
        )
        pr = ImageInspirationPrompt(g, m, ms, w, paths, roles=roles, mix_mode="Morph / Cycle", strength=1.0, morph_sec=10.0)
        pytti.t = 0.0
        w0 = pr._effective_weights(2, torch.device("cpu")).clone()
        pytti.t = 10.0
        w1 = pr._effective_weights(2, torch.device("cpu")).clone()
        self.assertGreater(float(w0[0]), float(w0[1]))
        self.assertGreater(float(w1[1]), float(w1[0]))

        pr.configure(weights=[3.0, 1.0], roles=["subject", "style"], strength=1.8, scale_match=0.5)
        self.assertEqual(pr.roles, ["subject", "style"])
        self.assertAlmostEqual(pr.strength, 1.8, places=6)
        self.assertAlmostEqual(pr.scale_match, 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
