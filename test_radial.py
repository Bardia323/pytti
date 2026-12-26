"""Checks for the radial crop basis in pixel and padded sampling coordinates."""
import unittest
import torch
from .cutout_sampling import balanced_boxes, radial_transform


class RadialTests(unittest.TestCase):
    def test_zoom_and_cardinal_directions(self):
        # Up in crop coordinates should point out from the frame center.
        delta = torch.tensor([[0., -40.], [40., 0.], [0., 40.], [-40., 0.], [30., 40.]])
        for zoom in (.5, 1., 1.5):
            size = torch.full((len(delta),), 12. * zoom)
            x, y = (delta * zoom).T
            theta, *_ = radial_transform(size, x + 100 - size/2, y + 160 - size/2,
                                          200, 320, 0, 'clamp')
            basis = theta[:, :, :2] * torch.tensor([200., 320.])[None, :, None] / size[:, None, None]
            torch.testing.assert_close(-basis[:, :, 1], torch.nn.functional.normalize(delta))
            torch.testing.assert_close(torch.linalg.det(basis), torch.ones_like(size))

    def test_center_and_anchors(self):
        side = torch.tensor([24., 100.])
        theta, *_ = radial_transform(side, torch.tensor([38., 0.]), torch.tensor([88., 100.]),
                                      100, 200, 0, 'clamp')
        torch.testing.assert_close(theta[:, 0, 1], torch.zeros(2))
        self.assertTrue((theta[:, 1, 1] > 0).all())

    def test_bounds_and_centers(self):
        for w,h in [(61, 108), (109, 61), (72,72)]:
            for mode in ('clamp', 'smear', 'black', 'wrap', 'mirror'):
                torch.manual_seed(41)
                s,x,y = balanced_boxes(120,w,h,16,1.42,.36,mode,'cpu')
                theta,side,left,top = radial_transform(s,x,y,w,h,.36,mode,padded=True)
                torch.testing.assert_close(left+side/2,x+s/2)
                torch.testing.assert_close(top+side/2,y+s/2)
                self.assertTrue(((theta.abs().sum(-1)) <= 1.00001).all())
                self.assertTrue(((side > 0) & (side <= s)).all())
                self.assertTrue((side[:(max(w,h)+min(w,h)-1)//min(w,h)] == min(w,h)).all())
