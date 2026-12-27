"""Unit tests for all 7 topological cutout patterns (shared by PyTTI + Diffusion)."""
import math
import torch

from pytti.cutout_sampling import (
    CUTOUT_MODES,
    STRUCTURED_MODES,
    sample_structured_cutouts,
    topology_angles_and_scales,
)

NEW_TOPOLOGIES = (
    "Hyperbolic Disk",
    "Dipole Vortex",
    "Möbius Twist",
    "Counter-Rotating Rings",
    "Torus Wrap",
    "Voronoi Shards",
    "Depth-Contour Aligned",
)


def test_all_topologies_in_modes_and_run_cleanly():
    img = torch.rand(1, 3, 256, 384)
    depth = torch.linspace(0.0, 1.0, 256)[:, None].expand(256, 384)
    motion_ctx = {"depth": depth}
    for mode in NEW_TOPOLOGIES:
        assert mode in CUTOUT_MODES
        assert mode in STRUCTURED_MODES
        theta, size, offx, offy, scale_eff, skip = sample_structured_cutouts(
            16, 384, 256, 64, 1.0, 0.1, "smear", torch.device("cpu"),
            mode=mode, input_img=img, motion_ctx=motion_ctx,
        )
        assert theta.shape == (16, 2, 3), f"{mode}: bad theta shape {theta.shape}"
        assert torch.isfinite(theta).all(), f"{mode}: non-finite theta"
        assert (size > 0).all(), f"{mode}: non-positive size"


def test_hyperbolic_shrinks_toward_rim():
    W, H = 400, 400
    cx = torch.tensor([200.0, 380.0])  # center vs outer rim
    cy = torch.tensor([200.0, 200.0])
    side = torch.tensor([200.0, 200.0])
    _, s_out = topology_angles_and_scales(cx, cy, side, W, H, "Hyperbolic Disk", keep_large_upright=False)
    assert s_out[1] < s_out[0] * 0.5, f"Expected rim to shrink sharply, got {s_out.tolist()}"


def test_mobius_half_twist():
    W, H = 400, 200
    cx = torch.tensor([0.0, 200.0, 400.0])
    cy = torch.tensor([100.0, 100.0, 100.0])
    side = torch.tensor([80.0, 80.0, 80.0])
    ang, _ = topology_angles_and_scales(cx, cy, side, W, H, "Möbius Twist", keep_large_upright=False)
    assert abs(float(ang[0]) - 0.0) < 1e-4
    assert abs(float(ang[1]) - math.pi * 0.5) < 1e-4
    assert abs(float(ang[2]) - math.pi) < 1e-4


def test_counter_rotating_rings_alternate():
    W, H = 400, 400
    # Ring 0 (r=0.1) vs Ring 1 (r=0.35) along top ray (dx=0, dy<0 -> base radial angle 0)
    cx = torch.tensor([200.0, 200.0])
    cy = torch.tensor([180.0, 130.0])
    side = torch.tensor([60.0, 60.0])
    ang, _ = topology_angles_and_scales(cx, cy, side, W, H, "Counter-Rotating Rings", spiral_angle=40.0, keep_large_upright=False)
    assert float(ang[0]) > 0.5 and float(ang[1]) < -0.5, f"Expected alternating signs, got {ang.tolist()}"


if __name__ == "__main__":
    test_all_topologies_in_modes_and_run_cleanly()
    test_hyperbolic_shrinks_toward_rim()
    test_mobius_half_twist()
    test_counter_rotating_rings_alternate()
    print("All 7 topological cutout tests passed!")
