"""Unit tests for MotionCutoutTracker & oriented_affine_theta (PyTTI + Diffusion)."""
import math
import torch
import torch.nn.functional as F

from pytti.cutout_sampling import (
    MotionCutoutTracker,
    oriented_affine_theta,
    sample_structured_cutouts,
)


def _make_rot_grid(H, W, deg, tx_px=0.0, ty_px=0.0, zoom=1.0):
    """Backward warp grid G(x_new, y_new) = (u_old, v_old) that rotates image content
    clockwise by `deg`, zooms by `zoom`, and shifts content by `(tx_px, ty_px)`."""
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    # Forward pixel map: p_new = zoom * R(+rad) * p_old + t
    # Backward map:      p_old = (1/zoom) * R(-rad) * (p_new - t)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, H),
        torch.linspace(-1.0, 1.0, W),
        indexing="ij",
    )
    x_px = xx * (W * 0.5) - tx_px
    y_px = yy * (H * 0.5) - ty_px
    x_old = (c * x_px + s * y_px) / zoom
    y_old = (-s * x_px + c * y_px) / zoom
    u_old = x_old / (W * 0.5)
    v_old = y_old / (H * 0.5)
    return torch.stack((u_old, v_old), dim=-1)[None]


def test_rotation_and_translation_tracking():
    H, W = 256, 256
    tr = MotionCutoutTracker("test_rot")
    cx0, cy0, s0, a0 = tr.step(8, W, H, 64, 1.0, 0.0, "clamp", torch.device("cpu"), motion_ctx={"grid_n": 0})
    assert torch.allclose(a0, torch.zeros_like(a0))

    # Rotate image content clockwise by 15 degrees
    g = _make_rot_grid(H, W, deg=15.0)
    cx1, cy1, s1, a1 = tr.step(8, W, H, 64, 1.0, 0.0, "clamp", torch.device("cpu"),
                               motion_ctx={"grid": g, "grid_n": 1}, keep_anchors=1)
    # Surviving cutouts should have tracked ~+15 degrees clockwise!
    deg_tracked = a1 * (180.0 / math.pi)
    assert abs(float(deg_tracked[0]) - 15.0) < 1.5, f"Expected ~15 deg, got {deg_tracked.tolist()}"

    # Verify oriented_affine_theta actually un-rotates a rotated feature back to upright!
    img = torch.zeros(1, 3, H, W)
    img[:, 0, 96:160, 120:136] = 1.0  # vertical bar in center
    img_rot = F.grid_sample(img, g, mode="bilinear", padding_mode="zeros", align_corners=True)
    theta = oriented_affine_theta(cx1[:1], cy1[:1], s1[:1], a1[:1], W, H)
    crop = F.grid_sample(img_rot, F.affine_grid(theta, (1, 3, 64, 64), align_corners=False),
                         mode="bilinear", align_corners=False)
    # In the un-rotated crop, vertical bar should remain taller than wide (energy concentrated in center columns)
    col_energy = crop[0, 0].mean(dim=0)
    assert col_energy[28:36].mean() > col_energy[:16].mean() * 3.0


def test_exiting_cutout_respawns_in_new_region():
    H, W = 256, 256
    tr = MotionCutoutTracker("test_respawn")
    tr.step(12, W, H, 64, 1.0, 0.0, "clamp", torch.device("cpu"), motion_ctx={"grid_n": 0})
    # Strong rightward shift (+80 px) pushes right-edge cutouts off-screen & exposes left edge!
    g = _make_rot_grid(H, W, deg=0.0, tx_px=80.0)
    cx1, cy1, s1, a1 = tr.step(12, W, H, 64, 1.0, 0.0, "clamp", torch.device("cpu"),
                               motion_ctx={"grid": g, "grid_n": 1}, keep_anchors=1)
    assert (cx1 >= 0).all() and (cx1 <= W).all()
    assert (cy1 >= 0).all() and (cy1 <= H).all()
    # At least one cutout should now cover the newly exposed left side (x < 90 px)
    assert (cx1 < 90.0).any(), f"Expected respawn on exposed left side, got cx={cx1.tolist()}"


def test_structured_cutouts_motion_track_api():
    img = torch.rand(1, 3, 256, 256)
    g = _make_rot_grid(256, 256, deg=10.0)
    theta, size, offx, offy, scale_eff, skip = sample_structured_cutouts(
        8, 256, 256, 64, 1.0, 0.0, "clamp", torch.device("cpu"),
        input_img=img, motion_ctx={"grid": g, "grid_n": 1}, motion_track=True,
    )
    assert theta.shape == (8, 2, 3)
    assert skip is True


if __name__ == "__main__":
    test_rotation_and_translation_tracking()
    test_exiting_cutout_respawns_in_new_region()
    test_structured_cutouts_motion_track_api()
    print("All MotionCutoutTracker tests passed!")
