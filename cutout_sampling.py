"""Square & expressive crop proposals for PyTTI. Resampling and augmentation stay in cell 2.15."""
import math

import torch
import torch.nn.functional as F

CUTOUT_MODES = (
    "Random",
    "Balanced",
    "Radial Balanced",
    "Soft Radial",
    "Upright Tilt",
    "Spiral Swirl",
    "Foveated",
    "Multi-Tier Pyramid",
    "Bilateral Mirror",
    "Kaleidoscope 4-Way",
    "Hyperbolic Disk",
    "Dipole Vortex",
    "Möbius Twist",
    "Counter-Rotating Rings",
    "Torus Wrap",
    "Voronoi Shards",
    "Depth-Contour Aligned",
)

ADAPTIVE_FOCUS_MODES = (
    "Off",
    "Disocclusion / New regions",
    "Edges / High detail",
    "Anti-neglect (flat regions)",
    "Depth-stratified",
)

# Modes that use our structured sampler instead of legacy random cutouts.
STRUCTURED_MODES = set(CUTOUT_MODES) - {"Random"}

# Modes whose orientation is deliberately structured (skip random kornia/homography flips & rotations).
ORIENTED_MODES = {
    "Radial Balanced",
    "Soft Radial",
    "Upright Tilt",
    "Spiral Swirl",
    "Bilateral Mirror",
    "Kaleidoscope 4-Way",
    "Hyperbolic Disk",
    "Dipole Vortex",
    "Möbius Twist",
    "Counter-Rotating Rings",
    "Voronoi Shards",
    "Depth-Contour Aligned",
}

TOPOLOGY_MODES = {
    "Radial Balanced",
    "Soft Radial",
    "Spiral Swirl",
    "Hyperbolic Disk",
    "Dipole Vortex",
    "Möbius Twist",
    "Counter-Rotating Rings",
    "Torus Wrap",
    "Voronoi Shards",
    "Depth-Contour Aligned",
}


def balanced_boxes(count, width, height, resolution, power, padding, border, device,
                   step_idx=None, native_detail=False, scale_mode="balanced"):
    """Return (side, left, top) in image pixels, with an exact batch budget.

    Use the fewest short-side squares that cover the frame, then sample
    progressively across position and scale. Each model can take a prefix
    of a shared batch. All randomness comes from the seeded torch generator.
    """
    short, long = min(width, height), max(width, height)
    required = (long + short - 1) // short
    anchors = min(count, required)
    axis = torch.arange(anchors, device=device, dtype=torch.float32)
    if count >= required:
        start = (axis * ((long - short) / max(1, anchors - 1))).round()
    else:
        # Too few squares to span a panorama. Jitter one inside each strip.
        start = (axis * (long / anchors) +
                 torch.rand_like(axis) * (long / anchors - short)).round()
    # Vary which end a model taking a short prefix sees first.
    start = torch.where(torch.rand((), device=device) < 0.5, start, long - short - start)
    zero = torch.zeros_like(start)
    left, top = (start, zero) if width >= height else (zero, start)
    full = torch.full_like(start, short)
    if count == anchors:
        return full, left, top

    # Low-discrepancy R3 sequence in (x, y, scale).
    # When step_idx is provided (Temporal R3), advance continuously across steps
    # so consecutive steps tile (x, y, scale) without clumping.
    n = count - anchors
    i = torch.arange(n, device=device, dtype=torch.float32)
    a = 0.8191725133961645
    if step_idx is not None:
        idx = i + float(int(step_idx) % 4096) * float(n)
        u = torch.stack((idx * a, idx * a**2, idx * a**3))
        u = (u + torch.rand_like(u) * (0.12 / math.sqrt(n))).remainder(1)
    else:
        u = torch.stack((i * a, i * a**2, i * a**3))
        u = (u + torch.rand(3, 1, device=device)
             + torch.rand_like(u) * (0.24 / math.sqrt(n))).remainder(1)

    low_base = min(0.45, resolution / max(1, short)) if native_detail else min(0.45, max(0.30, resolution / max(1, short)))
    low = max(0.10, low_base)

    if scale_mode == "pyramid":
        # Explicit multi-tier scale bands: 10% Macro, 30% Mid, 40% Detail, 20% Native 1:1
        nat = max(0.10, min(0.45, resolution / max(1, short)))
        frac = torch.empty(n, device=device, dtype=torch.float32)
        n_mac = max(1, round(n * 0.10))
        n_mid = max(1, round(n * 0.30))
        n_det = max(1, round(n * 0.40))
        n_nat = max(0, n - n_mac - n_mid - n_det)
        s0 = 0
        s1 = min(n, s0 + n_mac)
        s2 = min(n, s1 + n_mid)
        s3 = min(n, s2 + n_det)
        if s1 > s0:
            frac[s0:s1] = 0.78 + 0.20 * u[2, s0:s1]
        if s2 > s1:
            frac[s1:s2] = 0.46 + 0.32 * u[2, s1:s2]
        if s3 > s2:
            frac[s2:s3] = max(nat, 0.24) + max(0.05, 0.46 - max(nat, 0.24)) * u[2, s2:s3]
        if n > s3:
            frac[s3:n] = nat * (0.95 + 0.20 * u[2, s3:n])
        # Permute tiers across batch indices so prefix slicing for multi-model still gets all tiers
        perm = torch.randperm(n, device=device)
        frac = frac[perm].clamp(nat, 0.98)
        side = (short * frac).floor().clamp(1, short)
    elif scale_mode == "foveated":
        # Center-weighted foveated scale: small high-detail near center, broader framing at edges
        r = torch.hypot((u[0] - 0.5) * 2.0, (u[1] - 0.5) * 2.0).clamp(0.0, 1.414) / 1.414
        # Blend radius with R3 u[2] so every region still has some scale variety
        t_scale = (0.65 * r + 0.35 * u[2]).clamp(0.0, 1.0)
        side = (short * (low + (0.96 - low) * t_scale).pow(max(0.5, power * 0.9))).floor().clamp(1, short)
    else:
        side = (short * (low + (0.96 - low) * u[2]).pow(power)).floor().clamp(1, short)

    def offset(coord, extent):
        # Allow near-edge views to reach the boundary even with no padding.
        # Only the user's requested padding permits going outside the image.
        pad = min(round(extent * padding), extent)
        margin = side.clamp(max=pad) if border != "clamp" else 0
        spread = 0.12 * side + (pad if border == "clamp" else margin)
        end = extent - side
        pos = (coord * (end + 2 * spread) - spread).round()
        return pos.clamp_min(0).minimum(end) if border == "clamp" else pos.maximum(-margin).minimum(end + margin)

    return (torch.cat((full, side)), torch.cat((left, offset(u[0], width))),
            torch.cat((top, offset(u[1], height))))


def radial_transform(size, left, top, width, height, padding, border, padded=False,
                     blend=1.0, angle_offset_deg=0.0):
    """Balanced crop coordinates -> output-to-source affine maps for grid_sample.

    The crop's up direction points away from the image center (optionally blended
    toward upright via ``blend`` in [0, 1] and twisted by ``angle_offset_deg`` for
    logarithmic spiral / swirl patterns).
    """
    cx, cy = left + size / 2, top + size / 2
    dx, dy = cx - width / 2, cy - height / 2
    radius = torch.hypot(dx, dy)
    # The leading coverage squares and the exact center keep image orientation.
    upright = (size >= min(width, height)) | (radius == 0)
    r = radius.clamp_min(1e-8)
    raw_angle = torch.atan2(dx, -dy)  # 0 at top center, +pi/2 at right, pi at bottom
    if angle_offset_deg != 0.0:
        raw_angle = raw_angle + math.radians(float(angle_offset_deg))
    if blend < 1.0:
        # Soft radial: upright in the inner core, smoothly rotating toward radial at periphery
        r_norm = (radius / (0.5 * math.hypot(width, height))).clamp(0.0, 1.0)
        eff_blend = float(max(0.0, min(1.0, blend))) * ((r_norm - 0.15) / 0.85).clamp(0.0, 1.0)
        angle = raw_angle * eff_blend
    else:
        angle = raw_angle
    cos = torch.where(upright, torch.ones_like(angle), torch.cos(angle))
    sin = torch.where(upright, torch.zeros_like(angle), torch.sin(angle))

    px, py = (0, 0) if border == 'clamp' else (
        min(round(width * padding), width), min(round(height * padding), height))
    # Keep centers on their rays. Shrink only if a rotated corner would
    # cross the available image or its user-requested padding.
    room = torch.minimum(torch.minimum(cx, width - cx) + px, torch.minimum(cy, height - cy) + py)
    side = torch.minimum(size, 2 * room / (cos.abs() + sin.abs()).clamp_min(1e-6))
    w, h = (width + 2 * px, height + 2 * py) if padded else (width, height)
    theta = torch.stack((side * cos / w, -side * sin / w, 2 * dx / w,
                         side * sin / h, side * cos / h, 2 * dy / h), 1).view(-1, 2, 3)
    # Regional guidance and prompt masks use the original frame's coordinates.
    return theta, side, cx - side / 2, cy - side / 2


def _compute_importance_map(img, focus_mode, motion_ctx=None, grid_hw=48):
    """Build a lightweight (grid_hw, grid_hw) non-negative importance map on GPU (<0.1 ms)."""
    device = img.device
    with torch.no_grad():
        if focus_mode == "Disocclusion / New regions":
            # Prefer explicit fractal visibility mask if present (1 - vis = newly revealed)
            vis = (motion_ctx or {}).get("vis")
            if torch.is_tensor(vis):
                v = vis.float().to(device)
                if v.dim() == 2:
                    v = v[None, None]
                elif v.dim() == 3:
                    v = v[None, :1]
                imp = (1.0 - F.interpolate(v, size=(grid_hw, grid_hw), mode="area")[0, 0]).clamp(0.0, 1.0)
                return imp + 0.08
            # Otherwise derive disocclusion + zoom-expansion map from the latest warp grid!
            grid = (motion_ctx or {}).get("grid")
            if torch.is_tensor(grid) and grid.dim() == 4 and grid.shape[-1] == 2:
                g = grid[:1].float().to(device).permute(0, 3, 1, 2)  # (1, 2, H, W)
                gs = F.interpolate(g, size=(grid_hw, grid_hw), mode="bilinear", align_corners=True)[0]
                oob = ((gs[0].abs() > 0.98) | (gs[1].abs() > 0.98)).float()
                # Local Jacobian expansion (areas stretched by zoom-in need fresh detail)
                dx = gs[:, :, 1:] - gs[:, :, :-1]
                dy = gs[:, 1:, :] - gs[:, :-1, :]
                dx = F.pad(dx, (0, 1, 0, 0), mode="replicate")
                dy = F.pad(dy, (0, 0, 0, 1), mode="replicate")
                area = (dx[0] * dy[1] - dx[1] * dy[0]).abs()
                med = area.median().clamp_min(1e-6)
                stretch = (med / area.clamp_min(1e-6) - 1.0).clamp(0.0, 3.0) / 3.0
                return (oob * 1.5 + stretch + 0.12).clamp_min(0.05)
            # Fallback if no motion grid yet: slight center + edge bias (where 3D zoom stretches/enters)
            lin = torch.linspace(-1, 1, grid_hw, device=device)
            yy, xx = torch.meshgrid(lin, lin, indexing="ij")
            r = torch.hypot(xx, yy).clamp(0, 1.414) / 1.414
            return (1.0 - 0.6 * r + 0.5 * (r > 0.75).float()).clamp_min(0.1)

        if focus_mode in ("Edges / High detail", "Anti-neglect (flat regions)"):
            small = F.interpolate(img[:1].detach().float(), size=(grid_hw, grid_hw), mode="area")[0]
            luma = (0.299 * small[0] + 0.587 * small[1] + 0.114 * small[2])[None, None]
            gx = F.pad((luma[:, :, :, 1:] - luma[:, :, :, :-1]).abs(), (0, 1, 0, 0), mode="replicate")[0, 0]
            gy = F.pad((luma[:, :, 1:, :] - luma[:, :, :-1, :]).abs(), (0, 0, 0, 1), mode="replicate")[0, 0]
            grad = (gx + gy)
            scale = grad.mean().clamp_min(1e-4)
            norm_g = (grad / (scale * 2.0)).clamp(0.0, 2.0)
            if focus_mode == "Edges / High detail":
                return norm_g + 0.10
            # Anti-neglect: higher weight where gradient/detail is flat or muddy
            return (1.25 - norm_g.clamp(0.0, 1.0)) + 0.10

        if focus_mode == "Depth-stratified":
            depth = (motion_ctx or {}).get("depth")
            if torch.is_tensor(depth):
                d = depth.float().to(device)
                if d.dim() == 2:
                    d = d[None, None]
                elif d.dim() == 3:
                    d = d[None, :1]
                ds = F.interpolate(d, size=(grid_hw, grid_hw), mode="area")[0, 0]
                lo, hi = ds.min(), ds.max()
                return ((ds - lo) / (hi - lo).clamp_min(1e-5)).clamp(0.0, 1.0)
            # Fallback proxy when no depth map exists: vertical gradient (bottom = near, top = far)
            lin = torch.linspace(1.0, 0.0, grid_hw, device=device)
            return lin[:, None].expand(grid_hw, grid_hw)

    return None


class MotionCutoutTracker:
    """Tracks a bank of (cx, cy, side, angle) cutouts across camera warps using the
    exact backward warp grid ``motion_ctx["grid"]``:
      1. Advects each cutout center forward through the warp (via fast vectorized inverse-grid lookup + Newton step).
      2. Extracts exact local rotation (polar decomposition of the 2x2 Jacobian) and scale so rotating/zooming
         subjects (like faces) stay orientation-locked inside their cutouts.
      3. Detects cutouts leaving the frame or over/under-zooming and respawns them preferentially in newly
         disoccluded / stretched / smeared regions (``oob`` + Jacobian expansion).
    """

    def __init__(self, key="default"):
        self.key = key
        self.cx = None
        self.cy = None
        self.side = None
        self.angle = None
        self.grid_n = -1
        self.shape = None  # (count, width, height)

    def reset(self):
        self.cx = self.cy = self.side = self.angle = None
        self.grid_n = -1
        self.shape = None

    @torch.no_grad()
    def _init_bank(self, count, width, height, cut_size, power, padding, border, device, min_side_frac=0.0):
        side, offx, offy = balanced_boxes(
            count, width, height, cut_size, power, padding, border, device,
            step_idx=0, native_detail=True, scale_mode="balanced",
        )
        short = float(min(width, height))
        if min_side_frac > 0.0:
            side = side.clamp(min=short * float(min_side_frac), max=short)
            offx = offx.clamp_min(0.0).minimum(float(width) - side)
            offy = offy.clamp_min(0.0).minimum(float(height) - side)
        self.cx = offx + side * 0.5
        self.cy = offy + side * 0.5
        self.side = side
        self.angle = torch.zeros(count, device=device, dtype=torch.float32)
        self.shape = (count, width, height)

    @torch.no_grad()
    def step(self, count, width, height, cut_size, power, padding, border, device,
             motion_ctx=None, input_img=None, min_side_frac=0.0, keep_anchors=1):
        """Return tracked ``(cx, cy, side, angle)`` tensors of shape ``(count,)`` on ``device``."""
        need_init = (
            self.cx is None
            or self.shape != (count, width, height)
            or self.cx.device != device
        )
        if need_init:
            self._init_bank(count, width, height, cut_size, power, padding, border, device,
                            min_side_frac=min_side_frac)
            self.grid_n = int((motion_ctx or {}).get("grid_n", -1))
            return self.cx, self.cy, self.side, self.angle

        mc = motion_ctx or {}
        gn = int(mc.get("grid_n", -1))
        grid = mc.get("grid")
        if gn == self.grid_n or not torch.is_tensor(grid) or grid.dim() != 4 or grid.shape[-1] != 2:
            return self.cx, self.cy, self.side, self.angle

        self.grid_n = gn
        short = float(min(width, height))
        ghw = 48
        # Downsample backward warp grid G(x_new, y_new) = (u_old, v_old) in [-1, 1]
        g = grid[:1].float().to(device).permute(0, 3, 1, 2)  # (1, 2, H, W)
        gs = F.interpolate(g, size=(ghw, ghw), mode="bilinear", align_corners=True)[0]  # (2, ghw, ghw)
        # Pixel-scaled spatial derivatives of backward map G w.r.t. new pixel coords
        # d(u_old_px)/d(x_new_px), d(u_old_px)/d(y_new_px), d(v_old_px)/d(x_new_px), d(v_old_px)/d(y_new_px)
        step_x_px = float(width) / max(1, ghw - 1)
        step_y_px = float(height) / max(1, ghw - 1)
        du_dx = F.pad(((gs[0, :, 1:] - gs[0, :, :-1]) * (0.5 * width / step_x_px))[None, None], (0, 1, 0, 0), mode="replicate")[0, 0]
        du_dy = F.pad(((gs[0, 1:, :] - gs[0, :-1, :]) * (0.5 * width / step_y_px))[None, None], (0, 0, 0, 1), mode="replicate")[0, 0]
        dv_dx = F.pad(((gs[1, :, 1:] - gs[1, :, :-1]) * (0.5 * height / step_x_px))[None, None], (0, 1, 0, 0), mode="replicate")[0, 0]
        dv_dy = F.pad(((gs[1, 1:, :] - gs[1, :-1, :]) * (0.5 * height / step_y_px))[None, None], (0, 0, 0, 1), mode="replicate")[0, 0]

        # Invert G to advect each cutout's old center (u_old, v_old) -> new center (u_new, v_new)
        u_old = (self.cx / float(width)) * 2.0 - 1.0
        v_old = (self.cy / float(height)) * 2.0 - 1.0
        lin = torch.linspace(-1.0, 1.0, ghw, device=device)
        gy_grid, gx_grid = torch.meshgrid(lin, lin, indexing="ij")
        # Nearest-neighbor lookup on the 48x48 grid (exact, non-divergent even under large jumps)
        flat_u = gs[0].reshape(1, -1)  # (1, ghw*ghw)
        flat_v = gs[1].reshape(1, -1)
        dist2 = (flat_u - u_old[:, None]).square() + (flat_v - v_old[:, None]).square()
        min_d2, best = dist2.min(dim=1)
        u_new = gx_grid.reshape(-1)[best]
        v_new = gy_grid.reshape(-1)[best]

        # 2 vectorized Newton refinement steps using local Jacobian of G for sub-pixel accuracy
        gs_b = gs[None]  # (1, 2, ghw, ghw)
        j_map = torch.stack((du_dx, du_dy, dv_dx, dv_dy), dim=0)[None]  # (1, 4, ghw, ghw)
        for _ in range(2):
            pts = torch.stack((u_new, v_new), dim=-1).view(1, 1, count, 2)
            g_at = F.grid_sample(gs_b, pts, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0]  # (2, N)
            err_x = (g_at[0] - u_old) * (0.5 * width)
            err_y = (g_at[1] - v_old) * (0.5 * height)
            j_at = F.grid_sample(j_map, pts, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0]  # (4, N)
            a, b, c, d = j_at[0], j_at[1], j_at[2], j_at[3]
            det = a * d - b * c
            safe_det = torch.where(det.abs() < 1e-4, torch.full_like(det, 1e-4), det)
            dx_px = (d * err_x - b * err_y) / safe_det
            dy_px = (-c * err_x + a * err_y) / safe_det
            u_new = (u_new - (dx_px.clamp(-width * 0.15, width * 0.15)) * (2.0 / width)).clamp(-1.3, 1.3)
            v_new = (v_new - (dy_px.clamp(-height * 0.15, height * 0.15)) * (2.0 / height)).clamp(-1.3, 1.3)

        # Evaluate local backward Jacobian J at final new positions -> forward Jacobian M = J^-1
        pts = torch.stack((u_new, v_new), dim=-1).view(1, 1, count, 2)
        j_at = F.grid_sample(j_map, pts, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0]
        a, b, c, d = j_at[0], j_at[1], j_at[2], j_at[3]
        det = a * d - b * c
        valid_j = det.abs() > 1e-3
        safe_det = torch.where(valid_j, det, torch.ones_like(det))
        # Forward map M = J^-1 = [[d, -b], [-c, a]] / det
        m00, m01, m10, m11 = d / safe_det, -b / safe_det, -c / safe_det, a / safe_det
        # Polar decomposition rotation angle of M: delta_theta = atan2(m10 - m01, m00 + m11)
        d_theta = torch.where(valid_j, torch.atan2(m10 - m01, m00 + m11), torch.zeros_like(det))
        d_theta = d_theta.clamp(-math.radians(45.0), math.radians(45.0))
        # Local isotropic scale factor = sqrt(|det(M)|) = 1 / sqrt(|det(J)|)
        scale_f = torch.where(valid_j, det.abs().clamp_min(0.25).rsqrt(), torch.ones_like(det)).clamp(0.82, 1.22)

        new_cx = (u_new + 1.0) * 0.5 * float(width)
        new_cy = (v_new + 1.0) * 0.5 * float(height)
        new_side = self.side * scale_f
        new_angle = torch.remainder(self.angle + d_theta + math.pi, 2.0 * math.pi) - math.pi

        # Mark cutouts that exited the frame, lost correspondence (occluded), or over/under-zoomed
        min_s = max(float(cut_size) * 0.65, short * max(0.16, float(min_side_frac)))
        max_s = short * 0.98
        margin_x = 0.06 * float(width)
        margin_y = 0.06 * float(height)
        dead = (
            (min_d2 > 0.025)  # old center no longer visible in new frame
            | (new_cx < margin_x) | (new_cx > float(width) - margin_x)
            | (new_cy < margin_y) | (new_cy > float(height) - margin_y)
            | (new_side < min_s) | (new_side > max_s)
            | (~valid_j)
        )
        # Keep leading anchor(s) gently centered on-frame if requested (global coherence)
        k_anc = min(count, max(0, int(keep_anchors)))
        if k_anc > 0:
            dead[:k_anc] = False
            new_cx[:k_anc] = new_cx[:k_anc].clamp(short * 0.25, float(width) - short * 0.25)
            new_cy[:k_anc] = new_cy[:k_anc].clamp(short * 0.25, float(height) - short * 0.25)
            new_side[:k_anc] = new_side[:k_anc].clamp(short * 0.72, short)

        n_dead = int(dead.sum().item())
        if n_dead > 0:
            # Respawn dead cutouts in newly revealed / disoccluded / smeared regions!
            dummy_img = input_img if input_img is not None else torch.zeros((1, 3, 16, 16), device=device)
            imp = _compute_importance_map(dummy_img, "Disocclusion / New regions", motion_ctx=mc, grid_hw=ghw)
            probs = imp.reshape(-1).clamp_min(1e-5) if imp is not None else torch.ones(ghw * ghw, device=device)
            picks = torch.multinomial(probs, n_dead, replacement=True)
            gy_r = (picks // ghw).float() + torch.rand(n_dead, device=device)
            gx_r = (picks % ghw).float() + torch.rand(n_dead, device=device)
            rx_cx = (gx_r / ghw) * float(width)
            ry_cy = (gy_r / ghw) * float(height)
            lo_f = max(0.24, float(min_side_frac))
            rs = (short * (lo_f + (0.72 - lo_f) * torch.rand(n_dead, device=device).pow(max(0.5, float(power) * 0.6)))).clamp(min_s, max_s)
            idx_dead = torch.nonzero(dead, as_tuple=False).squeeze(1)
            new_cx[idx_dead] = rx_cx.clamp(rs * 0.35, float(width) - rs * 0.35)
            new_cy[idx_dead] = ry_cy.clamp(rs * 0.35, float(height) - rs * 0.35)
            new_side[idx_dead] = rs
            new_angle[idx_dead] = 0.0  # fresh upright orientation in newly revealed region

        self.cx = new_cx
        self.cy = new_cy
        self.side = new_side
        self.angle = new_angle
        return self.cx, self.cy, self.side, self.angle


_TRACKERS = {}


def get_motion_tracker(key="pytti"):
    tr = _TRACKERS.get(key)
    if tr is None:
        tr = MotionCutoutTracker(key=key)
        _TRACKERS[key] = tr
    return tr


def oriented_affine_theta(cx, cy, side, angle, width, height, padding=0.0, border="clamp", padded=False):
    """Build ``(N, 2, 3)`` affine sampling matrices for ``F.affine_grid`` / ``F.grid_sample``
    centered at ``(cx, cy)`` (pixels) with size ``side`` and clockwise rotation ``angle`` (radians).
    When a subject rotates by ``+angle`` in image space, sampling with this ``theta`` keeps the
    subject upright inside the extracted cutout!
    """
    cos = torch.cos(angle)
    sin = torch.sin(angle)
    px, py = (0, 0) if border == "clamp" else (
        min(round(width * padding), width), min(round(height * padding), height))
    w_dom = float(width + 2 * px) if padded else float(width)
    h_dom = float(height + 2 * py) if padded else float(height)
    # In grid_sample coords (x right, y down), rotating the sampling box by +angle clockwise:
    # x_img = cx + (u * cos - v * sin) * (side / 2)
    # y_img = cy + (u * sin + v * cos) * (side / 2)
    dx = cx - float(width) * 0.5
    dy = cy - float(height) * 0.5
    theta = torch.stack((
        side * cos / w_dom, -side * sin / w_dom, 2.0 * dx / w_dom,
        side * sin / h_dom,  side * cos / h_dom, 2.0 * dy / h_dom,
    ), dim=1).view(-1, 2, 3)
    return theta


@torch.no_grad()
def topology_angles_and_scales(
    cx, cy, side, width, height, mode,
    radial_blend=0.5, spiral_angle=40.0, motion_ctx=None, input_img=None, keep_large_upright=True,
):
    """Single source of truth for topological cutout orientations and scale modulation,
    shared by BOTH PyTTI (`sample_structured_cutouts`) and Diffusion (`_pass_cutouts`).
    Returns ``(angle_rad, side_out)`` tensors of shape ``(N,)``."""
    device = cx.device
    short = float(min(width, height))
    dx = cx - float(width) * 0.5
    dy = cy - float(height) * 0.5
    radius = torch.hypot(dx, dy)
    r_ell = torch.hypot(dx / max(1.0, width * 0.5), dy / max(1.0, height * 0.5)).clamp(0.0, 1.414)
    is_rad_sing = mode in ("Radial Balanced", "Soft Radial", "Spiral Swirl", "Hyperbolic Disk", "Counter-Rotating Rings")
    sing = (radius < 1e-4) if is_rad_sing else torch.zeros_like(cx, dtype=torch.bool)
    upright = ((side >= short * 0.98) | sing) if keep_large_upright else sing
    ang = torch.zeros_like(cx)
    s_out = side.clone()

    if mode == "Radial Balanced":
        ang = torch.where(upright, ang, torch.atan2(dx, -dy))
    elif mode == "Soft Radial":
        r_norm = (radius / max(1.0, 0.5 * math.hypot(width, height))).clamp(0.0, 1.0)
        eff_b = float(max(0.0, min(1.0, radial_blend))) * ((r_norm - 0.15) / 0.85).clamp(0.0, 1.0)
        ang = torch.where(upright, ang, torch.atan2(dx, -dy) * eff_b)
    elif mode == "Spiral Swirl":
        ang = torch.where(upright, ang, torch.atan2(dx, -dy) + math.radians(float(spiral_angle)))
    elif mode == "Hyperbolic Disk":
        # Poincaré disk: conformal scale shrinks toward rim (1 - r^2), radial orientation outward
        r_cl = r_ell.clamp(0.0, 1.0)
        poincare = (1.0 - 0.72 * (r_cl * r_cl)).clamp(0.24, 1.0)
        s_out = torch.where(upright, s_out, (s_out * poincare).clamp(min=short * 0.16, max=short))
        ang = torch.where(upright, ang, torch.atan2(dx, -dy))
    elif mode == "Dipole Vortex":
        # Two opposite singularities along the longer axis -> magnetic field / figure-8 topology
        if height >= width:
            x1, y1 = width * 0.5, height * 0.30
            x2, y2 = width * 0.5, height * 0.70
        else:
            x1, y1 = width * 0.30, height * 0.5
            x2, y2 = width * 0.70, height * 0.5
        a1 = torch.atan2(cy - y1, cx - x1)
        a2 = torch.atan2(cy - y2, cx - x2)
        ang = torch.where(upright, ang, a1 - a2)
    elif mode == "Möbius Twist":
        # Smooth 0 -> 180 deg half-twist along the long axis of the frame
        u_long = (cy / max(1.0, float(height))) if height >= width else (cx / max(1.0, float(width)))
        ang = torch.where(upright, ang, u_long.clamp(0.0, 1.0) * math.pi)
    elif mode == "Counter-Rotating Rings":
        # Concentric bands alternating +twist and -twist like interlocking gears
        ring_idx = (r_ell.clamp(0.0, 0.999) * 4.0).floor().long()
        sign = torch.where((ring_idx % 2) == 0, torch.ones_like(cx), -torch.ones_like(cx))
        twist = math.radians(max(20.0, abs(float(spiral_angle))))
        ang = torch.where(upright, ang, torch.atan2(dx, -dy) + sign * twist)
    elif mode == "Voronoi Shards":
        # 9 deterministic golden-angle cellular shards, each with its own locked gravity orientation
        n_seeds = 9
        idx = torch.arange(n_seeds, device=device, dtype=torch.float32)
        ga = idx * 2.399963229728653
        rad_s = ((idx + 0.5) / n_seeds).sqrt() * 0.44
        sx = (0.5 + torch.cos(ga) * rad_s) * float(width)
        sy = (0.5 + torch.sin(ga) * rad_s) * float(height)
        seed_ang = ((idx * 1.61803398875) % 1.0) * (2.0 * math.pi) - math.pi
        d2 = (cx[:, None] - sx[None, :]).square() + (cy[:, None] - sy[None, :]).square()
        nearest = d2.argmin(dim=1)
        ang = torch.where(upright, ang, seed_ang[nearest])
    elif mode == "Depth-Contour Aligned":
        # Align each cutout along the local 3D depth contour tangent (or luma edge tangent if no depth)
        ghw = 48
        field = None
        depth = (motion_ctx or {}).get("depth")
        if torch.is_tensor(depth):
            d = depth.float().to(device)
            if d.dim() == 2:
                d = d[None, None]
            elif d.dim() == 3:
                d = d[None, :1]
            field = F.interpolate(d, size=(ghw, ghw), mode="area")
        elif input_img is not None:
            sm = F.interpolate(input_img[:1].detach().float().to(device), size=(ghw, ghw), mode="area")
            field = (0.299 * sm[:, 0:1] + 0.587 * sm[:, 1:2] + 0.114 * sm[:, 2:3])
        if field is not None:
            gx = F.pad(field[:, :, :, 1:] - field[:, :, :, :-1], (0, 1, 0, 0), mode="replicate")
            gy = F.pad(field[:, :, 1:, :] - field[:, :, :-1, :], (0, 0, 0, 1), mode="replicate")
            gxy = torch.cat([gx, gy], dim=1)  # (1, 2, ghw, ghw)
            pts = torch.stack(((cx / float(width)) * 2.0 - 1.0, (cy / float(height)) * 2.0 - 1.0), dim=-1).view(1, 1, -1, 2)
            sampled = F.grid_sample(gxy, pts, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0]
            mag = torch.hypot(sampled[0], sampled[1])
            tangent = torch.atan2(sampled[1], sampled[0])
            ang = torch.where(upright | (mag < 1e-4), ang, tangent)

    return ang, s_out


def sample_structured_cutouts(
    count, width, height, cut_size, power, padding, border, device,
    mode="Radial Balanced",
    input_img=None,
    padded=False,
    overview=False,
    native_detail=False,
    temporal_step=None,
    aspect_jitter=0.0,
    radial_blend=0.5,
    spiral_angle=40.0,
    adaptive_focus="Off",
    adaptive_strength=0.4,
    motion_ctx=None,
    motion_track=False,
):
    """Unified structured cutout generator supporting all composition, orientation,
    symmetry, aspect-jitter, and adaptive-focus patterns.

    Returns ``(theta_2x3, size, offx, offy, scale_eff, skip_random_geom)`` where:
      - ``theta_2x3`` is ``(count, 2, 3)`` affine mapping for ``grid_sample`` / ``trilinear_cutouts``
      - ``size, offx, offy`` are pixel-space bounding info for regional guidance & prompt masks
      - ``scale_eff`` is the effective downsample ratio ``(count,)`` for trilinear mip LOD
      - ``skip_random_geom`` tells the caller whether to skip extra random flip/rotation homographies
    """
    short, long = min(width, height), max(width, height)
    px, py = (0, 0) if border == "clamp" else (
        min(round(width * padding), width), min(round(height * padding), height))
    w_dom = (width + 2 * px) if padded else width
    h_dom = (height + 2 * py) if padded else height

    # Motion-tracked & orientation-matched cutouts: follow camera rotation/zoom/pan and respawn
    # exiting cutouts into newly disoccluded/smeared regions.
    if motion_track:
        tr = get_motion_tracker("pytti")
        n_anc = min(count, (long + short - 1) // short)
        cx, cy, size, angle = tr.step(
            count, width, height, cut_size, power, padding, border, device,
            motion_ctx=motion_ctx, input_img=input_img, keep_anchors=n_anc,
        )
        # Small per-step micro-jitter (+/- 1.5% of side) so CLIP doesn't overfit exact pixel grid
        j_px = (torch.rand_like(cx) - 0.5) * (size * 0.03)
        j_py = (torch.rand_like(cy) - 0.5) * (size * 0.03)
        cx_j = (cx + j_px).clamp(0.0, float(width))
        cy_j = (cy + j_py).clamp(0.0, float(height))
        theta = oriented_affine_theta(cx_j, cy_j, size, angle, width, height,
                                      padding=padding, border=border, padded=padded)
        offx = cx_j - size * 0.5
        offy = cy_j - size * 0.5
        scale_eff = size / float(cut_size)
        if overview and count >= 2:
            theta[0] = 0.0
            theta[0, 0, 0] = width / float(w_dom)
            theta[0, 1, 1] = height / float(h_dom)
            size[0] = float(short)
            offx[0] = 0.0
            offy[0] = 0.0
            scale_eff[0] = float(max(width, height)) / float(cut_size)
        return theta, size, offx, offy, scale_eff, True

    scale_mode = "pyramid" if mode == "Multi-Tier Pyramid" else ("foveated" if mode == "Foveated" else "balanced")
    size, offx, offy = balanced_boxes(
        count, width, height, cut_size, power, padding, border, device,
        step_idx=temporal_step,
        native_detail=(native_detail or mode == "Multi-Tier Pyramid"),
        scale_mode=scale_mode,
    )

    n_anchors = min(count, (long + short - 1) // short)
    n_free = max(0, count - n_anchors)

    # 1) Adaptive spatial focus (Disocclusion, Edges, Anti-neglect, Depth-stratified)
    if (adaptive_focus and adaptive_focus != "Off" and adaptive_strength > 0.0
            and n_free > 0 and input_img is not None):
        n_adapt = max(1, min(n_free, round(n_free * float(adaptive_strength))))
        ghw = 48
        imap = _compute_importance_map(input_img, adaptive_focus, motion_ctx=motion_ctx, grid_hw=ghw)
        if imap is not None:
            # Pick indices from the tail of the non-anchor crops so leading anchors stay intact
            idx_start = count - n_adapt
            if adaptive_focus == "Depth-stratified":
                # Split into 3 depth bands (near=detail, mid=medium, far=broad)
                flat_d = imap.reshape(-1)
                q1 = torch.quantile(flat_d, 0.33)
                q2 = torch.quantile(flat_d, 0.67)
                bands = [
                    (flat_d <= q1).float() + 1e-4,
                    ((flat_d > q1) & (flat_d <= q2)).float() + 1e-4,
                    (flat_d > q2).float() + 1e-4,
                ]
                band_scales = [(0.24, 0.45), (0.42, 0.68), (0.62, 0.94)]
                per_b = [n_adapt // 3, n_adapt // 3, n_adapt - 2 * (n_adapt // 3)]
                cur = idx_start
                for b_w, (slo, shi), nb in zip(bands, band_scales, per_b):
                    if nb <= 0:
                        continue
                    picks = torch.multinomial(b_w, nb, replacement=True)
                    gy = (picks // ghw).float() + torch.rand(nb, device=device)
                    gx = (picks % ghw).float() + torch.rand(nb, device=device)
                    cx_a = (gx / ghw) * width
                    cy_a = (gy / ghw) * height
                    s_a = (short * (slo + (shi - slo) * torch.rand(nb, device=device))).floor().clamp(1, short)
                    size[cur:cur + nb] = s_a
                    offx[cur:cur + nb] = (cx_a - s_a / 2).clamp_min(-px).minimum(width - s_a + px)
                    offy[cur:cur + nb] = (cy_a - s_a / 2).clamp_min(-py).minimum(height - s_a + py)
                    cur += nb
            else:
                probs = imap.reshape(-1).clamp_min(1e-5)
                picks = torch.multinomial(probs, n_adapt, replacement=True)
                gy = (picks // ghw).float() + torch.rand(n_adapt, device=device)
                gx = (picks % ghw).float() + torch.rand(n_adapt, device=device)
                cx_a = (gx / ghw) * width
                cy_a = (gy / ghw) * height
                s_a = size[idx_start:count]
                offx[idx_start:count] = (cx_a - s_a / 2).clamp_min(-px).minimum(width - s_a + px)
                offy[idx_start:count] = (cy_a - s_a / 2).clamp_min(-py).minimum(height - s_a + py)

    # 2) Symmetry patterns (Bilateral Mirror / Kaleidoscope 4-Way) on non-anchor centers
    flip_x = torch.ones(count, device=device, dtype=torch.float32)
    flip_y = torch.ones(count, device=device, dtype=torch.float32)
    if mode == "Bilateral Mirror" and n_free >= 2:
        half = n_free // 2
        a0, a1 = n_anchors, n_anchors + half
        b0, b1 = a1, a1 + half
        size[b0:b1] = size[a0:a1]
        offy[b0:b1] = offy[a0:a1]
        offx[b0:b1] = width - (offx[a0:a1] + size[a0:a1])
        flip_x[b0:b1] = -1.0
    elif mode == "Kaleidoscope 4-Way" and n_free >= 4:
        q = n_free // 4
        s_base = size[n_anchors:n_anchors + q]
        x_base = offx[n_anchors:n_anchors + q]
        y_base = offy[n_anchors:n_anchors + q]
        # Q2: horizontal mirror
        i1, i2, i3 = n_anchors + q, n_anchors + 2 * q, n_anchors + 3 * q
        size[i1:i2] = s_base; offx[i1:i2] = width - (x_base + s_base); offy[i1:i2] = y_base; flip_x[i1:i2] = -1.0
        # Q3: vertical mirror
        size[i2:i3] = s_base; offx[i2:i3] = x_base; offy[i2:i3] = height - (y_base + s_base); flip_y[i2:i3] = -1.0
        # Q4: 180-deg mirror
        size[i3:i3 + q] = s_base
        offx[i3:i3 + q] = width - (x_base + s_base)
        offy[i3:i3 + q] = height - (y_base + s_base)
        flip_x[i3:i3 + q] = -1.0; flip_y[i3:i3 + q] = -1.0

    # 3) Orientation & topological transform -> theta (count, 2, 3)
    if mode == "Torus Wrap":
        # Allow cutouts to straddle all 4 borders freely; caller wraps grid modulo [-1, 1]
        cx = torch.rand(count, device=device) * float(width)
        cy = torch.rand(count, device=device) * float(height)
        if n_anchors > 0:
            cx[:n_anchors] = offx[:n_anchors] + size[:n_anchors] * 0.5
            cy[:n_anchors] = offy[:n_anchors] + size[:n_anchors] * 0.5
        offx, offy = cx - size * 0.5, cy - size * 0.5
        dx, dy = cx - width / 2, cy - height / 2
        theta = torch.zeros(count, 2, 3, device=device, dtype=torch.float32)
        theta[:, 0, 0] = (size / w_dom) * flip_x
        theta[:, 1, 1] = (size / h_dom) * flip_y
        theta[:, 0, 2] = 2 * dx / w_dom
        theta[:, 1, 2] = 2 * dy / h_dom
    elif mode in ("Hyperbolic Disk", "Dipole Vortex", "Möbius Twist", "Counter-Rotating Rings",
                  "Voronoi Shards", "Depth-Contour Aligned"):
        cx, cy = offx + size / 2, offy + size / 2
        ang, size = topology_angles_and_scales(
            cx, cy, size, width, height, mode,
            radial_blend=float(radial_blend), spiral_angle=float(spiral_angle),
            motion_ctx=motion_ctx, input_img=input_img, keep_large_upright=True,
        )
        cos, sin = torch.cos(ang), torch.sin(ang)
        room = torch.minimum(torch.minimum(cx, width - cx) + px, torch.minimum(cy, height - cy) + py)
        size = torch.minimum(size, (2 * room / (cos.abs() + sin.abs()).clamp_min(1e-6)).clamp_min(1.0))
        offx, offy = cx - size / 2, cy - size / 2
        dx, dy = cx - width / 2, cy - height / 2
        theta = torch.stack((size * cos / w_dom, -size * sin / w_dom, 2 * dx / w_dom,
                             size * sin / h_dom,  size * cos / h_dom, 2 * dy / h_dom), 1).view(-1, 2, 3)
    elif mode == "Radial Balanced":
        theta, size, offx, offy = radial_transform(
            size, offx, offy, width, height, padding, border, padded=padded, blend=1.0, angle_offset_deg=0.0)
    elif mode == "Soft Radial":
        theta, size, offx, offy = radial_transform(
            size, offx, offy, width, height, padding, border, padded=padded, blend=float(radial_blend), angle_offset_deg=0.0)
    elif mode == "Spiral Swirl":
        theta, size, offx, offy = radial_transform(
            size, offx, offy, width, height, padding, border, padded=padded, blend=1.0, angle_offset_deg=float(spiral_angle))
    elif mode == "Upright Tilt":
        cx, cy = offx + size / 2, offy + size / 2
        dx, dy = cx - width / 2, cy - height / 2
        upright = size >= short
        tilt = (torch.rand(count, device=device) * 2.0 - 1.0) * math.radians(16.0)
        cos = torch.where(upright, torch.ones_like(tilt), torch.cos(tilt))
        sin = torch.where(upright, torch.zeros_like(tilt), torch.sin(tilt))
        room = torch.minimum(torch.minimum(cx, width - cx) + px, torch.minimum(cy, height - cy) + py)
        size = torch.minimum(size, 2 * room / (cos.abs() + sin.abs()).clamp_min(1e-6))
        offx, offy = cx - size / 2, cy - size / 2
        theta = torch.stack((size * cos / w_dom, -size * sin / w_dom, 2 * dx / w_dom,
                             size * sin / h_dom, size * cos / h_dom, 2 * dy / h_dom), 1).view(-1, 2, 3)
    else:
        cx, cy = offx + size / 2, offy + size / 2
        dx, dy = cx - width / 2, cy - height / 2
        theta = torch.zeros(count, 2, 3, device=device, dtype=torch.float32)
        theta[:, 0, 0] = (size / w_dom) * flip_x
        theta[:, 1, 1] = (size / h_dom) * flip_y
        theta[:, 0, 2] = 2 * dx / w_dom
        theta[:, 1, 2] = 2 * dy / h_dom

    # 4) Anisotropic / aspect-ratio jitter (scales X and Y axes inversely to preserve crop area)
    aj = float(max(0.0, min(0.45, aspect_jitter)))
    if aj > 0.0 and n_free > 0:
        log_r = (torch.rand(count, device=device) * 2.0 - 1.0) * math.log(1.0 + aj)
        # Keep leading anchors square
        log_r[:n_anchors] = 0.0
        ax = log_r.exp()
        ay = (-log_r).exp()
        theta[:, 0, 0] = theta[:, 0, 0] * ax
        theta[:, 1, 0] = theta[:, 1, 0] * ax
        theta[:, 0, 1] = theta[:, 0, 1] * ay
        theta[:, 1, 1] = theta[:, 1, 1] * ay

    scale_eff = size / float(cut_size)

    # 5) Full-frame overview anchors (replace first 1-2 anchor cuts with true full-frame views)
    if overview and count >= 2:
        n_ov = 2 if count >= 6 else 1
        # Cut 0: exact full frame (0..W, 0..H)
        theta[0] = 0.0
        theta[0, 0, 0] = width / float(w_dom)
        theta[0, 1, 1] = height / float(h_dom)
        size[0] = float(short)
        offx[0] = 0.0
        offy[0] = 0.0
        scale_eff[0] = float(max(width, height)) / float(cut_size)
        if n_ov >= 2:
            # Cut 1: slightly wider context full frame (respects border/padding)
            ctx_mul = 1.0 + (0.12 * min(1.0, float(padding)) if border != "clamp" else 0.0)
            theta[1] = 0.0
            theta[1, 0, 0] = (width * ctx_mul) / float(w_dom)
            theta[1, 1, 1] = (height * ctx_mul) / float(h_dom)
            size[1] = float(short)
            offx[1] = 0.0
            offy[1] = 0.0
            scale_eff[1] = float(max(width, height) * ctx_mul) / float(cut_size)

    skip_random_geom = mode in ORIENTED_MODES
    return theta, size, offx, offy, scale_eff, skip_random_geom
