"""Structured starting-canvas noise generators for PyTTI Studio.

Generates visually distinct, resolution-independent [1, 3, h, w] sRGB tensors in [0, 1]
for initializing PixelImage at step 0, Reset, and Retry Draft.
"""
import math
import torch
from torch.nn import functional as F

INIT_NOISE_MODES = (
    "Default",
    "Uniform",
    "Pink (1/f)",
    "Brown (1/f²)",
    "Blue (high-freq)",
    "Perlin / fBm",
    "Turbulence",
    "Curl (swirl)",
    "Voronoi",
    "Gaussian",
)


def _fft_shaped(c, h, w, exponent, scale, device, highpass=False):
    raw = torch.randn((1, c, h, w), device=device, dtype=torch.float32)
    spec = torch.fft.rfft2(raw, norm="ortho")
    fy = torch.fft.fftfreq(h, device=device, dtype=torch.float32)[:, None]
    fx = torch.fft.rfftfreq(w, device=device, dtype=torch.float32)[None, :]
    r = torch.sqrt(fx * fx + fy * fy)
    s = max(0.1, float(scale))
    if highpass:
        filt = r / (r + 0.15 / s)
    else:
        f_cut = (0.025 if exponent <= 1.2 else 0.035) / s
        filt = (r + f_cut).pow(-float(exponent))
    filt[0, 0] = 0.0
    return torch.fft.irfft2(spec * filt, s=(h, w), norm="ortho")


def _fbm_pyramid(c, h, w, scale, octaves, device, folded=False):
    s = max(0.1, float(scale))
    n_oct = max(1, min(6, int(octaves)))
    base = max(2, int(round(min(h, w) / (32.0 * s))))
    acc = torch.zeros((1, c, h, w), device=device, dtype=torch.float32)
    amp = 1.0
    for o in range(n_oct):
        gh = max(2, min(h, int(round(base * (h / float(min(h, w))) * (2 ** o)))))
        gw = max(2, min(w, int(round(base * (w / float(min(h, w))) * (2 ** o)))))
        grid = torch.randn((1, c, gh, gw), device=device, dtype=torch.float32)
        up = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)
        if folded:
            up = up.abs()
        acc = acc + up * amp
        amp *= 0.55
    return acc


def _curl_noise(c, h, w, scale, octaves, device):
    psi = _fbm_pyramid(c, h, w, scale=max(0.2, float(scale) * 1.4), octaves=octaves, device=device)
    dy = F.pad(psi[:, :, 1:, :] - psi[:, :, :-1, :], (0, 0, 0, 1))
    dx = F.pad(psi[:, :, :, 1:] - psi[:, :, :, :-1], (0, 1, 0, 0))
    if c == 1:
        return dy - dx
    return torch.cat([dy[:, 0:1], -dx[:, 1:2], 0.7071 * (dy[:, 2:3] - dx[:, 2:3])], dim=1)


def _voronoi_noise(c, h, w, scale, device):
    s = max(0.1, float(scale))
    cell = max(8.0, 48.0 * s)
    k = max(6, min(512, int(round((h * w) / (cell * cell)))))
    # Evaluate on a grid capped at 256px on the long side and upsample smoothly if larger
    eh, ew = h, w
    if max(h, w) > 256:
        r = 256.0 / float(max(h, w))
        eh, ew = max(16, int(round(h * r))), max(16, int(round(w * r)))
    ys = torch.linspace(0.0, 1.0, eh, device=device, dtype=torch.float32)
    xs = torch.linspace(0.0, 1.0, ew, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pts_grid = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)  # [eh*ew, 2]
    chans = []
    for _ in range(c):
        centers = torch.rand((k, 2), device=device, dtype=torch.float32)
        dists = torch.cdist(pts_grid, centers)  # [eh*ew, k]
        top2 = torch.topk(dists, k=2, dim=-1, largest=False).values
        field = (top2[:, 1] - top2[:, 0]).view(1, 1, eh, ew)
        chans.append(field)
    out = torch.cat(chans, dim=1)
    if (eh, ew) != (h, w):
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
    return out


@torch.no_grad()
def generate_starting_noise(
    h,
    w,
    mode="Pink (1/f)",
    scale=1.0,
    contrast=1.0,
    octaves=4,
    color="RGB",
    mix=1.0,
    device="cuda",
):
    """Generate a [1, 3, h, w] sRGB starting-canvas noise tensor in [0, 1]."""
    h, w = max(4, int(h)), max(4, int(w))
    c_mode = str(color or "RGB")
    c = 1 if c_mode == "Grayscale" else 3

    if mode == "Pink (1/f)":
        x = _fft_shaped(c, h, w, exponent=1.0, scale=scale, device=device)
    elif mode == "Brown (1/f²)":
        x = _fft_shaped(c, h, w, exponent=2.0, scale=scale, device=device)
    elif mode == "Blue (high-freq)":
        x = _fft_shaped(c, h, w, exponent=1.0, scale=scale, device=device, highpass=True)
    elif mode == "Perlin / fBm":
        x = _fbm_pyramid(c, h, w, scale=scale, octaves=octaves, device=device, folded=False)
    elif mode == "Turbulence":
        x = _fbm_pyramid(c, h, w, scale=scale, octaves=octaves, device=device, folded=True)
    elif mode == "Curl (swirl)":
        x = _curl_noise(c, h, w, scale=scale, octaves=octaves, device=device)
    elif mode == "Voronoi":
        x = _voronoi_noise(c, h, w, scale=scale, device=device)
    elif mode == "Gaussian":
        x = torch.randn((1, c, h, w), device=device, dtype=torch.float32)
    else:
        # Uniform flat sRGB noise in [-1, 1] scaled by contrast & color mode
        x = torch.rand((1, c, h, w), device=device, dtype=torch.float32) * 2.0 - 1.0
        if c == 1:
            x = x.expand(1, 3, h, w).contiguous()
        elif c_mode == "Palette":
            luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
            x = luma * 0.65 + x * 0.35
        x = 0.5 + x * (0.5 * max(0.05, float(contrast)))
        m = max(0.0, min(1.0, float(mix)))
        if m < 0.999:
            x = 0.5 * (1.0 - m) + x * m
        return x.clamp(0.0, 1.0)

    if c == 1:
        x = x.expand(1, 3, h, w).contiguous()
    elif c_mode == "Palette":
        luma = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        x = luma * 0.65 + x * 0.35

    mean = x.mean(dim=(-2, -1), keepdim=True)
    std = x.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    x = (x - mean) / std
    x = 0.5 + x * (0.22 * max(0.05, float(contrast)))

    m = max(0.0, min(1.0, float(mix)))
    if m < 0.999:
        x = 0.5 * (1.0 - m) + x * m
    return x.clamp(0.0, 1.0)
