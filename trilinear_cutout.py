"""Fused Triton/CUDA trilinear mip-mapped cutout sampler (exact match to Cell 2.15's _make_cutouts_fused + _mip_sample).

Eliminates:
  - the (cutn * cut_size * cut_size * 2) grid tensor (~63 MB at 120x256)
  - running full-batch F.grid_sample + backward across ALL mip levels (including 0-weight levels!)
  - 3-4 full-batch intermediate (cutn, 3, cut_size, cut_size) tensors (~94 MB each)
  - NCHW <-> channels_last layout copies: mip levels stay in channels_last (interleaved RGB) end-to-end!

Backward uses a native CUDA 8x4 warp-coalesced (__match_any_sync) NHWC kernel when available,
with an exact Triton NHWC fallback.
"""
import torch
import triton
import triton.language as tl

from pytti._cuda_ops import get_ops as _get_cuda_ops


@triton.jit
def _pad_coord(c, N, PAD_MODE: tl.constexpr):
    # PAD_MODE: 0 = border, 1 = reflection, 2 = zeros
    if PAD_MODE == 0:
        return tl.minimum(tl.maximum(c, 0), N - 1)
    elif PAD_MODE == 1:
        # Reflection padding matching PyTorch align_corners=False reflection_pad (mirror about -0.5 and N-0.5)
        twoN = 2 * N
        c = c % twoN
        c = tl.where(c < 0, c + twoN, c)
        c = tl.where(c >= N, twoN - 1 - c, c)
        return tl.minimum(tl.maximum(c, 0), N - 1)
    else:
        return c


@triton.jit
def _bilinear_sample_nhwc(img_ptr, H, W, gx, gy, mask, PAD_MODE: tl.constexpr):
    """Bilinear sample (H, W, 3) interleaved RGB at normalized coords gx, gy in [-1, 1] (align_corners=False)."""
    ix = (gx + 1.0) * (0.5 * W) - 0.5
    iy = (gy + 1.0) * (0.5 * H) - 0.5
    x0 = tl.math.floor(ix).to(tl.int32)
    y0 = tl.math.floor(iy).to(tl.int32)
    fx = ix - x0.to(tl.float32)
    fy = iy - y0.to(tl.float32)
    x1 = x0 + 1
    y1 = y0 + 1

    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy

    px0 = _pad_coord(x0, W, PAD_MODE)
    px1 = _pad_coord(x1, W, PAD_MODE)
    py0 = _pad_coord(y0, H, PAD_MODE)
    py1 = _pad_coord(y1, H, PAD_MODE)

    if PAD_MODE == 2:
        m00 = mask & (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H)
        m01 = mask & (x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H)
        m10 = mask & (x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H)
        m11 = mask & (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H)
    else:
        m00 = mask
        m01 = mask
        m10 = mask
        m11 = mask

    o00 = (py0 * W + px0) * 3
    o01 = (py0 * W + px1) * 3
    o10 = (py1 * W + px0) * 3
    o11 = (py1 * W + px1) * 3

    r = (w00 * tl.load(img_ptr + o00 + 0, mask=m00, other=0.0).to(tl.float32)
         + w01 * tl.load(img_ptr + o01 + 0, mask=m01, other=0.0).to(tl.float32)
         + w10 * tl.load(img_ptr + o10 + 0, mask=m10, other=0.0).to(tl.float32)
         + w11 * tl.load(img_ptr + o11 + 0, mask=m11, other=0.0).to(tl.float32))
    g = (w00 * tl.load(img_ptr + o00 + 1, mask=m00, other=0.0).to(tl.float32)
         + w01 * tl.load(img_ptr + o01 + 1, mask=m01, other=0.0).to(tl.float32)
         + w10 * tl.load(img_ptr + o10 + 1, mask=m10, other=0.0).to(tl.float32)
         + w11 * tl.load(img_ptr + o11 + 1, mask=m11, other=0.0).to(tl.float32))
    b = (w00 * tl.load(img_ptr + o00 + 2, mask=m00, other=0.0).to(tl.float32)
         + w01 * tl.load(img_ptr + o01 + 2, mask=m01, other=0.0).to(tl.float32)
         + w10 * tl.load(img_ptr + o10 + 2, mask=m10, other=0.0).to(tl.float32)
         + w11 * tl.load(img_ptr + o11 + 2, mask=m11, other=0.0).to(tl.float32))
    return r, g, b


@triton.jit
def _bilinear_scatter_nhwc(grad_ptr, H, W, gx, gy, gr, gg, gb, mask, PAD_MODE: tl.constexpr):
    """Backward of bilinear sample: atomic-add weighted gradients into (H, W, 3) interleaved grad buffer."""
    ix = (gx + 1.0) * (0.5 * W) - 0.5
    iy = (gy + 1.0) * (0.5 * H) - 0.5
    x0 = tl.math.floor(ix).to(tl.int32)
    y0 = tl.math.floor(iy).to(tl.int32)
    fx = ix - x0.to(tl.float32)
    fy = iy - y0.to(tl.float32)
    x1 = x0 + 1
    y1 = y0 + 1

    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy

    px0 = _pad_coord(x0, W, PAD_MODE)
    px1 = _pad_coord(x1, W, PAD_MODE)
    py0 = _pad_coord(y0, H, PAD_MODE)
    py1 = _pad_coord(y1, H, PAD_MODE)

    if PAD_MODE == 2:
        m00 = mask & (x0 >= 0) & (x0 < W) & (y0 >= 0) & (y0 < H)
        m01 = mask & (x1 >= 0) & (x1 < W) & (y0 >= 0) & (y0 < H)
        m10 = mask & (x0 >= 0) & (x0 < W) & (y1 >= 0) & (y1 < H)
        m11 = mask & (x1 >= 0) & (x1 < W) & (y1 >= 0) & (y1 < H)
    else:
        m00 = mask
        m01 = mask
        m10 = mask
        m11 = mask

    o00 = (py0 * W + px0) * 3
    o01 = (py0 * W + px1) * 3
    o10 = (py1 * W + px0) * 3
    o11 = (py1 * W + px1) * 3

    tl.atomic_add(grad_ptr + o00 + 0, gr * w00, mask=m00)
    tl.atomic_add(grad_ptr + o00 + 1, gg * w00, mask=m00)
    tl.atomic_add(grad_ptr + o00 + 2, gb * w00, mask=m00)

    tl.atomic_add(grad_ptr + o01 + 0, gr * w01, mask=m01)
    tl.atomic_add(grad_ptr + o01 + 1, gg * w01, mask=m01)
    tl.atomic_add(grad_ptr + o01 + 2, gb * w01, mask=m01)

    tl.atomic_add(grad_ptr + o10 + 0, gr * w10, mask=m10)
    tl.atomic_add(grad_ptr + o10 + 1, gg * w10, mask=m10)
    tl.atomic_add(grad_ptr + o10 + 2, gb * w10, mask=m10)

    tl.atomic_add(grad_ptr + o11 + 0, gr * w11, mask=m11)
    tl.atomic_add(grad_ptr + o11 + 1, gg * w11, mask=m11)
    tl.atomic_add(grad_ptr + o11 + 2, gb * w11, mask=m11)


@triton.jit
def _mip_fwd_kernel(
    T_ptr, lod_ptr, out_ptr,
    m0, h0, w0,
    m1, h1, w1,
    m2, h2, w2,
    m3, h3, w3,
    m4, h4, w4,
    cut_size, n_levels,
    PAD_MODE: tl.constexpr, B: tl.constexpr,
):
    """grid = (cutn, cdiv(cut_size * cut_size, B)). Reads & writes NHWC (channels_last) directly!"""
    n_idx = tl.program_id(0)
    p_idx = tl.program_id(1) * B + tl.arange(0, B)
    CS2 = cut_size * cut_size
    mask = p_idx < CS2

    py = p_idx // cut_size
    px = p_idx - py * cut_size
    inv_cs = 2.0 / cut_size
    lx = (px.to(tl.float32) + 0.5) * inv_cs - 1.0
    ly = (py.to(tl.float32) + 0.5) * inv_cs - 1.0

    tb = n_idx * 9
    t00 = tl.load(T_ptr + tb + 0)
    t01 = tl.load(T_ptr + tb + 1)
    t02 = tl.load(T_ptr + tb + 2)
    t10 = tl.load(T_ptr + tb + 3)
    t11 = tl.load(T_ptr + tb + 4)
    t12 = tl.load(T_ptr + tb + 5)
    t20 = tl.load(T_ptr + tb + 6)
    t21 = tl.load(T_ptr + tb + 7)
    t22 = tl.load(T_ptr + tb + 8)

    pw = tl.maximum(t20 * lx + t21 * ly + t22, 1e-6)
    gx = (t00 * lx + t01 * ly + t02) / pw
    gy = (t10 * lx + t11 * ly + t12) / pw

    lod = tl.load(lod_ptr + n_idx)
    lo = tl.math.floor(lod).to(tl.int32)
    frac = lod - lo.to(tl.float32)
    hi = tl.minimum(lo + 1, n_levels - 1)
    w_lo = 1.0 - frac

    r = tl.zeros((B,), dtype=tl.float32)
    g = tl.zeros((B,), dtype=tl.float32)
    b = tl.zeros((B,), dtype=tl.float32)

    if lo == 0:
        rl, gl, bl = _bilinear_sample_nhwc(m0, h0, w0, gx, gy, mask, PAD_MODE)
        r += w_lo * rl; g += w_lo * gl; b += w_lo * bl
    elif lo == 1:
        rl, gl, bl = _bilinear_sample_nhwc(m1, h1, w1, gx, gy, mask, PAD_MODE)
        r += w_lo * rl; g += w_lo * gl; b += w_lo * bl
    elif lo == 2:
        rl, gl, bl = _bilinear_sample_nhwc(m2, h2, w2, gx, gy, mask, PAD_MODE)
        r += w_lo * rl; g += w_lo * gl; b += w_lo * bl
    elif lo == 3:
        rl, gl, bl = _bilinear_sample_nhwc(m3, h3, w3, gx, gy, mask, PAD_MODE)
        r += w_lo * rl; g += w_lo * gl; b += w_lo * bl
    else:
        rl, gl, bl = _bilinear_sample_nhwc(m4, h4, w4, gx, gy, mask, PAD_MODE)
        r += w_lo * rl; g += w_lo * gl; b += w_lo * bl

    if frac > 0.0:
        if hi == 0:
            rh, gh, bh = _bilinear_sample_nhwc(m0, h0, w0, gx, gy, mask, PAD_MODE)
            r += frac * rh; g += frac * gh; b += frac * bh
        elif hi == 1:
            rh, gh, bh = _bilinear_sample_nhwc(m1, h1, w1, gx, gy, mask, PAD_MODE)
            r += frac * rh; g += frac * gh; b += frac * bh
        elif hi == 2:
            rh, gh, bh = _bilinear_sample_nhwc(m2, h2, w2, gx, gy, mask, PAD_MODE)
            r += frac * rh; g += frac * gh; b += frac * bh
        elif hi == 3:
            rh, gh, bh = _bilinear_sample_nhwc(m3, h3, w3, gx, gy, mask, PAD_MODE)
            r += frac * rh; g += frac * gh; b += frac * bh
        else:
            rh, gh, bh = _bilinear_sample_nhwc(m4, h4, w4, gx, gy, mask, PAD_MODE)
            r += frac * rh; g += frac * gh; b += frac * bh

    ob = (n_idx * CS2 + p_idx) * 3
    tl.store(out_ptr + ob + 0, r, mask=mask)
    tl.store(out_ptr + ob + 1, g, mask=mask)
    tl.store(out_ptr + ob + 2, b, mask=mask)


@triton.jit
def _mip_bwd_kernel(
    T_ptr, lod_ptr, go_ptr,
    g0, h0, w0,
    g1, h1, w1,
    g2, h2, w2,
    g3, h3, w3,
    g4, h4, w4,
    cut_size, n_levels,
    PAD_MODE: tl.constexpr, B: tl.constexpr,
):
    n_idx = tl.program_id(0)
    p_idx = tl.program_id(1) * B + tl.arange(0, B)
    CS2 = cut_size * cut_size
    mask = p_idx < CS2

    py = p_idx // cut_size
    px = p_idx - py * cut_size
    inv_cs = 2.0 / cut_size
    lx = (px.to(tl.float32) + 0.5) * inv_cs - 1.0
    ly = (py.to(tl.float32) + 0.5) * inv_cs - 1.0

    tb = n_idx * 9
    t00 = tl.load(T_ptr + tb + 0)
    t01 = tl.load(T_ptr + tb + 1)
    t02 = tl.load(T_ptr + tb + 2)
    t10 = tl.load(T_ptr + tb + 3)
    t11 = tl.load(T_ptr + tb + 4)
    t12 = tl.load(T_ptr + tb + 5)
    t20 = tl.load(T_ptr + tb + 6)
    t21 = tl.load(T_ptr + tb + 7)
    t22 = tl.load(T_ptr + tb + 8)

    pw = tl.maximum(t20 * lx + t21 * ly + t22, 1e-6)
    gx = (t00 * lx + t01 * ly + t02) / pw
    gy = (t10 * lx + t11 * ly + t12) / pw

    ob = (n_idx * CS2 + p_idx) * 3
    gr = tl.load(go_ptr + ob + 0, mask=mask, other=0.0).to(tl.float32)
    gg = tl.load(go_ptr + ob + 1, mask=mask, other=0.0).to(tl.float32)
    gb = tl.load(go_ptr + ob + 2, mask=mask, other=0.0).to(tl.float32)

    lod = tl.load(lod_ptr + n_idx)
    lo = tl.math.floor(lod).to(tl.int32)
    frac = lod - lo.to(tl.float32)
    hi = tl.minimum(lo + 1, n_levels - 1)
    w_lo = 1.0 - frac

    if lo == 0:
        _bilinear_scatter_nhwc(g0, h0, w0, gx, gy, gr * w_lo, gg * w_lo, gb * w_lo, mask, PAD_MODE)
    elif lo == 1:
        _bilinear_scatter_nhwc(g1, h1, w1, gx, gy, gr * w_lo, gg * w_lo, gb * w_lo, mask, PAD_MODE)
    elif lo == 2:
        _bilinear_scatter_nhwc(g2, h2, w2, gx, gy, gr * w_lo, gg * w_lo, gb * w_lo, mask, PAD_MODE)
    elif lo == 3:
        _bilinear_scatter_nhwc(g3, h3, w3, gx, gy, gr * w_lo, gg * w_lo, gb * w_lo, mask, PAD_MODE)
    else:
        _bilinear_scatter_nhwc(g4, h4, w4, gx, gy, gr * w_lo, gg * w_lo, gb * w_lo, mask, PAD_MODE)

    if frac > 0.0:
        if hi == 0:
            _bilinear_scatter_nhwc(g0, h0, w0, gx, gy, gr * frac, gg * frac, gb * frac, mask, PAD_MODE)
        elif hi == 1:
            _bilinear_scatter_nhwc(g1, h1, w1, gx, gy, gr * frac, gg * frac, gb * frac, mask, PAD_MODE)
        elif hi == 2:
            _bilinear_scatter_nhwc(g2, h2, w2, gx, gy, gr * frac, gg * frac, gb * frac, mask, PAD_MODE)
        elif hi == 3:
            _bilinear_scatter_nhwc(g3, h3, w3, gx, gy, gr * frac, gg * frac, gb * frac, mask, PAD_MODE)
        else:
            _bilinear_scatter_nhwc(g4, h4, w4, gx, gy, gr * frac, gg * frac, gb * frac, mask, PAD_MODE)


class _TrilinearMipSample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, T, lod, cut_size, pad_mode_int, *mips):
        n_levels = len(mips)
        cutn = T.shape[0]
        # Each mip is channels_last (1, 3, H, W) -> permute(0, 2, 3, 1) is contiguous (1, H, W, 3)
        ms_nhwc = [m.permute(0, 2, 3, 1).contiguous() for m in mips]
        ms = ms_nhwc + [ms_nhwc[-1]] * (5 - n_levels)
        Tc = T.contiguous().float()
        lc = lod.contiguous().float()
        out_nhwc = torch.empty((cutn, cut_size, cut_size, 3), device=T.device, dtype=mips[0].dtype)
        grid = (cutn, triton.cdiv(cut_size * cut_size, 256))
        _mip_fwd_kernel[grid](
            Tc, lc, out_nhwc,
            ms[0], ms[0].shape[1], ms[0].shape[2],
            ms[1], ms[1].shape[1], ms[1].shape[2],
            ms[2], ms[2].shape[1], ms[2].shape[2],
            ms[3], ms[3].shape[1], ms[3].shape[2],
            ms[4], ms[4].shape[1], ms[4].shape[2],
            cut_size, n_levels,
            PAD_MODE=pad_mode_int, B=256,
        )
        ctx.save_for_backward(Tc, lc)
        ctx.hw = [(m.shape[-2], m.shape[-1]) for m in mips]
        ctx.cut_size = cut_size
        ctx.pad_mode_int = pad_mode_int
        ctx.in_dtype = mips[0].dtype
        return out_nhwc.permute(0, 3, 1, 2)

    @staticmethod
    def backward(ctx, grad_out):
        Tc, lc = ctx.saved_tensors
        hws = ctx.hw
        n_levels = len(hws)
        cut_size = ctx.cut_size
        cutn = Tc.shape[0]
        go_nhwc = grad_out.permute(0, 2, 3, 1)
        if not go_nhwc.is_contiguous():
            go_nhwc = go_nhwc.contiguous()
        grads_nhwc = [torch.zeros((h, w, 3), device=Tc.device, dtype=torch.float32) for h, w in hws]
        ops = _get_cuda_ops()
        if ops is not None and go_nhwc.dtype in (torch.float16, torch.bfloat16, torch.float32):
            ops.mip_bwd_8x4(Tc, lc, go_nhwc, grads_nhwc, cut_size, ctx.pad_mode_int)
        else:
            gs = grads_nhwc + [grads_nhwc[-1]] * (5 - n_levels)
            grid = (cutn, triton.cdiv(cut_size * cut_size, 256))
            _mip_bwd_kernel[grid](
                Tc, lc, go_nhwc,
                gs[0], gs[0].shape[0], gs[0].shape[1],
                gs[1], gs[1].shape[0], gs[1].shape[1],
                gs[2], gs[2].shape[0], gs[2].shape[1],
                gs[3], gs[3].shape[0], gs[3].shape[1],
                gs[4], gs[4].shape[0], gs[4].shape[1],
                cut_size, n_levels,
                PAD_MODE=ctx.pad_mode_int, B=256,
            )
        # Convert dtype in NHWC then zero-copy permute to channels_last (1, 3, H, W) matching mips!
        return (None, None, None, None) + tuple(
            (g.to(ctx.in_dtype) if ctx.in_dtype != torch.float32 else g).permute(2, 0, 1).unsqueeze(0)
            for g in grads_nhwc
        )


def trilinear_cutouts(input_img, T, scale, n_levels, cut_size, pad_mode="border", mip_bias=-0.5):
    """Exact fused replacement for Cell 2.15's _make_cutouts_fused grid + _mip_sample."""
    n_levels = min(5, max(1, int(n_levels)))
    lod = (torch.log2(scale.clamp(min=1.0)) + mip_bias).clamp(0.0, float(n_levels - 1))
    mips = [input_img.contiguous(memory_format=torch.channels_last)]
    cur = mips[0]
    for _ in range(1, n_levels):
        cur = torch.nn.functional.avg_pool2d(cur, 2, ceil_mode=True).contiguous(memory_format=torch.channels_last)
        mips.append(cur)
    pad_int = {"border": 0, "reflection": 1, "zeros": 2}.get(pad_mode, 0)
    return _TrilinearMipSample.apply(T, lod, int(cut_size), pad_int, *mips)
