"""Fused CUDA / Triton kernels for the heaviest non-CLIP parts of a Limited Palette training step.

Provides:
  - fast_decode(pallet, value, tensor) -> (1, 3, H, W)
      Fuses break_tensor + argmax + pallet_lookup + _cont_blend + replace_grad(disc, 0.5*cont + 0.5*disc)
      into ONE forward pass (skipping the discarded _cont_blend forward completely!) and ONE coalesced
      32x33 SMEM-tiled CUDA backward pass (or persistent Triton fallback).
  - pallet_norm_loss(tensor) -> scalar
      1-pass shifted IEEE FP32 CUDA softmax + covariance + register-tiled backward (or persistent
      Triton _dot3 fallback; NaN-safe at zero variance).
  - cont_blend(pallet, floors, ceils, fracs, tensor) -> (H, W, 3)  (kept for compatibility)

All compute the exact same math as the PyTorch reference (differing only by float summation order).
"""
import torch
import triton
import triton.language as tl

from pytti._cuda_ops import get_ops as _get_cuda_ops

BLOCK = 128
PERSISTENT_CTAS = 256


def _p2(x, lo=16):
    n = lo
    while n < x:
        n *= 2
    return n


def supported(tensor, pallet=None):
    if not (tensor.is_cuda and tensor.dtype == torch.float32):
        return False
    n = tensor.shape[0]
    if n > 64:
        return False
    if n > 32 and _get_cuda_ops() is None:
        return False
    if pallet is not None and (pallet.dtype != torch.float32 or pallet.shape[0] > 64 or pallet.shape[-1] != 3):
        return False
    return True


@triton.jit
def _split_tf32(x):
    """x = hi + lo with hi exactly representable in TF32 (low 13 mantissa bits cleared)."""
    hi = (x.to(tl.int32, bitcast=True) & -8192).to(tl.float32, bitcast=True)
    return hi, x - hi


@triton.jit
def _dot3(a, b):
    """fp32-accurate a @ b from three TF32 tensor-core products (error ~2^-22 vs ~2^-11 for one)."""
    ah, al = _split_tf32(a)
    bh, bl = _split_tf32(b)
    return tl.dot(ah, bh, allow_tf32=True) + (tl.dot(ah, bl, allow_tf32=True) + tl.dot(al, bh, allow_tf32=True))


# =====================================================================================================
# Fused discrete forward + persistent 0.5*cont + 0.5*disc backward (replaces break_tensor + argmax +
# pallet_lookup + _cont_blend + permute + replace_grad in PixelImage.decode_tensor).
# =====================================================================================================
@triton.jit
def _decode_fwd_kernel(t_ptr, pal_ptr, val_ptr, out_ptr, idx_ptr, HW, L, n,
                       NP: tl.constexpr, BLOCK: tl.constexpr, STORE_IDX: tl.constexpr):
    pid = tl.program_id(0)
    pix = pid * BLOCK + tl.arange(0, BLOCK)
    pm = pix < HW
    p = tl.arange(0, NP)
    cm = p < n
    m2 = cm[:, None] & pm[None, :]

    t = tl.load(t_ptr + p[:, None] * HW + pix[None, :], mask=m2, other=-float("inf"))
    t = tl.where(pm[None, :], t, -float("inf"))
    mx = tl.max(t, 0)
    idx = tl.min(tl.where(m2 & (t == mx[None, :]), p[:, None], NP), 0)
    idx = tl.where(pm, idx, 0)

    v = tl.load(val_ptr + pix, mask=pm, other=0.0)
    vc = tl.minimum(tl.maximum(v, 0.0), 1.0) * (L - 1)
    rd = tl.math.rint(vc).to(tl.int32)
    rd = tl.minimum(tl.maximum(rd, 0), L - 1)

    flat = rd * n + idx
    if STORE_IDX:
        tl.store(idx_ptr + pix, flat, mask=pm)
    base = flat * 3
    for c in tl.static_range(3):
        col = tl.load(pal_ptr + base + c, mask=pm, other=0.0)
        tl.store(out_ptr + c * HW + pix, col, mask=pm)


@triton.jit
def _decode_bwd_persistent(t_ptr, pal_ptr, val_ptr, g_ptr, gt_ptr, gv_ptr, gpal_ptr,
                           HW, L, n, n_tiles,
                           NP: tl.constexpr, LP: tl.constexpr, BLOCK: tl.constexpr, N_CTA: tl.constexpr):
    cta = tl.program_id(0)
    p = tl.arange(0, NP)
    cm = p < n
    lv = tl.arange(0, LP)

    acc0 = tl.zeros([NP, LP], dtype=tl.float32)
    acc1 = tl.zeros([NP, LP], dtype=tl.float32)
    acc2 = tl.zeros([NP, LP], dtype=tl.float32)

    tile = cta
    while tile < n_tiles:
        pix = tile * BLOCK + tl.arange(0, BLOCK)
        pm = pix < HW
        m2 = cm[:, None] & pm[None, :]

        t = tl.load(t_ptr + p[:, None] * HW + pix[None, :], mask=m2, other=-float("inf"))
        t = tl.where(pm[None, :], t, 0.0)
        t = tl.where(cm[:, None], t, -float("inf"))
        mx = tl.max(t, 0)
        e = tl.exp(t - mx[None, :])
        w = e / tl.sum(e, 0)[None, :]
        w = tl.where(m2, w, 0.0)

        v = tl.load(val_ptr + pix, mask=pm, other=0.0)
        in_range = pm & (v >= 0.0) & (v <= 1.0)
        vc = tl.minimum(tl.maximum(v, 0.0), 1.0) * (L - 1)
        fl_f = tl.math.floor(vc)
        cl_f = tl.math.ceil(vc)
        fl = tl.minimum(tl.maximum(fl_f.to(tl.int32), 0), L - 1)
        cl = tl.minimum(tl.maximum(cl_f.to(tl.int32), 0), L - 1)
        f = vc - fl_f

        base_fl = (fl[None, :] * n + p[:, None]) * 3
        base_cl = (cl[None, :] * n + p[:, None]) * 3

        coef_c = (tl.where(fl[:, None] == lv[None, :], 1.0 - f[:, None], 0.0)
                  + tl.where(cl[:, None] == lv[None, :], f[:, None], 0.0))
        coef_c = tl.where(pm[:, None], coef_c, 0.0)
        ch, cl_ = _split_tf32(coef_c)

        dw = tl.zeros([NP, BLOCK], dtype=tl.float32)
        gf = tl.zeros([BLOCK], dtype=tl.float32)

        g0 = tl.load(g_ptr + 0 * HW + pix, mask=pm, other=0.0) * 0.5
        a0 = tl.load(pal_ptr + base_fl + 0, mask=m2, other=0.0)
        b0 = tl.load(pal_ptr + base_cl + 0, mask=m2, other=0.0)
        dw += (a0 * (1.0 - f[None, :]) + b0 * f[None, :]) * g0[None, :]
        gf += tl.sum(w * (b0 - a0), 0) * g0
        w0h, w0l = _split_tf32(w * g0[None, :])
        acc0 += tl.dot(w0h, ch, allow_tf32=True) + (tl.dot(w0h, cl_, allow_tf32=True) + tl.dot(w0l, ch, allow_tf32=True))

        g1 = tl.load(g_ptr + 1 * HW + pix, mask=pm, other=0.0) * 0.5
        a1 = tl.load(pal_ptr + base_fl + 1, mask=m2, other=0.0)
        b1 = tl.load(pal_ptr + base_cl + 1, mask=m2, other=0.0)
        dw += (a1 * (1.0 - f[None, :]) + b1 * f[None, :]) * g1[None, :]
        gf += tl.sum(w * (b1 - a1), 0) * g1
        w1h, w1l = _split_tf32(w * g1[None, :])
        acc1 += tl.dot(w1h, ch, allow_tf32=True) + (tl.dot(w1h, cl_, allow_tf32=True) + tl.dot(w1l, ch, allow_tf32=True))

        g2 = tl.load(g_ptr + 2 * HW + pix, mask=pm, other=0.0) * 0.5
        a2 = tl.load(pal_ptr + base_fl + 2, mask=m2, other=0.0)
        b2 = tl.load(pal_ptr + base_cl + 2, mask=m2, other=0.0)
        dw += (a2 * (1.0 - f[None, :]) + b2 * f[None, :]) * g2[None, :]
        gf += tl.sum(w * (b2 - a2), 0) * g2
        w2h, w2l = _split_tf32(w * g2[None, :])
        acc2 += tl.dot(w2h, ch, allow_tf32=True) + (tl.dot(w2h, cl_, allow_tf32=True) + tl.dot(w2l, ch, allow_tf32=True))

        gt = w * (dw - tl.sum(w * dw, 0)[None, :])
        tl.store(gt_ptr + p[:, None] * HW + pix[None, :], gt, mask=m2)
        gv = tl.where(in_range, gf * (L - 1), 0.0)
        tl.store(gv_ptr + pix, gv, mask=pm)

        tile += N_CTA

    base_out = cta * 3 * NP * LP
    off = p[:, None] * LP + lv[None, :]
    tl.store(gpal_ptr + base_out + 0 * NP * LP + off, acc0)
    tl.store(gpal_ptr + base_out + 1 * NP * LP + off, acc1)
    tl.store(gpal_ptr + base_out + 2 * NP * LP + off, acc2)


class _FastDecode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pallet, value, tensor):
        L, n, _ = pallet.shape
        H, W = value.shape
        HW = H * W
        pal = pallet.contiguous()
        val = value.contiguous().view(-1)
        t = tensor.contiguous()
        out = torch.empty(1, 3, H, W, device=t.device, dtype=torch.float32)
        ops = _get_cuda_ops()
        stride = 33 if n <= 32 else 65
        smem_bytes = (L * n * 3 + 32 * stride) * 4
        use_cuda = (ops is not None) and (smem_bytes <= ops.max_decode_smem(t.get_device()))
        NP = _p2(n)
        blk = 64 if NP > 32 else BLOCK
        if use_cuda:
            # CUDA backward fuses discrete argmax+rd in registers -> skip 16.6 MB flat_idx write!
            _decode_fwd_kernel[(triton.cdiv(HW, blk),)](
                t, pal, val, out, out, HW, L, n, NP=NP, BLOCK=blk, STORE_IDX=False,
            )
            ctx.save_for_backward(pal, val, t)
        else:
            flat_idx = torch.empty(HW, device=t.device, dtype=torch.int64)
            _decode_fwd_kernel[(triton.cdiv(HW, blk),)](
                t, pal, val, out, flat_idx, HW, L, n, NP=NP, BLOCK=blk, STORE_IDX=True,
            )
            ctx.save_for_backward(pal, val, t, flat_idx)
        ctx.dims = (L, n, H, W, use_cuda)
        return out

    @staticmethod
    def backward(ctx, gout):
        L, n, H, W, use_cuda = ctx.dims
        g = gout.contiguous()
        if use_cuda:
            pal, val, t = ctx.saved_tensors
            ops = _get_cuda_ops()
            gp, gv, gt = ops.decode_bwd_fast(t, pal, val, g)
            return gp, gv.view(H, W), gt
        pal, val, t, flat_idx = ctx.saved_tensors
        HW = H * W
        NP, LP = _p2(n), _p2(L)
        n_tiles = triton.cdiv(HW, BLOCK)
        n_cta = min(PERSISTENT_CTAS, n_tiles)
        gt = torch.empty_like(t)
        gv = torch.empty(HW, device=t.device, dtype=torch.float32)
        gpal = torch.empty(n_cta, 3, NP, LP, device=t.device, dtype=torch.float32)
        _decode_bwd_persistent[(n_cta,)](
            t, pal, val, g, gt, gv, gpal, HW, L, n, n_tiles,
            NP=NP, LP=LP, BLOCK=BLOCK, N_CTA=n_cta, num_warps=8,
        )
        gp = gpal.sum(0)[:, :n, :L].permute(2, 1, 0).contiguous()  # (L, n, 3)
        # Add discrete branch 0.5*gout into gp via fast index_add_ (zero intermediate copy!)
        gp.view(L * n, 3).index_add_(0, flat_idx, g[0].view(3, HW).T, alpha=0.5)
        return gp, gv.view(H, W), gt


def fast_decode(pallet, value, tensor):
    return _FastDecode.apply(pallet, value, tensor)


# =====================================================================================================
# Legacy cont_blend (kept for compatibility, also upgraded to persistent backward)
# =====================================================================================================
@triton.jit
def _blend_fwd(t_ptr, pal_ptr, fl_ptr, cl_ptr, f_ptr, out_ptr, HW, n,
               NP: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    pix = pid * BLOCK + tl.arange(0, BLOCK)
    pm = pix < HW
    p = tl.arange(0, NP)
    cm = p < n
    m2 = cm[:, None] & pm[None, :]
    t = tl.load(t_ptr + p[:, None] * HW + pix[None, :], mask=m2, other=-float("inf"))
    t = tl.where(pm[None, :], t, 0.0)
    t = tl.where(cm[:, None], t, -float("inf"))
    mx = tl.max(t, 0)
    e = tl.exp(t - mx[None, :])
    w = e / tl.sum(e, 0)[None, :]
    fl = tl.load(fl_ptr + pix, mask=pm, other=0)
    cl = tl.load(cl_ptr + pix, mask=pm, other=0)
    f = tl.load(f_ptr + pix, mask=pm, other=0.0)
    base_fl = (fl[None, :] * n + p[:, None]) * 3
    base_cl = (cl[None, :] * n + p[:, None]) * 3
    for c in tl.static_range(3):
        a = tl.load(pal_ptr + base_fl + c, mask=m2, other=0.0)
        b = tl.load(pal_ptr + base_cl + c, mask=m2, other=0.0)
        v = tl.sum((a * (1 - f[None, :]) + b * f[None, :]) * w, 0)
        tl.store(out_ptr + pix * 3 + c, v, mask=pm)


@triton.jit
def _blend_bwd(t_ptr, pal_ptr, fl_ptr, cl_ptr, f_ptr, g_ptr, gt_ptr, gf_ptr, gpal_ptr, HW, n, n_tiles,
               NP: tl.constexpr, LP: tl.constexpr, BLOCK: tl.constexpr, N_CTA: tl.constexpr):
    cta = tl.program_id(0)
    p = tl.arange(0, NP)
    cm = p < n
    lv = tl.arange(0, LP)
    acc0 = tl.zeros([NP, LP], dtype=tl.float32)
    acc1 = tl.zeros([NP, LP], dtype=tl.float32)
    acc2 = tl.zeros([NP, LP], dtype=tl.float32)
    tile = cta
    while tile < n_tiles:
        pix = tile * BLOCK + tl.arange(0, BLOCK)
        pm = pix < HW
        m2 = cm[:, None] & pm[None, :]
        t = tl.load(t_ptr + p[:, None] * HW + pix[None, :], mask=m2, other=-float("inf"))
        t = tl.where(pm[None, :], t, 0.0)
        t = tl.where(cm[:, None], t, -float("inf"))
        mx = tl.max(t, 0)
        e = tl.exp(t - mx[None, :])
        w = e / tl.sum(e, 0)[None, :]
        w = tl.where(m2, w, 0.0)
        fl = tl.load(fl_ptr + pix, mask=pm, other=0)
        cl = tl.load(cl_ptr + pix, mask=pm, other=0)
        f = tl.load(f_ptr + pix, mask=pm, other=0.0)
        base_fl = (fl[None, :] * n + p[:, None]) * 3
        base_cl = (cl[None, :] * n + p[:, None]) * 3
        coef = tl.where(fl[:, None] == lv[None, :], 1 - f[:, None], 0.0) + tl.where(cl[:, None] == lv[None, :], f[:, None], 0.0)
        coef = tl.where(pm[:, None], coef, 0.0)
        dw = tl.zeros([NP, BLOCK], dtype=tl.float32)
        gf = tl.zeros([BLOCK], dtype=tl.float32)

        a = tl.load(pal_ptr + base_fl + 0, mask=m2, other=0.0)
        b = tl.load(pal_ptr + base_cl + 0, mask=m2, other=0.0)
        g = tl.load(g_ptr + pix * 3 + 0, mask=pm, other=0.0)
        dw += (a * (1 - f[None, :]) + b * f[None, :]) * g[None, :]
        gf += tl.sum(w * (b - a), 0) * g
        acc0 += _dot3(w * g[None, :], coef)

        a = tl.load(pal_ptr + base_fl + 1, mask=m2, other=0.0)
        b = tl.load(pal_ptr + base_cl + 1, mask=m2, other=0.0)
        g = tl.load(g_ptr + pix * 3 + 1, mask=pm, other=0.0)
        dw += (a * (1 - f[None, :]) + b * f[None, :]) * g[None, :]
        gf += tl.sum(w * (b - a), 0) * g
        acc1 += _dot3(w * g[None, :], coef)

        a = tl.load(pal_ptr + base_fl + 2, mask=m2, other=0.0)
        b = tl.load(pal_ptr + base_cl + 2, mask=m2, other=0.0)
        g = tl.load(g_ptr + pix * 3 + 2, mask=pm, other=0.0)
        dw += (a * (1 - f[None, :]) + b * f[None, :]) * g[None, :]
        gf += tl.sum(w * (b - a), 0) * g
        acc2 += _dot3(w * g[None, :], coef)

        gt = w * (dw - tl.sum(w * dw, 0)[None, :])
        tl.store(gt_ptr + p[:, None] * HW + pix[None, :], gt, mask=m2)
        tl.store(gf_ptr + pix, gf, mask=pm)
        tile += N_CTA
    base_out = cta * 3 * NP * LP
    off = p[:, None] * LP + lv[None, :]
    tl.store(gpal_ptr + base_out + 0 * NP * LP + off, acc0)
    tl.store(gpal_ptr + base_out + 1 * NP * LP + off, acc1)
    tl.store(gpal_ptr + base_out + 2 * NP * LP + off, acc2)


class _ContBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pallet, floors, ceils, fracs, tensor):
        L, n, _ = pallet.shape
        H, W = fracs.shape
        HW = H * W
        pal = pallet.contiguous()
        t = tensor.contiguous()
        fl = floors.contiguous().view(-1)
        cl = ceils.contiguous().view(-1)
        f = fracs.contiguous().view(-1)
        out = torch.empty(H, W, 3, device=t.device, dtype=torch.float32)
        NP = _p2(n)
        _blend_fwd[(triton.cdiv(HW, BLOCK),)](t, pal, fl, cl, f, out, HW, n, NP=NP, BLOCK=BLOCK)
        ctx.save_for_backward(pal, fl, cl, f, t)
        ctx.dims = (L, n, H, W)
        return out

    @staticmethod
    def backward(ctx, gout):
        pal, fl, cl, f, t = ctx.saved_tensors
        L, n, H, W = ctx.dims
        HW = H * W
        NP, LP = _p2(n), _p2(L)
        n_tiles = triton.cdiv(HW, BLOCK)
        n_cta = min(PERSISTENT_CTAS, n_tiles)
        g = gout.contiguous()
        gt = torch.empty_like(t)
        gf = torch.empty(HW, device=t.device, dtype=torch.float32)
        gpal = torch.empty(n_cta, 3, NP, LP, device=t.device, dtype=torch.float32)
        _blend_bwd[(n_cta,)](t, pal, fl, cl, f, g, gt, gf, gpal, HW, n, n_tiles,
                             NP=NP, LP=LP, BLOCK=BLOCK, N_CTA=n_cta)
        gp = gpal.sum(0)[:, :n, :L].permute(2, 1, 0).contiguous()
        return gp, None, None, gf.view(H, W), gt


def cont_blend(pallet, floors, ceils, fracs, tensor):
    return _ContBlend.apply(pallet, floors, ceils, fracs, tensor)


# =====================================================================================================
# Persistent palette normalization loss (exact FP32 via _dot3 on tensor cores, 512 KB scratch vs 66 MB)
# =====================================================================================================
@triton.jit
def _softmax_tile(t_ptr, pix, HW, n, NP: tl.constexpr):
    pm = pix < HW
    p = tl.arange(0, NP)
    cm = p < n
    m2 = cm[:, None] & pm[None, :]
    t = tl.load(t_ptr + p[:, None] * HW + pix[None, :], mask=m2, other=-float("inf"))
    t = tl.where(pm[None, :], t, 0.0)
    t = tl.where(cm[:, None], t, -float("inf"))
    mx = tl.max(t, 0)
    e = tl.exp(t - mx[None, :])
    x = e / tl.sum(e, 0)[None, :]
    return tl.where(m2, x, 0.0), m2


@triton.jit
def _pn_sum_persistent(t_ptr, s_ptr, HW, n, n_tiles, NP: tl.constexpr, BLOCK: tl.constexpr, N_CTA: tl.constexpr):
    cta = tl.program_id(0)
    acc = tl.zeros([NP], dtype=tl.float32)
    tile = cta
    while tile < n_tiles:
        pix = tile * BLOCK + tl.arange(0, BLOCK)
        x, _ = _softmax_tile(t_ptr, pix, HW, n, NP)
        acc += tl.sum(x, 1)
        tile += N_CTA
    tl.store(s_ptr + cta * NP + tl.arange(0, NP), acc)


@triton.jit
def _pn_cov_persistent(t_ptr, mu_ptr, a_ptr, HW, n, n_tiles, NP: tl.constexpr, BLOCK: tl.constexpr, N_CTA: tl.constexpr):
    cta = tl.program_id(0)
    p = tl.arange(0, NP)
    mu = tl.load(mu_ptr + p)
    acc = tl.zeros([NP, NP], dtype=tl.float32)
    tile = cta
    while tile < n_tiles:
        pix = tile * BLOCK + tl.arange(0, BLOCK)
        x, m2 = _softmax_tile(t_ptr, pix, HW, n, NP)
        xc = tl.where(m2, x - mu[:, None], 0.0)
        acc += _dot3(xc, tl.trans(xc))
        tile += N_CTA
    tl.store(a_ptr + cta * NP * NP + p[:, None] * NP + p[None, :], acc)


@triton.jit
def _pn_bwd(t_ptr, mu_ptr, g2_ptr, h_ptr, gt_ptr, HW, n, NP: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    pix = pid * BLOCK + tl.arange(0, BLOCK)
    x, m2 = _softmax_tile(t_ptr, pix, HW, n, NP)
    p = tl.arange(0, NP)
    mu = tl.load(mu_ptr + p)
    h = tl.load(h_ptr + p)
    g2 = tl.load(g2_ptr + p[:, None] * NP + p[None, :])
    xc = tl.where(m2, x - mu[:, None], 0.0)
    gx = _dot3(g2, xc) + xc * h[:, None]
    gt = x * (gx - tl.sum(x * gx, 0)[None, :])
    tl.store(gt_ptr + p[:, None] * HW + pix[None, :], gt, mask=m2)


class _PalletNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        n = tensor.shape[0]
        t = tensor.contiguous()
        HW = t.numel() // n
        N = float(HW)
        ops = _get_cuda_ops()
        use_cuda = ops is not None
        if use_cuda:
            s_out, a_out = ops.pn_fwd_1pass(t)
            mu_s = s_out.double().sum(0) / N
            mu = (mu_s + 1.0 / float(n)).float()
            A = (a_out.double().sum(0) - N * (mu_s[:, None] * mu_s[None, :])).float()
            NP = n
        else:
            NP = _p2(n)
            n_tiles = triton.cdiv(HW, BLOCK)
            n_cta = min(PERSISTENT_CTAS, n_tiles)
            s = torch.empty(n_cta, NP, device=t.device, dtype=torch.float32)
            _pn_sum_persistent[(n_cta,)](t, s, HW, n, n_tiles, NP=NP, BLOCK=BLOCK, N_CTA=n_cta)
            mu = s.sum(0) / HW
            a = torch.empty(n_cta, NP, NP, device=t.device, dtype=torch.float32)
            _pn_cov_persistent[(n_cta,)](t, mu, a, HW, n, n_tiles, NP=NP, BLOCK=BLOCK, N_CTA=n_cta)
            A = a.sum(0)[:n, :n]
        sigma0 = (A.diagonal() / max(1.0, N - 1.0)).clamp_min(0.0).sqrt()
        sigma = sigma0 + 1e-8
        S = A / (sigma[:, None] * sigma[None, :] * N)
        off = S - torch.diag(S.diagonal())
        loss = off.mean() + (sigma * N).reciprocal().mean()
        ctx.save_for_backward(t, mu, sigma0, sigma, off)
        ctx.dims = (n, HW, NP, use_cuda)
        return loss

    @staticmethod
    def backward(ctx, go):
        t, mu, sigma0, sigma, off = ctx.saved_tensors
        n, HW, NP, use_cuda = ctx.dims
        N = float(HW)
        eye = torch.eye(n, device=t.device, dtype=torch.float32)
        Q = (1.0 - eye) / (n * n * N * sigma[:, None] * sigma[None, :])
        dsig = -2.0 / (n * n) * off.sum(1) / sigma - 1.0 / (n * N * sigma * sigma)
        denom = max(1.0, N - 1.0) * sigma0
        h_n = torch.where(sigma0 > 1e-12, dsig * go / denom.clamp_min(1e-12), torch.zeros_like(sigma0))
        if use_cuda:
            ops = _get_cuda_ops()
            M = (2.0 * Q * go + torch.diag(h_n)).contiguous()
            return ops.pn_bwd_fast(t, mu.contiguous(), M)
        g2 = torch.zeros(NP, NP, device=t.device, dtype=torch.float32)
        g2[:n, :n] = 2.0 * Q * go
        h = torch.zeros(NP, device=t.device, dtype=torch.float32)
        h[:n] = h_n
        gt = torch.empty_like(t)
        nb = triton.cdiv(HW, BLOCK)
        _pn_bwd[(nb,)](t, mu, g2, h, gt, HW, n, NP=NP, BLOCK=BLOCK)
        return gt


def pallet_norm_loss(tensor):
    return _PalletNorm.apply(tensor)
