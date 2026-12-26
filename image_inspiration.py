"""Multi-image inspiration mixer for purely image-driven CLIP/SigLIP guidance.

Encodes a set of inspiration images into two complementary, position-free
representations per active CLIP/SigLIP perceptor (all on GPU, zero CPU matching):
  1. Global prototype g_k: normalized average of full-frame + overlapping macro
     views + horizontal flips, capturing overall subject, lighting, mood, and style.
  2. Scale-tagged multi-scale motif bank (B_k, s_k): 24 structured crops per image
     spanning macro (0.68-0.92), mid (0.42-0.68), and detail (0.22-0.42) tiers,
     so macro cutouts match macro compositional motifs and detail cutouts match
     fine brushwork/textures (completely decoupled from (x, y) pixel layout).

Supports per-image roles ("all", "subject", "style") so you can drive macro
composition/subjects from one set of images and fine brushwork/style from another,
plus four live-switchable mixing modes:
  - Creative Mix (Balanced): 55% global + 45% scale-matched diversity-balanced motifs
  - Style + Motif Collage:   25% global + 75% scale-matched diversity-balanced motifs
  - Smooth Blend (Centroid): 100% scale-aware spherical centroid across inspirations
  - Morph / Cycle:           smoothly cycles inspiration weights over time (pytti.t)
"""
import math
import torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from PIL import Image, ImageOps

import pytti
from pytti import DEVICE, clip_normalize, fetch
from pytti.Perceptor.Prompt import Prompt, spherical_dist_loss, mask_all

INSPIRATION_MODES = (
    "Creative Mix (Balanced)",
    "Style + Motif Collage",
    "Smooth Blend (Centroid)",
    "Morph / Cycle",
)

INSPIRATION_ROLES = ("all", "subject", "style")
_ROLE_TO_ID = {"all": 0, "subject": 1, "style": 2}


def _extract_inspiration_crops(pil_img, cut_size, n_motifs=24):
    """Build deterministic global (6) + scale-tagged motif (n_motifs) crops.

    Returns ``(global_crops, motif_crops, motif_scales)`` where ``motif_scales``
    holds each motif crop's fractional size relative to ``min(H, W)`` in [0.22, 0.92].
    """
    im = ImageOps.exif_transpose(pil_img).convert("RGB")
    t = TF.to_tensor(im).unsqueeze(0)  # (1, 3, H, W)
    _, _, H, W = t.shape
    short = min(H, W)

    # 1) Aspect-preserving global views (never squash a panorama into a distorted square!):
    #    - letterboxed full composition (pad to square with edge-replicate so proportions stay 1:1)
    #    - 3 evenly spaced overlapping short-side squares spanning the full image + flips
    globals_list = []
    if max(H, W) > short:
        pad_h = (max(H, W) - H) // 2
        pad_h2 = max(H, W) - H - pad_h
        pad_w = (max(H, W) - W) // 2
        pad_w2 = max(H, W) - W - pad_w
        sq_full = F.pad(t, (pad_w, pad_w2, pad_h, pad_h2), mode="replicate")
    else:
        sq_full = t
    full_view = F.interpolate(sq_full, size=(cut_size, cut_size), mode="bicubic", align_corners=False, antialias=True)
    globals_list.append(full_view)
    globals_list.append(torch.flip(full_view, dims=[3]))

    long_side = max(H, W)
    n_span = 3 if long_side > int(short * 1.15) else 1
    for k in range(n_span):
        pos = int(round((long_side - short) * (k / max(1, n_span - 1)))) if n_span > 1 else 0
        sq = t[:, :, :, pos:pos + short] if W >= H else t[:, :, pos:pos + short, :]
        v = F.interpolate(sq, size=(cut_size, cut_size), mode="bicubic", align_corners=False, antialias=True)
        globals_list.append(v)
        if k == n_span // 2:
            globals_list.append(torch.flip(v, dims=[3]))

    # 2) Stratified 3-tier R3 motif bank: macro [0.68, 0.92], mid [0.42, 0.68], detail [0.22, 0.42]
    motifs_list = []
    scales_list = []
    a = 0.8191725133961645
    for idx in range(n_motifs):
        ux = ((idx + 0.5) * a) % 1.0
        uy = ((idx + 0.5) * (a * a)) % 1.0
        us = ((idx + 0.5) * (a * a * a)) % 1.0
        tier = idx % 3
        if tier == 0:
            frac = 0.68 + 0.24 * us   # macro / composition
        elif tier == 1:
            frac = 0.42 + 0.26 * us   # mid / subject
        else:
            frac = 0.22 + 0.20 * us   # detail / brushwork & texture
        side = max(16, int(round(short * frac)))
        max_x = max(0, W - side)
        max_y = max(0, H - side)
        x0 = int(round(ux * max_x))
        y0 = int(round(uy * max_y))
        crop = t[:, :, y0:y0 + side, x0:x0 + side]
        motifs_list.append(
            F.interpolate(crop, size=(cut_size, cut_size), mode="bicubic", align_corners=False, antialias=True)
        )
        scales_list.append(float(side) / max(1.0, float(short)))

    return (
        torch.cat(globals_list, dim=0).clamp(0.0, 1.0),
        torch.cat(motifs_list, dim=0).clamp(0.0, 1.0),
        torch.tensor(scales_list, dtype=torch.float32),
    )


@torch.no_grad()
def encode_inspiration_bank(embedder, items, n_motifs=24, device=DEVICE):
    """Encode a list of ``[{"path": ..., "weight": ..., "role": ...}]`` across all active perceptors.

    Returns ``(global_embeds, motif_embeds, motif_scales, weights, roles, valid_paths)``.
    """
    pil_images = []
    weights = []
    roles = []
    valid_paths = []
    for it in items:
        if isinstance(it, dict):
            path = str(it.get("path", "") or "").strip()
            w = float(it.get("weight", 1.0) or 1.0)
            role = str(it.get("role", "all") or "all").strip().lower()
        else:
            path = str(it or "").strip()
            w = 1.0
            role = "all"
        if role not in _ROLE_TO_ID:
            role = "all"
        if not path or w <= 0.0:
            continue
        try:
            with Image.open(fetch(path)) as im_raw:
                im = im_raw.convert("RGB")
        except Exception:
            continue
        pil_images.append(im)
        weights.append(max(0.01, w))
        roles.append(role)
        valid_paths.append(path)

    if not pil_images:
        return None, None, None, None, [], []

    perceptors = embedder.perceptors
    cut_sizes = embedder.cut_sizes

    per_p_global = []
    per_p_motif = []
    motif_scales_out = None
    for p_idx, (perceptor, cut_size) in enumerate(zip(perceptors, cut_sizes)):
        g_list = []
        m_list = []
        s_list = []
        for im in pil_images:
            g_crops, m_crops, m_scales = _extract_inspiration_crops(im, int(cut_size), n_motifs=n_motifs)
            batch = torch.cat((g_crops, m_crops), dim=0).to(device=device, dtype=torch.float32)
            # Use the exact per-model normalization (SigLIP2 [-1,1], CLIP mean/std, etc.)!
            batch = clip_normalize(perceptor, batch)
            with torch.amp.autocast("cuda", enabled=(batch.is_cuda)):
                emb = perceptor.encode_image(batch).float()
            emb = F.normalize(emb, dim=-1)
            n_g = g_crops.shape[0]
            g_proto = F.normalize(emb[:n_g].mean(dim=0, keepdim=True), dim=-1)  # (1, D)
            m_bank = emb[n_g:].unsqueeze(0)  # (1, M, D)
            g_list.append(g_proto)
            m_list.append(m_bank)
            if p_idx == 0:
                s_list.append(m_scales.unsqueeze(0))
        per_p_global.append(torch.cat(g_list, dim=0).unsqueeze(0))   # (1, K, D)
        per_p_motif.append(torch.cat(m_list, dim=0).unsqueeze(0))    # (1, K, M, D)
        if p_idx == 0:
            motif_scales_out = torch.cat(s_list, dim=0)              # (K, M)

    d_max = max(x.shape[-1] for x in per_p_global)

    def _pad_last(x):
        pad = d_max - x.shape[-1]
        return F.pad(x, (0, pad)) if pad > 0 else x

    global_embeds = torch.cat([_pad_last(x) for x in per_p_global], dim=0).to(device)  # (P, K, D_max)
    motif_embeds = torch.cat([_pad_last(x) for x in per_p_motif], dim=0).to(device)    # (P, K, M, D_max)
    motif_scales_out = motif_scales_out.to(device)                                      # (K, M)
    w_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return global_embeds, motif_embeds, motif_scales_out, w_tensor, roles, valid_paths


class ImageInspirationPrompt(Prompt):
    """Purely image-driven multi-inspiration CLIP/SigLIP guidance prompt with
    scale-matched motif banks and per-image Subject / Style / All roles.
    """

    def __init__(
        self,
        global_embeds,
        motif_embeds,
        motif_scales,
        weights,
        paths,
        roles=None,
        mix_mode="Creative Mix (Balanced)",
        strength=1.2,
        diversity=0.6,
        scale_match=0.75,
        morph_sec=12.0,
    ):
        w_norm = weights / weights.sum().clamp_min(1e-6)
        centroid = F.normalize((global_embeds * w_norm[None, :, None]).sum(dim=1), dim=-1).unsqueeze(0)  # (1, P, D)
        super().__init__(
            embeds=centroid,
            weight=str(float(strength)),
            stop="-inf",
            text=f"Inspirations ({len(paths)})",
            prompt_string=f"[inspirations:{len(paths)}]",
            mask=mask_all,
        )
        self.register_buffer("global_embeds", global_embeds)   # (P, K, D)
        self.register_buffer("motif_embeds", motif_embeds)     # (P, K, M, D)
        self.register_buffer("motif_scales", motif_scales)     # (K, M)
        self.register_buffer("insp_weights", weights)          # (K,)
        role_list = list(roles) if roles is not None else ["all"] * len(paths)
        role_ids = torch.tensor([_ROLE_TO_ID.get(r, 0) for r in role_list],
                                dtype=torch.long, device=weights.device)
        self.register_buffer("insp_role_ids", role_ids)        # (K,) 0=all, 1=subject, 2=style
        self.paths = list(paths)
        self.roles = role_list
        self.mix_mode = str(mix_mode or "Creative Mix (Balanced)")
        self.strength = float(strength)
        self.diversity = float(max(0.0, min(1.0, diversity)))
        self.scale_match = float(max(0.0, min(1.0, scale_match)))
        self.morph_sec = max(1.0, float(morph_sec))

    def configure(self, weights=None, roles=None, mix_mode=None, strength=None,
                  diversity=None, scale_match=None, morph_sec=None):
        """Update mixing parameters, weights, and roles live without re-encoding images."""
        if weights is not None and len(weights) == self.insp_weights.numel():
            w = torch.tensor([max(0.01, float(x)) for x in weights],
                             dtype=torch.float32, device=self.insp_weights.device)
            self.insp_weights.copy_(w)
            w_norm = w / w.sum().clamp_min(1e-6)
            centroid = F.normalize((self.global_embeds * w_norm[None, :, None]).sum(dim=1), dim=-1).unsqueeze(0)
            self.embeds.copy_(centroid)
        if roles is not None and len(roles) == self.insp_role_ids.numel():
            clean_r = [str(r or "all").strip().lower() for r in roles]
            self.roles = [r if r in _ROLE_TO_ID else "all" for r in clean_r]
            r_ids = torch.tensor([_ROLE_TO_ID[r] for r in self.roles],
                                 dtype=torch.long, device=self.insp_role_ids.device)
            self.insp_role_ids.copy_(r_ids)
        if mix_mode is not None:
            self.mix_mode = str(mix_mode)
        if strength is not None:
            self.strength = float(strength)
            self.weight = str(float(strength))
        if diversity is not None:
            self.diversity = float(max(0.0, min(1.0, diversity)))
        if scale_match is not None:
            self.scale_match = float(max(0.0, min(1.0, scale_match)))
        if morph_sec is not None:
            self.morph_sec = max(1.0, float(morph_sec))

    def _effective_weights(self, K, device):
        w = self.insp_weights.to(device=device, dtype=torch.float32).clamp_min(1e-4)
        if self.mix_mode == "Morph / Cycle" and K > 1:
            t_now = float(getattr(pytti, "t", 0.0) or 0.0)
            phase = (t_now / max(1.0, self.morph_sec)) % float(K)
            idx = torch.arange(K, device=device, dtype=torch.float32)
            dist = torch.minimum((idx - phase).abs(), float(K) - (idx - phase).abs())
            wave = torch.cos(dist.clamp(0.0, 1.0) * (math.pi * 0.5)).pow(2).clamp_min(0.04)
            w = w * wave
        return w / w.sum().clamp_min(1e-6)

    def _role_scale_weights(self, cut_scale, base_w):
        """Compute per-cutout, per-image role weights ``(P, C, K)`` from cutout scale ``(P, C)``.

        - role 0 ("all"):     uniform weight across all cutout scales
        - role 1 ("subject"): strong on macro/mid cutouts, quiet on tiny detail cutouts
        - role 2 ("style"):   strong on detail/brushstroke cutouts, quiet on macro cutouts
        """
        r_ids = self.insp_role_ids.to(cut_scale.device)  # (K,)
        u_macro = ((cut_scale - 0.30) / 0.55).clamp(0.0, 1.0).unsqueeze(-1)  # (P, C, 1)
        u_detail = 1.0 - u_macro
        is_subj = (r_ids == 1).float()[None, None, :]   # (1, 1, K)
        is_style = (r_ids == 2).float()[None, None, :]  # (1, 1, K)
        is_all = (r_ids == 0).float()[None, None, :]    # (1, 1, K)
        mult = (
            is_all * 1.0
            + is_subj * (0.12 + 1.38 * u_macro)
            + is_style * (0.12 + 1.38 * u_detail)
        )
        w_pck = base_w[None, None, :] * mult
        return w_pck / w_pck.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def forward(self, embed, position, size, offset=0.0, device=DEVICE):
        if not self.enabled or self.strength <= 0.0:
            z = torch.as_tensor(offset, device=embed.device, dtype=embed.dtype)
            return z, z

        idx = getattr(Prompt, "_ACTIVE_IDX", None)
        g_all = self.global_embeds[idx] if idx is not None else self.global_embeds  # (P_act, K, D)
        m_all = self.motif_embeds[idx] if idx is not None else self.motif_embeds    # (P_act, K, M, D)

        # Prompt.input_axes = ('n', 'c', 'i') -> (C, P_act, D). Transpose to (P_act, C, D).
        e_pc = embed.transpose(0, 1)  # (P_act, C, D)
        D_emb = e_pc.shape[-1]
        if g_all.shape[-1] != D_emb:
            g_all = g_all[..., :D_emb] if g_all.shape[-1] > D_emb else F.pad(g_all, (0, D_emb - g_all.shape[-1]))
            m_all = m_all[..., :D_emb] if m_all.shape[-1] > D_emb else F.pad(m_all, (0, D_emb - m_all.shape[-1]))

        P, K, M, D = m_all.shape
        C = e_pc.shape[1]
        w = self._effective_weights(K, e_pc.device)  # (K,)

        # Extract per-cutout normalized scale in [0.15, 1.0] from `size` (C, P_act, 2)
        if torch.is_tensor(size) and size.dim() >= 2:
            sz = size.detach().float().to(e_pc.device)
            if sz.shape[0] == C and sz.shape[1] == P:
                sz_pc = sz.transpose(0, 1)  # (P, C, 2)
            elif sz.shape[0] == P and sz.shape[1] == C:
                sz_pc = sz
            else:
                sz_pc = sz.new_full((P, C, 2), 0.55)
            cut_scale = sz_pc.mean(dim=-1).clamp(0.15, 1.0)  # (P, C)
        else:
            cut_scale = torch.full((P, C), 0.55, device=e_pc.device, dtype=torch.float32)

        # Role-aware weights per cutout (P, C, K)
        has_roles = bool((self.insp_role_ids != 0).any())
        if has_roles:
            w_pck = self._role_scale_weights(cut_scale, w)  # (P, C, K)
            # Scale-aware global centroid per cutout: macro cutouts follow Subject, detail cutouts follow Style!
            g_cent = F.normalize(torch.bmm(w_pck, g_all), dim=-1)  # (P, C, D)
        else:
            w_pck = None
            g_cent = F.normalize((g_all * w[None, :, None]).sum(dim=1, keepdim=True), dim=-1)  # (P, 1, D)

        loss_global = spherical_dist_loss(e_pc, g_cent)  # (P, C)

        mode = self.mix_mode
        if mode == "Smooth Blend (Centroid)":
            dists_raw = loss_global + offset
        else:
            # Scale-matched & role-aware diversity-balanced motif bank attention (100% GPU!)
            e_norm = F.normalize(e_pc, dim=-1)    # (P, C, D)
            m_flat = m_all.reshape(P, K * M, D)   # (P, K*M, D)
            m_scales = self.motif_scales.to(e_pc.device).reshape(1, 1, K * M)  # (1, 1, K*M)
            tau = 0.08
            with torch.no_grad():
                sim = torch.bmm(e_norm.detach(), m_flat.transpose(1, 2))  # (P, C, K*M)
                if w_pck is not None:
                    log_w = torch.log(w_pck.clamp_min(1e-4)).repeat_interleave(M, dim=-1)  # (P, C, K*M)
                else:
                    log_w = torch.log(w.clamp_min(1e-4)).repeat_interleave(M)[None, None, :]  # (1, 1, K*M)
                logits = sim / tau + log_w

                # Scale-matching Gaussian affinity: macro -> macro, mid -> mid, detail -> detail
                if self.scale_match > 0.0:
                    sigma_s = 0.22
                    scale_diff = cut_scale.unsqueeze(-1) - m_scales  # (P, C, K*M)
                    scale_bonus = -0.5 * (scale_diff / sigma_s).pow(2)
                    logits = logits + (2.2 * self.scale_match) * scale_bonus

                # 1-step anti-monopoly diversity balance across the K inspiration images
                if self.diversity > 0.0 and K > 1:
                    p0 = F.softmax(logits, dim=-1).view(P, C, K, M)
                    img_share = p0.sum(dim=-1).mean(dim=1)  # (P, K)
                    target_share = w_pck.mean(dim=1) if w_pck is not None else w[None, :]
                    penalty = (img_share - target_share) * (3.5 * self.diversity)
                    logits = logits - penalty.repeat_interleave(M, dim=-1)[:, None, :]

                attn = F.softmax(logits, dim=-1)  # (P, C, K*M)
                target_motif = F.normalize(torch.bmm(attn, m_flat), dim=-1)  # (P, C, D)

            loss_motif = spherical_dist_loss(e_pc, target_motif)  # (P, C)
            if mode == "Style + Motif Collage":
                base_g = 0.25
            elif mode == "Morph / Cycle":
                base_g = 0.60
            else:  # "Creative Mix (Balanced)"
                base_g = 0.55
            # Coherence-first scale routing: large/macro cutouts lean strongly toward
            # unified global composition so the scene never fragments into tiny repeated figures.
            macro_boost = ((cut_scale - 0.55) / 0.40).clamp(0.0, 1.0)  # (P, C)
            alpha_g = base_g + (0.90 - base_g) * macro_boost
            dists_raw = (alpha_g * loss_global + (1.0 - alpha_g) * loss_motif) + offset

        raw_mean = dists_raw.mean()
        return raw_mean * self.strength, raw_mean
