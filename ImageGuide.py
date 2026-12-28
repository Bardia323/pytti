from torch import optim, nn
from pytti.Notebook import tqdm
from pytti import *
import pandas as pd
import math
import inspect
import torch
import torch.nn.functional as F

from labellines import labelLines
from scipy.signal import savgol_filter
import torch.optim as optim
import matplotlib.pyplot as plt
from pytti import format_input

_ADAM_KERNEL = None
_ADAM_KERNEL_BOUNDED = None
_NESTEROV_KERNEL = None

def _adam_update(p, g, m, v, lr, bc1, bc2_sqrt, beta1: float, beta2: float, eps: float):
    m.lerp_(g, 1 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    p.sub_(lr / bc1 * m / (v.sqrt() / bc2_sqrt + eps))

def _adam_update_bounded(p, g, m, v, lr, bc1, bc2_sqrt, beta1: float, beta2: float, eps: float):
    # same, but no element moves more than lr in one step: a gradient spike far above the element's history (e.g. a
    # small cutout landing on pixels used to the weak gradients of large ones) can't throw a patch into noise
    m.lerp_(g, 1 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    p.sub_(lr * (m / bc1 / (v.sqrt() / bc2_sqrt + eps)).clamp(-1, 1))

# Preconditioners for image parameters (opt-in; param group key "precond", set per step by cell 2.15):
#  "pyramid": Adam on a Laplacian-pyramid view of the image. The gradient is pooled to each of up to 6 octaves, each
#             octave keeps its own Adam moments, and the per-octave steps are upsampled and averaged. Coarse structure
#             moves coherently and faint high-frequency gradient noise isn't blown up to a full-size step the way
#             per-pixel Adam does it. The largest possible step is still lr.
#  "block":   Adam with one second moment per 8x8 block (Adam-mini / Adafactor style), upsampled smoothly: a pixel's
#             step is scaled by its neighbourhood's gradient history, not its own, so isolated spikes / quiet patches
#             aren't equalised into noise.
# Only for image-shaped parameters (last two dims >= 32) that don't opt out (PixelImage's palette-choice scores do);
# anything else uses plain Adam.
_PYR_MAX_LEVELS = 6
_BLOCK = 8

def _pyr_sizes(H, W):
    sizes, k = [], 0
    while k < _PYR_MAX_LEVELS and min(-(-H // 2 ** k), -(-W // 2 ** k)) >= 16:
        sizes.append((-(-H // 2 ** k), -(-W // 2 ** k)))
        k += 1
    return sizes

def _adam_dir(g, m, v, bc1: float, bc2_sqrt: float, beta1: float, beta2: float, eps: float, bounded: bool):
    m.lerp_(g, 1 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    u = m / bc1 / (v.sqrt() / bc2_sqrt + eps)
    return u.clamp(-1, 1) if bounded else u

class FastAdam(optim.Optimizer):
    """torch.optim.Adam's update rule (no weight decay / amsgrad) as one fused kernel per parameter:
    a single pass over p, grad and both moments (optionally fusing nan_to_num sanitization and
    post-step parameter clamping via native float4 CUDA). Differences vs torch Adam are float rounding."""
    _handles_sanitize = True

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))
        global _ADAM_KERNEL, _ADAM_KERNEL_BOUNDED
        if _ADAM_KERNEL is None:
            _ADAM_KERNEL = torch.compile(_adam_update, dynamic=False)
            _ADAM_KERNEL_BOUNDED = torch.compile(_adam_update_bounded, dynamic=False)
        dev = self.param_groups[0]["params"][0].device
        self._lr, self._bc1, self._bc2 = (torch.zeros((), device=dev) for _ in range(3))

    @torch.no_grad()
    def step(self, closure=None):
        global _NESTEROV_KERNEL
        from pytti._cuda_ops import get_ops as _get_cuda_ops
        cuda_ops = _get_cuda_ops()
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            b1, b2 = group["betas"]
            precond_mode = group.get("precond", "none")
            multiscale = precond_mode == "multiscale"
            fuzzy = precond_mode == "fuzzy"
            sanitize = bool(group.get("sanitize", False))
            bounded = bool(group.get("bounded", False))
            lr_val = float(group["lr"])
            eps_val = float(group["eps"])
            if multiscale or fuzzy:
                # Changes in crop content and camera moves make a long
                # variance history stale. Retain per-entry palette scaling.
                b2 = min(b2, 0.99)
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                mode = precond_mode
                if not multiscale and (mode not in ("pyramid", "block", "fuzzy") or p.dim() < 2
                                       or min(p.shape[-2:]) < 32 or not getattr(p, "_pytti_precond", True)):
                    mode = "none"
                if st and st.get("mode", "none") != mode:
                    st.clear()                                  # switched preconditioner: fresh moments
                if mode in ("pyramid", "block", "fuzzy"):
                    if sanitize:
                        torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                    self._precond_step(p, st, group, mode, b1, b2)
                    continue
                use_nesterov = multiscale or fuzzy
                if not st:
                    if use_nesterov:
                        st["mode"] = mode
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"] += 1
                t = st["step"]
                bc1_val = 1.0 - b1 ** (t + int(use_nesterov))
                bc2_val = math.sqrt(1.0 - b2 ** t)
                p_lr = lr_val * float(group.get("pallet_lr_scale", 1.0)) if getattr(p, "_pytti_pallet", False) else lr_val
                value_plane = bool(use_nesterov and getattr(p, "_pytti_value", False))
                # Vectorized float4 CUDA single-pass step: fuses sanitize + adam/nesterov + bounded + clamp!
                if (
                    cuda_ops is not None
                    and not value_plane
                    and p.is_cuda
                    and p.dtype == torch.float32
                    and p.is_contiguous()
                    and p.grad.is_contiguous()
                    and st["exp_avg"].is_contiguous()
                    and st["exp_avg_sq"].is_contiguous()
                ):
                    clamp_cfg = getattr(p, "_pytti_clamp", None)
                    c_mode, c_lo, c_hi = clamp_cfg if clamp_cfg is not None else (0, 0.0, 0.0)
                    cuda_ops.fused_opt_step(
                        p, p.grad, st["exp_avg"], st["exp_avg_sq"],
                        p_lr, bc1_val, bc2_val, float(b1), float(b2), eps_val,
                        use_nesterov, bounded, sanitize, int(c_mode), float(c_lo), float(c_hi),
                    )
                    if c_mode:
                        p._pytti_clamped_ver = p._version
                    continue
                if sanitize:
                    torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                self._lr.fill_(p_lr)
                self._bc1.fill_(bc1_val)
                self._bc2.fill_(bc2_val)
                if use_nesterov:
                    if _NESTEROV_KERNEL is None:
                        from pytti.multiscale import nesterov_update
                        _NESTEROV_KERNEL = torch.compile(nesterov_update, dynamic=False)
                    _NESTEROV_KERNEL(p, p.grad, st["exp_avg"], st["exp_avg_sq"], self._lr,
                                     self._bc1, self._bc2, float(b1), float(b2), eps_val,
                                     bounded, value_plane)
                    continue
                kernel = _ADAM_KERNEL_BOUNDED if bounded else _ADAM_KERNEL
                kernel(p, p.grad, st["exp_avg"], st["exp_avg_sq"], self._lr, self._bc1, self._bc2,
                       float(b1), float(b2), eps_val)
        return loss

    def _precond_step(self, p, st, group, mode, b1, b2):
        H, W = p.shape[-2:]
        g = p.grad.reshape(-1, 1, H, W)
        if not st:
            st["mode"], st["step"] = mode, 0
            if mode == "pyramid":
                for k, (h, w) in enumerate(_pyr_sizes(H, W)):
                    st[f"m{k}"] = g.new_zeros(g.shape[0], 1, h, w)
                    st[f"v{k}"] = g.new_zeros(g.shape[0], 1, h, w)
            elif mode == "fuzzy":
                strides = [s for s in (16, 8, 4, 2, 1) if s == 1 or min(H, W) >= s * 2]
                st["strides"] = strides
                for k, s in enumerate(strides):
                    hk, wk = (H, W) if s == 1 else (max(1, -(-H // s)), max(1, -(-W // s)))
                    st[f"m{k}"] = g.new_zeros(g.shape[0], 1, hk, wk)
                    st[f"v{k}"] = g.new_zeros(g.shape[0], 1, hk, wk)
                    st[f"tk{k}"] = 0
            else:
                st["exp_avg"] = torch.zeros_like(p)
                st["v_block"] = g.new_zeros(g.shape[0], 1, -(-H // _BLOCK), -(-W // _BLOCK))
        st["step"] += 1
        t = st["step"]
        bc1, bc2 = 1 - b1 ** t, math.sqrt(1 - b2 ** t)
        eps, bounded = float(group["eps"]), bool(group.get("bounded"))
        if mode == "fuzzy":
            # Layered-music fuzzy-parallel Laplacian optimizer (up to 5 octaves: 1/16, 1/8, 1/4, 1/2, 1/1).
            # Coarsest band enters first, then each finer octave fades in smoothly in staggered overlap,
            # and all bands keep playing together indefinitely with independent Nesterov Adam moments.
            strides = st["strides"]
            nb = len(strides)
            # Pooled low-pass pyramid from coarsest (0) to finest (nb-1)
            lows = [g if s == 1 else F.avg_pool2d(g, s, ceil_mode=True) for s in strides]
            # Smooth staggered entrance schedule across the nb octaves (coarsest -> finest)
            # For 5 octaves: onset = [0, 6, 14, 24, 36], fade = [1, 10, 14, 18, 22], mix = [0.75, 0.80, 0.75, 0.55, 0.38]
            onsets = (0, 6, 14, 24, 36)[-nb:]
            fades = (1, 10, 14, 18, 22)[-nb:]
            mixes = (0.75, 0.80, 0.75, 0.55, 0.38)[-nb:]
            total = None
            for k in range(nb):
                t0_k = onsets[k] - onsets[0]
                if t <= t0_k and k > 0:
                    continue
                if k == 0:
                    enter = 1.0
                    wk = mixes[0] + 0.60 * math.exp(-t / 18.0)
                else:
                    prog = max(0.0, min(1.0, (t - t0_k) / float(fades[k])))
                    enter = 0.5 * (1.0 - math.cos(math.pi * prog))
                    wk = mixes[k] * enter
                if wk <= 1e-6:
                    continue
                if k == 0:
                    gb = lows[0]
                else:
                    prev_up = F.interpolate(lows[k - 1], size=lows[k].shape[-2:], mode="bilinear", align_corners=False)
                    gb = lows[k] - prev_up
                tk = st[f"tk{k}"] + 1
                st[f"tk{k}"] = tk
                bc1_k = 1.0 - float(b1) ** (tk + 1)
                bc2_k = math.sqrt(1.0 - float(b2) ** tk)
                mb, vb = st[f"m{k}"], st[f"v{k}"]
                mb.lerp_(gb, 1.0 - float(b1))
                vb.mul_(float(b2)).addcmul_(gb, gb, value=1.0 - float(b2))
                pred = torch.lerp(mb, gb, 1.0 - float(b1))
                u = (pred / bc1_k) / (vb.sqrt() / bc2_k + eps)
                if bounded:
                    u = u.clamp(-1.0, 1.0)
                if strides[k] > 1:
                    u = F.interpolate(u, size=(H, W), mode="bilinear", align_corners=False)
                total = u.mul(wk) if total is None else total.add_(u, alpha=wk)
            step = total.mul_(1.0 / 2.2).view_as(p)
            if getattr(p, "_pytti_value", False):
                padded = F.pad(p[None, None], (1, 1, 1, 1), "replicate")[0, 0]
                left, right = padded[1:-1, :-2], padded[1:-1, 2:]
                up, down = padded[:-2, 1:-1], padded[2:, 1:-1]
                horiz = p.clamp(torch.minimum(left, right), torch.maximum(left, right))
                vert = p.clamp(torch.minimum(up, down), torch.maximum(up, down))
                step = step + 2.5 * (2.0 * p - horiz - vert)
            p.sub_(step.clamp(-1.0, 1.0) if bounded else step, alpha=float(group["lr"]))
            return
        if mode == "pyramid":
            n = len(_pyr_sizes(H, W))
            total = None
            for k in range(n):
                gk = g if k == 0 else F.avg_pool2d(g, 2 ** k, ceil_mode=True)
                u = _adam_dir(gk, st[f"m{k}"], st[f"v{k}"], bc1, bc2, float(b1), float(b2), eps, bounded)
                if k:
                    u = F.interpolate(u, size=(H, W), mode="bilinear", align_corners=False)
                total = u if total is None else total.add_(u)
            p.sub_(total.view_as(p), alpha=group["lr"] / n)
        else:
            m, vb = st["exp_avg"], st["v_block"]
            m.lerp_(p.grad, 1 - b1)
            vb.mul_(b2).add_(F.avg_pool2d(g * g, _BLOCK, ceil_mode=True), alpha=1 - b2)
            den = F.interpolate(vb.sqrt() / bc2, size=(H, W), mode="bilinear", align_corners=False)
            u = m / bc1 / (den.view_as(p) + eps)
            p.sub_(u.clamp(-1, 1) if bounded else u, alpha=group["lr"])

def make_adam(params, cls=None, **kw):
    """FastAdam when every parameter is on the GPU and the options allow it, else torch's Adam/AdamW."""
    cls = cls or optim.Adam
    params = list(params)
    plain = cls is optim.Adam and not kw.get("weight_decay") and not kw.get("amsgrad") \
        and set(kw) <= {"lr", "betas", "eps"}
    if plain and params and all(getattr(p, "is_cuda", False) for p in params):
        try:
            return FastAdam(params, **kw)
        except Exception:
            pass
    return cls(params, **kw)

def unpack_dict(D, n=2):
    ds = [{k: V[i] for k, V in D.items()} for i in range(n)]
    return tuple(ds)

def smooth_dataframe(df, window_size):
    """Applies a moving average filter to the columns of df."""
    smoothed_df = pd.DataFrame(index=df.index, columns=df.columns)
    for key in df.columns:
        smoothed_df[key] = savgol_filter(df[key], window_size, 2, mode='nearest')
    return smoothed_df

class DirectImageGuide():
    """
    Image guide that uses an optimizer and torch autograd to optimize an image representation.
    Based on the BigGan+CLIP algorithm by advadnoun (https://twitter.com/advadnoun).
    """
    def __init__(self, image_rep, embedder, optimizer=None, lr=None, **optimizer_params):
        self.image_rep = image_rep
        self.embedder = embedder
        if lr is None:
            lr = image_rep.lr
        optimizer_params['lr'] = lr
        self.optimizer_params = optimizer_params
        if optimizer is None:
            self.optimizer = make_adam(image_rep.parameters(), **optimizer_params)
        else:
            self.optimizer = optimizer
        self.dataframe = []

    def run_steps(self, n_steps, prompts, interp_prompts, loss_augs, stop=-math.inf, interp_steps=0, i_offset=0, skipped_steps=0):
        """Runs the optimizer."""
        for i in tqdm(range(n_steps)):
            self.update(i + i_offset, i + skipped_steps)
            losses = self.train(i + skipped_steps, prompts, interp_prompts, loss_augs, interp_steps=interp_steps)
            if losses['TOTAL'] <= stop:
                break
        return i + 1

    def set_optim(self, opt=None):
        if opt is not None:
            self.optimizer = opt
        else:
            self.optimizer = make_adam(self.image_rep.parameters(), **self.optimizer_params)

    def clear_dataframe(self):
        self.dataframe = []

    def plot_losses(self, axs):
        def plot_dataframe(df, ax, legend=False):
            keys = df.columns.tolist()
            keys.sort(reverse=True, key=lambda k: df[k].iloc[-1])
            ax.clear()
            df[keys].plot(ax=ax, legend=legend)
            if legend:
                ax.legend(bbox_to_anchor=(1.04, 1), loc="upper left")
            ax.tick_params(labelbottom=True, labeltop=False, labelleft=True, labelright=False,
                           bottom=True, top=False, left=True, right=False)
            labelLines(ax.get_lines(), align=False)
            return

        dfs = self.dataframe[:]
        if dfs:
            dfs[0] = smooth_dataframe(dfs[0], 17)
        for i, (df, ax) in enumerate(zip(dfs, axs)):
            if len(df.index) < 2:
                return False
            if not df.empty:
                plot_dataframe(df, ax, legend=(i == 0))
            ax.set_ylabel('Loss')
            ax.set_xlabel('Step')
        return True

    def update(self, i, stage_i):
        """Update hook called every step."""
        pass

    def train(self, i, prompts, interp_prompts, loss_augs, interp_steps=0, save_loss=True):
        """Performs a training step."""
        self.optimizer.zero_grad()
        z = self.image_rep.decode_training_tensor()

        # Precompute formatted inputs to avoid redundant computations
        if self.embedder is not None:
            image_embeds, offsets, sizes = self.embedder(self.image_rep, input=z)

            # Cache formatted inputs for prompts and interpolation prompts
            all_prompts = prompts + interp_prompts
            formatted_inputs = {}
            for prompt in set(all_prompts):
                formatted_inputs[prompt] = {
                    'embeds': format_input(image_embeds, self.embedder, prompt),
                    'offsets': format_input(offsets, self.embedder, prompt),
                    'sizes': format_input(sizes, self.embedder, prompt)
                }
        else:
            formatted_inputs = {}

        # Cache formatted inputs for loss augmentations
        formatted_z = {}
        for aug in loss_augs:
            formatted_z[aug] = format_input(z, self.image_rep, aug)

        # Compute interpolation factor
        if i < interp_steps:
            t = i / interp_steps
            interp_losses = [prompt(formatted_inputs[prompt]['embeds'],
                                    formatted_inputs[prompt]['offsets'],
                                    formatted_inputs[prompt]['sizes'])[0] * (1 - t) for prompt in interp_prompts]
        else:
            t = 1
            interp_losses = [0]

        # Compute prompt losses
        prompt_losses = {}
        for prompt in prompts:
            loss = prompt(formatted_inputs[prompt]['embeds'],
                          formatted_inputs[prompt]['offsets'],
                          formatted_inputs[prompt]['sizes'])
            # Scale loss by interpolation factor
            loss[0].mul_(t)
            prompt_losses[prompt] = loss

        # Compute augmentation losses
        aug_losses = {}
        for aug in loss_augs:
            loss = aug(formatted_z[aug], self.image_rep)
            aug_losses[aug] = loss

        # Compute image losses
        image_augs = self.image_rep.image_loss()
        image_losses = {}
        for aug in image_augs:
            loss = aug(self.image_rep)
            image_losses[aug] = loss

        # Aggregate losses
        total_loss = sum(loss[0] for loss in prompt_losses.values()) + \
                     sum(loss[0] for loss in aug_losses.values()) + \
                     sum(loss[0] for loss in image_losses.values()) + \
                     sum(interp_losses)

        # Prepare loss tracking
        if save_loss:
            loss_dict = {'TOTAL': float(total_loss)}
            loss_dict.update({str(k): float(v[0]) for k, v in prompt_losses.items()})
            loss_dict.update({str(k): float(v[0]) for k, v in aug_losses.items()})
            loss_dict.update({str(k): float(v[0]) for k, v in image_losses.items()})
            if not self.dataframe:
                self.dataframe = [pd.DataFrame(loss_dict, index=[i])]
            else:
                self.dataframe[0] = pd.concat([self.dataframe[0], pd.DataFrame(loss_dict, index=[i])])

        total_loss.backward()
        self.optimizer.step()
        self.image_rep.update()

        return {'TOTAL': float(total_loss)}

class EnhancedImageGuide(DirectImageGuide):
    """
    Enhanced version of DirectImageGuide with support for:
    1. Multiple optimizer types (Adam, AdamW, RAdam, Lookahead)
    2. Adaptive loss weighting
    """
    def __init__(self, image_rep, embedder, optimizer_name='adam', lr=None, adaptive_weights=False, 
                 weight_update_freq=10, weight_scale_factor=0.5, **optimizer_params):
        """
        image_rep: The image representation to optimize
        embedder: The embedder to use for image-text comparison
        optimizer_name: One of 'adam', 'adamw', 'radam', or 'lookahead'
        lr: Learning rate (if None, uses image_rep.lr)
        adaptive_weights: Whether to use adaptive loss weighting
        weight_update_freq: How often to update loss weights (in steps)
        weight_scale_factor: How strongly to adjust weights (0-1)
        """
        self.image_rep = image_rep
        self.embedder = embedder
        
        # Set up learning rate
        if lr is None:
            lr = image_rep.lr
        optimizer_params['lr'] = lr
        self.optimizer_params = optimizer_params
        
        # Store adaptive weighting parameters
        self.adaptive_weights = adaptive_weights
        self.weight_update_freq = weight_update_freq
        self.weight_scale_factor = weight_scale_factor
        self.loss_history = {}
        self.initial_weights = {}
        
        # Create optimizer based on name
        self.optimizer_name = optimizer_name.lower()
        self._create_optimizer()
        
        self.dataframe = []
    
    def _create_optimizer(self):
        """Create the specified optimizer type"""
        params = self.image_rep.parameters()
        
        if self.optimizer_name == 'adam':
            self.optimizer = make_adam(params, **self.optimizer_params)
        elif self.optimizer_name == 'adamw':
            self.optimizer = make_adam(params, cls=optim.AdamW, **self.optimizer_params)
        elif self.optimizer_name == 'radam':
            try:
                from torch_optimizer import RAdam
                self.optimizer = RAdam(params, **self.optimizer_params)
            except ImportError:
                print("RAdam optimizer not available, falling back to Adam")
                self.optimizer = optim.Adam(params, **self.optimizer_params)
        elif self.optimizer_name == 'lookahead':
            try:
                from torch_optimizer import Lookahead
                base_opt = optim.Adam(params, **self.optimizer_params)
                self.optimizer = Lookahead(base_opt)
            except ImportError:
                print("Lookahead optimizer not available, falling back to Adam")
                self.optimizer = optim.Adam(params, **self.optimizer_params)
        else:
            print(f"Unknown optimizer {self.optimizer_name}, using Adam")
            self.optimizer = optim.Adam(params, **self.optimizer_params)
    
    def set_optim(self, opt=None, optimizer_name=None):
        """Set a new optimizer"""
        if opt is not None:
            self.optimizer = opt
        elif optimizer_name is not None:
            self.optimizer_name = optimizer_name.lower()
            self._create_optimizer()
        else:
            self._create_optimizer()
    
    def _store_initial_weights(self, prompt_losses, aug_losses, image_losses):
        """Store initial weights of loss components"""
        if not self.initial_weights:
            for prompt, loss in prompt_losses.items():
                if hasattr(prompt, 'weight'):
                    # Handle both tensor and non-tensor weights
                    if hasattr(prompt.weight, 'clone'):
                        self.initial_weights[str(prompt)] = prompt.weight.clone()
                    else:
                        self.initial_weights[str(prompt)] = prompt.weight
            
            for aug, loss in aug_losses.items():
                if hasattr(aug, 'weight'):
                    # Handle both tensor and non-tensor weights
                    if hasattr(aug.weight, 'clone'):
                        self.initial_weights[str(aug)] = aug.weight.clone()
                    else:
                        self.initial_weights[str(aug)] = aug.weight
            
            for aug, loss in image_losses.items():
                if hasattr(aug, 'weight'):
                    # Handle both tensor and non-tensor weights
                    if hasattr(aug.weight, 'clone'):
                        self.initial_weights[str(aug)] = aug.weight.clone()
                    else:
                        self.initial_weights[str(aug)] = aug.weight
    
    def _update_loss_weights(self, i, prompt_losses, aug_losses, image_losses):
        """Adaptively adjust loss weights based on their magnitudes"""
        if not self.adaptive_weights or i % self.weight_update_freq != 0:
            return
        
        # Calculate mean loss for each component
        all_losses = {}
        for prompt, loss in prompt_losses.items():
            all_losses[str(prompt)] = float(loss[0])
        
        for aug, loss in aug_losses.items():
            all_losses[str(aug)] = float(loss[0])
        
        for aug, loss in image_losses.items():
            all_losses[str(aug)] = float(loss[0])
        
        # Skip if we don't have enough history
        for key, value in all_losses.items():
            if key not in self.loss_history:
                self.loss_history[key] = []
            self.loss_history[key].append(value)
        
        if i < self.weight_update_freq * 2:
            return
        
        # Calculate mean and std for each loss
        loss_stats = {}
        for key, history in self.loss_history.items():
            if len(history) >= 5:  # Need enough samples
                recent = history[-5:]
                loss_stats[key] = (sum(recent) / len(recent), max(recent) - min(recent))
        
        # Skip if not enough components have stats
        if len(loss_stats) < 2:
            return

        # We need to delay weight updates until after backward() to avoid autograd errors
        # Store the weights to update after backward
        self.weights_to_update = []
        
        # Adjust weights - increase weight for smaller losses, decrease for larger ones
        for prompt, loss in prompt_losses.items():
            if str(prompt) in loss_stats and hasattr(prompt, 'weight') and hasattr(prompt, 'set_weight'):
                stat = loss_stats[str(prompt)]
                mean_loss = stat[0]
                
                # Calculate adjustment factor based on relative magnitude
                all_means = [s[0] for s in loss_stats.values()]
                mean_of_means = sum(all_means) / len(all_means)
                
                if mean_loss > 0 and mean_of_means > 0:
                    # If this loss is smaller than average, increase its weight
                    # If it's larger, decrease its weight
                    ratio = mean_of_means / mean_loss
                    adjust = (ratio - 1.0) * self.weight_scale_factor
                    
                    # Apply adjustment with limit
                    initial_weight = self.initial_weights.get(str(prompt), prompt.weight)
                    
                    # Handle both tensor and non-tensor weights
                    current_weight = float(prompt.weight) if not hasattr(prompt.weight, 'item') else prompt.weight.item()
                    new_weight = current_weight * (1.0 + min(max(adjust, -0.2), 0.2))
                    
                    # Get initial weight as float
                    init_weight_val = float(initial_weight) if not hasattr(initial_weight, 'item') else initial_weight.item()
                    
                    # Don't let weight go below 20% or above 500% of initial
                    new_weight = max(min(new_weight, init_weight_val * 5.0), init_weight_val * 0.2)
                    
                    # Save for later application after backward pass
                    self.weights_to_update.append((prompt, new_weight))
        
        # Same for augmentation losses
        for aug, loss in {**aug_losses, **image_losses}.items():
            if str(aug) in loss_stats and hasattr(aug, 'weight') and hasattr(aug, 'set_weight'):
                stat = loss_stats[str(aug)]
                mean_loss = stat[0]
                
                all_means = [s[0] for s in loss_stats.values()]
                mean_of_means = sum(all_means) / len(all_means)
                
                if mean_loss > 0 and mean_of_means > 0:
                    ratio = mean_of_means / mean_loss
                    adjust = (ratio - 1.0) * self.weight_scale_factor
                    
                    # Apply adjustment with limit
                    initial_weight = self.initial_weights.get(str(aug), aug.weight)
                    
                    # Handle both tensor and non-tensor weights
                    current_weight = float(aug.weight) if not hasattr(aug.weight, 'item') else aug.weight.item()
                    new_weight = current_weight * (1.0 + min(max(adjust, -0.2), 0.2))
                    
                    # Get initial weight as float
                    init_weight_val = float(initial_weight) if not hasattr(initial_weight, 'item') else initial_weight.item()
                    
                    # Don't let weight go below 20% or above 500% of initial
                    new_weight = max(min(new_weight, init_weight_val * 5.0), init_weight_val * 0.2)
                    
                    # Save for later application after backward pass
                    self.weights_to_update.append((aug, new_weight))

    def _apply_weight_updates(self):
        """Apply weight updates after backward pass to avoid autograd errors"""
        if not hasattr(self, 'weights_to_update') or not self.weights_to_update:
            return
            
        for obj, new_weight in self.weights_to_update:
            try:
                # Check if the weight needs to be an integer
                if hasattr(obj.weight, 'dtype') and obj.weight.dtype == torch.int64:
                    new_weight = int(new_weight)
                
                # Get the number of arguments expected by set_weight
                sig = inspect.signature(obj.set_weight)
                num_params = len(sig.parameters)
                
                # Only call with the right number of arguments
                if num_params == 1:
                    obj.set_weight(new_weight)
                elif num_params == 2 and 'device' in str(sig):
                    obj.set_weight(new_weight, DEVICE)
                else:
                    print(f"Warning: Cannot set weight for {obj}, unexpected number of parameters ({num_params})")
            except Exception as e:
                print(f"Warning: Could not set weight for {obj}: {e}")
                
        # Clear the list
        self.weights_to_update = []
    
    def train(self, i, prompts, interp_prompts, loss_augs, interp_steps=0, save_loss=True):
        """Performs a training step with adaptive weight adjustment."""
        self.optimizer.zero_grad()
        z = self.image_rep.decode_training_tensor()

        # Precompute formatted inputs to avoid redundant computations
        if self.embedder is not None:
            image_embeds, offsets, sizes = self.embedder(self.image_rep, input=z)

            # Cache formatted inputs for prompts and interpolation prompts
            all_prompts = prompts + interp_prompts
            formatted_inputs = {}
            for prompt in set(all_prompts):
                formatted_inputs[prompt] = {
                    'embeds': format_input(image_embeds, self.embedder, prompt),
                    'offsets': format_input(offsets, self.embedder, prompt),
                    'sizes': format_input(sizes, self.embedder, prompt)
                }
        else:
            formatted_inputs = {}

        # Cache formatted inputs for loss augmentations
        formatted_z = {}
        for aug in loss_augs:
            formatted_z[aug] = format_input(z, self.image_rep, aug)

        # Compute interpolation factor
        if i < interp_steps:
            t = i / interp_steps
            interp_losses = [prompt(formatted_inputs[prompt]['embeds'],
                                    formatted_inputs[prompt]['offsets'],
                                    formatted_inputs[prompt]['sizes'])[0] * (1 - t) for prompt in interp_prompts]
        else:
            t = 1
            interp_losses = [0]

        # Compute prompt losses
        prompt_losses = {}
        for prompt in prompts:
            loss = prompt(formatted_inputs[prompt]['embeds'],
                          formatted_inputs[prompt]['offsets'],
                          formatted_inputs[prompt]['sizes'])
            # Scale loss by interpolation factor
            loss[0].mul_(t)
            prompt_losses[prompt] = loss

        # Compute augmentation losses
        aug_losses = {}
        for aug in loss_augs:
            loss = aug(formatted_z[aug], self.image_rep)
            aug_losses[aug] = loss

        # Compute image losses
        image_augs = self.image_rep.image_loss()
        image_losses = {}
        for aug in image_augs:
            loss = aug(self.image_rep)
            image_losses[aug] = loss
            
        # Store initial weights if using adaptive weights
        if self.adaptive_weights:
            self._store_initial_weights(prompt_losses, aug_losses, image_losses)
            
        # Update weights adaptively if enabled - this now just calculates new weights
        # but doesn't apply them yet to avoid autograd errors
        self._update_loss_weights(i, prompt_losses, aug_losses, image_losses)

        # Aggregate losses
        total_loss = sum(loss[0] for loss in prompt_losses.values()) + \
                     sum(loss[0] for loss in aug_losses.values()) + \
                     sum(loss[0] for loss in image_losses.values()) + \
                     sum(interp_losses)

        # Prepare loss tracking
        if save_loss:
            loss_dict = {'TOTAL': float(total_loss)}
            loss_dict.update({str(k): float(v[0]) for k, v in prompt_losses.items()})
            loss_dict.update({str(k): float(v[0]) for k, v in aug_losses.items()})
            loss_dict.update({str(k): float(v[0]) for k, v in image_losses.items()})
            if not self.dataframe:
                self.dataframe = [pd.DataFrame(loss_dict, index=[i])]
            else:
                self.dataframe[0] = pd.concat([self.dataframe[0], pd.DataFrame(loss_dict, index=[i])])

        # First do the backward pass
        total_loss.backward()
        
        # Apply the optimizer step
        self.optimizer.step()
        
        # Now it's safe to apply weight updates after backward and optimizer steps
        if self.adaptive_weights:
            self._apply_weight_updates()
            
        self.image_rep.update()

        return {'TOTAL': float(total_loss)}
