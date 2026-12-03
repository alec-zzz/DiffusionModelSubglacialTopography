"""
diffusion.py -- STAGES 5-6: conditional diffusion model     (from Diffusion_Model.ipynb)
========================================================================================
STAGE 5  train_model()      learn to denoise bed patches GIVEN surface + observations
STAGE 6  sample_ensembles() draw N realizations per test patch

Inputs to the U-Net (4 channels, 32 x 32):
    [0] noisy bed           (what is being denoised)
    [1] surface elevation   (condition)
    [2] observed bed        (condition; 0 where there is no observation)
    [3] observation mask    (condition; 1 where observed)
Output (1 channel): the added noise (prediction='eps', default) or the clean bed ('x0').

Training targets = SGS realizations (complete grids that honour the radar and
the exposed rock). Each (patch, realization) pair is one training example.
Everything is scaled as the RESIDUAL from the geostatistical surface trend
(see ResidualScaler), so SGS and diffusion model the same quantity.

Changes from your original notebook, and why:
  * register_buffer for the noise schedule       -> fixes the CPU/MPS device error
  * skip-connection channel counts in up1/up2     -> the original would crash
  * 4 input channels                              -> conditional, not random beds
  * GroupNorm instead of BatchNorm                -> standard for diffusion; BatchNorm's
                                                     running stats behave badly at sampling
  * base_channels setting                         -> small model for the demo, full for real
  * random half-hiding of observations in training -> test patches have half their
                                                     data hidden, so training must see that too
  * enforce_observations at sampling               -> realizations match the data exactly
  * residual scaling (ResidualScaler)               -> values ~N(0, 1), the range diffusion
                                                     models are designed for
  * clipped x0 estimate at each sampling step       -> stops samples from blowing up

M4 (training that survives long runs), see D21-D23:
  * last.pt after EVERY epoch (atomic write) and automatic resume; a fingerprint
    of the settings + data refuses to resume a different run (--fresh overrides)
  * EMA of the weights (with warm-up) -> used for validation, best.pt, sampling
  * validation loss on val patches with FIXED noise -> comparable across epochs
  * gradient clipping; per-epoch reseeding so a resumed run is bit-identical
  * learning rate: short linear warm-up, then cosine decay to lr_min_frac x lr (D24)
  * targets scaled per item (no second copy of every realization in memory);
    n_realizations_per_patch uses the first n SGS realizations of each patch

M5 (sampling at scale), see D25:
  * DDIM: sample_steps < timesteps skips along a subset of noise levels with the
    same network (ddim_eta = 1 keeps DDPM-like spread); = timesteps is plain DDPM
  * observations enforced at every step in both samplers, copied back exactly
  * sample_patches(): several patches per GPU batch; patch i's noise comes from
    its own seed, so batching and chunking don't change its realizations
  * run_sampling(): chunked + resumable (chunking.run_chunked), like SGS
"""
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def get_device():
    """PyTorch device, chosen by the BEDML_DEVICE environment variable. Default: CPU.

      (unset) or cpu  CPU: works everywhere, bit-for-bit deterministic (tests rely on it)
      mps             Apple GPU (the published timings used it: export BEDML_DEVICE=mps)
      cuda            NVIDIA GPU
      auto            CUDA -> MPS -> CPU, whichever is available (the old default)

    CPU is the default because recent PyTorch builds abort the whole process on Apple
    GPUs under macOS 14 (an uncatchable Objective-C exception), so a GPU must be asked for.
    A requested GPU that is not available falls back to the CPU with a warning.
    """
    import os
    import warnings
    want = os.environ.get("BEDML_DEVICE", "cpu").strip().lower() or "cpu"
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if want == "auto":
        want = "cuda" if available["cuda"] else "mps" if available["mps"] else "cpu"
    if want == "cpu":
        return torch.device("cpu")
    if want not in available:
        raise ValueError(f"BEDML_DEVICE={want!r}: use cpu, mps, cuda or auto")
    if not available[want]:
        warnings.warn(f"BEDML_DEVICE={want} but {want} is not available here; using the CPU")
        return torch.device("cpu")
    return torch.device(want)


# ---------------------------------------------------------------------------
# Scaling: model the RESIDUAL from the surface trend, like SGS does
# ---------------------------------------------------------------------------
class ResidualScaler:
    """bed  <->  z = (bed - trend(surface)) / resid_std,   trend = a + b * surface

    Why not one global min/max (the first version)? A 16 km patch spans only a
    sliver of the Peninsula's 4 km elevation range, so the network had to model
    tiny values near one end of [-1, 1]; at high noise levels its clean-bed
    estimate hit the clip limit and samples stuck there. Residuals from the
    geostatistical trend are roughly N(0, 1) everywhere -- what diffusion models
    expect -- and SGS and diffusion now model exactly the same quantity.
    The surface channel is centred on each patch's mean (absolute height adds
    nothing the trend doesn't already carry) and divided by a global std.
    """
    def __init__(self, trend_a, trend_b, resid_std, surf_std):
        self.trend_a, self.trend_b = float(trend_a), float(trend_b)
        self.resid_std, self.surf_std = float(resid_std), float(surf_std)

    @classmethod
    def fit(cls, geo, sgs_train, surface):
        """geo: fitted GeoModel; sgs_train (N, R, H, W); surface (N, H, W)."""
        resid = sgs_train - geo.trend(surface)[:, None]
        anom = surface - surface.mean(axis=(1, 2), keepdims=True)
        return cls(geo.trend_a, geo.trend_b, np.nanstd(resid), max(np.std(anom), 1.0))

    def trend(self, surface):
        return self.trend_a + self.trend_b * surface

    def scale_bed(self, bed, surface):
        return (bed - self.trend(surface)) / self.resid_std

    def unscale_bed(self, z, surface):
        return z * self.resid_std + self.trend(surface)

    def scale_surface(self, surface):
        return (surface - surface.mean(axis=(-2, -1), keepdims=True)) / self.surf_std

    def state(self):
        return (self.trend_a, self.trend_b, self.resid_std, self.surf_std)


# ---------------------------------------------------------------------------
# Network (your U-Net, with the fixes listed above)
# ---------------------------------------------------------------------------
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        args = t[:, None].float() * freqs[None, :]
        return torch.cat((args.sin(), args.cos()), dim=-1)


class Block(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.time_mlp = nn.Linear(time_dim, out_ch)

    def forward(self, x, t):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + F.silu(self.time_mlp(t))[:, :, None, None]     # tell the block which noise level
        return F.silu(self.norm2(self.conv2(h)))


class UNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1, base_channels=64, time_dim=32):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4
        self.time_mlp = nn.Sequential(SinusoidalPositionEmbeddings(time_dim),
                                      nn.Linear(time_dim, time_dim * 4), nn.GELU(),
                                      nn.Linear(time_dim * 4, time_dim))
        self.conv0 = nn.Conv2d(in_channels, c1, 3, padding=1)
        self.down1 = Block(c1, c2, time_dim)                          # 32x32
        self.downsample1 = nn.Conv2d(c2, c2, 4, stride=2, padding=1)  # -> 16x16
        self.down2 = Block(c2, c3, time_dim)
        self.downsample2 = nn.Conv2d(c3, c3, 4, stride=2, padding=1)  # -> 8x8
        self.bottleneck1 = Block(c3, c3, time_dim)
        self.bottleneck2 = Block(c3, c3, time_dim)
        self.upsample1 = nn.ConvTranspose2d(c3, c2, 4, stride=2, padding=1)  # -> 16x16
        self.up1 = Block(c2 + c3, c2, time_dim)                       # + skip from down2
        self.upsample2 = nn.ConvTranspose2d(c2, c1, 4, stride=2, padding=1)  # -> 32x32
        self.up2 = Block(c1 + c2, c1, time_dim)                       # + skip from down1
        self.out_conv = nn.Conv2d(c1, out_channels, 1)

    def forward(self, x, t):
        t = self.time_mlp(t)
        h1 = self.down1(self.conv0(x), t)
        h2 = self.down2(self.downsample1(h1), t)
        h = self.bottleneck2(self.bottleneck1(self.downsample2(h2), t), t)
        h = self.up1(torch.cat([self.upsample1(h), h2], 1), t)
        h = self.up2(torch.cat([self.upsample2(h), h1], 1), t)
        return self.out_conv(h)


# ---------------------------------------------------------------------------
# DDPM noise process
# ---------------------------------------------------------------------------
def make_betas(timesteps, schedule="cosine"):
    """Noise schedule. 'linear' = your original; 'cosine' (Nichol & Dhariwal 2021) destroys
    information more gradually, which works better with few steps and small datasets."""
    if schedule == "linear":
        scale = 1000 / timesteps
        return torch.linspace(scale * 1e-4, scale * 0.02, timesteps)
    s = 0.008
    f = torch.cos((torch.linspace(0, timesteps, timesteps + 1) / timesteps + s) / (1 + s) * math.pi / 2) ** 2
    return (1 - f[1:] / f[:-1]).clamp(max=0.999)


class GaussianDiffusion(nn.Module):
    """prediction = 'eps': network predicts the added noise (your original, standard DDPM).
                        The default: with residual scaling it trains well and keeps
                        realistic spread between realizations.
    prediction = 'x0' : network predicts the clean bed directly. Easier to train, but
                        tends to collapse every realization toward the mean, which
                        defeats the point of an ensemble. Kept as an option to test."""
    def __init__(self, model, timesteps=1000, schedule="cosine", prediction="eps"):
        super().__init__()
        self.model, self.timesteps = model, timesteps
        self.schedule, self.prediction = schedule, prediction
        betas = make_betas(timesteps, schedule)
        alphas = 1 - betas
        self.register_buffer("betas", betas)                       # buffers follow .to(device)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", torch.cumprod(alphas, 0))

    def q_sample(self, x0, t, noise):
        a = self.alphas_cumprod[t].sqrt()[:, None, None, None]
        b = (1 - self.alphas_cumprod[t]).sqrt()[:, None, None, None]
        return a * x0 + b * noise

    def training_loss(self, x0, cond, t=None, noise=None, reduction="mean"):
        """MSE between the network output and its target at random noise levels t.
        Validation passes FIXED t and noise (M4), so its loss is comparable across epochs."""
        if t is None:
            t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        if noise is None:
            noise = torch.randn_like(x0)
        pred = self.model(torch.cat([self.q_sample(x0, t, noise), cond], 1), t)
        return F.mse_loss(pred, noise if self.prediction == "eps" else x0, reduction=reduction)

    @torch.no_grad()
    def sample(self, cond, enforce_observations=True, steps=None, eta=1.0, noise_fn=None, callback=None):
        """cond (N, 3, H, W) -> N realizations (N, 1, H, W), in scaled units.

        steps = None or timesteps -> the full DDPM chain (every noise level).
        steps < timesteps         -> DDIM (M5): skip along an evenly spaced subset of
                                     noise levels; eta = 1 keeps DDPM-like randomness
                                     (ensemble spread), eta = 0 is deterministic.
        noise_fn(shape) supplies every random draw (default: torch.randn on the
        device); the batched sampler passes one that draws each patch's noise from
        that patch's own seed, so results don't depend on batching.
        callback(k, x, x0) (DDIM only; poster figure 12) sees the state after step k
        (k = -1: the starting noise, x0 = None) and the clean-bed estimate of step k.
        """
        if steps is None or int(steps) >= self.timesteps:
            if callback is not None:
                raise ValueError("callback is only supported for DDIM (steps < timesteps)")
            return self._ddpm_sample(cond, enforce_observations, noise_fn)
        return self.ddim_sample(cond, enforce_observations, int(steps), eta, noise_fn, callback)

    def _noise(self, noise_fn, like_shape, device):
        return noise_fn(like_shape) if noise_fn is not None else torch.randn(like_shape, device=device)

    @torch.no_grad()
    def _ddpm_sample(self, cond, enforce_observations=True, noise_fn=None):
        """Full DDPM chain. Each step estimates the clean bed x0 from the network
        output, clips it to +-5 standard deviations (a safety net against blow-ups),
        then steps to the posterior q(x_{t-1} | x_t, x0)."""
        n, _, h, w = cond.shape
        obs, obs_mask = cond[:, 1:2], cond[:, 2:3]
        shape = (n, 1, h, w)
        x = self._noise(noise_fn, shape, cond.device)
        ac = self.alphas_cumprod
        for i in reversed(range(self.timesteps)):
            t = torch.full((n,), i, device=cond.device, dtype=torch.long)
            out = self.model(torch.cat([x, cond], 1), t)
            ac_t = ac[i]
            ac_prev = ac[i - 1] if i > 0 else torch.tensor(1.0, device=cond.device)
            beta_t = self.betas[i]
            x0 = out if self.prediction == "x0" else (x - (1 - ac_t).sqrt() * out) / ac_t.sqrt()
            x0 = x0.clamp(-5, 5)          # residuals are ~N(0, 1); this only stops blow-ups
            mean = (beta_t * ac_prev.sqrt() / (1 - ac_t)) * x0 + \
                   ((1 - ac_prev) * self.alphas[i].sqrt() / (1 - ac_t)) * x
            if i > 0:
                var = beta_t * (1 - ac_prev) / (1 - ac_t)
                x = mean + var.sqrt() * self._noise(noise_fn, shape, cond.device)
            else:
                x = mean
            if enforce_observations:
                # Put the observations back, noised to the current level (RePaint-style).
                target = obs if i == 0 else self.q_sample(obs, t - 1, self._noise(noise_fn, shape, cond.device))
                x = torch.where(obs_mask > 0, target, x)
        return x

    def ddim_timesteps(self, steps):
        """Evenly spaced noise levels from timesteps-1 down to 0 (descending, unique)."""
        ts = np.unique(np.linspace(0, self.timesteps - 1, int(steps)).round().astype(int))[::-1]
        return [int(t) for t in ts]

    @torch.no_grad()
    def ddim_sample(self, cond, enforce_observations=True, steps=50, eta=1.0, noise_fn=None, callback=None):
        """DDIM (Song et al. 2021) on a subset of noise levels, same trained network.

        From level t to the next level s:  x_s = sqrt(a_s) x0 + sqrt(1 - a_s - sigma^2) eps + sigma z,
        sigma = eta * sqrt((1 - a_s)/(1 - a_t) * (1 - a_t/a_s)). With every level and eta = 1
        this is exactly the DDPM step above (tested). Observations are enforced after every
        step exactly as in DDPM: noised to level s, and copied in clean at the end.
        """
        n, _, h, w = cond.shape
        obs, obs_mask = cond[:, 1:2], cond[:, 2:3]
        shape = (n, 1, h, w)
        x = self._noise(noise_fn, shape, cond.device)
        ac = self.alphas_cumprod
        ts = self.ddim_timesteps(steps)
        if callback is not None:
            callback(-1, x, None)
        for k, i in enumerate(ts):
            s_lvl = ts[k + 1] if k + 1 < len(ts) else -1          # -1 = the clean bed
            t = torch.full((n,), i, device=cond.device, dtype=torch.long)
            out = self.model(torch.cat([x, cond], 1), t)
            ac_t = ac[i]
            ac_s = ac[s_lvl] if s_lvl >= 0 else torch.tensor(1.0, device=cond.device)
            x0 = out if self.prediction == "x0" else (x - (1 - ac_t).sqrt() * out) / ac_t.sqrt()
            x0 = x0.clamp(-5, 5)
            eps = (x - ac_t.sqrt() * x0) / (1 - ac_t).sqrt()      # consistent with the clipped x0
            if s_lvl >= 0:
                sigma = eta * ((1 - ac_s) / (1 - ac_t) * (1 - ac_t / ac_s)).clamp(min=0).sqrt()
                x = ac_s.sqrt() * x0 + (1 - ac_s - sigma ** 2).clamp(min=0).sqrt() * eps
                x = x + sigma * self._noise(noise_fn, shape, cond.device)
            else:
                x = x0
            if enforce_observations:
                if s_lvl < 0:
                    target = obs
                else:
                    ts_s = torch.full((n,), s_lvl, device=cond.device, dtype=torch.long)
                    target = self.q_sample(obs, ts_s, self._noise(noise_fn, shape, cond.device))
                x = torch.where(obs_mask > 0, target, x)
            if callback is not None:
                callback(k, x, x0)
        return x


# ---------------------------------------------------------------------------
# Training data: (patch, SGS realization) pairs
# ---------------------------------------------------------------------------
class TrainingPairs(Dataset):
    """Item k = (patch i, realization j) with k = i * R + j.

    Targets are scaled one item at a time from the SGS array in metres (M4), so no
    second, scaled copy of all realizations is held in memory. `n_per_patch` uses
    only the FIRST n realizations of each patch (deadline setting: 10 of 20); the
    first n are always the same ones, so resumed runs see identical data.
    """
    def __init__(self, patches, sims, scaler, augment=True, hide_prob=0.5, n_per_patch=None):
        N, R, H, W = sims.shape
        if n_per_patch is not None and int(n_per_patch) > R:
            raise ValueError(f"n_realizations_per_patch={n_per_patch} but the SGS file has only {R} per patch")
        self.R = R if n_per_patch is None else int(n_per_patch)
        self.sims = sims                                         # metres, NOT copied
        surf = patches["surface"]
        self.trend = scaler.trend(surf).astype(np.float32)       # (N, H, W): small
        self.resid_std = np.float32(scaler.resid_std)
        self.surface = scaler.scale_surface(surf).astype(np.float32)
        obs = patches["cond_bed"]
        self.obs = np.where(np.isfinite(obs), scaler.scale_bed(obs, surf), 0).astype(np.float32)
        self.mask = np.isfinite(obs).astype(np.float32)
        self.augment, self.hide_prob = augment, hide_prob

    def __len__(self):
        return len(self.sims) * self.R

    def target(self, k):
        i, j = divmod(k, self.R)
        return ((self.sims[i, j] - self.trend[i]) / self.resid_std).astype(np.float32)

    def __getitem__(self, k):
        i = k // self.R
        obs, mask = self.obs[i].copy(), self.mask[i].copy()
        if self.augment and np.random.rand() < self.hide_prob:     # mimic test-time hidden half
            h = obs.shape[0] // 2
            sl = [np.s_[:, :h], np.s_[:, h:], np.s_[:h, :], np.s_[h:, :]][np.random.randint(4)]
            obs[sl], mask[sl] = 0, 0
        stack = np.stack([self.target(k), self.surface[i], obs, mask])
        if self.augment:                                            # 8 rotations/flips
            stack = np.rot90(stack, np.random.randint(4), axes=(1, 2))
            if np.random.rand() < 0.5:
                stack = stack[:, :, ::-1]
        stack = torch.from_numpy(np.ascontiguousarray(stack))
        return stack[:1], stack[1:]


def make_condition(patches, scaler):
    """Condition tensor (N, 3, H, W) for sampling: surface, visible obs, mask."""
    obs, surf = patches["cond_bed"], patches["surface"]
    return torch.from_numpy(np.stack([
        scaler.scale_surface(surf),
        np.where(np.isfinite(obs), scaler.scale_bed(obs, surf), 0),
        np.isfinite(obs)], axis=1).astype(np.float32))


# ---------------------------------------------------------------------------
# M4: EMA weights, fixed-noise validation, checkpoints that survive a crash
# ---------------------------------------------------------------------------
class EMA:
    """Exponential moving average of the network weights (used for sampling and best.pt).

    Raw weights jump around from batch to batch; their running average gives
    smoother, usually better samples. Warm-up: decay = min(ema_decay,
    (1 + step) / (10 + step)), so early on the average follows the model
    closely instead of staying stuck near the random initial weights
    (step 0: 0.1, step 90: 0.91, step 990: 0.99, then capped at ema_decay).
    """
    def __init__(self, model, decay=0.999):
        self.decay, self.step = float(decay), 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def current_decay(self):
        return min(self.decay, (1 + self.step) / (10 + self.step))

    @torch.no_grad()
    def update(self, model):
        d = self.current_decay()
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)
        self.step += 1

    def copy_to(self, model):
        model.load_state_dict(self.shadow)

    def state_dict(self):
        return {"decay": self.decay, "step": self.step, "shadow": self.shadow}

    def load_state_dict(self, state):
        self.decay, self.step = float(state["decay"]), int(state["step"])
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}


class FixedValSet:
    """Validation items with noise levels t and noise drawn ONCE from a fixed seed.

    The training loss uses fresh random t and noise every batch, so it jitters;
    with everything fixed here, a lower val loss means a better model, not luckier
    noise. No augmentation and no hidden half: the val patches as they are.
    """
    def __init__(self, pairs, timesteps, seed):
        items = [pairs[k] for k in range(len(pairs))]
        self.x0 = torch.stack([a for a, _ in items])
        self.cond = torch.stack([c for _, c in items])
        g = torch.Generator().manual_seed(int(seed))
        self.t = torch.randint(0, timesteps, (len(items),), generator=g)
        self.noise = torch.randn(self.x0.shape, generator=g)

    def __len__(self):
        return len(self.x0)


@torch.no_grad()
def fixed_val_loss(diffusion, valset, batch_size=64):
    """Mean squared error over every pixel of every val item (independent of batch size)."""
    device = next(diffusion.parameters()).device
    diffusion.model.eval()
    total, count = 0.0, 0
    for s in range(0, len(valset), batch_size):
        sl = slice(s, s + batch_size)
        err = diffusion.training_loss(valset.x0[sl].to(device), valset.cond[sl].to(device),
                                      valset.t[sl].to(device), valset.noise[sl].to(device), reduction="sum")
        total += float(err); count += valset.x0[sl].numel()
    return total / count


# Settings that change what the network learns. A checkpoint made with different
# values must not be resumed. `epochs` is left out on purpose: raising it lets a
# finished run continue for more epochs (D21).
FINGERPRINT_KEYS = ("base_channels", "timesteps", "schedule", "prediction", "batch_size", "lr", "seed",
                    "ema_decay", "grad_clip", "n_realizations_per_patch",
                    "lr_schedule", "lr_warmup_steps", "lr_min_frac")


def training_settings(cfg, train, sims, scaler, augment, n_val, steps_per_epoch=None):
    d = cfg["diffusion"]
    s = {k: d.get(k, DEFAULTS.get(k)) for k in FINGERPRINT_KEYS}
    s.update({"n_patches": int(len(sims)), "sgs_shape": list(sims.shape), "augment": bool(augment),
              "steps_per_epoch": steps_per_epoch,
              "n_val_items": int(n_val), "scaler": [round(v, 6) for v in scaler.state()],
              "data_fingerprint": _data_fingerprint(train, sims)})
    return s


def _data_fingerprint(train, sims):
    import hashlib
    h = hashlib.sha1()
    for a in (train["surface"], train["cond_bed"], sims[:, :1]):     # first realization is enough
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]


def fingerprint(settings):
    """Hash of the settings. Unset (None) entries are left out, so adding a new
    optional setting to the code doesn't invalidate checkpoints made before it."""
    import hashlib, json
    kept = {k: v for k, v in settings.items() if v is not None}
    return hashlib.sha1(json.dumps(kept, sort_keys=True).encode()).hexdigest()[:12]


def settings_diff(old, new):
    """{key: (old, new)} for every setting that differs (None = not recorded)."""
    return {k: (old.get(k), new.get(k)) for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)}


DEFAULTS = {"ema_decay": 0.999, "grad_clip": 1.0, "n_realizations_per_patch": None, "best_by": "val_loss",
            "lr_schedule": "constant", "lr_warmup_steps": 0, "lr_min_frac": 0.1}


def lr_factor(step, total_steps, schedule="cosine", warmup_steps=0, min_frac=0.1):
    """Learning-rate multiplier at optimizer step `step` (0-based).

    'cosine': linear warm-up from ~0 to 1 over `warmup_steps` (big early updates
    from random weights are the least reliable), then a cosine curve from 1 down
    to `min_frac` at the last step. Small steps at the end let the weights settle
    instead of jittering around the minimum (D24). 'constant': always 1.
    """
    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError(f"lr_schedule must be 'cosine' or 'constant', got {schedule!r}")
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * progress))


def _atomic_torch_save(obj, path):
    """torch.save to path.tmp, then rename: last.pt is never half-written."""
    import os
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_csv(df, path):
    import os
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _arch(diffusion, base_channels):
    return {"timesteps": diffusion.timesteps, "schedule": diffusion.schedule,
            "prediction": diffusion.prediction, "base_channels": base_channels}


def _reseed(seed, epoch, loader_gen):
    """Every epoch starts from its own seed, so epoch e is identical whether the run
    went straight through or was killed and resumed before it (invariant 5)."""
    s = int(seed) * 1000 + int(epoch)
    torch.manual_seed(s); np.random.seed(s % 2**32); loader_gen.manual_seed(s)


def _fmt(seconds):
    from .sgs_runner import _fmt as f
    return f(seconds)


def train_model(train, sgs_train, geo, cfg, ckpt_dir=None, val=None, sgs_val=None, fresh=False,
                epochs=None, augment=True, steps_per_epoch=None, log=print):
    """Train the conditional DDPM. Returns (diffusion, scaler, train_losses).

    With ckpt_dir (M4), after EVERY epoch it writes, atomically:
      last.pt   everything needed to continue (model, EMA, optimizer, epoch, RNG
                states, scaler, fingerprint, loss history)
      best.pt   EMA weights of the best epoch (lowest val loss; train loss if
                there is no val split)
      loss.csv  epoch, train_loss, val_loss, seconds
    If last.pt exists and was made with the same settings and data, training
    resumes after its last finished epoch; fresh=True deletes the three files first.
    The returned diffusion holds the RAW weights; diffusion.ema holds the EMA.
    steps_per_epoch (overfit check): draw that many random batches per epoch
    instead of one pass over the data -- 10 patches x 4 realizations is less
    than two batches, so an "epoch" would otherwise be a single optimizer step.
    """
    import pandas as pd
    from pathlib import Path
    d = cfg["diffusion"]
    epochs = int(d["epochs"] if epochs is None else epochs)
    ema_decay = float(d.get("ema_decay", DEFAULTS["ema_decay"]))
    grad_clip = d.get("grad_clip", DEFAULTS["grad_clip"])
    n_per = d.get("n_realizations_per_patch", DEFAULTS["n_realizations_per_patch"])
    best_by = d.get("best_by", DEFAULTS["best_by"])
    device = get_device()

    scaler = ResidualScaler.fit(geo, sgs_train[:, :n_per] if n_per else sgs_train, train["surface"])
    pairs = TrainingPairs(train, sgs_train, scaler, augment=augment, n_per_patch=n_per)
    if len(pairs) == 0:
        raise ValueError("no training pairs: patches_train / sgs_train are empty")
    valset = None
    if val is not None and sgs_val is not None and len(sgs_val):
        valset = FixedValSet(TrainingPairs(val, sgs_val, scaler, augment=False,
                                           n_per_patch=min(n_per or sgs_val.shape[1], sgs_val.shape[1])),
                             d["timesteps"], d["seed"])
    if best_by == "val_loss" and valset is None:
        log("  no val split: best.pt is chosen by TRAIN loss instead (the demo has no val box)")

    # drop_last skips a ragged final batch, but with fewer pairs than one batch
    # (a --max-patches dry run) it would skip everything and train on nothing.
    # So the batch is never larger than the data; full runs are unaffected (M1).
    loader_gen = torch.Generator()
    batch = min(d["batch_size"], len(pairs))
    if steps_per_epoch:
        from torch.utils.data import RandomSampler
        sampler = RandomSampler(pairs, replacement=True, num_samples=int(steps_per_epoch) * batch,
                                generator=loader_gen)
        loader = DataLoader(pairs, batch_size=batch, sampler=sampler, drop_last=True, num_workers=0)
    else:
        loader = DataLoader(pairs, batch_size=batch, shuffle=True,
                            drop_last=True, generator=loader_gen, num_workers=0)
    torch.manual_seed(d["seed"]); np.random.seed(d["seed"])
    unet = UNet(base_channels=d["base_channels"]).to(device)
    diffusion = GaussianDiffusion(unet, d["timesteps"], d.get("schedule", "cosine"),
                                  d.get("prediction", "eps")).to(device)
    opt = torch.optim.AdamW(unet.parameters(), lr=d["lr"])
    # The schedule spans the CURRENT epochs setting. Raising epochs later re-stretches
    # the remaining curve (the lr steps back up a little), which is fine for "train longer".
    sched_kind = d.get("lr_schedule", DEFAULTS["lr_schedule"])
    warm = int(d.get("lr_warmup_steps", DEFAULTS["lr_warmup_steps"]) or 0)
    min_frac = float(d.get("lr_min_frac", DEFAULTS["lr_min_frac"]))
    total_steps = epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: lr_factor(step, total_steps, sched_kind, warm, min_frac))
    ema = EMA(unet, ema_decay)
    ema_unet = UNet(base_channels=d["base_channels"]).to(device)          # holds EMA weights for val
    ema_diffusion = GaussianDiffusion(ema_unet, d["timesteps"], diffusion.schedule, diffusion.prediction).to(device)

    settings = training_settings(cfg, train, sgs_train, scaler, augment, len(valset) if valset else 0,
                                 steps_per_epoch)
    fp = fingerprint(settings)
    history, start_epoch, best = [], 0, float("inf")
    if ckpt_dir is not None:
        ckpt_dir = Path(ckpt_dir); ckpt_dir.mkdir(parents=True, exist_ok=True)
        last, best_path, csv = ckpt_dir / "last.pt", ckpt_dir / "best.pt", ckpt_dir / "loss.csv"
        for leftover in ckpt_dir.glob("*.tmp"):
            leftover.unlink()
        if fresh:
            for f in (last, best_path, csv):
                f.unlink(missing_ok=True)
        if last.exists():
            ck = torch.load(last, map_location="cpu", weights_only=False)
            if ck["fingerprint"] != fp:
                changed = settings_diff(ck.get("settings", {}), settings) or \
                    "(no recorded setting differs: the checkpoint comes from an older version of the code)"
                raise RuntimeError(f"{last} was made with different settings/data {changed} (old, new).\n"
                                   f"Rerun with --fresh to delete the checkpoints and train from scratch.")
            unet.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])         # step count -> lr continues where it was
            ema.load_state_dict({**ck["ema"], "shadow": {k: v.to(device) for k, v in ck["ema"]["shadow"].items()}})
            history, start_epoch, best = ck["history"], ck["epoch"], ck["best"]
            log(f"  resuming from {last.name}: {start_epoch} epochs done"
                + (f", continuing at epoch {start_epoch + 1}" if start_epoch < epochs else ""))

    log(f"device={device} | pairs={len(pairs)} ({len(sgs_train)} patches x {pairs.R} realizations) "
        f"| val items={len(valset) if valset else 0} | parameters={sum(p.numel() for p in unet.parameters()):,} "
        f"| epochs {epochs} x {len(loader)} steps | EMA {ema_decay} | grad clip {grad_clip} "
        f"| lr {d['lr']} {sched_kind}" + (f" (warm-up {warm} steps, down to {min_frac:g}x)" if sched_kind == "cosine" else ""))
    if start_epoch >= epochs:
        log(f"  already trained {start_epoch}/{epochs} epochs: nothing to do (raise diffusion.epochs to continue)")

    session = []
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        _reseed(d["seed"], epoch, loader_gen)
        unet.train(); total = 0.0
        for target, cond in loader:
            target, cond = target.to(device), cond.to(device)
            opt.zero_grad()
            loss = diffusion.training_loss(target, cond)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(unet.parameters(), float(grad_clip))
            opt.step(); scheduler.step(); ema.update(unet)
            total += loss.item()
        train_loss = total / len(loader)
        ema.copy_to(ema_unet)
        val_loss = fixed_val_loss(ema_diffusion, valset) if valset is not None else float("nan")
        seconds = time.time() - t0
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "seconds": seconds,
                        "lr": opt.param_groups[0]["lr"]})
        score = val_loss if (best_by == "val_loss" and valset is not None) else train_loss
        improved = score < best
        if improved:
            best = score

        if ckpt_dir is not None:
            arch = _arch(diffusion, d["base_channels"])
            if improved:
                _atomic_torch_save({**arch, "model": {k: v.cpu() for k, v in ema.shadow.items()},
                                    "weights": "ema", "scaler": scaler.state(), "epoch": epoch + 1,
                                    "score": score, "best_by": best_by if valset is not None else "train_loss",
                                    "fingerprint": fp}, best_path)
            _atomic_torch_save({**arch, "model": unet.state_dict(), "ema": ema.state_dict(),
                                "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
                                "epoch": epoch + 1, "history": history,
                                "best": best, "scaler": scaler.state(), "fingerprint": fp,
                                "settings": settings,
                                "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                                        "loader": loader_gen.get_state()}}, last)
            _atomic_csv(pd.DataFrame(history), csv)

        session.append(seconds)
        left = np.mean(session) * (epochs - epoch - 1)
        vtxt = f" | val {val_loss:.4f}" if valset is not None else ""
        log(f"  epoch {epoch + 1}/{epochs} | train {train_loss:.4f}{vtxt}{' (best)' if improved else ''} "
            f"| lr {opt.param_groups[0]['lr']:.2e} | {seconds:.1f}s/epoch | ETA {_fmt(left)}")

    diffusion.ema = ema
    return diffusion, scaler, [h["train_loss"] for h in history]


def ema_copy(diffusion):
    """A second GaussianDiffusion carrying the EMA weights of a trained one."""
    unet = UNet(base_channels=diffusion.model.conv0.out_channels)
    unet.load_state_dict({k: v.cpu() for k, v in diffusion.ema.shadow.items()})
    return GaussianDiffusion(unet, diffusion.timesteps, diffusion.schedule,
                             diffusion.prediction).to(next(diffusion.parameters()).device)


def save_checkpoint(path, diffusion, scaler, cfg):
    """Single-file checkpoint of the RAW weights (pre-M4 format; still readable)."""
    torch.save({"model": diffusion.model.state_dict(), "timesteps": diffusion.timesteps,
                "schedule": diffusion.schedule, "prediction": diffusion.prediction,
                "base_channels": cfg["diffusion"]["base_channels"],
                "scaler": scaler.state()}, path)


def load_checkpoint(path, use_ema=True):
    """Read best.pt, last.pt or the old diffusion.pt -> (diffusion, scaler).
    best.pt stores EMA weights; for last.pt, use_ema picks EMA (default) or raw."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    unet = UNet(base_channels=ck["base_channels"])
    state = ck["ema"]["shadow"] if (use_ema and "ema" in ck) else ck["model"]
    unet.load_state_dict({k: v.cpu() for k, v in state.items()})
    diffusion = GaussianDiffusion(unet, ck["timesteps"], ck["schedule"], ck["prediction"]).to(get_device())
    # Which weights these are (M5: recorded in the sampling manifest, so chunks made
    # with an older checkpoint are never mixed with chunks from a newer one)
    diffusion.checkpoint_info = {"file": Path(path).name, "epoch": ck.get("epoch"),
                                 "fingerprint": ck.get("fingerprint"),
                                 "score": None if ck.get("score") is None else float(ck["score"]),
                                 "weights": "ema" if (use_ema and "ema" in ck) or ck.get("weights") == "ema" else "raw"}
    return diffusion, ResidualScaler(*ck["scaler"])


def sample_seed(cfg, split, i):
    """Seed of patch i's diffusion noise: diffusion.seed + the split's seed base + i
    (same bases as SGS: train 0, test 500,000,000, val 600,000,000)."""
    from .sgs_runner import seed_base
    return int(cfg["diffusion"]["seed"]) + seed_base(split) + int(i)


def sample_patches(diffusion, scaler, patches, idx, n_real, steps=None, eta=1.0,
                   enforce_observations=True, seed_of=None, batch_patches=1):
    """Realizations (len(idx), n_real, H, W) in metres for the patches in `idx`.

    M5 batching: `batch_patches` patches x n_real copies go through the U-Net
    together (e.g. 8 x 50 = 400 small images), which keeps the GPU busy.
    seed_of(i) -> seed: patch i's noise then comes from its own random generator
    (drawn on the CPU, moved to the GPU), so patch i gives the same realizations
    whatever batch or chunk it lands in (determinism, invariant 5). Without
    seed_of, the global torch random state is used (pre-M5 behaviour).
    Hard data are copied back exactly at the end, like SGS (invariant 6).
    """
    device = next(diffusion.parameters()).device
    diffusion.model.eval()
    idx = [int(i) for i in idx]
    cond_all = make_condition({k: patches[k] for k in ("cond_bed", "surface")}, scaler)
    out = []
    for b0 in range(0, len(idx), batch_patches):
        b = idx[b0:b0 + batch_patches]
        c = torch.cat([cond_all[i:i + 1].repeat(n_real, 1, 1, 1) for i in b]).to(device)
        noise_fn = None
        if seed_of is not None:
            gens = [torch.Generator().manual_seed(int(seed_of(i))) for i in b]

            def noise_fn(shape, gens=gens):
                return torch.cat([torch.randn((n_real,) + tuple(shape[1:]), generator=g)
                                  for g in gens]).to(device)
        z = diffusion.sample(c, enforce_observations, steps=steps, eta=eta,
                             noise_fn=noise_fn).cpu().numpy()[:, 0]
        for j, i in enumerate(b):
            bed = scaler.unscale_bed(z[j * n_real:(j + 1) * n_real], patches["surface"][i])
            known = np.isfinite(patches["cond_bed"][i])
            bed[:, known] = patches["cond_bed"][i][known]          # exact data, like SGS
            out.append(bed)
    return np.stack(out).astype(np.float32)


def denoising_trajectory(diffusion, scaler, patches, i, n_real, seed, steps, eta=1.0, realization=0,
                         keep=None, enforce_observations=True):
    """Poster figure 12: the DDIM chain of one realization of patch i, in metres.

    Runs the same batch as sample_patches (n_real copies, noise from the patch's own
    seed), so the last state reproduces saved realization `realization` (up to
    GPU rounding). keep: step indices to record (-1 = starting noise; default
    -1, 9, 24, 49, 74, steps-1). Returns (keep, states (K, H, W), estimates (K, H, W),
    final (H, W) with the visible radar copied in exactly). estimates[k] is the
    clean-bed estimate made at that step (NaN for the starting noise)."""
    device = next(diffusion.parameters()).device
    diffusion.model.eval()
    keep = list(keep) if keep is not None else [-1] + [k for k in (9, 24, 49, 74) if k < steps - 1] + [steps - 1]
    c = make_condition({k: patches[k][i:i + 1] for k in ("cond_bed", "surface")}, scaler).repeat(n_real, 1, 1, 1)
    gen = torch.Generator().manual_seed(int(seed))

    def noise_fn(shape):
        return torch.randn((n_real,) + tuple(shape[1:]), generator=gen).to(device)

    rec = {}

    def cb(k, x, x0):
        if k in keep:
            rec[k] = (x[realization, 0].cpu().numpy(), None if x0 is None else x0[realization, 0].cpu().numpy())

    z = diffusion.sample(c.to(device), enforce_observations, steps=steps, eta=eta, noise_fn=noise_fn,
                         callback=cb).cpu().numpy()[realization, 0]
    surf = patches["surface"][i]
    states = np.stack([scaler.unscale_bed(rec[k][0], surf) for k in keep])
    est = np.stack([np.full(surf.shape, np.nan) if rec[k][1] is None else scaler.unscale_bed(rec[k][1], surf)
                    for k in keep])
    final = scaler.unscale_bed(z, surf)
    known = np.isfinite(patches["cond_bed"][i])
    final[known] = patches["cond_bed"][i][known]
    return keep, states.astype(np.float32), est.astype(np.float32), final.astype(np.float32)


def sample_ensembles(diffusion, scaler, patches, n_real, enforce_observations=True, log=print,
                     steps=None, eta=1.0, seed_of=None, batch_patches=1):
    """(N, n_real, H, W) realizations in metres for every patch (see sample_patches)."""
    start = time.time()
    out = sample_patches(diffusion, scaler, patches, range(len(patches["surface"])), n_real, steps, eta,
                         enforce_observations, seed_of, batch_patches)
    log(f"  sampled {len(out)} patches x {n_real} realizations in {time.time() - start:.0f}s")
    return out


# ---------------------------------------------------------------------------
# M5: chunked, resumable sampling of a whole split (stage 6)
# ---------------------------------------------------------------------------
def patch_fingerprint(patches):
    """Short code that changes if the input patches change."""
    import hashlib
    h = hashlib.sha1()
    for key in ["surface", "cond_bed"]:
        h.update(np.ascontiguousarray(patches[key]).tobytes())
    return h.hexdigest()[:12]


def sampling_settings(cfg, steps=None):
    """The sampling settings for one run, read from cfg['diffusion']."""
    d = cfg["diffusion"]
    steps = int(steps if steps is not None else d.get("sample_steps") or d["timesteps"])
    bp = int(d.get("sample_batch_patches") or 1)
    cs = int(d.get("sample_chunk_size") or bp)
    if cs % bp:
        raise ValueError(f"diffusion.sample_chunk_size ({cs}) must be a multiple of "
                         f"sample_batch_patches ({bp}), so resumed chunks are batched identically")
    return {"steps": steps, "eta": float(d.get("ddim_eta", 1.0)), "batch_patches": bp, "chunk_size": cs,
            "n_realizations": int(d["n_realizations"]), "enforce_observations": bool(d["enforce_observations"])}


def run_sampling(diffusion, scaler, patches, cfg, split, folder, steps=None, fresh=False, log=print):
    """Sample every patch of a split in chunks (chunking.run_chunked), resuming
    from finished chunks. Returns (sims (N, R, H, W) metres, seconds per realization)."""
    from . import chunking
    st = sampling_settings(cfg, steps)
    steps = min(st["steps"], diffusion.timesteps)
    N = len(patches["surface"])
    settings = {"split": split, "n_patches": N, **st, "steps": steps,
                "timesteps": diffusion.timesteps, "seed": int(cfg["diffusion"]["seed"]),
                "checkpoint": getattr(diffusion, "checkpoint_info", None),
                "input_fingerprint": patch_fingerprint(patches)}
    kind = "DDPM" if steps >= diffusion.timesteps else f"DDIM eta={st['eta']}"
    log(f"  {split}: {N} patches x {st['n_realizations']} realizations, {steps} steps ({kind}), "
        f"{st['batch_patches']} patches per batch, chunks of {st['chunk_size']} -> {folder}")

    def job(start, end):
        sims = sample_patches(diffusion, scaler, patches, range(start, end), st["n_realizations"], steps,
                              st["eta"], st["enforce_observations"],
                              seed_of=lambda i: sample_seed(cfg, split, i), batch_patches=st["batch_patches"])
        return {"sims": sims}

    merged, seconds = chunking.run_chunked(job, N, folder, settings, st["chunk_size"], log=log,
                                           fresh=fresh, label=f"{split} {steps} steps")
    sims = merged["sims"]
    return sims, seconds / sims[:, :, 0, 0].size
