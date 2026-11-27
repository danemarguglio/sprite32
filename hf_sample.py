"""Sample PNG grids from a run trained by hf_train.py.

    .venv/bin/python hf_sample.py RUN_DIR --weights ema0.9999 --prompts "red heart icon" "green sword"
    .venv/bin/python hf_sample.py RUN_DIR --images data_v13/openmoji/1F600.png ...  # prompts from sidecars,
                                                                              # real image as row 0
Grid layout: one column per prompt, one row per seed.
Guidance: CFG against the encoded "" branch, optional guidance interval
(Kynkaenniemi et al. 2024) and autoguidance (--guide_weights: a weaker UNet run
with the same prompt replaces the unconditional branch, Karras et al. 2024).

Off by default, so that the benchmarks sample what they always did:
  --guide_cfg W   with --guide_weights: text CFG on top of autoguidance (Karras et al. 2024, eq. 6)
  --rewrite       put the prompts into the training-caption form first (scripts/prompt_rewrite.py)
  --snap          palette snap for pixel-art prompts: K colours, hard alpha, no stray colours (palette_snap)
Measured 2026-11-25 (scripts/bench_hit.py, 231 prompts x 8 seeds): none of the three changes the hit rate.
Autoguidance from the 25k-step export at 1.5 with --guide_cfg 3 gives cleaner pixel art (median 73 -> 47
colours) for a third UNet pass; without text CFG it loses 5 points of hit rate. --snap takes pixel-art samples
from a median of 73 colours to 8 (real 32 px pixel art: 7) and leaves rendered text as readable as it was;
--snap_steps gives the same result as the snap at the end.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import hf_common
from hf_common import CATEGORIES, add_labels, build_scheduler, load_run_meta, null_labels, pick_device, to_pil_grid


def karras_sigmas(num_steps, sigma_min=0.002, sigma_max=80.0, rho=7.0, device="cpu"):
    """EDM (Karras et al. 2022) sigma schedule: num_steps sigmas + a final 0."""
    i = torch.arange(num_steps, dtype=torch.float32, device=device)
    s = (sigma_max ** (1 / rho) + i / max(num_steps - 1, 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([s, torch.zeros(1, device=device)])


@torch.no_grad()
def heun_sample(unet, text, edm, shape, device, num_steps=20, captions=None, guidance=1.0,
                interval=None, sigma_min=0.002, sigma_max=80.0, rho=7.0, labels=None):
    """EDM Algorithm 1 (deterministic 2nd-order Heun). The starting noise is torch.randn(shape) * sigma_max
    from the global RNG.
    `edm` is any diffusers EDM scheduler; only its precondition_* functions are used.
    labels: (quality, category) indices for a label_cond model, else None; the unconditional
    branch gets null labels."""
    B = shape[0]
    if getattr(unet, "distilled_guidance", None):  # already in the weights (distill_guidance.py)
        guidance = 1.0
    captions = captions if captions is not None else [""] * B
    ctx, mask, pooled = text(captions)
    pooled = add_labels(pooled, labels)
    if guidance != 1.0:
        uctx, umask, upooled = text([""] * B)
        upooled = add_labels(upooled, None if labels is None else tuple(torch.zeros_like(t) for t in labels))

    def denoise(x, sigma):
        s4 = sigma.expand(B)[:, None, None, None]
        x_in = edm.precondition_inputs(x, s4)
        c_noise = edm.precondition_noise(sigma.expand(B))
        out = unet(x_in, c_noise, encoder_hidden_states=ctx, class_labels=pooled,
                   encoder_attention_mask=mask).sample
        if guidance != 1.0 and (interval is None or interval[0] < float(sigma) <= interval[1]):
            unc = unet(x_in, c_noise, encoder_hidden_states=uctx, class_labels=upooled,
                       encoder_attention_mask=umask).sample
            out = unc + guidance * (out - unc)
        return edm.precondition_outputs(x, out.float(), s4)

    sigmas = karras_sigmas(num_steps, sigma_min, sigma_max, rho, device)
    x = torch.randn(shape, device=device) * sigmas[0]
    for i in range(num_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        d_cur = (x - denoise(x, sigma)) / sigma
        x_next = x + (sigma_next - sigma) * d_cur
        if sigma_next > 0:
            d_next = (x_next - denoise(x_next, sigma_next)) / sigma_next
            x_next = x + (sigma_next - sigma) * (d_cur + d_next) / 2
        x = x_next
    return x


def _oklab(rgb):
    """sRGB in [0, 1], (..., 3) -> Oklab (Ottosson 2020), where Euclidean distance is close to seen difference."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(lin @ np.array([[0.4122214708, 0.2119034982, 0.0883024619],
                                  [0.5363325363, 0.6806995451, 0.2817188376],
                                  [0.0514459929, 0.1073969566, 0.6299787005]]))
    return lms @ np.array([[0.2104542553, 1.9779984951, 0.0259040371],
                           [0.7936177850, -2.4285922050, 0.7827717662],
                           [-0.0040720468, 0.4505937099, -0.8086757660]])


def snap_one(im, max_colors=24, tol=0.04, alpha=0.5, orphan=2):
    """One sprite, premultiplied RGBA float (H, W, 4) in [0, 1] -> the same with a small palette.
    Alpha goes to 0 or 1 at `alpha`. The opaque pixels are clustered in Oklab (k-means from a farthest-point
    start, so no random numbers), then the two closest colours are merged until no two are within `tol` of each
    other: that picks K per image, at most max_colors. The rule is a distance between colours and not an error
    over the sprite, which would trade away a two-pixel eye for a smoother gradient. Colours left with `orphan`
    pixels or fewer then go to their nearest neighbour. Each palette colour is the mean sRGB of its pixels."""
    solid = im[..., 3] >= alpha
    out = np.zeros_like(im)
    if not solid.any():
        return out
    rgb = np.clip(im[solid][:, :3] / np.maximum(im[solid][:, 3:], 1e-3), 0, 1)
    lab = _oklab(rgb)
    cen = lab[[0]]
    for _ in range(min(max_colors, len(np.unique((rgb * 255).round(), axis=0))) - 1):
        d = ((lab[:, None] - cen[None]) ** 2).sum(-1).min(1)
        cen = np.concatenate([cen, lab[[d.argmax()]]])
    for _ in range(8):
        idx = ((lab[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
        cen = np.stack([lab[idx == k].mean(0) if (idx == k).any() else cen[k] for k in range(len(cen))])
    idx = ((lab[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
    n = np.bincount(idx, minlength=len(cen)).astype(np.float64)
    while (n > 0).sum() > 1:
        d = np.sqrt(((cen[:, None] - cen[None]) ** 2).sum(-1))
        d[(n[:, None] == 0) | (n[None] == 0) | np.eye(len(n), dtype=bool)] = np.inf
        small = np.where((n > 0) & (n <= orphan))[0]
        i, j = np.unravel_index(d.argmin(), d.shape)
        if d[i, j] >= tol:  # no two colours left that look alike: only stray colours still go
            if not len(small):
                break
            j = small[0]
            i = d[j].argmin()
        cen[i] = (n[i] * cen[i] + n[j] * cen[j]) / (n[i] + n[j]) if n[j] > orphan else cen[i]
        n[i], n[j] = n[i] + n[j], 0
        idx[idx == j] = i
    colors = np.stack([rgb[idx == k].mean(0) if n[k] else np.zeros(3) for k in range(len(n))])
    out[solid] = np.concatenate([(colors[idx] * 255).round() / 255, np.ones((len(idx), 1))], 1)
    return out


def palette_snap(x, which=None, **kw):
    """snap_one for the rows of x ((B, 4, H, W) premultiplied RGBA in [-1, 1]) where `which` is true (all
    when None); the other rows are returned as they are. For pixel-art prompts only: it would flatten the
    soft edges of an emoji or a clip-art icon."""
    out = x.clone()
    for i in range(len(x)):
        if which is None or which[i]:
            im = ((x[i].float().cpu().permute(1, 2, 0).numpy().astype(np.float64) + 1) / 2).clip(0, 1)
            out[i] = torch.from_numpy(snap_one(im, **kw) * 2 - 1).permute(2, 0, 1).to(x)
    return out


PIXEL_PROMPT = re.compile(r"\bpixel|\b(8|16)[- ]?bit\b", re.I)


def wants_pixels(prompt):
    """True when the prompt asks for pixel art, which is when --snap applies."""
    return bool(PIXEL_PROMPT.search(prompt))


@torch.no_grad()
def sample_images(unet, text, scheduler, prompts, n_per_prompt=4, steps=35, guidance=3.0,
                  interval=None, seed=0, guide_unet=None, s_churn=0.0, channels=4, size=32, labels=None,
                  guide_cfg=1.0, snap=None, snap_steps=0, snap_kw=None, noise=None):
    """Returns (n_per_prompt * len(prompts), C, H, W) premultiplied RGBA in [-1, 1],
    ordered row-major: row r = seed r, column p = prompt p. labels as heun_sample.
    guide_cfg: with guide_unet, the weight of text CFG next to autoguidance (weight `guidance`), eq. 6 of
    Karras et al. 2024: D = D_c + (guidance - 1)(D_c - D_guide) + (guide_cfg - 1)(D_c - D_uncond).
    snap: one bool per prompt; those samples get palette_snap at the end, and with snap_steps = k also on the
    denoised estimate of the k steps before the last one (the last step returns its estimate as it is).
    noise: the unit-variance starting noise (B, C, H, W) instead of the one drawn from `seed`
    (scripts/bench_hit.py gives every sample of a prompt the same noise in every variant)."""
    device = next(unet.parameters()).device
    dtype = next(unet.parameters()).dtype
    if getattr(unet, "distilled_guidance", None):  # already in the weights (distill_guidance.py)
        guidance = 1.0
    batch_prompts = [p for _ in range(n_per_prompt) for p in prompts]
    B = len(batch_prompts)
    ctx, mask, pooled = text(batch_prompts)
    uctx, umask, upooled = text([""] * B)
    pooled = add_labels(pooled, labels)
    upooled = add_labels(upooled, None if labels is None else tuple(torch.zeros_like(t) for t in labels))
    # token ids (a UNet with its text encoder inside, tiny_text.TinyTokens) stay integers
    ctx, uctx, pooled, upooled = (t.to(dtype) if t.is_floating_point() else t for t in (ctx, uctx, pooled, upooled))

    scheduler.set_timesteps(steps, device=device)
    gen = torch.Generator("cpu").manual_seed(seed)
    x = (torch.randn(B, channels, size, size, generator=gen) if noise is None else noise).to(device)
    x = x * scheduler.init_noise_sigma
    step_kw = {"s_churn": s_churn, "generator": gen} if s_churn else {}
    snap_rows = [s for _ in range(n_per_prompt) for s in snap] if snap is not None and any(snap) else None
    for i, t in enumerate(scheduler.timesteps):
        sigma = float(scheduler.sigmas[i])
        x_in = scheduler.scale_model_input(x, t).to(dtype)
        out = unet(x_in, t, encoder_hidden_states=ctx, class_labels=pooled,
                   encoder_attention_mask=mask).sample
        guided = ((guidance != 1.0 or (guide_unet is not None and guide_cfg != 1.0))
                  and (interval is None or interval[0] < sigma <= interval[1]))
        if guided:
            # D is affine in the network output F with the same coefficients for both
            # branches, so guiding F is identical to guiding D.
            if guide_unet is not None:
                bad = guide_unet(x_in, t, encoder_hidden_states=ctx, class_labels=pooled,
                                 encoder_attention_mask=mask).sample
            else:
                bad = unet(x_in, t, encoder_hidden_states=uctx, class_labels=upooled,
                           encoder_attention_mask=umask).sample
            if guide_unet is not None and guide_cfg != 1.0:
                unc = unet(x_in, t, encoder_hidden_states=uctx, class_labels=upooled,
                           encoder_attention_mask=umask).sample
                out = out + (guidance - 1) * (out - bad) + (guide_cfg - 1) * (out - unc)
            else:
                out = bad + guidance * (out - bad)
        if snap_rows is not None and steps - 1 - snap_steps <= i < steps - 1:
            # the scheduler turns `out` into the denoised estimate D = c_skip x + c_out out; move D onto the palette
            den = scheduler.precondition_outputs(x, out.float(), sigma)
            c_out = sigma * scheduler.config.sigma_data / (sigma ** 2 + scheduler.config.sigma_data ** 2) ** 0.5
            out = out.float() + (palette_snap(den.clamp(-1, 1), snap_rows, **(snap_kw or {})) - den) / c_out
        x = scheduler.step(out.float(), t, x, **step_kw).prev_sample
    x = x.clamp(-1, 1)
    return x if snap_rows is None else palette_snap(x, snap_rows, **(snap_kw or {}))


def load_unet(run_dir, weights, device):
    return hf_common.load_unet(Path(run_dir) / f"unet_{weights}", load_run_meta(run_dir), device)


def caption_for(path, key):
    meta = json.load(open(f"{path}.json"))
    return meta.get(key) or meta.get("description") or ""


def load_reference(path, size=32):
    """Real image through the training pipeline (premultiplied RGBA, [-1, 1])."""
    from hf_data import premultiply_alpha
    from torchvision import transforms
    img = premultiply_alpha(Image.open(path))
    tf = transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.LANCZOS),
        transforms.CenterCrop(size), transforms.ToTensor(), transforms.Normalize([0.5] * 4, [0.5] * 4)])
    return tf(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--weights", default=None, help="raw | ema<decay> (default: longest EMA)")
    ap.add_argument("--prompts", nargs="*", default=None)
    ap.add_argument("--images", nargs="*", default=None, help="use these images' sidecar captions")
    ap.add_argument("--caption_key", default="description")
    ap.add_argument("--n", type=int, default=4, help="samples per prompt (rows)")
    ap.add_argument("--steps", type=int, default=35)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--interval", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    ap.add_argument("--guide_weights", default=None, help="autoguidance: RUN_DIR/unet_<name> or a path; "
                    "--guidance is then its weight")
    ap.add_argument("--guide_cfg", type=float, default=1.0,
                    help="with --guide_weights: weight of text CFG on top of autoguidance (1 = none)")
    ap.add_argument("--rewrite", default="none", choices=["none", "style", "llm"],
                    help="scripts/prompt_rewrite.py: style = add 'pixel art' when no style is named, llm = also "
                         "let the text encoder's own LLM write the caption out; prints what it sampled from")
    ap.add_argument("--rewrite_form", default="short", choices=["short", "long"], help="--rewrite llm: caption form")
    ap.add_argument("--snap", default="off", choices=["off", "pixel", "all"],
                    help="palette snap (palette_snap): pixel = only prompts that say pixel art, all = every prompt")
    ap.add_argument("--snap_steps", type=int, default=0,
                    help="--snap: also snap the denoised estimate in this many steps before the last (dpmpp/euler)")
    ap.add_argument("--snap_colors", type=int, default=24, help="--snap: most colours per sprite")
    ap.add_argument("--sampler", default="dpmpp_2m", choices=["dpmpp_2m", "dpmpp_2m_sde", "euler", "heun"],
                    help="heun = EDM Algorithm 1, the benchmark's sampler")
    ap.add_argument("--s_churn", type=float, default=0.0, help="euler only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quality", type=int, default=5, help="label_cond runs: 1-5, 0 = no label")
    ap.add_argument("--category", default=None, choices=CATEGORIES, help="label_cond runs (default: no label)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_run_meta(args.run_dir)
    device = pick_device(args.device)
    weights = args.weights or f"ema{max(cfg['ema_decays'])}"
    unet = load_unet(args.run_dir, weights, device)
    guide = None
    if args.guide_weights:
        p = Path(args.guide_weights)
        p = p if p.exists() else Path(args.run_dir) / f"unet_{args.guide_weights}"
        guide = hf_common.load_unet(p, cfg, device)  # a weaker snapshot of the same architecture
    from hf_text import build_text_encoder
    text = build_text_encoder(cfg, device)
    scheduler = build_scheduler(cfg, "euler" if args.sampler == "heun" else args.sampler)

    refs = None
    if args.images:
        prompts = [caption_for(p, args.caption_key) for p in args.images]
        refs = torch.stack([load_reference(p, cfg.get("image_size", 32)) for p in args.images])
    else:
        prompts = args.prompts or cfg["sample_prompts"]
    if args.rewrite != "none":
        sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
        from prompt_rewrite import rewrite
        typed, prompts = prompts, rewrite(prompts, args.rewrite, args.rewrite_form, text)
        for a, b in zip(typed, prompts):
            print(f"rewrite: {a!r} -> {b!r}")
    snap = None if args.snap == "off" else [args.snap == "all" or wants_pixels(p) for p in prompts]
    snap_kw = {"max_colors": args.snap_colors}
    labels = null_labels(cfg, args.n * len(prompts), args.quality,
                         CATEGORIES.index(args.category) + 1 if args.category else 0)
    if args.sampler == "heun":
        torch.manual_seed(args.seed)
        size = cfg.get("image_size", 32)
        x = heun_sample(unet, text, scheduler, (args.n * len(prompts), cfg.get("channels", 4), size, size),
                        device, args.steps, [p for _ in range(args.n) for p in prompts], args.guidance,
                        args.interval, labels=labels).clamp(-1, 1)
        x = x if snap is None else palette_snap(x, [s for _ in range(args.n) for s in snap], **snap_kw)
    else:
        x = sample_images(unet, text, scheduler, prompts, args.n, args.steps, args.guidance,
                          args.interval, args.seed, guide, args.s_churn, cfg.get("channels", 4),
                          cfg.get("image_size", 32), labels, args.guide_cfg, snap, args.snap_steps, snap_kw)
    if refs is not None:
        x = torch.cat([refs.to(x.device), x])
    out = Path(args.out or Path(args.run_dir) / "samples" / f"{weights}_g{args.guidance}_s{args.steps}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    to_pil_grid(x, nrow=len(prompts)).save(out)
    to_pil_grid(x, nrow=len(prompts), background="alpha").save(out.with_suffix(".rgba.png"))
    with open(out.with_suffix(".prompts.txt"), "w") as fh:
        fh.write("\n".join(f"col {i}: {p}" for i, p in enumerate(prompts)) + "\n")
    xs = x.float().cpu()
    print(f"saved {out} ({len(prompts)} prompts x {args.n}{' + reference row' if refs is not None else ''}); "
          f"finite={bool(torch.isfinite(xs).all())} std={xs.std():.3f}")


if __name__ == "__main__":
    main()
