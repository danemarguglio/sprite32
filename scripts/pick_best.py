#!/usr/bin/env python3
"""Best of N without a person: sample N seeds of a prompt and rank them.

The README's samples were picked by hand from 16 seeds. The scorers here try to do that pick:

  clip_b, clip_l  cosine between CLIP's image and text embeddings (ViT-B/32, ViT-L/14), the sprite over white and
                  upscaled to 224 with nearest neighbour. B/32 is also the model's pooled text encoder.
  gap             the model's own opinion of its sprite, as in a diffusion classifier (Li et al. 2023): add noise
                  to the finished sprite, denoise it once with the prompt and once without, and score by how much
                  the prompt lowers the error, relative to the error without it, over a few noise levels. The
                  noise is the same for every candidate, so the candidates are compared on equal terms. Costs
                  2 x levels x draws UNet passes per candidate, no second model.
  vlm             a local vision-language model (bench_hit.py's judge model) is asked "does the image show
                  <prompt>?"; the score is logit(yes) - logit(no). 19 GiB of GPU memory.

  python scripts/pick_best.py pick RUN_DIR --prompt "pixel art narwhal" --n 16 --scorer clip_l --out picked/
  python scripts/pick_best.py eval HIT_DIR RUN_DIR      # HIT_DIR: a judged directory of scripts/bench_hit.py

Measured 2026-11-25 on sprite32 1.0 (413 prompts x 16 seeds of bench_hit.py, a random seed hits 79.3%, a hit
exists among 16 for 95.4%): the top sprite of 16 hits 85.0% by clip_b and 84.8% by clip_l (+5 to +6 points,
interval clear of 0; most on rare subjects, counts and unstyled prompts); gap is no better than a random seed
(79.2%), at any single noise level too, and adding it to clip_l makes clip_l worse. So: clip_b.
vlm on 120 of the prompts: 90.0% against clip_l's 85.8% there, but the benchmark's judge is the same model,
so that number flatters it.

`eval` answers whether a scorer is worth having: for every benchmark prompt it takes the scorer's top sprite
of the first 8 seeds, of the next 8 and of all 16, and compares the judged hit rate of those picks with the hit
rate of a random seed (the prompt's mean) and with the best any picker could do (a hit among the candidates).
The interval is a bootstrap over prompts of pick minus random. Scores are kept in HIT_DIR/pick_scores.npz.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from hf_common import add_labels, build_scheduler, load_run_meta, null_labels, pick_device  # noqa: E402

CLIP = {"clip_b": "openai/clip-vit-base-patch32", "clip_l": "openai/clip-vit-large-patch14"}
VLM = "Qwen/Qwen3.5-9B"
GAP_SIGMAS = (0.5, 1.5, 3.0)
_models = {}


def over_white(im, scale=7):
    """Straight-alpha uint8 (32, 32, 4) -> PIL RGB, nearest-neighbour upscaled."""
    from PIL import Image
    a = im[..., 3:].astype(np.float32) / 255
    rgb = (im[..., :3] * a + 255 * (1 - a)).round().astype(np.uint8)
    return Image.fromarray(rgb).resize((im.shape[1] * scale, im.shape[0] * scale), Image.NEAREST)


@torch.no_grad()
def clip_scores(images, prompts, name, device, batch=256):
    """Cosine(image, its prompt) for straight-alpha uint8 sprites (N, 32, 32, 4) and N prompts."""
    from transformers import CLIPModel, CLIPProcessor
    if name not in _models:
        _models[name] = (CLIPModel.from_pretrained(name).to(device).eval(), CLIPProcessor.from_pretrained(name))
    model, proc = _models[name]
    out = []
    for i in range(0, len(images), batch):
        inp = proc(text=list(prompts[i:i + batch]), images=[over_white(im) for im in images[i:i + batch]],
                   return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
        o = model(**inp)
        out.append((torch.nn.functional.normalize(o.image_embeds, dim=-1)
                    * torch.nn.functional.normalize(o.text_embeds, dim=-1)).sum(-1).float().cpu())
    return torch.cat(out).numpy()


def premultiplied(images, device):
    """Straight-alpha uint8 (N, 32, 32, 4) -> the model's view: premultiplied RGBA (N, 4, 32, 32) in [-1, 1]."""
    x = torch.from_numpy(images.astype(np.float32) / 255).permute(0, 3, 1, 2)
    return (torch.cat([x[:, :3] * x[:, 3:], x[:, 3:]], 1) * 2 - 1).to(device)


@torch.no_grad()
def denoise_errors(unet, text, edm, cfg, x, prompts, sigmas=GAP_SIGMAS, draws=2, seed=0, quality=5, batch=256):
    """Squared error of the denoised sprite with and without its prompt -> (N, len(sigmas), 2) [with, without].
    x: (N, 4, H, W) as `premultiplied`. One noise per (sigma, draw), shared by all sprites."""
    dtype = next(unet.parameters()).dtype
    gen = torch.Generator("cpu").manual_seed(seed)
    eps = torch.randn(len(sigmas), draws, *x.shape[1:], generator=gen).to(x.device)
    out = torch.zeros(len(x), len(sigmas), 2)
    for i in range(0, len(x), batch):
        x0, caps = x[i:i + batch], list(prompts[i:i + batch])
        B = len(x0)
        labels = null_labels(cfg, B, quality, 0)
        conds = []
        for c, lab in ((caps, labels), ([""] * B, None if labels is None else tuple(torch.zeros_like(t) for t in labels))):
            ctx, mask, pooled = text(c)
            pooled = add_labels(pooled, lab)
            conds.append((ctx.to(dtype) if ctx.is_floating_point() else ctx, mask, pooled.to(dtype)))
        for k, sigma in enumerate(sigmas):
            s = torch.tensor(float(sigma), device=x.device)
            s4 = s.expand(B)[:, None, None, None]
            for d in range(draws):
                xn = x0 + sigma * eps[k, d]
                x_in, c_noise = edm.precondition_inputs(xn, s4).to(dtype), edm.precondition_noise(s.expand(B))
                for j, (ctx, mask, pooled) in enumerate(conds):
                    f = unet(x_in, c_noise, encoder_hidden_states=ctx, class_labels=pooled,
                             encoder_attention_mask=mask).sample
                    den = edm.precondition_outputs(xn, f.float(), s4)
                    out[i:i + B, k, j] += ((den - x0) ** 2).flatten(1).mean(1).cpu() / draws
    return out.numpy()


def gap_from_errors(err):
    """(N, sigmas, 2) -> (N,): mean over the noise levels of (without - with) / without."""
    return ((err[..., 1] - err[..., 0]) / np.maximum(err[..., 1], 1e-12)).mean(-1)


@torch.no_grad()
def vlm_scores(images, prompts, device, name=VLM, batch=24, scale=8):
    """logit(yes) - logit(no) of a vision-language model asked whether the sprite shows its prompt."""
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if name not in _models:
        proc = AutoProcessor.from_pretrained(name)
        proc.tokenizer.padding_side = "left"
        _models[name] = (AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).to(device).eval(), proc)
    model, proc = _models[name]
    yes, no = (proc.tokenizer.encode(w, add_special_tokens=False)[0] for w in ("yes", "no"))
    out = []
    for i in range(0, len(images), batch):
        msgs = [[{"role": "user", "content": [
            {"type": "image", "image": over_white(im, scale)},
            {"type": "text", "text": f"This is a 32x32 sprite, enlarged. Does it clearly show: {p}? Answer yes or no."}]}]
            for im, p in zip(images[i:i + batch], prompts[i:i + batch])]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                       return_tensors="pt", padding=True, enable_thinking=False).to(device)
        logits = model(**inp).logits[:, -1].float()
        out.append((logits[:, yes] - logits[:, no]).cpu())
    return torch.cat(out).numpy()


class Scorer:
    """The run's UNet and text encoder (for gap) and the other models, each loaded when first used."""

    def __init__(self, run_dir, weights=None, device="auto"):
        from hf_sample import load_unet
        from hf_text import build_text_encoder
        self.cfg, self.device = load_run_meta(run_dir), pick_device(device)
        self.weights = weights or f"ema{max(self.cfg['ema_decays'])}"
        self.unet = load_unet(run_dir, self.weights, self.device)
        self.text = build_text_encoder(self.cfg, self.device)
        self.edm = build_scheduler(self.cfg, "euler")

    def errors(self, images, sent, **kw):
        return denoise_errors(self.unet, self.text, self.edm, self.cfg, premultiplied(images, self.device), sent, **kw)

    def __call__(self, name, images, typed, sent=None):
        """Scores (N,), higher = better, for sprites (N, 32, 32, 4) uint8. typed: what the person asked for;
        sent: what the model was given, when a rewrite changed it (gap asks the model about its own input)."""
        if name in CLIP:
            return clip_scores(images, typed, CLIP[name], self.device)
        if name == "gap":
            return gap_from_errors(self.errors(images, sent or typed))
        if name == "vlm":
            return vlm_scores(images, typed, self.device)
        raise ValueError(name)


def to_uint8(x):
    """Sampler output -> straight-alpha uint8 (N, H, W, 4), as hf_common.to_pil_grid writes it."""
    p = ((x.float().cpu() + 1) / 2).clamp(0, 1)
    rgb = (p[:, :3] / p[:, 3:].clamp(min=1e-3)).clamp(0, 1)
    return (torch.cat([rgb, p[:, 3:]], 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def cmd_pick(args):
    from PIL import Image
    from hf_sample import sample_images
    S = Scorer(args.run_dir, args.weights)
    steps = args.steps or (12 if S.cfg.get("distilled_guidance") else 35)
    x = sample_images(S.unet, S.text, build_scheduler(S.cfg, "dpmpp_2m"), [args.prompt], args.n, steps, args.guidance,
                      seed=args.seed, labels=null_labels(S.cfg, args.n, 5, 0))
    images = to_uint8(x)
    t = time.time()
    scores = S(args.scorer, images, [args.prompt] * args.n)
    order = np.argsort(-scores)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(images[order[0]], "RGBA").save(out / "best.png")
    Image.fromarray(np.concatenate([images[i] for i in order], 1), "RGBA").save(out / "ranked.png")  # best first
    (out / "scores.json").write_text(json.dumps({"prompt": args.prompt, "seed": args.seed, "scorer": args.scorer,
                                                  "order": order.tolist(), "scores": scores[order].tolist()}) + "\n")
    print(f"{args.scorer}: sample {int(order[0])} of {args.n} ({time.time() - t:.2f} s to score) -> {out / 'best.png'}; "
          f"ranked.png has all of them, best first")


def cmd_eval(args):
    import bench_hit
    data = bench_hit.Samples(args.dir)
    verdicts = bench_hit.load_judged(data, data.dir / (f"judged_{args.tag}.jsonl" if args.tag else "judged.jsonl"))
    rows = [i for i in data.rows if data.specs[i]["id"] in verdicts]
    if args.limit:
        rows = rows[::max(1, len(rows) // args.limit)][:args.limit]
    n = len(data.seeds)
    hits = np.array([[v["hit"] for v in verdicts[data.specs[i]["id"]]] for i in rows], dtype=float)  # (P, n)
    groups = [data.specs[i]["group"] for i in rows]
    images = data.images[rows][:, data.seeds].reshape(-1, 32, 32, 4)
    typed = [data.specs[i]["prompt"] for i in rows for _ in range(n)]
    sent = [data.manifest["prompts"][i]["sent"] for i in rows for _ in range(n)]
    S = Scorer(args.run_dir, args.weights)
    scores, seconds = {}, {}
    for name in args.scorers:
        if name == "gap":
            S(name, images[:n], typed[:n], sent[:n])  # warm-up, so that the time is the scoring
        t = time.time()
        if name == "gap":
            err = S.errors(images, sent, sigmas=args.sigmas, draws=args.draws)
            scores["gap"] = gap_from_errors(err)
            for k, s in enumerate(args.sigmas):  # each level alone, and the error with the prompt alone
                scores[f"gap@{s:g}"] = gap_from_errors(err[:, k:k + 1])
            scores["-error_with_prompt"] = -(err[..., 0] / np.asarray(args.sigmas) ** 2).mean(-1)
        else:
            scores[name] = S(name, images, typed, sent)
        if S.device.type == "cuda":
            torch.cuda.synchronize()
        seconds[name] = (time.time() - t) / len(rows)
        if name == "gap":
            S.text.release() if hasattr(S.text, "release") else None  # room for the next scorer's model
    if "clip_l" in scores and "gap" in scores:  # the two that see different things, each as a z-score per prompt
        def z(v):
            v = v.reshape(len(rows), n)
            return ((v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-9)).reshape(-1)
        scores["clip_l+gap"] = z(scores["clip_l"]) + z(scores["gap"])
    np.savez(data.dir / "pick_scores.npz", ids=[data.specs[i]["id"] for i in rows], hits=hits,
             **{k.replace("@", "_at_"): v.reshape(len(rows), n) for k, v in scores.items()})

    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(rows), (1000, len(rows)))
    halves = [list(range(0, n // 2)), list(range(n // 2, n))]
    summary = {"dir": str(data.dir), "prompts": len(rows), "seeds": n, "random": round(float(hits.mean()), 4),
               "oracle_of_8": round(float(np.mean([hits[:, h].max(1) for h in halves])), 4),
               "oracle_of_16": round(float(hits.max(1).mean()), 4), "scorers": {}}
    print(f"{len(rows)} prompts x {n} seeds; random seed {summary['random']:.3f}, a hit among 8 "
          f"{summary['oracle_of_8']:.3f}, among {n} {summary['oracle_of_16']:.3f}")
    print(f"{'scorer':20s} {'top1 of 8':>10s} {'minus random [95%]':>24s} {'top1 of ' + str(n):>11s} "
          f"{'minus random [95%]':>24s} {'s/prompt':>9s}")
    for name, v in scores.items():
        v = v.reshape(len(rows), n)
        pick8 = np.mean([hits[np.arange(len(rows)), np.array(h)[v[:, h].argmax(1)]] for h in halves], 0)  # per prompt
        pick16 = hits[np.arange(len(rows)), v.argmax(1)]
        res = {}
        for key, pick in (("top1_of_8", pick8), (f"top1_of_{n}", pick16)):
            gain = pick - hits.mean(1)
            ci = np.percentile(gain[draws].mean(1), (2.5, 97.5))
            res[key] = round(float(pick.mean()), 4)
            res[key + "_gain"] = round(float(gain.mean()), 4)
            res[key + "_gain_ci95"] = [round(float(c), 4) for c in ci]
            for g in dict.fromkeys(groups):
                sel = np.array([gg == g for gg in groups])
                res[f"{key}_gain_{g}"] = round(float(gain[sel].mean()), 4)
        res["seconds_per_prompt"] = round(seconds.get(name, seconds.get("gap", 0.0) if "gap" in name else 0.0), 4)
        summary["scorers"][name] = res
        a, b = res["top1_of_8_gain_ci95"], res[f"top1_of_{n}_gain_ci95"]
        print(f"{name:20s} {res['top1_of_8']:10.3f} {res['top1_of_8_gain']:+8.3f} [{a[0]:+.3f}, {a[1]:+.3f}] "
              f"{res[f'top1_of_{n}']:11.3f} {res[f'top1_of_{n}_gain']:+8.3f} [{b[0]:+.3f}, {b[1]:+.3f}] "
              f"{res['seconds_per_prompt']:9.3f}")
    for g in dict.fromkeys(groups):
        sel = np.array([gg == g for gg in groups])
        print(f"  {g:10s} random {hits[sel].mean():.3f}  top1 of {n} minus random: "
              + "  ".join(f"{k} {r[f'top1_of_{n}_gain_{g}']:+.3f}" for k, r in summary["scorers"].items()
                          if k in args.scorers or k == "clip_l+gap"))
    (data.dir / "pick_summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick", help="sample N seeds of one prompt and rank them")
    p.add_argument("run_dir")
    p.add_argument("--prompt", required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--scorer", default="clip_l", choices=[*CLIP, "gap", "vlm"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="default: 35, or 12 for a guidance-distilled run")
    p.add_argument("--guidance", type=float, default=3.0)
    p.add_argument("--weights", default=None)
    p.add_argument("--out", required=True)
    e = sub.add_parser("eval", help="hit rate of each scorer's pick on a judged bench_hit.py directory")
    e.add_argument("dir")
    e.add_argument("run_dir", help="the run the sprites came from (gap asks its UNet)")
    e.add_argument("--scorers", nargs="+", default=["clip_b", "clip_l", "gap"], choices=[*CLIP, "gap", "vlm"])
    e.add_argument("--sigmas", type=float, nargs="+", default=list(GAP_SIGMAS))
    e.add_argument("--draws", type=int, default=2)
    e.add_argument("--weights", default=None)
    e.add_argument("--tag", default=None, help="judged_<tag>.jsonl instead of judged.jsonl")
    e.add_argument("--limit", type=int, default=None, help="only this many prompts, evenly spread")
    args = ap.parse_args()
    {"pick": cmd_pick, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
