#!/usr/bin/env python3
"""Hit rate: how many seeds of a prompt give a sprite that matches it (see BENCHMARK.md). FID is at its
finite-sample floor and no longer separates models; this is what a user of the site experiences.

  prompts  curation/hit_prompts.jsonl, frozen. Written once from the tables at the end of this file
           (hand-written 2026-11-24 before any sample existed; no prompt was dropped or reworded afterwards. One
           check was: the flamingo question asked for a pink bird, which tested colour). Each prompt has explicit
           checks with expected answers, so the judge answers questions about the image and never sees the prompt.
  sample   every prompt at --seeds seeds with the labels the site sends (quality 5, no category). The noise of
           (prompt id, seed) is the same for every model.
  judge    a vision model answers, per sprite, the prompt's checks plus two generic ones: is it a drawing of
           something at all, and which style is it. Answers are cached by image hash and question.
  score    hit = share of seeds where every check has the expected answer and the sprite is a drawing.
           Style is scored from the pixels (pixel art or not, edge_blend): the judges cannot tell it on an
           enlarged sprite, so their style word is kept in the judged file and not used.
  pixels   no judge: pixel-art crispness of the samples that were asked to be pixel art, next to real pixel art
           from the holdout.
  calib / agree   sheets for a person to label, and a judge's agreement with those labels.

  python3 scripts/bench_hit.py prompts                                  # done once, then frozen
  python scripts/bench_hit.py sample RUN_DIR --out DIR                  # GPU
  python scripts/bench_hit.py judge DIR                                 # GPU (default judge: JUDGE)
  python3 scripts/bench_hit.py score DIR [--name NAME]
  python scripts/bench_hit.py pixels DIR
"""

import argparse
import base64
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

PROMPTS = REPO / "curation" / "hit_prompts.jsonl"
# The default judge, chosen on agreement with hand labels (BENCHMARK.md). hf:<model id>@<revision> runs with
# transformers on the GPU; claude-cli:<model id> runs through the local Claude Code CLI.
JUDGE = "hf:Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"
STYLES = ["pixel art", "flat icon", "emoji", "line icon", "3D icon", "illustration", "other"]
PROMPT_STYLES = STYLES[:5]  # what style_of() can return
Q_OK = ("Is the sprite a deliberate drawing of something, whatever it is? Soft, simple, odd or edge-touching "
        "drawings count. Answer no only for noise, smears, or a jumble of unrelated fragments.")
Q_STYLE = "Which style is the sprite drawn in?"
# A sprite counts as pixel art when at most this share of its strong colour transitions go through an in-between
# pixel (edge_blend). 92% of the holdout's native 32x32 pixel art is under it, 1% of its emoji and 3% of its colour
# icons; it agrees with 91% of the hand style labels, where the judges get 46% (local) and 77% (Claude): shown
# enlarged, every sprite looks like pixel art to them.
HARD_EDGES = 0.26
# pixels: a sprite is "crisp" with at most this share of half-transparent pixels and of orphan-coloured opaque
# pixels. 75% of the holdout's native 32x32 pixel art is.
CRISP = (0.02, 0.10)
DARK = (72, 72, 84)  # second background: white parts vanish on white, black outlines would on black


# ------------------------------------------------------------------------------------------- prompts

def style_of(prompt):
    """The style a prompt names, or None. Only explicit style words count ("retro", "sprite" do not)."""
    p = prompt.lower()
    if re.search(r"pixel|8-bit|16-bit", p):
        return "pixel art"
    if "emoji" in p:
        return "emoji"
    if re.search(r"line icon|outline icon", p):
        return "line icon"
    if re.search(r"\b3d\b", p):
        return "3D icon"
    if "flat" in p:
        return "flat icon"
    return None


def S(what):
    return {"q": f"Does the image show {what}?", "a": "yes", "kind": "subject"}


def A(q):
    return {"q": q, "a": "yes", "kind": "attribute"}


def R(q):
    return {"q": q, "a": "yes", "kind": "relation"}


def D(q):
    return {"q": q, "a": "yes", "kind": "action"}


def C(n, things):
    return {"q": f"How many {things} are in the image?", "a": str(n), "kind": "count"}


T = {"q": "Does the image contain letters, digits or written words?", "a": "no", "kind": "text"}


def build_prompts():
    rows = []
    for group, table in TABLES.items():
        for i, (prompt, *checks) in enumerate(table, 1):
            rows.append({"id": f"{group}-{i:02d}", "group": group, "prompt": prompt, "style": style_of(prompt),
                         "checks": [dict(c) for c in checks]})
    assert len({r["prompt"] for r in rows}) == len(rows), "duplicate prompt"
    return rows


def write_prompts(args):
    rows = build_prompts()
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if PROMPTS.exists() and PROMPTS.read_text() != text and not args.force:
        sys.exit(f"{PROMPTS} exists and differs from the tables: it is frozen (--force to overwrite)")
    PROMPTS.write_text(text)
    groups = {}
    for r in rows:
        groups[r["group"]] = groups.get(r["group"], 0) + 1
    print(f"{len(rows)} prompts -> {PROMPTS}: " + ", ".join(f"{g} {n}" for g, n in groups.items()))


def load_prompts(path=PROMPTS):
    return [json.loads(line) for line in open(path)]


# ------------------------------------------------------------------------------------------- sampling

def noise_seed(pid, seed):
    """Seed of the starting noise of one sample: a function of the prompt id and the seed only, so every model
    (and any subset of the prompts) starts each sample from the same noise."""
    return int(hashlib.sha1(f"{pid}:{seed}".encode()).hexdigest()[:15], 16)


def to_rgba(x):
    """[-1, 1] premultiplied [B, 4, H, W] -> straight-alpha uint8 [B, H, W, 4], as hf_sample.py saves it."""
    p = ((x.float().cpu() + 1) / 2).clamp(0, 1)
    rgb = (p[:, :3] / p[:, 3:].clamp(min=1e-3)).clamp(0, 1)
    out = np.concatenate([rgb.numpy(), p[:, 3:].numpy()], 1)
    return (out * 255).round().astype(np.uint8).transpose(0, 2, 3, 1)


def heun(unet, text, edm, noise, captions, labels, steps, guidance, interval=None):
    """hf_sample.heun_sample with the starting noise passed in (that one draws it from the global RNG, which
    ties a sample's noise to its place in the batch)."""
    import torch
    from hf_common import add_labels
    from hf_sample import karras_sigmas
    B, device = len(captions), noise.device
    if getattr(unet, "distilled_guidance", None):
        guidance = 1.0
    ctx, mask, pooled = text(captions)
    pooled = add_labels(pooled, labels)
    if guidance != 1.0:
        uctx, umask, upooled = text([""] * B)
        upooled = add_labels(upooled, None if labels is None else tuple(torch.zeros_like(t) for t in labels))

    def denoise(x, sigma):
        s4 = sigma.expand(B)[:, None, None, None]
        x_in, c_noise = edm.precondition_inputs(x, s4), edm.precondition_noise(sigma.expand(B))
        out = unet(x_in, c_noise, encoder_hidden_states=ctx, class_labels=pooled, encoder_attention_mask=mask).sample
        if guidance != 1.0 and (interval is None or interval[0] < float(sigma) <= interval[1]):
            unc = unet(x_in, c_noise, encoder_hidden_states=uctx, class_labels=upooled,
                       encoder_attention_mask=umask).sample
            out = unc + guidance * (out - unc)
        return edm.precondition_outputs(x, out.float(), s4)

    with torch.no_grad():
        sigmas = karras_sigmas(steps, device=device)
        x = noise * sigmas[0]
        for i in range(steps):
            sigma, nxt = sigmas[i], sigmas[i + 1]
            d = (x - denoise(x, sigma)) / sigma
            x_next = x + (nxt - sigma) * d
            if nxt > 0:
                x_next = x + (nxt - sigma) * (d + (x_next - denoise(x_next, nxt)) / nxt) / 2
            x = x_next
    return x.clamp(-1, 1)


def sample(run_dir, out, seeds=16, guidance=3.0, steps=35, sampler="heun", weights=None, quality=5, category=None,
           batch=256, interval=None, rewrite=None, prompts=None, denoiser=None, note=None, amp=False):
    """Sample every prompt at `seeds` seeds -> out/sprites.npz + manifest.json.

    Hooks for callers that import this: rewrite(prompt) -> the text sent to the model (the checks stay those of
    the original prompt); denoiser(unet, text, scheduler, noise, captions, labels) -> x replaces the sampler
    for anything else (another guidance scheme, a refiner). The CLI takes --rewrite module:function."""
    import torch
    from hf_common import CATEGORIES, build_scheduler, load_run_meta, null_labels, pick_device
    from hf_sample import load_unet
    from hf_text import build_text_encoder
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    specs = prompts or load_prompts()
    cfg, device = load_run_meta(run_dir), pick_device()
    weights = weights or f"ema{max(cfg['ema_decays'])}"
    unet, text = load_unet(run_dir, weights, device), build_text_encoder(cfg, device)
    scheduler = build_scheduler(cfg, "euler" if sampler == "heun" else sampler)
    size, ch = cfg.get("image_size", 32), cfg.get("channels", 4)
    sent = [rewrite(s["prompt"]) if rewrite else s["prompt"] for s in specs]
    jobs = [(p, s) for p in range(len(specs)) for s in range(seeds)]
    images = np.zeros((len(specs), seeds, size, size, 4), np.uint8)
    for i in range(0, len(jobs), batch):
        chunk = jobs[i:i + batch]
        noise = torch.stack([torch.randn(ch, size, size, generator=torch.Generator().manual_seed(
            noise_seed(specs[p]["id"], s))) for p, s in chunk]).to(device)
        captions = [sent[p] for p, _ in chunk]
        labels = null_labels(cfg, len(chunk), quality, CATEGORIES.index(category) + 1 if category else 0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            if denoiser:
                x = denoiser(unet, text, scheduler, noise, captions, labels)
            elif sampler == "heun":
                x = heun(unet, text, scheduler, noise, captions, labels, steps, guidance, interval)
            else:  # the diffusers samplers draw their own noise: the same for every model, but tied to the batch
                from hf_sample import sample_images
                x = sample_images(unet, text, scheduler, captions, 1, steps, guidance, interval, i, None, 0.0, ch,
                                  size, labels)
        for (p, s), im in zip(chunk, to_rgba(x)):
            images[p, s] = im
        print(f"  {min(i + batch, len(jobs))}/{len(jobs)}", flush=True)
    np.savez_compressed(out / "sprites.npz", images=images)
    manifest = {"run": str(run_dir), "weights": weights, "sampler": sampler, "steps": steps, "guidance": guidance,
                "interval": interval, "amp": amp, "quality": quality, "category": category, "seeds": seeds,
                "rewrite": getattr(rewrite, "__name__", None), "denoiser": getattr(denoiser, "__name__", None),
                "note": note, "prompts_sha1": hashlib.sha1(PROMPTS.read_bytes()).hexdigest() if not prompts else None,
                "prompts": [{"id": s["id"], "prompt": s["prompt"], "sent": t} for s, t in zip(specs, sent)]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(specs)} prompts x {seeds} seeds -> {out / 'sprites.npz'}")


def cmd_sample(args):
    rewrite = None
    if args.rewrite:
        import importlib
        mod, fn = args.rewrite.split(":")
        rewrite = getattr(importlib.import_module(mod), fn)
    sample(args.run_dir, args.out, args.seeds, args.guidance, args.steps, args.sampler, args.weights, args.quality,
           args.category, args.batch, args.interval, rewrite, note=args.note, amp=args.amp)


class Samples:
    """A directory written by `sample`: the prompt specs in manifest order and their sprites."""

    def __init__(self, d, ids=None, seeds=None):
        self.dir = Path(d)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.images = np.load(self.dir / "sprites.npz")["images"]
        by_id = {s["id"]: s for s in load_prompts()}
        self.specs = [by_id[p["id"]] for p in self.manifest["prompts"]]
        self.rows = [i for i, s in enumerate(self.specs) if ids is None or s["id"] in ids]
        lo, hi = seeds or (0, self.images.shape[1])
        self.seeds = list(range(lo, min(hi, self.images.shape[1])))

    def items(self):
        """(spec, [(seed, image)]) per prompt."""
        for i in self.rows:
            yield self.specs[i], [(s, self.images[i, s]) for s in self.seeds]


def image_hash(im):
    return hashlib.sha1(np.ascontiguousarray(im).tobytes()).hexdigest()[:20]


# ------------------------------------------------------------------------------------------- judge

def over(im, bg, scale):
    """Straight RGBA uint8 sprite over a flat colour, nearest-neighbour upscale -> PIL RGB."""
    from PIL import Image
    a = im[..., 3:].astype(np.float32) / 255
    rgb = (im[..., :3] * a + np.array(bg, np.float32) * (1 - a)).round().astype(np.uint8)
    return Image.fromarray(rgb).resize((im.shape[1] * scale, im.shape[0] * scale), Image.NEAREST)


def panel(images, bg, scale, numbered, cols=4):
    """One picture of the sprites over `bg`, 4 per row, each with its number above it when numbered."""
    from PIL import Image, ImageDraw, ImageFont
    side, gap = images[0].shape[0] * scale, 12
    top = 30 if numbered else 0
    cols = min(cols, len(images))
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * (side + gap) + gap, rows * (side + gap + top) + gap), (150, 150, 160))
    draw = ImageDraw.Draw(canvas)
    for k, im in enumerate(images):
        x, y = gap + (k % cols) * (side + gap), gap + (k // cols) * (side + gap + top)
        if numbered:
            draw.text((x + 4, y), str(k + 1), fill=(0, 0, 0), font=ImageFont.load_default(26))
        canvas.paste(over(im, bg, scale), (x, y + top))
    return canvas


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def request(spec, images, bg, scale):
    """(text, [PIL pictures], keys) for one judge request about len(images) sprites of one prompt."""
    n = len(images)
    pics = [panel(images, (255, 255, 255), scale, n > 1)]
    if bg == "both":
        pics.append(panel(images, DARK, scale, n > 1))
    keys = [f"q{i + 1}" for i in range(len(spec["checks"]))] + ["ok", "style"]
    what = "one 32x32-pixel game sprite, enlarged" if n == 1 else \
        f"{n} separate 32x32-pixel game sprites, each enlarged and with its number (1 to {n}) above it"
    two = (" The second picture shows the same on a dark background, so that white and light parts can be seen;"
           " the background is not part of a sprite.") if bg == "both" else ""
    each = "" if n == 1 else (" Answer for every sprite on its own: they are independent attempts, they differ, and"
                              " many of them are wrong.")
    lines = [f"The picture shows {what}. Transparent areas show the background colour.{two}{each}", "",
             "Questions:"]
    for k, c in zip(keys, spec["checks"]):
        lines.append(f"- {k}: {c['q']}" + (" Answer with a number (0 if there are none)." if c["kind"] == "count"
                                           else " Answer yes or no."))
    lines += [f"- ok: {Q_OK} Answer yes or no.",
              f"- style: {Q_STYLE} One of: {', '.join(STYLES)}. Every sprite looks blocky because it is enlarged, "
              "so judge by the drawing: \"pixel art\" has hard-edged pixels in a few flat colours, usually with a "
              "dark outline, as in old video games; \"flat icon\" is a smooth vector shape in flat colours whose "
              "edges are blurred by anti-aliasing; \"emoji\" is a face or object in the style of phone emoji; "
              "\"line icon\" is drawn with outlines only, in one colour; \"3D icon\" is a glossy or shaded 3D "
              "render; \"illustration\" is a soft, shaded or detailed drawing or clip art.",
              "", "Be strict: answer yes only when you can actually see it. Lines or squiggles that only suggest "
              "writing are not letters.", ""]
    one = "{" + ", ".join(f'"{k}": "..."' for k in keys) + "}"
    lines.append(f"Reply with JSON only: {one}" if n == 1 else
                 "Reply with JSON only, one entry per sprite number: {\"1\": " + one + ", \"2\": ..., \"" + str(n)
                 + "\": ...}")
    return "\n".join(lines), pics, keys


def norm_answer(a, kind=None):
    a = str(a).strip().lower().strip(".\"'")
    if kind == "count":
        m = re.search(r"\d+", a)
        words = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
        return m.group(0) if m else (str(words.index(a)) if a in words else a)
    if kind == "style":
        return next((s for s in STYLES if s.lower() == a), "other")
    return "yes" if a in ("yes", "true", "y") else "no" if a in ("no", "false", "n") else a


def parse_reply(text, keys, n):
    """Model reply -> [answers dict or None] per sprite."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except ValueError:
        obj = {}
    if n == 1:
        obj = {"1": obj.get("1", obj) if isinstance(obj, dict) else {}}
    out = []
    for k in range(1, n + 1):
        v = obj.get(str(k)) if isinstance(obj, dict) else None
        out.append(v if isinstance(v, dict) and all(key in v for key in keys) else None)
    return out


class HFJudge:
    """A local vision-language model with transformers, greedy decoding, so a rerun gives the same answers.
    Keep the batch size: in bf16 the padding of a batch can flip an answer (1 of 384 sprites between 4 and 24)."""

    def __init__(self, name, batch=4):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        model, _, rev = name.partition("@")
        self.proc = AutoProcessor.from_pretrained(model, revision=rev or None)
        self.proc.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(model, revision=rev or None, dtype=torch.bfloat16,
                                                                 device_map="cuda").eval()
        self.torch, self.batch, self.requests = torch, batch, 0

    def __call__(self, reqs):
        """reqs: [(text, pictures, keys, n)] -> [reply text]."""
        out = []
        for i in range(0, len(reqs), self.batch):
            chunk = reqs[i:i + self.batch]
            msgs = [[{"role": "user", "content": [{"type": "image", "image": p} for p in pics]
                      + [{"type": "text", "text": text}]}] for text, pics, _, _ in chunk]
            inputs = self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                   return_tensors="pt", processor_kwargs={"padding": True},
                                                   enable_thinking=False)
            inputs = inputs.to(self.model.device)
            longest = max(n * (14 + 9 * len(keys)) for _, _, keys, n in chunk) + 20
            with self.torch.no_grad():
                gen = self.model.generate(**inputs, max_new_tokens=longest, do_sample=False)
            out.extend(self.proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
            self.requests += len(chunk)
        return out


class ClaudeJudge:
    """The local Claude Code CLI as in scripts/vlm_curate.py (subscription usage). Not frozen: the id names a
    model that can be retired, and replies are not guaranteed to repeat."""

    def __init__(self, name, workers=4, effort="low"):
        self.model, self.workers, self.effort, self.requests, self.cost = name, workers, effort, 0, 0.0

    def one(self, req):
        from vlm_curate import call_claude_cli
        text, pics, keys, n = req
        item = {"type": "object", "additionalProperties": False, "required": ["id"] + keys,
                "properties": {"id": {"type": "integer"}, **{k: {"type": "string"} for k in keys}}}
        item["properties"]["style"] = {"type": "string", "enum": STYLES}
        schema = {"schema": {"type": "object", "additionalProperties": False, "required": ["items"],
                             "properties": {"items": {"type": "array", "items": item}}}}
        text = text[:text.rindex("Reply with JSON only")] + "Return one item per sprite, `id` = its number."
        j, _ = call_claude_cli("claude-cli:" + self.model, self.effort, text, [png_bytes(p) for p in pics], schema,
                               labels={k: f"Picture {k}" for k in range(1, len(pics) + 1)})
        self.cost += j["usage"].get("cost") or 0
        items = json.loads(j["choices"][0]["message"]["content"])["items"]
        return json.dumps({str(it.get("id", 1)): it for it in items} if n > 1 else items[0])

    def __call__(self, reqs):
        from concurrent.futures import ThreadPoolExecutor
        self.requests += len(reqs)
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self.one, reqs))


def judge_tag(judge, group, bg, scale):
    return re.sub(r"[^A-Za-z0-9.]+", "-", judge.split("@")[0]) + f"_g{group}_{bg}_x{scale}"


def read_cache(path):
    cache = {}
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            cache[(r["image"], r["q"])] = r["a"]
    return cache


def questions(spec):
    """[(question text, kind)] of a prompt, the two generic ones last."""
    return [(c["q"], c["kind"]) for c in spec["checks"]] + [(Q_OK, "ok"), (Q_STYLE, "style")]


def cmd_judge(args):
    """Judge every sprite of DIR. The cache DIR/judge/<tag>.jsonl holds one answer per (image hash, question);
    a request is only sent for sprites with an answer missing, so a rerun is free and an interrupted run
    resumes. Writes DIR/judged[_<tag>].jsonl, one row per (prompt, seed), for `score`."""
    ids = set(Path(args.ids).read_text().split()) if args.ids else None
    data = Samples(args.dir, ids, args.seed_range)
    tag = judge_tag(args.judge, args.group, args.bg, args.scale)
    path = data.dir / "judge" / f"{tag}.jsonl"
    path.parent.mkdir(exist_ok=True)
    cache = read_cache(path)
    todo = []  # (spec, [(hash, image)])
    for spec, seeds in data.items():
        qs = questions(spec)
        hs = [(image_hash(im), im) for _, im in seeds]
        if args.group == 1:
            hs = list({h: (h, im) for h, im in hs if any((h, q) not in cache for q, _ in qs)}.values())
            todo.extend((spec, [x]) for x in hs)
        else:  # fixed groups of seeds, so the cells a sprite shares a picture with never change
            for i in range(0, len(hs), args.group):
                part = hs[i:i + args.group]
                if any((h, q) not in cache for h, _ in part for q, _ in qs):
                    todo.append((spec, part))
    print(f"{tag}: {len(todo)} requests to send ({len(cache)} answers cached)", flush=True)
    if todo and not args.dry_run:
        kind, _, name = args.judge.partition(":")
        backend = {"hf": HFJudge, "claude-cli": ClaudeJudge}[kind](name)
        if args.batch:
            backend.batch = args.batch
        step = backend.batch * 8 if kind == "hf" else 16
        failed = 0
        with open(path, "a") as fh:
            for i in range(0, len(todo), step):
                chunk = todo[i:i + step]
                reqs = [(*request(spec, [im for _, im in part], args.bg, args.scale), len(part))
                        for spec, part in chunk]
                retry = list(range(len(reqs)))
                for attempt in range(2):  # a reply that does not parse is asked once more
                    replies = backend([reqs[k] for k in retry])
                    retry_next = []
                    for k, reply in zip(retry, replies):
                        spec, part = chunk[k]
                        answers = parse_reply(reply, reqs[k][2], len(part))
                        if any(a is None for a in answers):
                            retry_next.append(k)
                            continue
                        for (h, _), ans in zip(part, answers):
                            for key, (q, qkind) in zip(reqs[k][2], questions(spec)):
                                a = norm_answer(ans[key], qkind)
                                cache[(h, q)] = a
                                fh.write(json.dumps({"image": h, "q": q, "a": a}) + "\n")
                    retry = retry_next
                    if not retry:
                        break
                failed += len(retry)
                fh.flush()
                print(f"  {min(i + step, len(todo))}/{len(todo)}", flush=True)
        print(f"{backend.requests} requests sent, {failed} without a usable reply"
              + (f", list-price equivalent ${backend.cost:.2f}" if getattr(backend, "cost", 0) else ""))
    rows = []
    for spec, seeds in data.items():
        for s, im in seeds:
            h = image_hash(im)
            got = [cache.get((h, q)) for q, _ in questions(spec)]
            rows.append({"id": spec["id"], "seed": s, "image": h, "answers": got[:-2], "ok": got[-2],
                         "style": got[-1]})
    out = data.dir / ("judged.jsonl" if args.judge == JUDGE and (args.group, args.bg, args.scale) == JUDGE_VIEW
                      and not ids and not args.seed_range else f"judged_{tag}.jsonl")
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    missing = sum(r["ok"] is None for r in rows)
    print(f"{len(rows)} sprites judged by {args.judge} -> {out}" + (f" ({missing} unanswered)" if missing else ""))


# ------------------------------------------------------------------------------------------- score

def edge_blend(im):
    """Share of a straight-alpha uint8 sprite's strong colour transitions (over 80 of 255 in a channel of the
    premultiplied view, along a row or a column) that pass through a pixel lying between the two sides. A smooth
    drawing shrunk to 32x32 has such anti-aliasing pixels on every edge (holdout emoji: median 0.41); pixel art
    steps straight from one colour to the next (native 32x32 pixel art: median 0.00)."""
    a = im[..., 3:].astype(np.float32) / 255
    x = np.concatenate([im[..., :3].astype(np.float32) * a, im[..., 3:].astype(np.float32)], -1)
    hard = between = 0
    for y in (x, x.transpose(1, 0, 2)):
        hard += int((np.abs(y[:, 1:] - y[:, :-1]).max(-1) > 80).sum())
        left, mid, right = y[:, :-2], y[:, 1:-1], y[:, 2:]
        span = np.abs(left - right).max(-1)
        apart = (np.abs(mid - left).max(-1) > 16) & (np.abs(mid - right).max(-1) > 16)
        centred = np.abs((mid - left) + (mid - right)).max(-1) <= span * 0.6 + 8
        inside = ((mid >= np.minimum(left, right) - 8) & (mid <= np.maximum(left, right) + 8)).all(-1)
        between += int(((span > 80) & apart & centred & inside).sum())
    return between / max(between + hard, 1)


def passes(spec, row, im=None):
    """Per-sprite verdicts from a judged (or hand-labelled) row. An unanswered question counts as a miss.
    Style is measured, not judged, and only as pixel art or not: with the sprite `im`, a prompt that names
    pixel art wants hard edges (edge_blend) and one that names any other style wants soft ones."""
    right = [a == c["a"] for a, c in zip(row["answers"], spec["checks"])]
    kinds = [c["kind"] for c in spec["checks"]]
    pixel_art = None if im is None else edge_blend(im) <= HARD_EDGES
    v = {"hit": all(right) and row["ok"] == "yes", "ok": row["ok"] == "yes", "pixel_art": pixel_art,
         "subject": all(r for r, k in zip(right, kinds) if k in ("subject", "count")),
         "style": pixel_art == (spec["style"] == "pixel art") if spec["style"] and im is not None else None}
    for kind in ("attribute", "relation", "action", "count", "text"):
        sub = [r for r, k in zip(right, kinds) if k == kind]
        v[kind] = all(sub) if sub else None
    return v


def best_of(m, n, k):
    """Chance that k of a prompt's n seeds include a hit, when m of the n hit."""
    return 1 - math.comb(n - m, k) / math.comb(n, k) if k <= n else float("nan")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def summarize(specs, verdicts):
    """specs: {id: spec}; verdicts: {id: [per-seed dict of passes()]} -> flat summary of the metrics."""
    ids = sorted(verdicts)
    hits = {i: [v["hit"] for v in verdicts[i]] for i in ids}
    flat = [(specs[i], v) for i in ids for v in verdicts[i]]
    head = {"hit": lambda sel: mean([h for i in sel for h in hits[i]]),
            "hit_any": lambda sel: mean([any(hits[i]) for i in sel]),
            "hit_best_of_4": lambda sel: mean([best_of(sum(hits[i]), len(hits[i]), 4) for i in sel]),
            "hit_best_of_8": lambda sel: mean([best_of(sum(hits[i]), len(hits[i]), 8) for i in sel])}
    out = {k: f(ids) for k, f in head.items()}
    rng = np.random.default_rng(0)  # bootstrap over prompts: the prompts are the sample, seeds are nested in them
    draws = [[ids[j] for j in rng.integers(0, len(ids), len(ids))] for _ in range(1000)]
    for k, f in head.items():
        vals = [f(d) for d in draws]
        out[f"{k}_ci95"] = [round(float(np.percentile(vals, q)), 4) for q in (2.5, 97.5)]
    for g in TABLES:
        if any(specs[i]["group"] == g for i in ids):
            out[f"hit_{g}"] = mean([h for i in ids if specs[i]["group"] == g for h in hits[i]])
    out["complete"] = mean([v["ok"] for _, v in flat])
    out["subject_ok"] = mean([v["subject"] for _, v in flat])
    for kind in ("attribute", "relation", "action"):
        out[f"{kind}_ok"] = mean([v[kind] for _, v in flat])
    out["style_ok"] = mean([v["style"] for _, v in flat])
    for st in PROMPT_STYLES:
        out[f"style_ok_{st.replace(' ', '_')}"] = mean([v["style"] for s, v in flat if s["style"] == st])
    out["hit_and_style"] = mean([v["hit"] and v["style"] is not False for _, v in flat])
    out["bare_pixel_art_share"] = mean([v["pixel_art"] for s, v in flat if s["group"] == "bare"])
    out["unstyled_pixel_art_share"] = mean([v["pixel_art"] for s, v in flat if s["style"] is None])
    bare = [v["judged_style"] for s, v in flat if s["group"] == "bare"]  # the judge's word: recorded, not scored
    out["bare_judged_style"] = {st: round(bare.count(st) / max(len(bare), 1), 4) for st in STYLES if st in bare}
    out["no_text_violations"] = mean([v["text"] is False for _, v in flat if v["text"] is not None])
    out["no_text_prompts_any_violation"] = mean([any(v["text"] is False for v in verdicts[i]) for i in ids
                                                 if verdicts[i][0]["text"] is not None])
    for n in range(1, 7):
        out[f"count_acc_{n}"] = mean([v["count"] for s, v in flat
                                      if any(c["kind"] == "count" and c["a"] == str(n) for c in s["checks"])])
    out["prompts"], out["sprites"] = len(ids), len(flat)
    return out


def load_judged(data, path):
    by = {(r["id"], r["seed"]): r for r in map(json.loads, open(path))}
    verdicts = {}
    for spec, seeds in data.items():
        rows = [by.get((spec["id"], s)) for s, _ in seeds]
        if all(r is not None for r in rows):
            verdicts[spec["id"]] = [{**passes(spec, r, im), "judged_style": r["style"]}
                                    for r, (_, im) in zip(rows, seeds)]
    return verdicts


def contact_sheets(data, verdicts, out, scale=3):
    """One sheet per group: a row per prompt, a column per seed, green frame = hit, red = miss; a dot in the
    corner marks a sprite whose style is not the one the prompt named."""
    from PIL import Image, ImageDraw, ImageFont
    font, cell, left = ImageFont.load_default(13), 32 * scale + 8, 330
    yy, xx = np.mgrid[0:32, 0:32]
    check = np.where(((yy // 4 + xx // 4) % 2)[..., None] == 0, 170, 215).astype(np.float32)  # shows white and black
    groups = {}
    for spec, seeds in data.items():
        if spec["id"] in verdicts:
            groups.setdefault(spec["group"], []).append((spec, seeds))
    for g, rows in groups.items():
        img = Image.new("RGB", (left + cell * len(rows[0][1]), cell * len(rows)), (150, 150, 160))
        draw = ImageDraw.Draw(img)
        for y, (spec, seeds) in enumerate(rows):
            vs = verdicts[spec["id"]]
            words, lines = spec["prompt"].split(), [""]
            for w in words:
                if draw.textlength(lines[-1] + " " + w, font=font) > left - 60:
                    lines.append("")
                lines[-1] = (lines[-1] + " " + w).strip()
            draw.text((4, y * cell + 4), f"{spec['id']}  {sum(v['hit'] for v in vs)}/{len(vs)}\n" + "\n".join(lines[:4]),
                      fill=(0, 0, 0), font=font)
            for x, ((_, im), v) in enumerate(zip(seeds, vs)):
                x0, y0 = left + x * cell, y * cell
                draw.rectangle([x0 + 1, y0 + 1, x0 + cell - 2, y0 + cell - 2],
                               fill=(40, 170, 60) if v["hit"] else (210, 50, 50))
                a = im[..., 3:].astype(np.float32) / 255
                rgb = (im[..., :3] * a + check * (1 - a)).round().astype(np.uint8)
                img.paste(Image.fromarray(rgb).resize((32 * scale, 32 * scale), Image.NEAREST), (x0 + 4, y0 + 4))
                if v["style"] is False:
                    draw.ellipse([x0 + 4, y0 + 4, x0 + 14, y0 + 14], fill=(255, 200, 0), outline=(0, 0, 0))
        img.save(out / f"sheet_{g}.png")


def cmd_score(args):
    data = Samples(args.dir, None, args.seed_range)
    path = data.dir / (f"judged_{args.tag}.jsonl" if args.tag else "judged.jsonl")
    verdicts = load_judged(data, path)
    specs = {s["id"]: s for s in data.specs}
    summary = {"run": data.manifest["run"], "judged": path.name, "seeds": len(data.seeds),
               **summarize(specs, verdicts)}
    suffix = (f"_{args.tag}" if args.tag else "") + (f"_s{args.seed_range[0]}-{args.seed_range[1]}"
                                                     if args.seed_range else "")
    (data.dir / f"summary{suffix}.json").write_text(json.dumps(summary, indent=1) + "\n")
    if not args.no_sheets:
        sheets = data.dir / f"sheets{suffix}"
        sheets.mkdir(exist_ok=True)
        contact_sheets(data, verdicts, sheets)
    name = args.name or data.dir.name
    for k, v in summary.items():
        if k not in ("run", "judged") and v is not None and not isinstance(v, dict):
            print(f"{name} {k} {' '.join(map(str, v)) if isinstance(v, list) else v}")


# ------------------------------------------------------------------------------------------- pixels

def pixel_stats(im):
    """Crispness of one straight-alpha uint8 sprite: (distinct colours among visible pixels, share of pixels
    with alpha strictly between 0 and 255, share of opaque pixels whose colour fewer than 3 pixels have, 1 if all
    four corners are opaque: a filled background, which only a tile should have, edge_blend)."""
    a = im[..., 3].ravel()
    rgb = im[..., :3].reshape(-1, 3).astype(np.uint32)
    code = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    opaque = code[a == 255]
    _, inv, counts = np.unique(opaque, return_inverse=True, return_counts=True)
    orphan = float((counts[inv] < 3).mean()) if len(opaque) else 0.0
    filled = float(all(im[y, x, 3] == 255 for y in (0, -1) for x in (0, -1)))
    return len(np.unique(code[a > 0])), float(((a > 0) & (a < 255)).mean()), orphan, filled, edge_blend(im)


def holdout_pixel_art(root):
    """Training views (straight alpha) of the holdout images labelled pixel_art, and whether each file is 32x32
    (shown as drawn; the 166 larger ones are resampled by the loader, which leaves no crisp pixel in them)."""
    from PIL import Image
    from torchvision import transforms
    from hf_data import premultiply_alpha
    tf = transforms.Compose([transforms.Resize(32, interpolation=transforms.InterpolationMode.LANCZOS),
                             transforms.CenterCrop(32)])
    ims, native = [], []
    for line in (REPO / "curation" / "holdout.txt").read_text().split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        p = Path(root) / line.strip()
        try:
            if json.load(open(f"{p}.json")).get("category") != "pixel_art":
                continue
            src = Image.open(p)
            pm = np.asarray(tf(premultiply_alpha(src)), dtype=np.float32)
        except (OSError, ValueError):
            continue
        a = pm[..., 3:]
        rgb = np.where(a > 0, pm[..., :3] * 255 / np.maximum(a, 1), 0)
        ims.append(np.concatenate([rgb.clip(0, 255), a], -1).round().astype(np.uint8))
        native.append(src.size == (32, 32))
    return np.stack(ims), np.array(native)


def cmd_pixels(args):
    data = Samples(args.dir)
    ref_file = Path(args.reference)
    if ref_file.exists():
        ref = json.loads(ref_file.read_text())
    else:
        ims, native = holdout_pixel_art(args.data_root)
        st = np.array([pixel_stats(im) for im in ims])
        ref = {"real": st.tolist(), "native": native.tolist()}
        ref_file.parent.mkdir(parents=True, exist_ok=True)
        ref_file.write_text(json.dumps(ref))
    real, native = np.array(ref["real"]), np.array(ref["native"], bool)
    sets = {"real_pixel_art": real, "real_pixel_art_native32": real[native]}
    gen = {s["id"]: np.array([pixel_stats(im) for _, im in seeds]) for s, seeds in data.items()}
    by = {s["id"]: s for s in data.specs}
    sets["asked_pixel_art"] = np.concatenate([v for i, v in gen.items() if by[i]["style"] == "pixel art"])
    sets["asked_other_style"] = np.concatenate([v for i, v in gen.items() if by[i]["style"] not in (None, "pixel art")])
    sets["unstyled"] = np.concatenate([v for i, v in gen.items() if by[i]["style"] is None])
    sets["not_ui"] = np.concatenate([v for i, v in gen.items() if by[i]["group"] != "ui"])  # for filled_background
    summary = {}
    for name, st in sets.items():
        summary[f"{name}_n"] = len(st)
        summary[f"{name}_colours_median"] = float(np.median(st[:, 0]))
        summary[f"{name}_colours_le16"] = round(float((st[:, 0] <= 16).mean()), 4)
        summary[f"{name}_partial_alpha"] = round(float(st[:, 1].mean()), 4)
        summary[f"{name}_partial_alpha_median"] = round(float(np.median(st[:, 1])), 4)
        summary[f"{name}_orphan"] = round(float(st[:, 2].mean()), 4)
        summary[f"{name}_orphan_median"] = round(float(np.median(st[:, 2])), 4)
        summary[f"{name}_crisp"] = round(float(((st[:, 1] <= CRISP[0]) & (st[:, 2] <= CRISP[1])).mean()), 4)
        summary[f"{name}_filled_background"] = round(float(st[:, 3].mean()), 4)
        summary[f"{name}_edge_blend_median"] = round(float(np.median(st[:, 4])), 4)
        summary[f"{name}_hard_edges"] = round(float((st[:, 4] <= HARD_EDGES).mean()), 4)
    (data.dir / "pixels.json").write_text(json.dumps(summary, indent=1) + "\n")
    name = args.name or data.dir.name
    for k, v in summary.items():
        print(f"{name} {k} {v}")


# ------------------------------------------------------------------------------------------- calibration

def calib_ids(per_group=4):
    """The prompts of the calibration set: per group, those with the lowest hash of their id."""
    ids = []
    for g in TABLES:
        own = [f"{g}-{i:02d}" for i in range(1, len(TABLES[g]) + 1)]
        ids += sorted(sorted(own, key=lambda x: hashlib.sha1(("calib:" + x).encode()).hexdigest())[:per_group])
    return ids


def cmd_calib(args):
    """Write the calibration set of DIR to --out: ids.txt, one sheet per prompt (4 sprites per row, on white and
    on dark) and questions.txt for labelling, and with --labels an HTML page of the labels, which a person can
    correct and export."""
    from PIL import Image
    out = Path(args.out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    ids = calib_ids(args.per_group)
    (out / "ids.txt").write_text("\n".join(ids) + "\n")
    data = Samples(args.dir, set(ids), (0, args.seeds))
    labels = {}
    if args.labels and Path(args.labels).exists():
        labels = {(r["id"], r["seed"]): r for r in map(json.loads, open(args.labels))}
    text, cards = [], []
    for spec, seeds in data.items():
        ims = [im for _, im in seeds]
        white, dark = panel(ims, (255, 255, 255), 8, True), panel(ims, DARK, 8, True)
        both = Image.new("RGB", (white.width, white.height * 2))
        both.paste(white, (0, 0))
        both.paste(dark, (0, white.height))
        both.save(out / "sheets" / f"{spec['id']}.png")
        text.append(f"{spec['id']}  \"{spec['prompt']}\"  style={spec['style']}\n"
                    + "".join(f"   q{i + 1}: {c['q']} (expected {c['a']})\n" for i, c in enumerate(spec["checks"])))
        for s, im in seeds:
            lab = labels.get((spec["id"], s), {})
            dark1 = base64.b64encode(png_bytes(over(im, DARK, 6))).decode()
            white1 = base64.b64encode(png_bytes(over(im, (255, 255, 255), 6))).decode()
            cards.append({"id": spec["id"], "seed": s, "image": image_hash(im), "prompt": spec["prompt"],
                          "qs": [c["q"] + f" (expected {c['a']})" for c in spec["checks"]],
                          "answers": lab.get("answers", [""] * len(spec["checks"])), "ok": lab.get("ok", ""),
                          "style": lab.get("style", ""), "white": white1, "dark": dark1})
    (out / "questions.txt").write_text("\n".join(text))
    (out / "labels.html").write_text(LABEL_HTML.replace("__CARDS__", json.dumps(cards))
                                     .replace("__STYLES__", json.dumps(STYLES)).replace("__QOK__", json.dumps(Q_OK)))
    print(f"{len(ids)} prompts x {len(data.seeds)} seeds -> {out} (sheets/, questions.txt, labels.html)")


LABEL_HTML = """<!doctype html><meta charset="utf-8"><title>hit-rate calibration labels</title>
<style>body{font:14px sans-serif;margin:16px;background:#ddd}.c{background:#fff;margin:8px 0;padding:8px;display:flex;
gap:12px}img{image-rendering:pixelated;width:192px;height:192px}input{width:5em}</style>
<p>Reference labels for the judge. Correct any answer (yes / no, a number for counts), then
<button onclick="save()">download labels.jsonl</button> and put it next to this file.</p><div id="root"></div>
<script>
const cards = __CARDS__, styles = __STYLES__, qok = __QOK__;
const root = document.getElementById("root");
cards.forEach((c, n) => {
  const d = document.createElement("div"); d.className = "c";
  let h = `<img src="data:image/png;base64,${c.white}"><img src="data:image/png;base64,${c.dark}"><div>
    <b>${c.id} seed ${c.seed}</b> &nbsp; ${c.prompt}<br>`;
  c.qs.forEach((q, i) => { h += `<input id="a${n}_${i}" value="${c.answers[i] || ""}"> ${q}<br>`; });
  h += `<input id="ok${n}" value="${c.ok}"> ${qok}<br><select id="st${n}">` +
    styles.map(s => `<option${s == c.style ? " selected" : ""}>${s}</option>`).join("") + "</select> style</div>";
  d.innerHTML = h; root.appendChild(d);
});
function save() {
  const rows = cards.map((c, n) => JSON.stringify({id: c.id, seed: c.seed, image: c.image,
    answers: c.qs.map((_, i) => document.getElementById(`a${n}_${i}`).value.trim()),
    ok: document.getElementById(`ok${n}`).value.trim(), style: document.getElementById(`st${n}`).value}));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"])); a.download = "labels.jsonl"; a.click();
}
</script>
"""


def cmd_agree(args):
    """Agreement of a judge (DIR/judged_<tag>.jsonl) with hand labels: the pass/fail verdict overall and per
    group (accuracy, precision and recall of "pass"), and each kind of question on its own."""
    specs = {s["id"]: s for s in load_prompts()}
    labels = {(r["id"], r["seed"]): r for r in map(json.loads, open(args.labels))}
    path = Path(args.dir) / (f"judged_{args.tag}.jsonl" if args.tag else "judged.jsonl")
    judged = {(r["id"], r["seed"]): r for r in map(json.loads, open(path))}
    keys = [k for k in labels if k in judged and judged[k]["ok"] is not None]
    name = args.tag or "default"
    data = Samples(args.dir)
    image = {(spec["id"], s): im for spec, seeds in data.items() for s, im in seeds}

    def prf(ks):
        ref = np.array([passes(specs[k[0]], labels[k])["hit"] for k in ks])
        got = np.array([passes(specs[k[0]], judged[k])["hit"] for k in ks])
        tp = int((ref & got).sum())
        return (len(ks), round(float((ref == got).mean()), 3), round(tp / max(int(got.sum()), 1), 3),
                round(tp / max(int(ref.sum()), 1), 3), round(float(ref.mean()), 3), round(float(got.mean()), 3))

    print(f"{name} n={len(keys)} of {len(labels)} labelled")
    print(f"{name} {'set':<12} {'n':>4} {'acc':>6} {'prec':>6} {'rec':>6} {'ref':>6} {'judge':>6}")
    for g in ["all"] + list(TABLES):
        ks = [k for k in keys if g == "all" or specs[k[0]]["group"] == g]
        if ks:
            print(f"{name} {g:<12} " + " ".join(f"{x:>6}" if i else f"{x:>4}" for i, x in enumerate(prf(ks))))
    per = {}
    for k in keys:
        spec, lab, jud = specs[k[0]], labels[k], judged[k]
        for c, a, b in zip(spec["checks"], lab["answers"], jud["answers"]):
            per.setdefault(c["kind"], []).append(a == b)
        per.setdefault("ok", []).append(lab["ok"] == jud["ok"])
        per.setdefault("style", []).append(lab["style"] == jud["style"])
        per.setdefault("pixel art or not", []).append((lab["style"] == "pixel art") == (jud["style"] == "pixel art"))
        per.setdefault("pixel art or not, by HARD_EDGES (no judge)", []).append(
            (lab["style"] == "pixel art") == (edge_blend(image[k]) <= HARD_EDGES))
    for kind, v in per.items():
        print(f"{name} answers:{kind} n={len(v)} agree={np.mean(v):.3f}")
    if args.out:
        with open(args.out, "w") as fh:
            for k in keys:
                spec, lab, jud = specs[k[0]], labels[k], judged[k]
                if passes(spec, lab)["hit"] != passes(spec, jud)["hit"]:
                    fh.write(json.dumps({"id": k[0], "seed": k[1], "prompt": spec["prompt"],
                                         "label": lab["answers"] + [lab["ok"]],
                                         "judge": jud["answers"] + [jud["ok"]]}) + "\n")


# ------------------------------------------------------------------------------------------- the prompts
# Frozen 2026-11-24. Twelve groups; each row is a prompt as a user of a sprite site would type it, followed by
# its checks. S = the subject is there, A = an attribute, R = a relation between two things, D = an action or
# a direction, C = a count, T = no letters or digits. Rendered-text spelling is scored by bench_extra.py and
# has no prompts here.

TABLES = {
    # common game items: the model should get these on nearly every seed
    "common": [
        ("pixel art iron sword", S("a sword")),
        ("pixel art red health potion", S("a potion bottle or flask"), A("Is the liquid in the bottle red?")),
        ("pixel art wooden shield", S("a shield")),
        ("pixel art gold coin", S("a coin")),
        ("pixel art treasure chest", S("a treasure chest")),
        ("pixel art golden key", S("a key")),
        ("pixel art red heart", S("a heart shape"), A("Is the heart red?")),
        ("pixel art bomb with a lit fuse", S("a bomb")),
        ("pixel art blue gem", S("a gem or crystal"), A("Is the gem blue?")),
        ("pixel art wooden bow", S("a bow (the weapon that shoots arrows)")),
        ("pixel art battle axe", S("an axe")),
        ("pixel art skull", S("a skull")),
        ("pixel art red mushroom", S("a mushroom"), A("Is the mushroom cap red?")),
        ("pixel art burning torch", S("a torch with a flame")),
        ("pixel art green slime monster", S("a slime or blob creature"), A("Is the creature green?")),
        ("pixel art ghost", S("a ghost")),
        ("pixel art steel helmet", S("a helmet")),
        ("pixel art leather boots", S("a boot or a pair of boots")),
        ("game sprite of a magic staff", S("a staff or wand")),
        ("game icon of a silver dagger", S("a dagger or knife")),
        ("rpg item: blue mana potion", S("a potion bottle or flask"), A("Is the liquid in the bottle blue?")),
        ("gold crown icon", S("a crown")),
        ("red apple sprite", S("an apple"), A("Is the apple red?")),
        ("yellow star icon", S("a star"), A("Is the star yellow?")),
        ("fish item icon", S("a fish")),
        ("flat icon of a campfire", S("a campfire (flames on logs)")),
        ("bone sprite, pixel art", S("a bone")),
        ("gold ring with a red gem, pixel art", S("a ring (jewellery)"), A("Does the ring have a red gem?")),
        ("pixel art pine tree", S("a tree")),
        ("pixel art bat enemy", S("a bat (the flying animal)")),
        ("roasted meat on a bone, pixel art", S("a piece of meat on a bone")),
        ("silver trophy cup icon", S("a trophy cup")),
        ("pixel art pickaxe", S("a pickaxe")),
        ("lightning bolt icon", S("a lightning bolt")),
    ],
    # long-tail subjects an icon set might have and game sprite sheets do not; five each of animals,
    # instruments, tools, vehicles, foods, professions and mythical creatures
    "rare": [
        ("pixel art narwhal", S("a narwhal, that is a whale with a long pointed tusk")),
        ("flamingo icon", S("a flamingo (a bird with long thin legs and a long curved neck)")),
        ("pixel art armadillo", S("an armadillo (an animal with a banded armoured shell)")),
        ("stingray", S("a stingray (a flat, wide fish with a thin tail)")),
        ("pixel art toucan", S("a toucan (a bird with a very large beak)")),
        ("pixel art saxophone", S("a saxophone (a curved brass instrument with a flared bell)")),
        ("accordion icon", S("an accordion (a musical instrument with bellows)")),
        ("pixel art harp", S("a harp (a frame with strings)")),
        ("banjo", S("a banjo (a string instrument with a round body and a long neck)")),
        ("pixel art bagpipes", S("bagpipes (a bag with several pipes)")),
        ("pixel art pipe wrench", S("a wrench")),
        ("soldering iron icon", S("a soldering iron (a handle with a thin metal tip)")),
        ("pixel art hacksaw", S("a saw with a frame and a handle")),
        ("measuring tape", S("a measuring tape")),
        ("pixel art garden trowel", S("a trowel or small hand shovel")),
        ("pixel art forklift", S("a forklift truck with its fork")),
        ("unicycle icon", S("a unicycle (one wheel with a seat)")),
        ("submarine", S("a submarine")),
        ("pixel art tractor", S("a tractor with large rear wheels")),
        ("pixel art blimp", S("a blimp or airship")),
        ("pixel art croissant", S("a croissant")),
        ("pretzel icon", S("a pretzel (a knot-shaped pastry)")),
        ("pixel art taco", S("a taco")),
        ("sushi roll", S("a piece of sushi")),
        ("pixel art pineapple", S("a pineapple")),
        ("pixel art astronaut", S("an astronaut in a space suit with a helmet")),
        ("beekeeper", S("a person in a beekeeper's suit or veiled hat")),
        ("pixel art firefighter", S("a firefighter (a person with a firefighter's helmet)")),
        ("chef with a white hat icon", S("a person wearing a tall white chef's hat")),
        ("pixel art scuba diver", S("a diver with a mask or an air tank")),
        ("pixel art griffin", S("a griffin (a winged creature with an eagle's head and a lion's body)")),
        ("minotaur", S("a minotaur (a human body with a bull's horned head)")),
        ("pixel art phoenix", S("a phoenix (a bird made of fire or with flaming wings)")),
        ("kraken icon", S("a kraken, octopus or squid-like monster with tentacles")),
        ("pixel art centaur", S("a centaur (a human upper body on a horse's body)")),
    ],
    # the same ten subjects as pixel art, as a flat icon and as an emoji, plus three line icons and three 3D
    # icons: the subject is ordinary, the style it is asked in is not the one it usually comes in
    "style": [row for subject, what in [
        ("cactus", "a cactus"), ("lighthouse", "a lighthouse"), ("penguin", "a penguin"),
        ("bicycle", "a bicycle with two wheels"), ("pizza slice", "a slice of pizza"), ("rocket", "a rocket"),
        ("umbrella", "an umbrella"), ("owl", "an owl"), ("anchor", "an anchor"), ("teapot", "a teapot")]
        for row in [(f"pixel art {subject}", S(what)), (f"flat icon of a{'n' * (subject[0] in 'aeiou')} {subject}", S(what)),
                    (f"{subject} emoji", S(what))]] + [
        ("line icon of a camera", S("a camera")),
        ("outline icon of a house", S("a house")),
        ("line icon of a light bulb", S("a light bulb")),
        ("3D icon of a gift box", S("a gift box")),
        ("3D icon of a padlock", S("a padlock")),
        ("3D rendered gold trophy icon", S("a trophy cup")),
    ],
    # two colours on two parts of one object
    "binding": [
        ("pixel art red sword with a blue handle", S("a sword"), A("Is the blade red?"), A("Is the handle blue?")),
        ("pixel art green potion in a bottle with a red cork", S("a potion bottle"), A("Is the liquid green?"),
         A("Is the cork or stopper red?")),
        ("blue shield with a yellow star on it", S("a shield"), A("Is the shield blue?"),
         A("Is there a yellow star on the shield?")),
        ("pixel art purple wizard hat with a gold star", S("a pointed wizard hat"), A("Is the hat purple?"),
         A("Is there a gold or yellow star on the hat?")),
        ("red mushroom with white spots and a yellow stem", S("a mushroom"), A("Is the cap red with white spots?"),
         A("Is the stem yellow?")),
        ("pixel art green tree with a red trunk", S("a tree"), A("Are the leaves green?"), A("Is the trunk red?")),
        ("yellow key with a green gem in the handle", S("a key"), A("Is the key yellow or gold?"),
         A("Is there a green gem on the key?")),
        ("pixel art white ghost with red eyes", S("a ghost"), A("Is the ghost white?"), A("Are its eyes red?")),
        ("black cat with green eyes, pixel art", S("a cat"), A("Is the cat black?"), A("Are its eyes green?")),
        ("orange fish with blue fins", S("a fish"), A("Is the body of the fish orange?"), A("Are the fins blue?")),
        ("pixel art blue house with a red roof", S("a house"), A("Are the walls blue?"), A("Is the roof red?")),
        ("flat icon of a green car with black wheels", S("a car"), A("Is the car body green?"),
         A("Are the wheels black?")),
        ("pink flower with a blue stem", S("a flower"), A("Are the petals pink?"), A("Is the stem blue?")),
        ("pixel art silver axe with a red handle", S("an axe"), A("Is the axe head silver or grey?"),
         A("Is the handle red?")),
        ("brown chest with a gold lock, pixel art", S("a chest"), A("Is the chest brown?"),
         A("Does it have a gold or yellow lock?")),
        ("purple gem in a gold ring", S("a ring (jewellery)"), A("Is the ring gold or yellow?"),
         A("Is the gem purple?")),
        ("pixel art red flag on a white pole", S("a flag on a pole"), A("Is the flag red?"), A("Is the pole white?")),
        ("green apple with a brown stem and a red leaf", S("an apple"), A("Is the apple green?"),
         A("Is the leaf red?")),
        ("pixel art blue bird with a yellow beak", S("a bird"), A("Is the bird's body blue?"),
         A("Is the beak yellow?")),
        ("white skull with blue glowing eyes", S("a skull"), A("Is the skull white?"), A("Are the eye sockets blue?")),
        ("pixel art yellow lantern with a green flame", S("a lantern"), A("Is the lantern yellow?"),
         A("Is the flame or light inside green?")),
        ("red heart with a white outline", S("a heart shape"), A("Is the heart red?"),
         A("Does the heart have a white outline?")),
        ("pixel art orange robot with a blue antenna", S("a robot"), A("Is the robot orange?"),
         A("Does it have a blue antenna?")),
        ("blue cup with a red handle icon", S("a cup or mug"), A("Is the cup blue?"), A("Is the handle red?")),
        ("pixel art green dragon with purple wings", S("a dragon"), A("Is the dragon's body green?"),
         A("Are the wings purple?")),
        ("black bomb with a blue fuse", S("a bomb"), A("Is the bomb black?"), A("Is the fuse blue?")),
        ("pixel art pink slime with a yellow crown", S("a slime or blob creature"), A("Is the slime pink?"),
         A("Is it wearing a yellow or gold crown?")),
        ("gray rock with green moss on top, pixel art", S("a rock"), A("Is the rock grey?"),
         A("Is there green moss on top of it?")),
        ("red umbrella with a yellow handle", S("an umbrella"), A("Is the canopy red?"), A("Is the handle yellow?")),
        ("pixel art blue fish with an orange tail", S("a fish"), A("Is the body of the fish blue?"),
         A("Is the tail orange?")),
        ("yellow star with a red border", S("a star"), A("Is the star yellow?"), A("Does it have a red border?")),
        ("pixel art brown boots with green laces", S("a boot or a pair of boots"), A("Are the boots brown?"),
         A("Are there green laces?")),
        ("white egg with purple spots", S("an egg"), A("Is the egg white?"), A("Does it have purple spots?")),
        ("pixel art cyan sword with a gold hilt", S("a sword"), A("Is the blade cyan or light blue?"),
         A("Is the hilt gold or yellow?")),
    ],
    # one to six of a thing, six prompts per number
    "count": [
        ("a single gold coin, pixel art", C(1, "coins")),
        ("one red apple", C(1, "apples")),
        ("pixel art one heart", C(1, "hearts")),
        ("one blue gem icon", C(1, "gems")),
        ("a single green tree, pixel art", C(1, "trees")),
        ("one white egg", C(1, "eggs")),
        ("two crossed swords, pixel art", C(2, "swords")),
        ("two red cherries", C(2, "cherries")),
        ("pixel art two gold keys", C(2, "keys")),
        ("two blue potions", C(2, "potion bottles")),
        ("two yellow stars", C(2, "stars")),
        ("pixel art two green slimes", C(2, "slime creatures")),
        ("three gold coins, pixel art", C(3, "coins")),
        ("three red hearts in a row", C(3, "hearts")),
        ("pixel art three arrows", C(3, "arrows")),
        ("three green gems", C(3, "gems")),
        ("3 eggs in a nest", C(3, "eggs")),
        ("pixel art three mushrooms", C(3, "mushrooms")),
        ("four gold coins, pixel art", C(4, "coins")),
        ("four blue squares in a grid", C(4, "blue squares")),
        ("pixel art four red hearts", C(4, "hearts")),
        ("4 yellow stars", C(4, "stars")),
        ("four green apples", C(4, "apples")),
        ("pixel art four skulls", C(4, "skulls")),
        ("five gold coins, pixel art", C(5, "coins")),
        ("five red hearts in a row", C(5, "hearts")),
        ("pixel art five blue gems", C(5, "gems")),
        ("5 yellow stars", C(5, "stars")),
        ("five white bones", C(5, "bones")),
        ("pixel art five green bottles", C(5, "bottles")),
        ("six gold coins, pixel art", C(6, "coins")),
        ("six red apples", C(6, "apples")),
        ("pixel art six eggs in a carton", C(6, "eggs")),
        ("6 blue dots", C(6, "blue dots")),
        ("six yellow stars", C(6, "stars")),
        ("pixel art six arrows", C(6, "arrows")),
    ],
    # two objects and where one is relative to the other
    "spatial": [
        ("pixel art bird above a tree", S("a bird"), S("a tree"), R("Is the bird above the tree, not touching it?")),
        ("a key to the left of a treasure chest", S("a key"), S("a chest"), R("Is the key to the left of the chest?")),
        ("pixel art cat sitting on top of a box", S("a cat"), S("a box"), R("Is the cat on top of the box?")),
        ("a star inside a circle", S("a star"), S("a circle or ring"), R("Is the star inside the circle?")),
        ("pixel art sword to the right of a shield", S("a sword"), S("a shield"),
         R("Is the sword to the right of the shield, not on top of it?")),
        ("a sun above a house", S("a sun"), S("a house"), R("Is the sun above the house?")),
        ("pixel art fish below a boat", S("a fish"), S("a boat"), R("Is the fish below the boat?")),
        ("an apple next to a banana", S("an apple"), S("a banana"), R("Are the apple and the banana side by side?")),
        ("pixel art mushroom under a tree", S("a mushroom"), S("a tree"),
         R("Is the mushroom at the foot of the tree or under its crown?")),
        ("a heart inside a square frame", S("a heart shape"), S("a square frame"),
         R("Is the heart inside the frame?")),
        ("pixel art potion on a table", S("a potion bottle"), S("a table"), R("Is the bottle standing on the table?")),
        ("a moon above a mountain", S("a moon"), S("a mountain"), R("Is the moon above the mountain?")),
        ("pixel art crown on top of a skull", S("a crown"), S("a skull"), R("Is the crown on top of the skull?")),
        ("a ball under a table", S("a ball"), S("a table"), R("Is the ball under the table?")),
        ("pixel art flag on top of a castle tower", S("a flag"), S("a tower"), R("Is the flag on top of the tower?")),
        ("a coin to the right of a key", S("a coin"), S("a key"), R("Is the coin to the right of the key?")),
        ("pixel art ghost to the left of a tombstone", S("a ghost"), S("a tombstone"),
         R("Is the ghost to the left of the tombstone?")),
        ("a bird on a branch", S("a bird"), S("a branch"), R("Is the bird sitting on the branch?")),
        ("pixel art gem inside an open chest", S("a gem"), S("an open chest"), R("Is the gem inside the chest?")),
        ("a cloud above an umbrella", S("a cloud"), S("an umbrella"), R("Is the cloud above the umbrella?")),
        ("pixel art arrow stuck in a target", S("an arrow"), S("a round target"), R("Is the arrow stuck in the target?")),
        ("a dog next to a doghouse", S("a dog"), S("a doghouse or small house"),
         R("Is the dog beside the doghouse (not inside it)?")),
        ("pixel art candle on top of a book", S("a candle"), S("a book"), R("Is the candle standing on the book?")),
        ("a star on top of a pine tree", S("a star"), S("a pine tree"), R("Is the star at the top of the tree?")),
        ("pixel art fish inside a round bowl", S("a fish"), S("a bowl"), R("Is the fish inside the bowl?")),
        ("a red ball to the left of a blue cube", S("a red ball"), S("a blue cube or square"),
         R("Is the red ball to the left of the blue cube?")),
        ("pixel art green bottle to the right of a red bottle", S("a green bottle"), S("a red bottle"),
         R("Is the green bottle to the right of the red bottle?")),
        ("a small tree on an island surrounded by water", S("a tree"), S("an island or patch of land in water"),
         R("Is the tree standing on the island?")),
        ("pixel art skull on top of a pile of bones", S("a skull"), S("several bones"),
         R("Is the skull on top of the bones?")),
        ("a hat above a pair of boots", S("a hat"), S("a pair of boots"), R("Is the hat above the boots?")),
        ("pixel art torch to the left of a door", S("a torch"), S("a door"), R("Is the torch to the left of the door?")),
        ("a butterfly above a flower", S("a butterfly"), S("a flower"), R("Is the butterfly above the flower?")),
    ],
    # which way something faces or points, and characters doing something
    "action": [
        ("pixel art knight facing left", S("a knight"), D("Is the knight facing the left side of the image?")),
        ("pixel art dragon facing right", S("a dragon"), D("Is the dragon's head facing the right side of the image?")),
        ("a duck facing left", S("a duck"), D("Is the duck facing the left side of the image?")),
        ("pixel art car side view facing right", S("a car seen from the side"),
         D("Is the front of the car toward the right side of the image?")),
        ("fish swimming to the left", S("a fish"), D("Is the fish's head toward the left side of the image?")),
        ("pixel art horse facing right", S("a horse"), D("Is the horse facing the right side of the image?")),
        ("arrow pointing up", S("an arrow"), D("Does the arrow point straight up?")),
        ("pixel art arrow pointing left", S("an arrow"), D("Does the arrow point to the left?")),
        ("a hand pointing right icon", S("a hand"), D("Does a finger point to the right?")),
        ("pixel art spaceship pointing up", S("a spaceship"), D("Is the nose of the ship pointing up?")),
        ("pixel art wizard seen from behind", S("a wizard"),
         D("Is the character seen from behind, with no face visible?")),
        ("skeleton warrior facing left, pixel art", S("a skeleton"),
         D("Is the skeleton facing the left side of the image?")),
        ("pixel art bird flying to the right", S("a bird"), D("Is the bird's head toward the right side of the image?")),
        ("pixel art tank facing left", S("a tank (military vehicle)"), D("Does the gun barrel point to the left?")),
        ("a rocket pointing up and to the right", S("a rocket"),
         D("Does the rocket's nose point diagonally to the upper right?")),
        ("pixel art snail crawling to the left", S("a snail"), D("Is the snail's head toward the left side of the image?")),
        ("sword pointing down, pixel art", S("a sword"), D("Does the tip of the blade point down?")),
        ("pixel art ninja throwing a shuriken", S("a ninja (a person)"), S("a shuriken or throwing star")),
        ("pixel art wizard casting a fireball", S("a wizard (a person)"), S("a fireball or flame")),
        ("a dog running", S("a dog"), D("Are the dog's legs in a running pose?")),
        ("pixel art knight swinging a sword", S("a knight (a person in armour)"), A("Is the knight holding a sword?")),
        ("archer drawing a bow, pixel art", S("a person"), A("Is the person holding a bow?")),
        ("pixel art frog jumping", S("a frog"), D("Is the frog in mid-jump with its legs stretched out?")),
        ("a man fishing with a rod", S("a person"), A("Is the person holding a fishing rod?")),
        ("pixel art miner swinging a pickaxe", S("a person"), A("Is the person holding a pickaxe?")),
        ("a cat sleeping", S("a cat"), D("Is the cat lying down or curled up asleep?")),
        ("pixel art bird flying with wings spread", S("a bird"), D("Are both wings spread out?")),
        ("a person waving hello icon", S("a person"), D("Is one arm raised as in waving?")),
        ("pixel art skeleton holding a shield", S("a skeleton"), A("Is the skeleton holding a shield?")),
        ("a chef holding a frying pan", S("a person in a chef's hat"), A("Is the person holding a frying pan?")),
        ("pixel art hero jumping with arms raised", S("a person or game character"), D("Are both arms raised?")),
        ("a girl holding a red balloon", S("a girl or person"), A("Is the person holding a red balloon?")),
        ("pixel art dragon breathing fire", S("a dragon"), D("Is fire coming out of the dragon's mouth?")),
        ("a monkey hanging from a branch", S("a monkey"), D("Is the monkey hanging from a branch or vine?")),
    ],
    # a character with two or three stated attributes
    "character": [
        ("pixel art wizard with a blue robe, a white beard and a wooden staff", S("a wizard (a person)"),
         A("Is the robe blue?"), A("Does the character have a white beard?"), A("Is the character holding a staff?")),
        ("pixel art knight in silver armor with a red cape", S("a knight (a person in armour)"),
         A("Is the armour silver or grey?"), A("Is there a red cape?")),
        ("a pirate with an eye patch and a red bandana", S("a pirate (a person)"), A("Is there an eye patch?"),
         A("Is there a red bandana or red headwear?")),
        ("pixel art elf archer with green clothes and blonde hair", S("a person with a bow"),
         A("Are the clothes green?"), A("Is the hair blonde or yellow?")),
        ("pixel art princess with a pink dress and a gold crown", S("a princess (a person in a dress)"),
         A("Is the dress pink?"), A("Is there a gold or yellow crown?")),
        ("a zombie with green skin and torn brown clothes", S("a zombie (a humanoid figure)"), A("Is the skin green?"),
         A("Are the clothes brown?")),
        ("pixel art robot with a square head and red eyes", S("a robot"), A("Is the head square or boxy?"),
         A("Are the eyes red?")),
        ("a viking with a horned helmet and an orange beard", S("a person"), A("Is there a helmet with horns?"),
         A("Is there an orange or red beard?")),
        ("pixel art witch with a purple hat and a broom", S("a witch (a person in a pointed hat)"),
         A("Is the hat purple?"), A("Is there a broom?")),
        ("a ninja in black with a red headband", S("a ninja (a person)"), A("Are the clothes black?"),
         A("Is there a red headband?")),
        ("pixel art king with a gold crown and a red robe", S("a king (a person with a crown)"),
         A("Is the crown gold or yellow?"), A("Is the robe red?")),
        ("a girl with pink hair and a blue dress", S("a girl or woman"), A("Is the hair pink?"),
         A("Is the dress blue?")),
        ("pixel art dwarf with a brown beard and an axe", S("a dwarf (a short bearded person)"),
         A("Is the beard brown?"), A("Is the character holding an axe?")),
        ("an old man with a gray beard and a green hat", S("a man"), A("Is there a grey or white beard?"),
         A("Is there a green hat?")),
        ("pixel art astronaut in a white suit with an orange visor", S("an astronaut"), A("Is the suit white?"),
         A("Is the visor orange?")),
        ("a clown with a red nose and blue hair", S("a clown"), A("Is the nose red?"), A("Is the hair blue?")),
        ("pixel art skeleton with a gold crown and a purple cape", S("a skeleton"),
         A("Is there a gold or yellow crown?"), A("Is there a purple cape?")),
        ("a farmer with a straw hat and blue overalls", S("a person"), A("Is there a yellow or straw hat?"),
         A("Are the clothes blue?")),
        ("pixel art goblin with green skin, big ears and a dagger", S("a goblin (a small humanoid creature)"),
         A("Is the skin green?"), A("Are the ears large or pointed?"), A("Is it holding a dagger or knife?")),
        ("a vampire with a black cape and pale skin", S("a vampire (a person)"), A("Is there a black cape?"),
         A("Is the skin pale or white?")),
        ("pixel art mermaid with red hair and a green tail", S("a mermaid (a person with a fish tail)"),
         A("Is the hair red?"), A("Is the tail green?")),
        ("a boy with a red cap and a yellow shirt", S("a boy or person"), A("Is there a red cap?"),
         A("Is the shirt yellow?")),
        ("pixel art samurai with red armor and a katana", S("a samurai (a person in armour)"),
         A("Is the armour red?"), A("Is the character holding a sword?")),
        ("a snowman with a black top hat and an orange carrot nose", S("a snowman"), A("Is there a black hat?"),
         A("Is the nose orange?")),
        ("pixel art angel with white wings and a gold halo", S("an angel (a person with wings)"),
         A("Are the wings white?"), A("Is there a gold or yellow halo?")),
        ("a devil with red skin, horns and a pitchfork", S("a devil (a humanoid figure)"), A("Is the skin red?"),
         A("Are there horns?"), A("Is there a pitchfork or trident?")),
        ("pixel art cowboy with a brown hat and a red scarf", S("a person"), A("Is there a brown hat?"),
         A("Is there a red scarf or bandana?")),
        ("a doctor in a white coat with a stethoscope", S("a person"), A("Is the coat white?"),
         A("Is there a stethoscope?")),
        ("pixel art fairy with blue wings and a yellow dress", S("a fairy (a small person with wings)"),
         A("Are the wings blue?"), A("Is the dress yellow?")),
        ("a police officer with a blue uniform and a cap", S("a person"), A("Is the uniform blue?"),
         A("Is the person wearing a cap?")),
        ("pixel art orc with green skin and a wooden club", S("an orc (a brutish humanoid creature)"),
         A("Is the skin green?"), A("Is it holding a club?")),
        ("a queen with a purple dress and a silver crown", S("a queen (a woman with a crown)"),
         A("Is the dress purple?"), A("Is the crown silver, grey or white?")),
        ("pixel art thief with a brown hood and a dagger", S("a person"), A("Is there a brown hood?"),
         A("Is the person holding a dagger or knife?")),
        ("santa claus with a red hat and a white beard", S("Santa Claus"), A("Is the hat red?"),
         A("Is there a white beard?")),
    ],
    # one to three words and no style: is the subject right. Which style comes out is recorded, not scored.
    "bare": [(p, S(w)) for p, w in [
        ("sword", "a sword"), ("a dog", "a dog"), ("coffee cup", "a cup or mug"), ("cat", "a cat"),
        ("tree", "a tree"), ("house", "a house"), ("heart", "a heart shape"), ("key", "a key"),
        ("apple", "an apple"), ("car", "a car"), ("fish", "a fish"), ("robot", "a robot"),
        ("potion", "a potion bottle or flask"), ("shield", "a shield"), ("star", "a star"),
        ("flower", "a flower"), ("bird", "a bird"), ("book", "a book"), ("skull", "a skull"),
        ("pizza", "a pizza or a slice of pizza"), ("rocket", "a rocket"), ("crown", "a crown"),
        ("mushroom", "a mushroom"), ("ghost", "a ghost"), ("a boat", "a boat or ship"),
        ("treasure chest", "a treasure chest"), ("dragon", "a dragon"), ("hammer", "a hammer"),
        ("a frog", "a frog"), ("banana", "a banana"), ("gold coin", "a coin"), ("lightbulb", "a light bulb"),
        ("snowman", "a snowman"), ("a horse", "a horse"), ("guitar", "a guitar"), ("cupcake", "a cupcake or muffin")]],
    # terrain tiles (should fill the square) and interface elements
    "ui": [
        ("grass tile, pixel art", S("grass seen from above"), A("Does the texture fill the whole square image?")),
        ("pixel art stone brick wall tile", S("a wall of stone bricks"),
         A("Does the texture fill the whole square image?")),
        ("water tile, top down", S("water"), A("Does the texture fill the whole square image?")),
        ("pixel art sand tile", S("sand"), A("Does the texture fill the whole square image?")),
        ("wooden plank floor tile", S("wooden planks"), A("Does the texture fill the whole square image?")),
        ("pixel art dirt tile", S("dirt or soil"), A("Does the texture fill the whole square image?")),
        ("lava tile", S("lava"), A("Does the texture fill the whole square image?")),
        ("pixel art cobblestone path tile", S("cobblestones or paving stones"),
         A("Does the texture fill the whole square image?")),
        ("snow tile", S("snow"), A("Does the texture fill the whole square image?")),
        ("pixel art dungeon floor tile", S("a stone floor"), A("Does the texture fill the whole square image?")),
        ("red brick wall texture", S("a brick wall"), A("Are the bricks red or red-brown?"),
         A("Does the texture fill the whole square image?")),
        ("pixel art grass tile with small flowers", S("grass seen from above"), A("Are there small flowers in it?"),
         A("Does the texture fill the whole square image?")),
        ("pixel art health bar, half full", S("a horizontal bar or gauge"),
         A("Is the bar partly filled, neither empty nor full?")),
        ("empty inventory slot frame", S("a square frame or slot"), A("Is the inside of the frame empty?")),
        ("pixel art mouse cursor arrow", S("a mouse pointer arrow")),
        ("blue button with a white arrow pointing right", S("a button"), A("Is the button blue?"),
         A("Is there a white arrow pointing right on it?"), T),
        ("pixel art checkbox with a green check mark", S("a box or square"), A("Is there a green check mark?")),
        ("pixel art play button, green triangle", S("a triangle pointing right"), A("Is the triangle or button green?"), T),
        ("pause icon", S("two vertical bars side by side")),
        ("pixel art gear settings icon", S("a gear or cogwheel")),
        ("speaker volume icon", S("a loudspeaker")),
        ("pixel art empty heart container, outline only", S("a heart shape"),
         A("Is the heart only an outline, not filled with red?")),
        ("pixel art dialog box frame, empty", S("a rectangular frame or panel"), T),
        ("magnifying glass search icon", S("a magnifying glass")),
        ("pixel art home button icon", S("a house")),
        ("hamburger menu icon, three lines", S("three horizontal lines stacked")),
        ("pixel art star rating, three stars", C(3, "stars")),
        ("progress bar, almost full, green", S("a horizontal bar or gauge"), A("Is the filled part green?"),
         A("Is the bar more than half filled?")),
        ("pixel art toggle switch, on", S("a toggle switch or slider")),
        ("wooden UI panel frame", S("a rectangular frame or panel"), A("Does it look like wood (brown)?"), T),
        ("pixel art up arrow button", S("an arrow pointing up")),
        ("round red button", S("a round button or disc"), A("Is it red?"), T),
        ("pixel art padlock icon", S("a padlock")),
        ("save icon floppy disk", S("a floppy disk")),
    ],
    # things that carry writing in real life, described without any wording: no letters should appear
    "notext": [
        ("game UI button, blue with a white arrow", S("a button"), A("Is there a white arrow on it?"), T),
        ("pixel art wooden signpost", S("a wooden sign on a post"), T),
        ("pixel art parchment scroll", S("a scroll"), T),
        ("open book, pixel art", S("an open book"), T),
        ("closed red spellbook with a gold clasp", S("a closed book"), T),
        ("pixel art computer monitor", S("a computer monitor or screen"), T),
        ("price tag icon", S("a tag or label"), T),
        ("green game button, rounded", S("a button"), T),
        ("pixel art speech bubble", S("a speech bubble"), T),
        ("hanging shop sign with a sword symbol", S("a hanging sign"), T),
        ("pixel art stone tablet", S("a stone tablet or slab"), T),
        ("red ribbon banner", S("a ribbon or banner"), T),
        ("pixel art folded map", S("a map"), T),
        ("envelope letter icon", S("an envelope"), T),
        ("pixel art handheld game console", S("a handheld game console"), T),
        ("smartphone icon", S("a phone"), T),
        ("pixel art tombstone", S("a tombstone"), T),
        ("road sign, yellow diamond", S("a diamond-shaped sign"), T),
        ("pixel art potion bottle with a paper label", S("a bottle"), T),
        ("notepad with a pencil icon", S("a notepad or sheet of paper"), T),
        ("pixel art television set", S("a television"), T),
        ("orange UI button, pressed", S("a button"), T),
        ("cardboard box with a shipping label", S("a box"), T),
        ("pixel art quest scroll with a red wax seal", S("a scroll"), T),
        ("chalkboard icon", S("a chalkboard or blackboard"), T),
        ("pixel art arcade cabinet", S("an arcade machine"), T),
        ("gold badge shield emblem", S("a badge or shield"), T),
        ("pixel art menu panel with three buttons", S("a panel with buttons"), T),
        ("name tag sticker icon", S("a tag, sticker or label"), T),
        ("pixel art rolled newspaper", S("a newspaper or roll of paper"), T),
        ("pixel art laptop", S("a laptop computer"), T),
        ("yellow ticket icon", S("a ticket"), T),
        ("pixel art medieval tavern sign", S("a hanging sign"), T),
        ("pixel art stack of books", S("several books"), T),
    ],
    # the way people actually type: size and mood words, platform words, a purpose instead of a description
    "tricky": [
        ("tiny red mushroom", S("a mushroom"), A("Is the cap red?")),
        ("cute slime", S("a slime or blob creature")),
        ("8-bit heart", S("a heart shape")),
        ("retro spaceship", S("a spaceship")),
        ("icon for my game inventory: healing potion", S("a potion bottle or flask")),
        ("rpg sword item 16x16", S("a sword")),
        ("chibi knight", S("a knight (a person in armour)")),
        ("kawaii cat face", S("a cat's face")),
        ("top down tree for rpg map", S("a tree")),
        ("simple shield logo", S("a shield")),
        ("little cute ghost, 8-bit style", S("a ghost")),
        ("small green gem for a match 3 game", S("a gem or crystal"), A("Is the gem green?")),
        ("enemy bat sprite for platformer", S("a bat (the flying animal)")),
        ("nes style hero with a sword", S("a person or game character"), A("Is the character holding a sword?")),
        ("gameboy style tree, four shades of green", S("a tree"), A("Is the whole image in shades of green only?")),
        ("cool fire sword", S("a sword"), A("Is the sword on fire or flame-coloured?")),
        ("a really shiny diamond", S("a diamond or gem")),
        ("coin pickup sprite", S("a coin")),
        ("loot bag icon", S("a bag or sack")),
        ("minimalist house icon", S("a house")),
        ("super tiny key", S("a key")),
        ("cute pixel dog", S("a dog")),
        ("food item: cheese wedge", S("a piece of cheese")),
        ("16-bit treasure chest, closed", S("a treasure chest"), A("Is the chest closed?")),
        ("boss monster, big red demon", S("a demon or monster"), A("Is the creature red?")),
        ("player ship for space shooter", S("a spaceship")),
        ("magic wand with sparkles", S("a wand"), A("Are there sparkles or stars around it?")),
        ("health pickup, red cross medkit", S("a first-aid kit or a cross symbol"), A("Is there a red cross?")),
        ("old school rpg potion sprite", S("a potion bottle or flask")),
        ("sticker of a happy sun", S("a sun"), A("Does the sun have a smiling face?")),
        ("cute tiny frog, retro game style", S("a frog")),
        ("dungeon door, wooden, for roguelike", S("a door")),
        ("weapon icon bow and arrow", S("a bow (the weapon)"), S("an arrow")),
        ("just a plain gold star", S("a star"), A("Is the star gold or yellow?")),
    ],
}
JUDGE_VIEW = (1, "both", 8)  # sprites per request, backgrounds, upscale: the view the default judge was chosen with


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts", help="write curation/hit_prompts.jsonl from the tables (done once)")
    p.add_argument("--force", action="store_true")
    s = sub.add_parser("sample")
    s.add_argument("run_dir")
    s.add_argument("--out", required=True)
    s.add_argument("--seeds", type=int, default=16)
    s.add_argument("--guidance", type=float, default=3.0)
    s.add_argument("--steps", type=int, default=35)
    s.add_argument("--sampler", default="heun", choices=["heun", "dpmpp_2m", "dpmpp_2m_sde", "euler"])
    s.add_argument("--interval", type=float, nargs=2, default=None, metavar=("LO", "HI"))
    s.add_argument("--weights", default=None, help="raw | ema<decay> (default: longest EMA)")
    s.add_argument("--quality", type=int, default=5, help="1-5, 0 = no label (the site sends 5)")
    s.add_argument("--category", default=None, help="category label (the site sends none)")
    s.add_argument("--batch", type=int, default=256)
    s.add_argument("--amp", action="store_true", help="bf16 autocast as hf_eval.py --amp (default: fp32, as the "
                   "site and hf_sample.py; compare models sampled the same way)")
    s.add_argument("--rewrite", default=None, help="module:function mapping a prompt to the text sent to the model")
    s.add_argument("--note", default=None, help="free text kept in the manifest")
    for name in ("judge", "score", "agree"):
        j = sub.add_parser(name)
        j.add_argument("dir")
        j.add_argument("--seed_range", type=int, nargs=2, default=None, metavar=("LO", "HI"), help="seeds LO..HI-1")
        if name == "judge":
            j.add_argument("--judge", default=JUDGE, help="hf:<model>[@revision] | claude-cli:<model>")
            j.add_argument("--group", type=int, default=JUDGE_VIEW[0], help="sprites per request (4 per row)")
            j.add_argument("--bg", default=JUDGE_VIEW[1], choices=["white", "both"], help="both = also on dark")
            j.add_argument("--scale", type=int, default=JUDGE_VIEW[2])
            j.add_argument("--batch", type=int, default=None, help="hf: requests per forward pass")
            j.add_argument("--ids", default=None, help="file of prompt ids to judge (default: all)")
            j.add_argument("--dry-run", action="store_true")
        else:
            j.add_argument("--tag", default=None, help="judged_<tag>.jsonl instead of judged.jsonl")
        if name == "score":
            j.add_argument("--name", default=None)
            j.add_argument("--no_sheets", action="store_true")
        if name == "agree":
            j.add_argument("--labels", required=True)
            j.add_argument("--out", default=None, help="write the disagreements here (JSONL)")
    x = sub.add_parser("pixels")
    x.add_argument("dir")
    x.add_argument("--name", default=None)
    x.add_argument("--data_root", default=str(REPO), help="where the holdout's data_v12/ paths resolve")
    x.add_argument("--reference", default=str(REPO / "outputs/benchmark/hit/pixels_reference.json"))
    c = sub.add_parser("calib")
    c.add_argument("dir")
    c.add_argument("--out", required=True)
    c.add_argument("--per_group", type=int, default=4)
    c.add_argument("--seeds", type=int, default=8)
    c.add_argument("--labels", default=None)
    args = ap.parse_args()
    {"prompts": write_prompts, "sample": cmd_sample, "judge": cmd_judge, "score": cmd_score, "pixels": cmd_pixels,
     "calib": cmd_calib, "agree": cmd_agree}[args.cmd](args)


if __name__ == "__main__":
    main()
