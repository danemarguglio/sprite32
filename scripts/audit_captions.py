"""Audit the hand-made + staged data on the training view: does each caption's claim match the pixels?"""
import json, re, sys, random
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
SKIP = {"pixel_art_atlas", "compositions", "textless_ui", "rendered_text", "rendered_text2"}
PIX = re.compile(r"\bpixel[ -]?art\b|\bpixelated\b|\b8-bit\b|\b16-bit\b", re.I)
BG = re.compile(r"\b(tile|texture|block|background|backdrop|pattern|wall|floor|ground|terrain|square|scene|landscape|panel|filled|sky|frame|card|icon on)\b", re.I)
TXT = re.compile(r"[\"“']|\b(says|reads|text|letter|letters|word|words|number|digit|label|labelled|labeled|written)\b", re.I)

def work(p):
    import bench_hit as B
    from hf_data import premultiply_alpha
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize(32, interpolation=transforms.InterpolationMode.LANCZOS), transforms.CenterCrop(32)])
    try:
        im = Image.open(p); big = max(im.size) > 32
        v = tf(premultiply_alpha(im.convert("RGBA")))
        a = np.asarray(v)
        v = Image.fromarray(np.concatenate([(a[..., :3].astype(np.float32) * 255 / np.maximum(a[..., 3:4], 1)).clip(0, 255).astype(np.uint8), a[..., 3:4]], -1), "RGBA")
        ncol, soft, orphan, filled, eb = B.pixel_stats(np.asarray(v))
        c = np.asarray(v)[[0, 0, -1, -1], [0, -1, 0, -1], :3].astype(int)
        corner = "white" if c.min() > 230 else "black" if c.max() < 25 else "filled"
        m = json.load(open(p + ".json"))
        s, l = m.get("verbose_description") or "", m.get("description") or ""
        return (p, big, ncol, round(soft, 3), bool(filled), round(eb, 3), bool(PIX.search(s) or PIX.search(l)), bool(BG.search(s) or BG.search(l)),
                bool(m.get("has_text")), bool(TXT.search(s) or TXT.search(l)), m.get("category"), m.get("quality"), corner)
    except Exception as e:
        return None

if __name__ == "__main__":
    roots = [Path("data_v14"), Path("data_incoming/_final")]
    paths = [str(p) for r in roots for d in sorted(r.iterdir()) if d.is_dir() and d.name not in SKIP for p in d.rglob("*.png") if p.is_file()]
    with Pool(12) as pool:
        res = [r for r in pool.map(work, paths, chunksize=1000) if r]
    import bench_hit as B
    H = B.HARD_EDGES
    with open("curation/audit_v15.tsv", "w") as fh:
        fh.write("path\tbig\tcolours\tsoft\tfilled\tedge_blend\tsays_pixel\tsays_bg\thas_text\tsays_text\tcategory\tquality\tcorner\n")
        for r in res:
            fh.write("\t".join(str(int(x)) if isinstance(x, bool) else str(x) for x in r) + "\n")
    n = len(res); print("images", n, "hard-edge threshold", H)
    px = [r for r in res if r[6]]
    print(f"caption says pixel art: {len(px)} ({len(px)/n:.1%}); of those soft-edged (edge_blend > {H}): {sum(r[5] > H for r in px)}"
          f" ({sum(r[5] > H for r in px)/len(px):.1%}); from >32px originals: {sum(r[1] for r in px)}; soft among those: {sum(r[1] and r[5] > H for r in px)}")
    print("  colours median: says pixel + hard", np.median([r[2] for r in px if r[5] <= H]), "says pixel + soft", np.median([r[2] for r in px if r[5] > H]))
    np_ = [r for r in res if not r[6]]
    print(f"caption does NOT say pixel art: {len(np_)}; of those hard-edged: {sum(r[5] <= H for r in np_)} ({sum(r[5] <= H for r in np_)/len(np_):.1%})")
    f = [r for r in res if r[4]]
    print(f"filled background: {len(f)} ({len(f)/n:.1%}); caption has no tile/background word: {sum(not r[7] for r in f)}")
    t = [r for r in res if r[8]]
    print(f"has_text flag: {len(t)} ({len(t)/n:.1%}); caption has no text word or quote: {sum(not r[9] for r in t)}")
    by = defaultdict(Counter)
    for r in res:
        s = r[0].split("/")[2 if r[0].startswith("data_incoming") else 1]
        by[s]["n"] += 1; by[s]["pix_soft"] += r[6] and r[5] > H; by[s]["fill_nobg"] += r[4] and not r[7]; by[s]["text"] += r[8]
    for k in ("pix_soft", "fill_nobg", "text"):
        print(k, [(s, c[k], f"{c[k]/c['n']:.0%}") for s, c in sorted(by.items(), key=lambda kv: -kv[1][k])[:12]])
    print("quality", sorted(Counter(r[11] for r in res).items()))
