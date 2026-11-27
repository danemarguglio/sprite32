"""Find 32x32 images that are a smaller sprite at an integer scale: every f x f block uniform (f = 2, 3, 4),
at any grid offset. Writes curation/doubled_v15.tsv (path, factor, has16tag)."""
import json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
SKIP = {"pixel_art_atlas", "compositions", "textless_ui", "rendered_text", "rendered_text2"}

def factor(a):
    """a: (32,32,4) premultiplied uint8. Largest f whose blocks are all uniform over the content, else 1."""
    ys, xs = np.nonzero(a[..., 3])
    if len(ys) == 0:
        return 0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    opaque = a[..., 3].all()
    for f in (4, 3, 2):
        for oy in range(f):
            for ox in range(f):
                # grid anchored at (oy, ox); for sprites with transparency the content box must sit on the grid
                if not opaque and ((y0 - oy) % f or (x0 - ox) % f or (y1 - oy) % f or (x1 - ox) % f):
                    continue
                c = a[oy:, ox:]
                h, w = (c.shape[0] // f) * f, (c.shape[1] // f) * f
                if h < 24 or w < 24:
                    continue
                b = c[:h, :w].reshape(h // f, f, w // f, f, 4)
                if (b == b[:, :1, :, :1]).all():
                    return f
    return 1

def work(p):
    try:
        im = Image.open(p)
        if im.size != (32, 32):
            return p, -1, 0, False
        a = np.asarray(im.convert("RGBA")).copy()
        a[a[..., 3] == 0] = 0
        f = factor(a)
        ncol = len(np.unique(a.reshape(-1, 4), axis=0))
        m = json.load(open(p + ".json"))
        tag = any("16x16" in (m.get(k) or "") for k in ("description", "verbose_description"))
        return p, f, ncol, tag
    except Exception:
        return p, -2, 0, False

if __name__ == "__main__":
    roots = [Path("data_v14"), Path("data_incoming/_final")]
    paths = [str(p) for r in roots for d in sorted(r.iterdir()) if d.is_dir() and d.name not in SKIP for p in d.rglob("*.png") if p.is_file()]
    print(len(paths), flush=True)
    with Pool(12) as pool:
        res = pool.map(work, paths, chunksize=2000)
    tot, by = Counter(), {}
    with open("curation/doubled_v15.tsv", "w") as fh:
        fh.write("path\tfactor\tcolours\ttagged\n")
        for p, f, n, t in res:
            src = p.split("/")[-0 + (2 if p.startswith("data_incoming") else 1)]
            key = "flat" if (f >= 2 and n <= 2) else {-1: "not32", -2: "error", 0: "empty", 1: "native"}.get(f, f"x{f}")
            tot[key] += 1
            by.setdefault(src, Counter())[key] += 1
            if f >= 2 and n > 2:
                fh.write(f"{p}\t{f}\t{n}\t{int(t)}\n")
                tot["tagged" if t else "untagged"] += 1
    print(dict(tot))
    for s, c in sorted(by.items(), key=lambda kv: -(kv[1]["x2"] + kv[1]["x3"] + kv[1]["x4"]))[:40]:
        n = sum(c.values())
        print(f"  {s:<24}{n:>8}  x2 {c['x2']:>6}  x3 {c['x3']:>5}  x4 {c['x4']:>5}  share {(c['x2'] + c['x3'] + c['x4']) / n:5.1%}")
