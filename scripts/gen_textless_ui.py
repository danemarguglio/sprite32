#!/usr/bin/env python3
"""Generate a "textless UI" training source: the containers of gen_rendered_text.py --v2 without a string.

sprite32 puts letters on buttons, signs, labels, banners and screens that were not asked to carry any, because
nearly every such shape in its generated sets (rendered_text, rendered_text2) has a string on it. This set is the
counterweight: the same shapes, drawn by the same layout code with the same colours and sizes, carrying

  blank    nothing
  symbol   a procedurally drawn symbol (arrow in four directions, plus, minus, check mark, cross, play
           triangle, pause bars, heart, star, dot)
  sprite   a small single-object sprite taken unscaled (or exactly 2:1 reduced, for 2x-upscaled pixel art)
           from the training data

with captions that name the object and what is on it and never state a string: hf_chars.find_text(caption) is
None for every caption here, and is the rendered string for every caption of rendered_text2. Four shapes that
--v2 does not have are added (scroll, screen, hanging_sign, round_button); they exist only here.

gen_rendered_text.py is imported, not modified: its --v2 output is unchanged.

Output (default data_incoming/_synth/textless_ui/), the layout of a gen_rendered_text.py output directory:
  images/<layout>/<nnnnnn>.png + .png.json   32x32 RGBA + sidecar (description = LONG caption,
                                             verbose_description = SHORT; has_text false; text "")
  _index.tsv          the gen_rendered_text.py columns + content, content_name, sprite_dst, sprite_source,
                      license, no_text_stated, long_caption
  _stats.json         counts by layout / content kind / symbol / sprite source / licence / explicit captions
  _sprite_pool.jsonl  the sprites that passed the filters (built on the first run, reused afterwards)
  _sheets/*.png       contact sheets, 6x nearest neighbour, short caption under each cell

Deterministic for a given --seed, --count and sprite pool. Needs Pillow and numpy, the fonts of
gen_rendered_text.py (only to size blank shapes like the ones that hold text; nothing is drawn with them) and,
for the sprites, the data directory with its _index.tsv.

  python3 scripts/gen_textless_ui.py                       # 40,000 images, seed 0
  python3 scripts/gen_textless_ui.py --count 600 --out /tmp/tl_smoke
"""

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import gen_rendered_text as G  # noqa: E402
from hf_chars import find_text  # noqa: E402

S = G.S
SOURCE = "textless_ui"
DEFAULT_OUT = REPO / "data_incoming" / "_synth" / "textless_ui"
DEFAULT_DATA = REPO / "data_v14"
DEFAULT_FORBID = REPO / "curation" / "hit_prompts.jsonl"
MARKER = ".gen_textless_ui"
KINDS = ("blank", "symbol", "sprite")

# ------------------------------------------------------------------------------------------- new layouts
# Same contract as the L_* functions of gen_rendered_text.py: (rng, tw, th, big) -> None or dict(img, x, y,
# inside, fill, c, f) for a content box of tw x th px.


def L_scroll(rng, tw, th, big):
    padx, pady = rng.choice([2, 2, 3]), rng.choice([1, 2, 2])
    rh, ext = rng.choice([3, 3, 4]), rng.choice([1, 2, 2])  # roll height, how far the rolls stick out
    w, h = tw + 2 * padx + 2, th + 2 * pady
    if rng.random() < 0.4:
        w, h = min(max(w, rng.randint(18, 26)), S - 2 * ext), min(max(h, rng.randint(12, 20)), S - 2 * rh)
    if w + 2 * ext > S or h + 2 * rh > S:
        return None
    x0, y0 = G.centre(0, S, w), G.centre(0, S, h + 2 * rh)
    fname, fill = G.pick(rng, ["cream", "cream", "tan", "tan", "white"])
    oname, out = G.pick(rng, ["brown", "brown", "dark gray", "black", "dark red"], against=[fill], min_ratio=2.0)
    img = G.blank()
    G.filled(img, G.rect(x0, y0 + rh - 1, x0 + w, y0 + rh + h + 1), fill, out)
    for ry in (y0, y0 + rh + h):
        G.filled(img, G.rrect(x0 - ext, ry, x0 + w + ext, ry + rh, 1), G.darken(fill, 0.82), out)
    return dict(img=img, x=G.centre(x0, x0 + w, tw), y=G.centre(y0 + rh, y0 + rh + h, th),
                inside=G.rect(x0 + 2, y0 + rh + 1, x0 + w - 2, y0 + rh + h - 1), fill=fill,
                c={"fill": fname, "outline": oname}, f={})


def L_screen(rng, tw, th, big):
    padx, pady, bz = rng.choice([1, 2, 2, 3]), rng.choice([1, 2, 2]), 2
    w, h = tw + 2 * padx + 2 * bz, th + 2 * pady + 2 * bz
    w, h = max(w, rng.choice([20, 24, 26, 28])), max(h, rng.choice([14, 16, 18]))
    neck, base = rng.choice([2, 2, 3]), rng.choice([1, 2])
    if w > S or h + neck + base > S:
        return None
    x0, y0 = G.centre(0, S, w), G.centre(0, S, h + neck + base)
    bname, bcol = G.pick(rng, ["dark gray", "dark gray", "black", "gray", "light gray", "cream", "white"])
    got = G.pick(rng, ["black", "navy blue", "blue", "sky blue", "cyan", "teal", "green", "dark green", "white",
                       "light gray", "purple"], avoid=(bname,), against=[bcol], min_ratio=1.5)
    if got is None:
        return None
    fname, fill = got
    img = G.blank()
    nw, bw = rng.choice([4, 6]), rng.choice([10, 12, 14])
    G.paint(img, G.rect(G.centre(0, S, nw), y0 + h, G.centre(0, S, nw) + nw, y0 + h + neck), G.darken(bcol, 0.75))
    G.paint(img, G.rect(G.centre(0, S, bw), y0 + h + neck, G.centre(0, S, bw) + bw, y0 + h + neck + base), bcol)
    body = G.rrect(x0, y0, x0 + w, y0 + h, rng.choice([1, 2]))
    if G.lum(bcol) > 0.3:  # a light case needs a dark edge to stand out
        G.filled(img, body, bcol, G.darken(bcol, 0.45))
    else:
        G.paint(img, body, bcol)
    G.paint(img, G.rect(x0 + bz, y0 + bz, x0 + w - bz, y0 + h - bz), fill)
    return dict(img=img, x=G.centre(x0, x0 + w, tw), y=G.centre(y0, y0 + h, th),
                inside=G.rect(x0 + bz + 1, y0 + bz + 1, x0 + w - bz - 1, y0 + h - bz - 1), fill=fill,
                c={"fill": fname, "frame": bname}, f={})


def L_hanging_sign(rng, tw, th, big):
    padx, pady = rng.choice([2, 2, 3]), rng.choice([2, 2, 3])
    w, h = tw + 2 * padx + 2, th + 2 * pady + 2
    if rng.random() < 0.4:
        w = min(max(w, rng.randint(20, 28)), 28)
    chain, bar = rng.choice([2, 3, 3, 4]), 2
    if w + 2 > S or bar + chain + h > S:
        return None
    x0, y0 = G.centre(0, S, w), G.centre(0, S, bar + chain + h)
    wood = rng.random() < 0.7
    fname, fill = G.pick(rng, ["brown", "tan", "tan", "cream"] if wood else ["white", "yellow", "green", "red", "blue",
                                                                             "orange", "light gray", "dark green"])
    oname, out = G.pick(rng, G.DARKS, avoid=(fname,), against=[fill], min_ratio=2.0)
    bname, bcol = G.pick(rng, ["brown", "dark gray", "gray", "black"], avoid=(fname,))
    img = G.blank()
    G.paint(img, G.rect(x0 - 1, y0, x0 + w + 1, y0 + bar), bcol)
    link = G.darken(bcol, 0.8) if G.lum(bcol) > 0.05 else (70, 70, 78)
    for cx in (x0 + 3, x0 + w - 4):
        G.paint(img, G.rect(cx, y0 + bar, cx + 1, y0 + bar + chain), link)
    board = G.rrect(x0, y0 + bar + chain, x0 + w, y0 + bar + chain + h, rng.choice([0, 1, 1, 2]))
    G.filled(img, board, fill, out)
    return dict(img=img, x=G.centre(x0, x0 + w, tw), y=G.centre(y0 + bar + chain, y0 + bar + chain + h, th),
                inside=G.erode(board, 2), fill=fill, c={"fill": fname, "outline": oname, "bar": bname},
                f={"wood": fname in ("brown", "tan")})


def L_round_button(rng, tw, th, big):
    bev = rng.choice([1, 2, 2])
    need = int(math.ceil(2 * (math.hypot(tw / 2.0, th / 2.0) + 2.6)))
    if need > S - bev:
        return None
    d = min(max(need, rng.choice([need, need + 2, 20, 24, 26])), S - bev)
    x0, y0 = (S - d) // 2, (S - d - bev) // 2
    top = G.disc(x0 + d / 2.0, y0 + d / 2.0, d / 2.0)
    m = top | G.disc(x0 + d / 2.0, y0 + d / 2.0 + bev, d / 2.0)
    fname, fill = G.pick(rng, [n for n in G.NAMES if n != "black"])
    oname, out = G.pick(rng, G.NAMES, avoid=(fname,), against=[fill], min_ratio=2.0, favour=G.DARKS, favour_p=0.75)
    img = G.blank()
    inner = G.filled(img, m, G.darken(fill, 0.68), out)
    face = inner & G.erode(top)
    G.paint(img, face, fill)
    return dict(img=img, x=G.centre(0, S, tw), y=y0 + G.centre(0, d, th), inside=G.erode(top, 2), fill=fill,
                c={"fill": fname, "outline": oname}, f={})


# layout -> (function, category, share of the set, (blank, symbol, sprite) weights, the --v2 layout whose strings
# size the blank shapes)
LAYOUTS = {
    "button": (G.L_button, "ui_element", 0.13, (34, 36, 30), "button"),
    "speech_bubble": (G.L_speech_bubble, "pixel_art", 0.10, (36, 30, 34), "speech_bubble"),
    "sign": (G.L_sign, "pixel_art", 0.08, (36, 30, 34), "sign"),
    "banner": (G.L_banner, "pixel_art", 0.07, (40, 32, 28), "banner"),
    "badge": (G.L_badge, "pixel_art", 0.06, (26, 37, 37), "badge"),
    "label": (G.L_label, "pixel_art", 0.06, (40, 30, 30), "label"),
    "price_tag": (G.L_price_tag, "pixel_art", 0.05, (45, 27, 28), "price_tag"),
    "key": (G.L_key, "ui_element", 0.05, (30, 50, 20), "key"),
    "dialog_box": (G.L_dialog_box, "ui_element", 0.07, (46, 22, 32), "dialog_box"),
    "chip": (G.L_chip, "ui_element", 0.04, (45, 45, 10), "chip"),
    "tile": (G.L_tile, "icon", 0.07, (24, 38, 38), "tile"),
    "scroll": (L_scroll, "pixel_art", 0.07, (40, 20, 40), "label"),
    "screen": (L_screen, "pixel_art", 0.05, (40, 30, 30), "dialog_box"),
    "hanging_sign": (L_hanging_sign, "pixel_art", 0.05, (30, 30, 40), "sign"),
    "round_button": (L_round_button, "ui_element", 0.05, (30, 40, 30), "badge"),
}

# ------------------------------------------------------------------------------------------- symbols


def _crop(m):
    ys, xs = np.where(m)
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def sym_arrow(n, direction):
    """Arrow in an n x n box (n odd): a triangular head half the box long and a shaft."""
    c = n // 2
    m = np.zeros((n, n), bool)
    for i in range(c + 1):
        m[i, c - i:c + i + 1] = True
    t = 3 if n <= 13 else 5
    m[c + 1:, c - t // 2:c + t // 2 + 1] = True
    return np.rot90(m, {"up": 0, "left": 1, "down": 2, "right": 3}[direction]).copy()


def sym_plus(n):
    c, t = n // 2, (1 if n <= 5 else 3 if n <= 11 else 5)
    m = np.zeros((n, n), bool)
    m[c - t // 2:c + t // 2 + 1, :] = True
    m[:, c - t // 2:c + t // 2 + 1] = True
    return m


def sym_minus(n):
    return np.ones((2 if n <= 8 else 3 if n <= 12 else 4, n), bool)


def sym_cross(n):
    yy, xx = np.mgrid[0:n, 0:n]
    w = 1 if n <= 11 else 2
    return (np.abs(yy - xx) <= w) | (np.abs(yy + xx - (n - 1)) <= w)


def sym_check(n):
    """Check mark: a short stroke down to a vertex a third of the way along, a long stroke up to the right."""
    m = np.zeros((n, n), bool)
    t = 2 if n <= 10 else 3
    vx = n // 3
    for k in range(vx + 1):  # short stroke, 45 degrees
        m[n - 1 - k - t + 1:n - k, vx - k] = True
    for k in range(n - vx):  # long stroke, 45 degrees
        y = n - 1 - k
        m[max(y - t + 1, 0):y + 1, vx + k] = True
    return _crop(m)


def sym_play(n):
    c = n // 2
    w = max(int(round(n * 0.85)), 4)
    m = np.zeros((n, w), bool)
    for i in range(n):
        m[i, :int(math.ceil(w * (c + 1 - abs(i - c)) / (c + 1.0)))] = True
    return _crop(m)


def sym_pause(n):
    b, g = max(2, n // 4), max(2, n // 4)
    m = np.ones((n, 2 * b + g), bool)
    m[:, b:b + g] = False
    return m


def sym_heart(n):
    """Pixel heart n wide (n odd): two bumps with a notch between them, full rows, then a 45 degree point."""
    h = n // 2
    rows = []
    if n >= 11:
        rows.append([2 <= x < h - 1 or h + 1 < x < n - 2 for x in range(n)])
    rows.append([x not in (0, h, n - 1) for x in range(n)])
    rows += [[True] * n] * (n // 4)
    for k in range(1, h + 1):
        rows.append([k <= x < n - k for x in range(n)])
    return np.array(rows, bool)


def sym_star(n):
    """Five-pointed star, rasterised at 4x and thresholded, made left-right symmetric."""
    k, r = 4, n / 2.0
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rad = r if i % 2 == 0 else r * 0.42
        pts.append(((r + rad * math.cos(a)) * k, (r * 1.05 + rad * math.sin(a)) * k))
    im = Image.new("L", (n * k, n * k), 0)
    ImageDraw.Draw(im).polygon(pts, fill=255)
    m = np.asarray(im).reshape(n, k, n, k).mean((1, 3)) >= 110
    return _crop(m | m[:, ::-1])


def sym_dot(n):
    yy, xx = np.mgrid[0:n, 0:n]
    return (xx + 0.5 - n / 2.0) ** 2 + (yy + 0.5 - n / 2.0) ** 2 <= (n / 2.0) ** 2


# symbol -> (draw(n), sizes, caption names taking an article, bare name for "<name> button", weight)
SYMBOLS = {
    "arrow_right": (lambda n: sym_arrow(n, "right"), [7, 9, 9, 11, 11, 13, 15],
                    ["right arrow", "arrow pointing right", "right-pointing arrow"], "right arrow", 1.3),
    "arrow_left": (lambda n: sym_arrow(n, "left"), [7, 9, 9, 11, 11, 13, 15],
                   ["left arrow", "arrow pointing left", "left-pointing arrow"], "left arrow", 1.3),
    "arrow_up": (lambda n: sym_arrow(n, "up"), [7, 9, 9, 11, 11, 13, 15],
                 ["up arrow", "arrow pointing up", "upward arrow"], "up arrow", 1.3),
    "arrow_down": (lambda n: sym_arrow(n, "down"), [7, 9, 9, 11, 11, 13, 15],
                   ["down arrow", "arrow pointing down", "downward arrow"], "down arrow", 1.3),
    "plus": (sym_plus, [7, 9, 9, 11, 13], ["plus sign", "plus symbol", "plus"], "plus", 1.0),
    "minus": (sym_minus, [7, 9, 10, 11, 13], ["minus sign", "minus symbol", "minus"], "minus", 1.0),
    "check": (sym_check, [8, 9, 10, 11, 12, 13], ["check mark", "checkmark", "tick mark"], "check mark", 1.0),
    "cross": (sym_cross, [9, 9, 11, 11, 13], ["cross", "diagonal cross", "cross mark"], "cross", 1.0),
    "play": (sym_play, [7, 9, 9, 11, 11, 13], ["play triangle", "play symbol", "triangle pointing right", "play icon"],
             "play", 1.0),
    "pause": (sym_pause, [7, 8, 9, 10, 11, 12], ["pause symbol", "pause icon", "pair of vertical bars"], "pause", 1.0),
    "heart": (sym_heart, [7, 9, 9, 11, 11, 13], ["heart", "heart symbol", "heart shape"], "heart", 1.0),
    "star": (sym_star, [11, 12, 13, 14, 15], ["star", "five-pointed star", "star shape"], "star", 1.0),
    "dot": (sym_dot, [4, 5, 6, 7, 8], ["dot", "round dot", "filled circle"], "dot", 1.0),
}
# symbols a layout prefers (weight multiplier)
# The cross and the pause bars are left out of the shapes that usually hold writing, where they would read as
# an X or as II.
_NO_GLYPHLIKE = {"cross": 0, "pause": 0}
SYMBOL_BIAS = {"key": {"arrow_right": 3, "arrow_left": 3, "arrow_up": 3, "arrow_down": 3},
               "screen": {"play": 3, "pause": 3, "cross": 0}, "chip": dict(_NO_GLYPHLIKE, dot=4),
               "speech_bubble": dict(_NO_GLYPHLIKE, heart=2, dot=0.3), "dialog_box": _NO_GLYPHLIKE,
               "label": _NO_GLYPHLIKE, "price_tag": _NO_GLYPHLIKE, "scroll": _NO_GLYPHLIKE, "sign": _NO_GLYPHLIKE,
               "hanging_sign": _NO_GLYPHLIKE, "banner": _NO_GLYPHLIKE}

# ------------------------------------------------------------------------------------------- sprite pool

POOL_CATEGORIES = ("pixel_art", "game_sprite", "emoji")  # not "icon": small desktop icons are action glyphs
POOL_EXCLUDE_SOURCES = ("pixel_art_atlas", "rendered_text", "rendered_text2", SOURCE)
# Subjects that are, or suggest, writing or marked faces (runes, dials, cards), views and UI actions rather
# than objects, or one of the containers themselves.
SUBJECT_BAN = set("""text letter letters word words number numbers digit digits numeral numerals character characters
font glyph alphabet symbol icon logo sprite sign signpost label button banner scroll bubble screen monitor badge tag
tile frame panel cursor blank empty unknown unidentified item object shape thing blob pixel pixels fragment part
writing written note notes paper page document newspaper book calendar keyboard nude naked blood gore corpse dead
swastika nazi penis breast breasts panties underwear bra lingerie bikini thong condom poop dung feces urine
back rear behind side file folder archive chart table email dialog warning error server window menu toolbar
add delete remove edit selected unselected disabled
rune runes runic inscription engraved token card ticket banknote bill dollar calculator clock watch stopwatch compass
gauge meter dial thermometer ruler dice die domino""".split())
MAX_SPRITE = 16
MAX_COLORS = 24


def clean_subject(s):
    """A short lowercase noun phrase usable in "a sign with a <subject> on it", or None."""
    if not isinstance(s, str):
        return None
    s = " ".join(s.lower().split())
    for art in ("a ", "an ", "the "):
        if s.startswith(art):
            s = s[len(art):]
    if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,2}", s) or not 3 <= len(s) <= 22:
        return None
    if any(w in SUBJECT_BAN for w in re.split(r"[ -]", s)):
        return None
    return s


def _largest_component_share(mask):
    seen = np.zeros_like(mask)
    best, total = 0, int(mask.sum())
    h, w = mask.shape
    for y0, x0 in zip(*np.where(mask)):
        if seen[y0, x0]:
            continue
        stack, n = [(y0, x0)], 0
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            n += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        best = max(best, n)
    return best / max(total, 1)


def load_sprite(path):
    """(cropped RGBA array, scale) of a pool sprite, or None: the image as it is, or reduced 2:1 if it is
    2x-upscaled pixel art (every aligned 2x2 block uniform), cropped to its non-transparent pixels."""
    try:
        im = Image.open(path)
        if im.size != (S, S):
            return None
        a = np.asarray(im.convert("RGBA")).copy()
    except Exception:
        return None
    scale = 1
    b = a.reshape(S // 2, 2, S // 2, 2, 4)
    if (b == b[:, :1, :, :1]).all():
        a, scale = a[::2, ::2], 2
    ys, xs = np.where(a[..., 3] > 0)
    if len(ys) == 0:
        return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    a[a[..., 3] == 0] = 0
    return a, scale


def scan_one(job):
    data_dir, row = job
    if row["quality"] not in ("4", "5") or row["category"] not in POOL_CATEGORIES or row["source"] in POOL_EXCLUDE_SOURCES:
        return None
    path = Path(data_dir) / row["dst"]
    try:
        meta = json.load(open(f"{path}.json"))
    except Exception:
        return None
    if meta.get("has_text") is not False or meta.get("fragment") is not False:
        return None
    subject = clean_subject(meta.get("subject"))
    if subject is None or find_text(f"a sign with a {subject} on it") is not None:
        return None
    got = load_sprite(path)
    if got is None:
        return None
    a, scale = got
    h, w = a.shape[:2]
    alpha = a[..., 3]
    solid = alpha >= 128
    if max(w, h) > MAX_SPRITE or max(w, h) < 7 or min(w, h) < 4 or solid.sum() < 20:
        return None
    if solid.sum() > 0.97 * w * h and min(w, h) >= 8:
        return None  # a filled rectangle: a tile or a cut-out, not an object on a transparent background
    if ((alpha > 0) & (alpha < 255)).sum() > 0.12 * (alpha > 0).sum():
        return None  # soft edges: a reduced photo or vector render, not crisp at this size
    if _largest_component_share(alpha > 0) < 0.9:
        return None  # several separate pieces
    rgb = a[..., :3][solid]
    n_colors = int(len(np.unique(rgb, axis=0)))
    if not 2 <= n_colors <= MAX_COLORS:
        return None  # a flat silhouette, or smooth shading (blurred when this small)
    return dict(dst=row["dst"], source=row["source"], subject=subject, category=row["category"],
                quality=int(row["quality"]), scale=scale, w=w, h=h, n_colors=n_colors,
                license=meta.get("license") or row.get("license") or "", attribution=meta.get("attribution") or "",
                sha=hashlib.blake2b(a.tobytes(), digest_size=12).hexdigest())


def build_pool(data_dir, path, procs):
    from multiprocessing import Pool
    rows = list(csv.DictReader(open(Path(data_dir) / "_index.tsv"), delimiter="\t"))
    print(f"scanning {len(rows):,} index rows of {data_dir} with {procs} processes", flush=True)
    with Pool(procs) as pool:
        found = [r for r in pool.imap(scan_one, ((str(data_dir), r) for r in rows), chunksize=2000) if r]
    seen, out = set(), []
    for r in found:  # index order: deterministic
        if r["sha"] not in seen:
            seen.add(r["sha"])
            out.append(r)
    with open(path, "w") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"sprite pool: {len(out):,} sprites ({len(found) - len(out):,} pixel duplicates dropped) -> {path}", flush=True)


class SpritePool:
    def __init__(self, path, data_dir, licences=None, reuse=3):
        self.items = []
        for line in open(path):
            r = json.loads(line)
            if licences and r["license"] not in licences:
                continue
            self.items.append(r)
        by_subject = Counter(r["subject"] for r in self.items)
        w = [1.0 / math.sqrt(by_subject[r["subject"]]) for r in self.items]  # common subjects do not swamp the set
        self.cum = np.cumsum(w).tolist()
        self.data_dir, self.reuse = Path(data_dir), reuse
        self.used, self.used_in, self.cache = Counter(), set(), {}

    def draw(self, rng, layout):
        for _ in range(200):
            i = rng.choices(range(len(self.items)), cum_weights=self.cum)[0]
            if self.used[i] >= self.reuse or (i, layout) in self.used_in:
                continue
            if i not in self.cache:
                got = load_sprite(self.data_dir / self.items[i]["dst"])
                self.cache[i] = got[0] if got else None
            if self.cache[i] is not None:
                return i, self.items[i], self.cache[i]
        return None

    def take(self, i, layout):
        self.used[i] += 1
        self.used_in.add((i, layout))


# ------------------------------------------------------------------------------------------- rendering


def text_sized(rng, layout, fonts, fn, min_w=0, min_h=0):
    """Call the layout function with the box of a string drawn the way --v2 draws one for this layout (same
    string kinds, fonts and scales, first that fits), enlarged to min_w x min_h. Returns (lay, bw, bh)."""
    src = LAYOUTS[layout][4]
    kinds, weights = zip(*G.v2_kinds(src).items())
    max_lines = G.LAYOUTS[src][4]
    for _ in range(40):
        text, _kind = G.STRING_GENS[rng.choices(kinds, weights)[0]](rng)
        words = text.split()
        options = [[text]] + ([words] if 1 < len(words) <= max_lines else [])
        if len(options) == 2 and rng.random() < 0.6:
            options.reverse()
        names = list(fonts)
        rng.shuffle(names)
        for lines in options:
            for name in names:
                font = fonts[name]
                if not all(font.can_render(t) for t in lines):
                    continue
                scales = [s for n, s in G.FONT_VARIANTS if n == name]
                if rng.random() < 0.6:
                    scales.sort(reverse=True)
                else:
                    rng.shuffle(scales)
                for scale in scales:
                    mask = font.render(lines, scale, 0, scale, "center")
                    if mask is None:
                        continue
                    bh, bw = max(mask.shape[0], min_h), max(mask.shape[1], min_w)
                    if bw > S or bh > S:
                        continue
                    lay = fn(rng, bw, bh, scale > 1)
                    if lay is not None:
                        return lay, bw, bh
    return None


def _lum_array(rgb):
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c @ np.array([0.2126, 0.7152, 0.0722])


def sprite_visible(spr, fill):
    """Most of the sprite, and most of its rim, must differ in lightness from the colour it sits on."""
    solid = spr[..., 3] >= 128
    lf = G.lum(fill)
    ls = _lum_array(spr[..., :3])
    ratio = (np.maximum(ls, lf) + 0.05) / (np.minimum(ls, lf) + 0.05)
    rim = solid & G.dilate(~np.pad(solid, 1), diag=False)[1:-1, 1:-1]
    return (ratio[solid] >= 1.6).mean() >= 0.65 and (ratio[rim] >= 1.6).mean() >= 0.65


def render_one(rng, layout, kind, fonts, pool):
    """One image of `layout` carrying `kind`; a record dict or None."""
    fn, category = LAYOUTS[layout][0], LAYOUTS[layout][1]
    rec = dict(layout=layout, category=category, kind=kind, content=None, content_name=None, tc=None, sprite=None,
               bbox=None)
    if kind == "blank":
        got = text_sized(rng, layout, fonts, fn)
        if got is None:
            return None
        lay = got[0]
        img = lay["img"].copy()
    else:
        if kind == "symbol":
            names = list(SYMBOLS)
            bias = SYMBOL_BIAS.get(layout, {})
            sym = rng.choices(names, [SYMBOLS[n][4] * bias.get(n, 1) for n in names])[0]
            draw, sizes = SYMBOLS[sym][:2]
            mask = draw(rng.choice(sizes))
            ch, cw = mask.shape
        else:
            got = pool.draw(rng, layout)
            if got is None:
                return None
            idx, item, spr = got
            ch, cw = spr.shape[:2]
            mask = spr[..., 3] > 0
        if rng.random() < 0.5:  # a container as large as one that holds a string
            got = text_sized(rng, layout, fonts, fn, cw, ch)
            if got is None:
                return None
            lay, bw, bh = got
        else:  # a container that fits its content
            lay, bw, bh = fn(rng, cw, ch, False), cw, ch
            if lay is None:
                return None
        x, y = lay["x"] + (bw - cw) // 2, lay["y"] + (bh - ch) // 2
        placed = G.place(mask, x, y)
        if placed is None or not (placed <= lay["inside"]).all():
            return None
        img, fill = lay["img"].copy(), lay["fill"]
        if kind == "symbol":
            got = G.pick(rng, G.NAMES, avoid=(lay["c"].get("fill"),), against=[fill], min_ratio=3.0,
                         favour=["white", "black"], favour_p=0.4)
            if got is None:
                return None
            tc, trgb = got
            G.paint(img, placed, trgb)
            same = (img[..., :3] == np.array(trgb, np.uint8)).all(-1) & (img[..., 3] == 255)
            if not np.array_equal(same & lay["inside"], placed):
                return None
            rec.update(content=sym, tc=tc)
        else:
            if not sprite_visible(spr, fill):
                return None
            region = img[y:y + ch, x:x + cw].astype(np.float64)
            a = spr[..., 3:4].astype(np.float64) / 255.0
            region[..., :3] = spr[..., :3] * a + region[..., :3] * (1 - a)
            img[y:y + ch, x:x + cw] = np.round(region).astype(np.uint8)
            rec.update(content="sprite", sprite=dict(item, index=idx))
        rec["bbox"] = [x, y, x + cw, y + ch]
    img[img[..., 3] == 0] = 0
    rec.update(img=img, c=lay["c"], f=lay["f"])
    return rec


# ------------------------------------------------------------------------------------------- captions
# The object words are those of gen_rendered_text.py's SHORT / LONG / TYPED_THING templates, so that a caption
# here and a --v2 caption of the same shape differ only in the part that names the string.

THING = dict(G.THING, scroll="scroll", screen="computer monitor", hanging_sign="hanging sign",
             round_button="round button")
NAME_THING = dict(THING, key="key", screen="monitor")  # "<name> <thing>": "up arrow key", "star badge"
OBJ = {
    "speech_bubble": ["speech bubble", "{fc} speech bubble", "pixel speech bubble"],
    "button": ["{fc} button", "{fc} game button", "button", "{fc} rounded button"],
    "sign": ["{sign}", "signpost", "{sign} on a post", "{sign} on {apc} post"],
    "banner": ["{fc} ribbon banner", "{fc} banner", "banner", "{fc} ribbon"],
    "badge": ["round {fc} badge", "{fc} circle badge", "{fc} round badge", "{fc} badge"],
    "label": ["{fc} label", "rectangular {fc} label", "label"],
    "price_tag": ["{fc} price tag", "price tag", "{fc} tag"],
    "key": ["{fc} keyboard key", "keyboard key"],
    "dialog_box": ["{fc} dialog box", "dialog box", "game dialog box", "RPG dialog box", "{fc} dialog box frame",
                   "{fc} UI panel"],
    "chip": ["{fc} pill-shaped chip", "{fc} UI chip", "small {fc} tag chip", "rounded {fc} pill"],
    "tile": ["{fc} rounded square", "{fc} tile", "{fc} square icon", "{fc} rounded square tile"],
    "scroll": ["{fc} scroll", "parchment scroll", "scroll", "paper scroll", "{fc} parchment scroll"],
    "screen": ["computer monitor", "{bz} computer monitor", "monitor with {afc} screen", "computer screen", "{bz} monitor"],
    "hanging_sign": ["hanging {sign}", "hanging sign", "hanging shop sign", "{sign} hanging from a bracket"],
    "round_button": ["round {fc} button", "{fc} round button", "round button", "round {fc} game button"],
}
UI_TAIL = ("button", "key", "dialog_box", "chip", "round_button")
# layouts where "<name> <thing>" reads naturally: "play button", "up arrow key", "star badge", "sword sign"
NAMED = ("button", "round_button", "key", "badge", "tile", "sign", "hanging_sign", "banner", "scroll")
LONG_BASE = {
    "speech_bubble": ["{Afc} speech bubble with {aoc} outline and a small tail at the lower {side}",
                      "A pixel art speech bubble, {fc} with {aoc} outline",
                      "{Afc} speech bubble with {aoc} outline, its tail pointing to the lower {side}"],
    "button": ["{Afc} rounded button with {aoc} outline and a darker bottom edge",
               "A rounded {fc} game button with {aoc} outline", "{Afc} button with {aoc} outline{hl}"],
    "sign": ["{Asign} on {apc} post with {aoc} outline", "A signpost with {afc} board and {apc} post"],
    "banner": ["{Afc} ribbon banner with notched ends and {aoc} outline",
               "{Afc} ribbon banner with swallowtail ends and {aoc} outline"],
    "badge": ["A round {fc} badge with {aoc} rim", "{Afc} circular badge with {aoc} outline"],
    "label": ["{Afc} rectangular label with {aoc} border", "A small {fc} label with {aoc} border"],
    "price_tag": ["{Afc} price tag with a pointed left end, a punched hole and {aoc} outline",
                  "{Afc} price tag with a small hole near its pointed end and {aoc} outline"],
    "key": ["{Afc} keyboard key with {aoc} outline and a shaded lower edge",
            "A square {fc} keyboard key with {aoc} outline"],
    "dialog_box": ["{Afc} dialog box with {frame}", "A game dialog box, {fc} with {frame}"],
    "chip": ["{Afc} pill-shaped chip{outl}", "A small {fc} pill-shaped UI chip{outl}"],
    "tile": ["{Afc} rounded square tile{outl}", "{Afc} rounded square{outl}"],
    "scroll": ["{Afc} parchment scroll with {aoc} outline, rolled at the top and bottom",
               "A {fc} paper scroll with rolled ends and {aoc} outline", "An unrolled {fc} scroll with {aoc} outline"],
    "screen": ["A computer monitor with {abz} frame and {afc} screen on a small stand",
               "{Abz} computer monitor with {afc} screen", "A monitor on a stand, {bz} with {afc} screen"],
    "hanging_sign": ["{Asign} hanging from {abar} bar on two short chains, with {aoc} outline",
                     "A hanging {sign} with {aoc} outline, suspended from {abar} bar"],
    "round_button": ["A round {fc} button with {aoc} outline and a darker lower rim",
                     "{Afc} circular game button with {aoc} outline"],
}
NO_TEXT_TAIL = [", no text", ", no letters", ", no text on it", ", without text"]
NO_TEXT_SENTENCE = [" There is no text.", " No letters or numbers.", " It has no text on it."]


def plural(s):
    last = s.split()[-1]
    return last.endswith("s") and not last.endswith(("ss", "us", "is"))


def content_terms(rng, rec):
    """(W, w): what is on the object as a noun phrase with its article, and its bare name."""
    if rec["kind"] == "symbol":
        names, bare = SYMBOLS[rec["content"]][2:4]
        name = rng.choice(names)
        return G.an(f"{rec['tc']} {name}" if rng.random() < 0.55 else name), bare
    s = rec["sprite"]["subject"]
    if plural(s):
        return rng.choice([s, s, f"small {s}"]), s
    return rng.choice([G.an(s)] * 6 + [G.an(s) + " icon", f"a small {s}", f"a small {s}", G.an(s) + " symbol",
                                       f"a picture of {G.an(s)}"]), s


def slots_for(rng, rec):
    c, f = rec["c"], rec["f"]
    fc, oc = c.get("fill", ""), c.get("outline", "")
    an = G.an
    sign = rng.choice(["wooden sign", f"{fc} wooden sign"]) if f.get("wood") else f"{fc} sign"
    if "edge" in c:
        frame = rng.choice([f"{an(c['border'])} border and {an(c['edge'])} outer edge",
                            f"a double {c['border']} and {c['edge']} border"])
    else:
        frame = f"{an(c.get('border', 'x'))} border"
    bz = c.get("frame", "")
    return dict(fc=fc, oc=oc, bc=c.get("border", ""), afc=an(fc), Afc=G.cap(an(fc)), aoc=an(oc) if oc else "",
                apc=an(c.get("post", "x")), sign=sign, Asign=G.cap(an(sign)), frame=frame, side=f.get("tail", ""),
                hl=" and a lighter top highlight" if f.get("highlight") else "", outl=f" with {an(oc)} outline" if oc else "",
                bz=bz, abz=an(bz) if bz else "", Abz=G.cap(an(bz)) if bz else "", abar=an(c.get("bar", "x")))


def typed_things(rng, rec, sl):
    """(thing, coloured thing) for typed-style captions: "button", "green button"."""
    layout, fc = rec["layout"], sl["fc"]
    thing = THING[layout]
    if layout == "sign":
        return thing, sl["sign"]
    if layout == "hanging_sign":
        return thing, f"hanging {sl['sign']}"
    if layout == "screen":
        thing = rng.choice(["computer monitor", "monitor", "computer screen"])
        return thing, f"{fc} {thing}" if thing == "computer screen" else f"{sl['bz']} {thing}"
    if layout == "round_button":
        return thing, f"round {fc} button"
    if layout == "scroll":
        return thing, rng.choice([f"{fc} scroll", "parchment scroll"])
    return thing, f"{fc} {thing}"


def short_caption(rng, rec, sl, typed_p):
    """(caption, says_no_text)."""
    layout, kind, an = rec["layout"], rec["kind"], G.an
    typed = rng.random() < typed_p
    thing, thc = typed_things(rng, rec, sl)
    athc = an(thc)
    explicit = False
    if kind == "blank":
        mode = rng.choices(["none", "word", "tail"], [64, 21, 15])[0]
        explicit = mode != "none"
        if typed:
            forms = {"none": ["a {thing}", "{athc}", "{athc}", "{athc}", "pixel art {thing}", "{thc}"],
                     "word": ["a blank {thing}", "an empty {thing}", "a blank {thc}", "blank {thing}", "{athc}, blank",
                              "an empty {thc}", "a blank {thc}", "blank {thc}"],
                     "tail": ["{athc} with nothing on it", "a {thing} with no text", "{athc} with no text on it",
                              "{thing} with nothing written on it", "{athc}, no text", "a {thing} without any text",
                              "{athc} with no letters on it"]}[mode]
            return rng.choice(forms).format(thing=thing, thc=thc, athc=athc), explicit
        obj = rng.choice(OBJ[layout]).format(**sl)
        core = (rng.choice(["blank ", "blank ", "empty "]) if mode == "word" else "") + obj
        if mode == "tail":
            core += rng.choice([", no text", " with no text", ", nothing on it", ", no letters", " with nothing on it"])
    else:
        W, w = content_terms(rng, rec)
        # "<name> <thing>" ("play button", "sword sign"), but not "plus sign" for a sign with a plus on it
        named = layout in NAMED and not (w in ("plus", "minus") and "sign" in layout)
        if typed:
            forms = ["a {thing} with {W} on it", "{athc} with {W} on it", "{athc} with {W}", "{thing} with {W}",
                     "pixel art {thing} with {W} on it", "{W} on a {thing}", "{athc} showing {W}", "{W} on {athc}",
                     "{athc} with {W} on it"] + (["{w} {nthing}"] if named else [])
            out = rng.choice(forms).format(thing=thing, athc=athc, W=W, w=w, nthing=NAME_THING[layout])
            if rng.random() < 0.08:
                out, explicit = out + rng.choice(NO_TEXT_TAIL), True
            return out, explicit
        obj = rng.choice(OBJ[layout]).format(**sl)
        if any(p in obj for p in (" with ", " on ", " from ")):
            core = rng.choice(["{O} showing {W}", "{W} on {aO}"]).format(O=obj, aO=an(obj), W=W)
        else:
            core = rng.choice(["{O} with {W}", "{O} with {W}", "{O} with {W} on it", "{W} on {aO}", "{O} showing {W}"] +
                              (["{w} {nthing}, {fc}", "{w} {nthing}"] if named else [])
                              ).format(O=obj, aO=an(obj), W=W, w=w, nthing=NAME_THING[layout], fc=sl["fc"])
        if rng.random() < 0.08:
            core, explicit = core + rng.choice(NO_TEXT_TAIL), True
    r = rng.random()
    if r < 0.40 or "pixel" in core:
        out = core
    elif r < 0.65:
        out = core + ", pixel art"
    elif r < 0.80:
        out = core + ", pixel art" if core.startswith(("a ", "an ")) else "pixel art " + core
    elif r < 0.90 and sl["oc"] and sl["fc"] and core.startswith((obj, "blank " + obj, "empty " + obj)) and sl["fc"] in obj:
        out = core + f", {sl['oc']} outline"
    elif layout in UI_TAIL and "game" not in core and "UI" not in core:
        out = core + ", game UI"
    else:
        out = core
    return out, explicit


def long_caption(rng, rec, sl):
    layout, kind = rec["layout"], rec["kind"]
    base = rng.choice(LONG_BASE[layout]).format(**sl)
    explicit = False
    if kind == "blank":
        mode = rng.choices(["none", "word", "tail"], [64, 21, 15])[0]
        explicit = mode != "none"
        if mode == "none":
            out = base + "."
        elif layout == "screen":
            out = base + rng.choice([". The screen is blank.", ". The screen is empty.", ", showing nothing.",
                                     ". Nothing is shown on the screen."])
        elif mode == "word":
            out = base + rng.choice([", blank.", ", left blank.", " with nothing on it.", ". It is blank.", ". It is empty."])
        else:
            out = base + rng.choice([" and no text.", ", with no text on it.", ". There is no text on it.",
                                     ". It has no letters or numbers on it."])
    else:
        W, _ = content_terms(rng, rec)
        if layout == "screen":
            out = base + rng.choice([f" showing {W}.", f". The screen shows {W}.", f", with {W} on the screen."])
        elif rng.random() < 0.3:
            out = f"{G.cap(W)} on {base[0].lower() + base[1:]}."
        else:
            out = base + rng.choice([f", with {W} on it.", f" showing {W}.", f", with {W} on it.", f". It shows {W}."] +
                                    ([f" bearing {W}."] if layout in ("banner", "badge", "sign", "hanging_sign") else []))
        if rng.random() < 0.08:
            out, explicit = out + rng.choice(NO_TEXT_SENTENCE), True
    if layout == "dialog_box" and rec["f"].get("pos") == "bottom":
        out += " The box sits at the bottom of the frame."
    if layout == "tile" and rec["f"].get("side") == S:
        out += rng.choice([" The tile fills the frame.", " Pixel art style, filling the frame."])
    else:
        out += " " + rng.choice(G.BG_END)
    return out, explicit


def norm_prompt(s):
    """Comparison form of a prompt or caption: its lowercase words, sorted, without a leading article, so that
    "speech bubble, pixel art" is the benchmark prompt "pixel art speech bubble"."""
    words = re.findall(r"[a-z0-9]+", s.lower())
    return " ".join(sorted(words[1:] if words and words[0] in ("a", "an", "the") else words))


def load_forbidden(path):
    return {norm_prompt(json.loads(line)["prompt"]) for line in open(path) if line.strip()}


def make_captions(rng, rec, forbidden, typed_p=0.35):
    """(short, long, subject, short says no text, long says no text), or None if no caption passes: find_text
    must read no string from either caption, and neither may be a benchmark prompt."""
    sl = slots_for(rng, rec)
    for _ in range(20):
        short, es = short_caption(rng, rec, sl, typed_p)
        long_, el = long_caption(rng, rec, sl)
        short, long_ = " ".join(short.split()), " ".join(long_.split())
        if find_text(short) is not None or find_text(long_) is not None:
            continue
        if norm_prompt(short) in forbidden or norm_prompt(long_) in forbidden:
            continue
        name = "blank" if rec["kind"] == "blank" else SYMBOLS[rec["content"]][3] if rec["kind"] == "symbol" \
            else rec["sprite"]["subject"]
        return short, long_, f"{name} {NAME_THING[rec['layout']]}", es, el
    return None


# ------------------------------------------------------------------------------------------- generate


def sidecar(rec, short, long_, subject, es, el, seed):
    spr = rec["sprite"]
    side = {
        "source": SOURCE,
        "license": (spr["license"] or "unknown") if spr else "CC0-1.0",
        "attribution": "Generated by scripts/gen_textless_ui.py (shape: CC0-1.0)."
                       + (f" Sprite from {spr['source']} ({spr['dst']}), licence {spr['license'] or 'unknown'}: "
                          f"{spr['attribution']}" if spr else ""),
        "origin": f"generated:gen_textless_ui.py:seed={seed}",
        "name": subject,
        "tags": [SOURCE, rec["layout"], rec["kind"]],
        "text": "",
        "lines": [],
        "layout": rec["layout"],
        "content": rec["kind"],
        "content_name": rec["content_name"],
        "content_color": rec["tc"],
        "content_bbox": rec["bbox"],
        "colors": rec["c"],
        "description": long_,
        "verbose_description": short,
        "quality": 5,
        "category": rec["category"],
        "subject": subject,
        "has_text": False,
        "fragment": False,
        "caption_source": "generated",
        "no_text_stated": {"short": es, "long": el},
    }
    if spr:
        side["sprite"] = {k: spr[k] for k in ("dst", "source", "subject", "license", "scale")}
    return side


def generate(args, fonts, pool, forbidden):
    rng = random.Random(args.seed)
    quotas = {k: int(round(args.count * v[2])) for k, v in LAYOUTS.items()}
    quotas["button"] += args.count - sum(quotas.values())
    seen, records, rejects = set(), [], Counter()
    for layout, quota in quotas.items():
        weights = list(LAYOUTS[layout][3])
        if pool is None:
            weights[2] = 0
        want = {k: int(round(quota * w / sum(weights))) for k, w in zip(KINDS, weights)}
        want["blank"] += quota - sum(want.values())
        made = Counter()
        tries = 0
        while sum(made.values()) < quota:
            tries += 1
            if tries > 400 * quota + 4000:
                sys.exit(f"{layout}: gave up after {tries} tries ({dict(made)} of {want})")
            open_kinds = [k for k in KINDS if made[k] < want[k]]
            if tries > 150 * quota:  # a kind that cannot fill its share (few distinct blanks): give it to the others
                open_kinds = [k for k in KINDS if k != "blank" and (pool is not None or k != "sprite")]
            kind = rng.choice(open_kinds)
            rec = render_one(rng, layout, kind, fonts, pool)
            if rec is None:
                rejects[f"no_fit_{kind}"] += 1
                continue
            ph = hashlib.blake2b(rec["img"].tobytes(), digest_size=16).digest()
            if ph in seen:
                rejects[f"duplicate_{kind}"] += 1
                continue
            rec["content_name"] = None if kind == "blank" else SYMBOLS[rec["content"]][3] if kind == "symbol" \
                else rec["sprite"]["subject"]
            caps = make_captions(rng, rec, forbidden)
            if caps is None:
                rejects["caption_rejected"] += 1
                continue
            seen.add(ph)
            if kind == "sprite":
                pool.take(rec["sprite"]["index"], layout)
            rec["side"] = sidecar(rec, *caps, args.seed)
            rec["rel"] = f"{layout}/{len(records):06d}.png"
            records.append(rec)
            made[kind] += 1
        print(f"  {layout:14s} {dict(made)} ({tries} tries)", flush=True)
    return records, rejects


# ------------------------------------------------------------------------------------------- output

INDEX_COLS = G.INDEX_COLS + ["content", "content_name", "sprite_dst", "sprite_source", "license", "no_text_stated",
                             "long_caption"]


def contact_sheet(recs, path, cols=8, scale=6, title=None, key="verbose_description"):
    """Nearest-neighbour upscaled grid on a checkerboard with the caption (wrapped) under each cell."""
    cell, per_line, n_lines = S * scale, S * scale // 6, 3
    lab = 11 * n_lines + 2
    rows = (len(recs) + cols - 1) // cols
    top = 14 if title else 0
    sheet = Image.new("RGB", (cols * (cell + 2) + 2, top + rows * (cell + lab + 2) + 2), (30, 30, 34))
    d = ImageDraw.Draw(sheet)
    if title:
        d.text((3, 1), title, fill=(255, 255, 160))
    yy, xx = np.mgrid[0:cell, 0:cell]
    even = ((yy // 12 + xx // 12) % 2 == 0)[..., None]
    bg = Image.fromarray(np.where(even, 150, 118).astype(np.uint8).repeat(3, 2), "RGB")
    for i, rec in enumerate(recs):
        x, y = 2 + (i % cols) * (cell + 2), top + 2 + (i // cols) * (cell + lab + 2)
        im = Image.fromarray(rec["img"], "RGBA").resize((cell, cell), Image.NEAREST)
        tile = bg.copy()
        tile.paste(im, (0, 0), im)
        sheet.paste(tile, (x, y))
        words, lines, cur = rec["side"][key].split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > per_line and cur:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        lines.append(cur)
        for j, line in enumerate(lines[:n_lines]):
            d.text((x + 1, y + cell + 1 + 11 * j), line[:per_line], fill=(235, 235, 235))
    sheet.save(path)


def write_sheets(records, out, seed, per=8):
    rng = random.Random(seed + 1)  # separate stream: sheets never change the dataset
    sheets = out / "_sheets"
    sheets.mkdir(exist_ok=True)
    names = list(LAYOUTS)
    for i in range(0, len(names), 2):
        recs = []
        for layout in names[i:i + 2]:
            for kind in KINDS:
                have = [r for r in records if r["layout"] == layout and r["kind"] == kind]
                recs += rng.sample(have, min(per, len(have)))
        contact_sheet(recs, sheets / f"layouts_{'_'.join(names[i:i + 2])}.png",
                      title=f"{' + '.join(names[i:i + 2])}: rows of blank / symbol / sprite, short captions")
    contact_sheet(rng.sample(records, min(48, len(records))), sheets / "overview_long_captions.png",
                  title="random sample, LONG captions (first lines)", key="description")
    recs = []
    for sym in SYMBOLS:
        have = [r for r in records if r["content"] == sym]
        recs += rng.sample(have, min(4, len(have)))
    contact_sheet(recs, sheets / "symbols.png", title="every symbol, four of each")


def main():
    global SOURCE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--count", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA), help="training tree the sprites are read from (read only)")
    ap.add_argument("--pool", default=None, help="sprite pool file; default <out>/_sprite_pool.jsonl, built if missing")
    ap.add_argument("--rebuild-pool", action="store_true")
    ap.add_argument("--pool-only", action="store_true", help="build the sprite pool and exit")
    ap.add_argument("--procs", type=int, default=10, help="processes for the sprite pool scan")
    ap.add_argument("--licences", default="", help="comma-separated licences a sprite may have; default: any")
    ap.add_argument("--sprite-reuse", type=int, default=3, help="most images one sprite may appear in")
    ap.add_argument("--no-sprites", action="store_true", help="blank and symbol images only")
    ap.add_argument("--font-dir", default=str(G.DEFAULT_OUT / "_fonts"))
    ap.add_argument("--forbid", default=str(DEFAULT_FORBID), help="benchmark prompts (jsonl with a prompt field) "
                                                                  "that no caption may equal (case, punctuation, word order and a leading article ignored)")
    ap.add_argument("--no-forbid", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an earlier run in --out")
    ap.add_argument("--no-sheets", action="store_true")
    args = ap.parse_args()
    SOURCE = args.source

    out = Path(args.out)
    if args.pool_only:
        out.mkdir(parents=True, exist_ok=True)
        build_pool(args.data_dir, Path(args.pool) if args.pool else out / "_sprite_pool.jsonl", min(args.procs, 12))
        return
    images = out / "images"
    if images.exists() and any(images.iterdir()):
        if not args.force:
            sys.exit(f"{images} is not empty; pass --force to replace it")
        if not (out / MARKER).exists():
            sys.exit(f"{out} was not made by this script (no {MARKER}); refusing to replace anything in it")
        shutil.rmtree(images)
        if (out / "_sheets").exists():
            shutil.rmtree(out / "_sheets")
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("made by scripts/gen_textless_ui.py; images/ and _sheets/ here are replaced by --force\n")

    if args.no_forbid:
        forbidden = set()
    elif not Path(args.forbid).exists():
        sys.exit(f"{args.forbid} not found; pass --forbid <file> or --no-forbid")
    else:
        forbidden = load_forbidden(args.forbid)
    fonts = G.load_fonts(args.font_dir)
    pool = None
    if not args.no_sprites:
        pool_path = Path(args.pool) if args.pool else out / "_sprite_pool.jsonl"
        if args.rebuild_pool or not pool_path.exists():
            build_pool(args.data_dir, pool_path, min(args.procs, 12))
        pool = SpritePool(pool_path, args.data_dir, set(filter(None, args.licences.split(","))) or None, args.sprite_reuse)
        print(f"sprite pool: {len(pool.items):,} sprites, {len({r['subject'] for r in pool.items}):,} subjects")

    print(f"generating {args.count:,} images (seed {args.seed}), {len(forbidden)} forbidden prompts")
    records, rejects = generate(args, fonts, pool, forbidden)

    # the two rules of the set, over everything that is about to be written
    for rec in records:
        for key in ("description", "verbose_description"):
            cap_ = rec["side"][key]
            assert find_text(cap_) is None, (cap_, find_text(cap_))
            assert norm_prompt(cap_) not in forbidden, cap_

    stats = defaultdict(Counter)
    try:
        src_root = images.resolve().relative_to(REPO)
    except ValueError:
        src_root = images
    with open(out / "_index.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(INDEX_COLS)
        for rec in records:
            dst = images / rec["rel"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rec["img"], "RGBA").save(dst, format="PNG")
            side, spr = rec["side"], rec["sprite"]
            Path(f"{dst}.json").write_text(json.dumps(side, ensure_ascii=False))
            nts = side["no_text_stated"]
            w.writerow([f"{SOURCE}/{rec['rel']}", f"{src_root}/{rec['rel']}", "generated", SOURCE, "generated",
                        side["category"], side["quality"], "", rec["layout"], "", "", 0, 0, side["verbose_description"],
                        rec["kind"], rec["content_name"] or "", spr["dst"] if spr else "", spr["source"] if spr else "",
                        side["license"], int(nts["short"]) + 2 * int(nts["long"]), side["description"]])
            stats["layout"][rec["layout"]] += 1
            stats["content"][rec["kind"]] += 1
            stats["layout_content"][f"{rec['layout']}/{rec['kind']}"] += 1
            stats["category"][side["category"]] += 1
            stats["license"][side["license"]] += 1
            stats["no_text_stated_short"][str(nts["short"])] += 1
            stats["no_text_stated_long"][str(nts["long"])] += 1
            stats["no_text_stated_either"][str(nts["short"] or nts["long"])] += 1
            if rec["kind"] == "symbol":
                stats["symbol"][rec["content"]] += 1
            if spr:
                stats["sprite_source"][spr["source"]] += 1
                stats["sprite_scale"][str(spr["scale"])] += 1
    stats["rejected_tries"] = rejects
    summary = {"total": len(records), "seed": args.seed, "count": args.count,
               "distinct_sprites": len({r["sprite"]["dst"] for r in records if r["sprite"]}),
               "distinct_sprite_subjects": len({r["sprite"]["subject"] for r in records if r["sprite"]})}
    summary.update({k: dict(sorted(v.items(), key=lambda kv: (-kv[1], str(kv[0])))) for k, v in stats.items()})
    (out / "_stats.json").write_text(json.dumps(summary, indent=1) + "\n")
    if not args.no_sheets:
        write_sheets(records, out, args.seed)
    print(f"{len(records):,} images -> {images}  (rejected tries: {dict(rejects)})")
    n = len(records)
    for key in ("layout", "content", "symbol", "license"):
        print(f"{key}: " + ", ".join(f"{k} {v}" for k, v in sorted(stats[key].items(), key=lambda kv: -kv[1])))
    print("top sprite sources: " + ", ".join(f"{k} {v}" for k, v in stats["sprite_source"].most_common(15)))
    print(f"captions that state there is no text: short {stats['no_text_stated_short']['True'] / n:.1%}, "
          f"long {stats['no_text_stated_long']['True'] / n:.1%}, either {stats['no_text_stated_either']['True'] / n:.1%}")


if __name__ == "__main__":
    main()
