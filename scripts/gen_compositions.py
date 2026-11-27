#!/usr/bin/env python3
"""Generate a "compositions" training source: 32x32 RGBA images put together from single-object sprites of the
training set, with captions that state a count or a spatial relation exactly.

Building blocks are single-object pixel sprites from data_v14 (quality 4-5, transparent background, hard alpha,
a short clean subject name, a tight content box small enough to place two or more on the canvas). They are
only ever copied, mirrored or enlarged by an integer factor with nearest neighbour; nothing is resampled.

Generators (the `generator` field of the sidecar and the folder name):
  count     N identical copies of one object, N = 1..6, in a row, a column, a grid, staggered rows or a loose
            cluster. Copies never touch: at least 2 screen pixels of transparency between any two.
  left_right, above_below, on_top, next_to
            two different objects with that relation
  facing    one sprite, as it is or mirrored, captioned "facing left/right"; only sprites whose own caption
            states a facing
  recolor   one single-hue object with its hue rotated and the colour word of its name replaced

Output (default data_incoming/_synth/compositions/):
  images/<generator>/<nnnnnn>.png + .png.json   32x32 RGBA + sidecar in the data_v12 convention
                                                (description = LONG caption, verbose_description = SHORT)
  _index.tsv       data_v14/_index.tsv columns + generator, layout, count, relation, scale, blocks, short_caption
  _stats.json      the distributions printed at the end of a run
  holdout.jsonl    object pairs and (object, count) combinations that never appear in the set
  blocks.tsv       the building blocks that were used (path, source, subject, size, licence)
  _blocks.pkl      cache of the image scan (delete it or pass --rescan after data_v14 changes)
  _sheets/*.png    contact sheets

Deterministic for a given --seed and --count once the block scan is fixed. Needs Pillow, numpy and scipy.

  python3 scripts/gen_compositions.py                         # 150,000 images, seed 0
  python3 scripts/gen_compositions.py --blocks-only           # scan + block statistics, no images
  python3 scripts/gen_compositions.py --count 3000 --out /tmp/comp_smoke
"""

import argparse
import csv
import hashlib
import json
import math
import pickle
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "data_incoming" / "_synth" / "compositions"
DEFAULT_DATA = REPO / "data_v14"
DEFAULT_PROMPTS = REPO / "curation" / "hit_prompts.jsonl"
SOURCE = "compositions"
S = 32  # canvas size
MARKER = ".gen_compositions"

# ------------------------------------------------------------------------------------------- block scan

EXCLUDE_SOURCES = {"pixel_art_atlas", "rendered_text", "rendered_text2"}
CATEGORIES = {"pixel_art", "game_sprite", "icon", "emoji"}  # not: tile_or_texture, ui_element, text, scene, ...
MAX_COLOURS = 48
_DATA = None


def _native(a):
    """Undo an integer nearest-neighbour upscale: the array at the largest factor whose k x k blocks are flat."""
    h, w = a.shape[:2]
    for k in (8, 6, 5, 4, 3, 2):
        if h % k or w % k:
            continue
        b = a.reshape(h // k, k, w // k, k, 4)
        if (b == b[:, :1, :, :1]).all():
            return np.ascontiguousarray(a[::k, ::k]), k
    return a, 1


def scan_one(row):
    """Pixel and sidecar tests for one index row; a candidate dict or a reject reason."""
    from scipy import ndimage
    dst, source, category, quality = row
    path = _DATA / dst
    try:
        side = json.loads(Path(f"{path}.json").read_text())
    except (OSError, ValueError):
        return "no_sidecar"
    if side.get("has_text") or side.get("fragment"):
        return "text_or_fragment"
    subject = side.get("subject")
    if not isinstance(subject, str) or not subject.strip():
        return "no_subject"
    try:
        im = Image.open(path)
        if max(im.size) > 512 or im.mode not in ("RGBA", "LA", "P", "PA"):
            return "size_or_no_alpha"
        a = np.asarray(im.convert("RGBA"))
    except Exception:
        return "unreadable"
    a, k = _native(a)
    H, W = a.shape[:2]
    al = a[..., 3]
    op = al > 0
    n_op = int(op.sum())
    if n_op < 14:
        return "empty"
    if ((al > 0) & (al < 250)).sum() > 0.03 * n_op:
        return "soft_alpha"
    corners = [al[0, 0], al[0, -1], al[-1, 0], al[-1, -1]]
    if sum(c == 0 for c in corners) < 3 or n_op > 0.75 * H * W:
        return "no_transparent_bg"
    edges = sum(int(e.sum() >= 3) for e in (op[0], op[-1], op[:, 0], op[:, -1]))
    if edges >= 2:
        return "touches_edges"
    ys, xs = np.nonzero(op)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = int(x1 - x0), int(y1 - y0)
    if min(w, h) > 15 or max(w, h) > 30 or max(w, h) < 5:
        return "box_size"
    if n_op < 0.12 * w * h:
        return "too_sparse"
    crop = np.ascontiguousarray(a[y0:y1, x0:x1])
    ring = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    if (ring == ring[0]).all() and ring[0, 3] >= 250 and (crop == ring[0]).all(-1).mean() >= 0.4:
        return "flat_background"   # a drawing on an opaque square, not a cut-out object
    solid = crop[crop[..., 3] >= 250][:, :3]
    if len(np.unique(solid, axis=0)) > MAX_COLOURS:
        return "too_many_colours"
    lab, n = ndimage.label(crop[..., 3] > 0, structure=np.ones((3, 3)))
    if n > 1 and np.bincount(lab.ravel())[1:].max() < 0.9 * n_op:
        return "several_parts"
    crop = crop.copy()
    crop[crop[..., 3] == 0] = 0
    lic = side.get("license") or ""
    att = side.get("attribution") or side.get("author") or ""
    return dict(dst=dst, source=source, category=category, quality=int(quality), w=w, h=h, k=k, n_op=n_op,
                px=crop.tobytes(), subject=subject.strip(), short=(side.get("verbose_description") or "").strip(),
                long=(side.get("description") or "").strip(), license=lic, attribution=att if isinstance(att, str) else "")


def _init(data):
    global _DATA
    _DATA = Path(data)


def scan_blocks(data, procs):
    rows = []
    with open(Path(data) / "_index.tsv", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["quality"] in ("4", "5") and r["category"] in CATEGORIES and r["source"] not in EXCLUDE_SOURCES:
                rows.append((r["dst"], r["source"], r["category"], r["quality"]))
    print(f"scanning {len(rows):,} index rows (quality 4-5, {'/'.join(sorted(CATEGORIES))}) with {procs} processes",
          flush=True)
    with Pool(procs, initializer=_init, initargs=(data,)) as pool:
        res = pool.map(scan_one, rows, chunksize=1000)
    rejects = Counter(r for r in res if isinstance(r, str))
    cands = [r for r in res if not isinstance(r, str)]
    print(f"  {len(cands):,} pass the pixel tests; rejected: {dict(rejects.most_common())}", flush=True)
    return dict(cands=cands, rejects=dict(rejects), n_rows=len(rows))


# ------------------------------------------------------------------------------------------- words

NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six"]
COLOURS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white", "gray", "grey",
           "gold", "golden", "silver", "cyan", "teal", "magenta", "violet", "tan", "beige"]

# a caption with one of these describes more than one object (or a part of one), so it is not a building block
MULTI_RE = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|dozen|several|many|multiple|pair|pairs|"
    r"group|pile|piles|stack|stacks|stacked|bunch|bundle|cluster|row|rows|set|sets|collection|both|couple|trio|"
    r"twin|twins|double|triple|crossed|heap|swarm|flock|crowd|assorted|various|scattered|"
    r"pieces|chunks|shards|fragments|\d+)\b", re.I)
SUBJECT_RE = re.compile(r"^[a-z]+(?:[ -][a-z]+){0,2}$")
# words that make a subject unusable as "an object": tiles, UI, text, effects, parts, abstract things
BAD_WORDS = set("""
tile tiles tileset wall floor ground terrain texture pattern background backdrop border frame panel window button
bar slider cursor pointer icon icons sprite spritesheet sheet pixel emoji logo symbol sign glyph letter letters
number digit text word label font ui hud menu interface overlay effect glow spark sparkle sparkles splash
explosion burst flash beam ray trail smoke puff dust particle particles shadow silhouette outline shape blob
part piece fragment segment section half corner edge side top bottom end tip strip slice chunk shard debris
animation frame pose unknown unidentified abstract misc object item thing stuff
stairs staircase path road track rail pipe wire cable fence railing ledge platform
line stripe dots
left right up down facing walking running standing sitting attacking jumping flying lying dead
severed bloody blood gore corpse body remains nude naked
view back behind front topdown template off lit mark plus control round charge upgrade slash pop remote hide
npc pda smg unit base component enemy lump clump mound tuft drop core
""".split())
# head nouns without a plain plural: mass nouns, clothing, pairs
MASS = set("""
armor armour water grass meat bread gold silver money food fire smoke dust sand dirt lava hair fur cloth wood ice snow
equipment clothing jewelry jewellery ammo ammunition foliage moss slime-mold goo ooze paper leather metal iron steel
copper ore coal glass sugar salt flour rice wheat corn hay straw wool silk cotton oil milk juice soup
stew tea coffee wine beer ale cheese butter honey jam dough pasta candy chocolate ink paint glue mud clay rubble
gravel ash powder dust seaweed ivy fungus lettuce cabbage garlic ginger bamboo wire rope chain thread yarn string
tape foil fabric rubber plastic debris trash garbage junk scrap loot treasure cash furniture luggage mail
ham bacon beef pork sushi toast broccoli lasagne rhubarb dynamite lemonade nigiri
pants trousers shorts jeans leggings scissors glasses goggles sunglasses binoculars pliers tongs shears tweezers
headphones overalls pajamas clothes robes greaves bracers gauntlets boots gloves shoes socks sandals earrings
uniform outfit attire
man woman person people child kid boy girl human
""".split())
IRREGULAR = {
    "knife": "knives", "leaf": "leaves", "wolf": "wolves", "shelf": "shelves", "loaf": "loaves", "scarf": "scarves",
    "elf": "elves", "dwarf": "dwarves", "thief": "thieves", "calf": "calves", "hoof": "hooves",
    "mouse": "mice", "tooth": "teeth", "foot": "feet", "goose": "geese", "ox": "oxen", "die": "dice",
    "cactus": "cacti", "octopus": "octopuses", "potato": "potatoes", "tomato": "tomatoes", "hero": "heroes",
    "torpedo": "torpedoes", "volcano": "volcanoes", "mango": "mangoes", "sheep": "sheep", "deer": "deer", "fish": "fish", "moose": "moose",
    "staff": "staffs", "roof": "roofs", "chief": "chiefs", "gem": "gems", "bus": "buses", "quiz": "quizzes",
    "mech": "mechs", "larva": "larvae", "sarcophagus": "sarcophagi", "stomach": "stomachs",
    "salmon": "salmon", "trout": "trout", "shrimp": "shrimp", "squid": "squid", "monarch": "monarchs",
    "snowman": "snowmen", "fireman": "firemen", "fairy": "fairies", "cherry": "cherries", "berry": "berries",
}
SINGULAR_S = ("ss", "us", "is")  # endings of singular nouns that end in s (glass, cactus, iris)


def plural(noun):
    if noun in IRREGULAR:
        return IRREGULAR[noun]
    if noun.endswith("fish"):
        return noun
    if noun.endswith(("s", "x", "z", "ch", "sh")):
        return noun + "es"
    if noun.endswith("y") and len(noun) > 1 and noun[-2] not in "aeiou":
        return noun[:-1] + "ies"
    if noun.endswith("man") and noun not in ("human", "shaman", "talisman", "ottoman", "caiman"):
        return noun[:-3] + "men"
    return noun + "s"


def head(subject):
    return re.split(r"[ -]", subject)[-1]


def plural_phrase(subject):
    h = head(subject)
    return subject[: len(subject) - len(h)] + plural(h)


def an(phrase):
    w = phrase.split()[0]
    vowel = w[0] in "aeiou" and not w.startswith(("uni", "use", "usb", "one", "eu", "ufo"))
    return ("an " if vowel or w.startswith(("hour", "honest", "heir")) else "a ") + phrase


def cap(s):
    return s[0].upper() + s[1:]


def clean_subject(c):
    """The subject as it is used in captions, or None with a reason."""
    s = c["subject"].lower().strip()
    if not SUBJECT_RE.match(s):
        return None, "subject_form"
    words = re.split(r"[ -]", s)
    if any(w in BAD_WORDS for w in words):
        return None, "subject_bad_word"
    if any(w in NUMBER_WORDS or w in ("of", "with", "and", "in", "on", "or", "for", "the", "a", "an") for w in words):
        return None, "subject_form"
    h = words[-1]
    if h in MASS or len(h) < 3:
        return None, "subject_mass_noun"
    if h.endswith("s") and not h.endswith(SINGULAR_S):
        return None, "subject_plural"
    if h in COLOURS or h.endswith(("ing", "ed", "ly")):
        return None, "subject_no_noun"
    if MULTI_RE.search(c["short"]) or MULTI_RE.search(c["long"]) or MULTI_RE.search(s):
        return None, "caption_multi"
    return s, None


FACING_RE = re.compile(r"\b(?:facing|faces|looking|looks|pointing|points|turned)(?: to(?:ward)?s?)?(?: the)? (left|right)\b", re.I)
LR_RE = re.compile(r"\b(left|right)\b", re.I)


def stated_facing(c):
    """'left' / 'right' when the block's own captions state one facing and say nothing else about left or right."""
    text = f"{c['short']} . {c['long']}"
    found = {m.lower() for m in FACING_RE.findall(text)}
    if len(found) != 1:
        return None
    side = next(iter(found))
    if any(m.lower() != side for m in LR_RE.findall(text)):
        return None
    if len(LR_RE.findall(text)) != len(FACING_RE.findall(text)):
        return None  # another left/right phrase ("sword on the left"): not sure what a mirror does to it
    return side


def block_style(c):
    """Style words of the block's own captions that are carried into the generated captions."""
    return "pixel art" if re.search(r"\bpixel[- ]art\b", f"{c['short']} {c['long']}", re.I) else None


PD_LICENSES = {"CC0", "CC0-1.0", "LicenseRef-PublicDomain", "LicenseRef-PublicDomainMark-1.0"}


class Block:
    __slots__ = ("id", "dst", "source", "category", "quality", "w", "h", "px", "mask", "subject", "head", "style",
                 "facing", "license", "attribution", "hue", "colour")

    def __init__(self, i, c, subject):
        self.id, self.dst, self.source, self.category, self.quality = i, c["dst"], c["source"], c["category"], c["quality"]
        self.w, self.h = c["w"], c["h"]
        self.px = np.frombuffer(c["px"], dtype=np.uint8).reshape(self.h, self.w, 4)
        self.mask = self.px[..., 3] > 0
        self.subject, self.head = subject, head(subject)
        self.style, self.facing = block_style(c), stated_facing(c)
        self.license, self.attribution = c["license"], c["attribution"]
        self.colour, self.hue = single_hue(self)


def select_blocks(cands, max_per_source, max_per_subject, max_per_source_subject, seed):
    """Text filters, pixel dedup and the caps. Deterministic: candidates are taken in the order of a salted hash."""
    def key(c):
        return hashlib.blake2b(f"{seed}:{c['dst']}".encode(), digest_size=8).digest()
    rejects, seen = Counter(), set()
    per_source, per_subject, per_ss = Counter(), Counter(), Counter()
    blocks = []
    for c in sorted(cands, key=key):
        subject, why = clean_subject(c)
        if why:
            rejects[why] += 1
            continue
        ph = hashlib.blake2b(c["px"], digest_size=12).digest()
        if ph in seen:
            rejects["duplicate_pixels"] += 1
            continue
        if per_source[c["source"]] >= max_per_source:
            rejects["source_cap"] += 1
            continue
        if per_subject[subject] >= max_per_subject or per_ss[(c["source"], subject)] >= max_per_source_subject:
            rejects["subject_cap"] += 1
            continue
        seen.add(ph)
        per_source[c["source"]] += 1
        per_subject[subject] += 1
        per_ss[(c["source"], subject)] += 1
        blocks.append((c, subject))
    blocks.sort(key=lambda cs: cs[0]["dst"])
    return [Block(i, c, s) for i, (c, s) in enumerate(blocks)], rejects


# ------------------------------------------------------------------------------------------- recolour

# name -> (lowest hue, highest hue, hue the rotation aims at), degrees. Only colours whose HSV hue rotation
# gives another clearly named colour at the same saturation and value (no yellow/orange: a dark yellow is brown).
HUES = {"red": (345, 12, 358), "green": (90, 150, 120), "blue": (200, 245, 222), "purple": (262, 295, 278)}


def _hsv(rgb):
    rgb = rgb.astype(np.float32) / 255.0
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        hue = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
        sat = np.where(mx > 0, d / mx, 0)
    return np.where(d > 0, hue, 0.0), sat, mx


def _rgb(h, s, v):
    h = (h % 360) / 60.0
    c = v * s
    x = c * (1 - np.abs(h % 2 - 1))
    z = np.zeros_like(c)
    i = np.floor(h).astype(int) % 6
    r = np.choose(i, [c, x, z, z, x, c])
    g = np.choose(i, [x, c, c, x, z, z])
    b = np.choose(i, [z, z, x, c, c, x])
    m = v - c
    return (np.stack([r + m, g + m, b + m], -1) * 255.0 + 0.5).astype(np.uint8)


def single_hue(b):
    """(colour name, mean hue) when the subject starts with a colour of HUES and every coloured pixel of the
    sprite has that hue; else (None, None). Pixels without colour (outline, highlights, greys) do not count."""
    first = b.subject.split()[0]
    if first not in HUES or " " not in b.subject:
        return None, None
    h, s, v = _hsv(b.px[..., :3])
    grey = (s < 0.12) | (v < 0.12)            # black, white and greys: stay as they are
    col = b.mask & ~grey
    vivid = col & (s >= 0.4) & (v >= 0.3)
    if vivid.sum() < 0.4 * b.mask.sum() or vivid.sum() < 0.8 * col.sum():
        return None, None
    if np.median(s[col]) < 0.6 or np.median(v[col]) < 0.45:
        return None, None   # pale or dark: a rotated hue would be pink, brown or maroon rather than the named colour
    rad = np.deg2rad(h[col])
    mean = math.degrees(math.atan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360
    dev = np.abs((h[col] - mean + 180) % 360 - 180)
    lo, hi, _ = HUES[first]
    inside = (lo <= mean <= hi) if lo < hi else (mean >= lo or mean <= hi)
    if not inside or dev.max() > 18:
        return None, None
    return first, mean


def recolour(b, target):
    """Pixels of b with the hue of every coloured pixel rotated to `target`."""
    h, s, v = _hsv(b.px[..., :3])
    col = b.mask & ~((s < 0.12) | (v < 0.12))
    out = b.px.copy()
    out[..., :3][col] = _rgb(h + (HUES[target][2] - b.hue), s, v)[col]
    return out


# ------------------------------------------------------------------------------------------- hold-outs

def bench_prompts(path):
    """Normalised count/spatial prompts of the benchmark; no caption of the set may equal one of them."""
    out = set()
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        d = json.loads(line)
        if d.get("group") in ("count", "spatial"):
            out.add(norm(d["prompt"]))
    return out


def norm(s):
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()


def make_holdout(blocks, seed, n_pairs=300, n_counts=150):
    """Seeded choice of unordered head-noun pairs and (head noun, count) combinations that are never generated.
    Matching is by head noun (the last word of the subject), so "red apple" and "green apple" are both "apple"."""
    rng = random.Random(f"holdout:{seed}")
    by_head = Counter(b.head for b in blocks)
    common = sorted(h for h, n in by_head.items() if n >= 6)
    pairs = set()
    while len(pairs) < min(n_pairs, len(common) * (len(common) - 1) // 4):
        a, b = rng.sample(common, 2)
        pairs.add(tuple(sorted((a, b))))
    counts = set()
    while len(counts) < min(n_counts, len(common) * 2):
        counts.add((rng.choice(common), rng.randint(2, 6)))
    return pairs, counts


# ------------------------------------------------------------------------------------------- geometry

def gap_min(s):
    """Smallest gap between two sprites in native pixels at scale s: at least 2 screen pixels."""
    return 2 if s == 1 else 1


def dilate(m, n):
    out = m.copy()
    for _ in range(n):
        p = np.pad(out, 1)
        out = (p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:] | p[1:-1, :-2] | p[1:-1, 1:-1] | p[1:-1, 2:]
               | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:])
    return out


def render(rng, parts, s):
    """parts: [(px, x, y)] in native pixels. Returns (32x32 RGBA, [screen box per part]) with the whole group
    enlarged s times and placed near the centre, or None if it does not fit or two parts touch."""
    x0 = min(x for _, x, _ in parts)
    y0 = min(y for _, _, y in parts)
    bw = max(x + px.shape[1] for px, x, _ in parts) - x0
    bh = max(y + px.shape[0] for px, _, y in parts) - y0
    if bw * s > S or bh * s > S:
        return None
    nat = np.zeros((bh, bw, 4), np.uint8)
    occ = np.zeros((bh, bw), bool)
    for px, x, y in parts:
        m = px[..., 3] > 0
        view = occ[y - y0:y - y0 + m.shape[0], x - x0:x - x0 + m.shape[1]]
        if (view & m).any():
            return None
        view |= m
        nat[y - y0:y - y0 + m.shape[0], x - x0:x - x0 + m.shape[1]][m] = px[m]
    big = nat.repeat(s, 0).repeat(s, 1)
    mx, my = S - bw * s, S - bh * s
    ox = mx // 2 + rng.randint(-min(2, mx // 2), min(2, mx - mx // 2))
    oy = my // 2 + rng.randint(-min(2, my // 2), min(2, my - my // 2))
    img = np.zeros((S, S, 4), np.uint8)
    img[oy:oy + bh * s, ox:ox + bw * s] = big
    boxes = [[ox + (x - x0) * s, oy + (y - y0) * s, ox + (x - x0 + px.shape[1]) * s, oy + (y - y0 + px.shape[0]) * s]
             for px, x, y in parts]
    return img, boxes


# count layouts: name -> rows (number of copies per row), by N
ROW_LAYOUTS = {
    1: {"single": [1]},
    2: {"row": [2], "column": [1, 1]},
    3: {"row": [3], "column": [1, 1, 1], "rows_2_1": [2, 1], "rows_1_2": [1, 2]},
    4: {"row": [4], "column": [1, 1, 1, 1], "grid_2x2": [2, 2]},
    5: {"row": [5], "column": [1] * 5, "rows_3_2": [3, 2], "rows_2_3": [2, 3], "rows_2_1_2": [2, 1, 2]},
    6: {"row": [6], "column": [1] * 6, "grid_2x3": [3, 3], "grid_3x2": [2, 2, 2]},
}
LAYOUT_WEIGHT = {"single": 1, "row": 30, "column": 14, "grid_2x2": 30, "grid_2x3": 18, "grid_3x2": 12,
                 "rows_2_1": 9, "rows_1_2": 9, "rows_3_2": 11, "rows_2_3": 11, "rows_2_1_2": 8, "cluster": 26}


def rows_size(rows, w, h, g):
    return max(rows) * (w + g) - g, len(rows) * (h + g) - g


def rows_parts(rows, b_px, g):
    h, w = b_px.shape[:2]
    full = max(rows) * (w + g) - g
    parts = []
    for i, n in enumerate(rows):
        x0 = (full - (n * (w + g) - g)) // 2
        parts += [(b_px, x0 + j * (w + g), i * (h + g)) for j in range(n)]
    return parts


def cluster_parts(rng, b, n, s, g, px=None):
    """n copies at random places of the (32 // s)-pixel canvas, no two closer than g pixels (pixelwise, also
    diagonally), and not all on one line. None if 60 tries do not find a place for every copy."""
    C = S // s
    if b.w > C or b.h > C:
        return None
    px = b.px if px is None else px
    mask = px[..., 3] > 0
    fat = dilate(np.pad(mask, g), g)
    for _ in range(60):
        occ = np.zeros((C + 2 * g, C + 2 * g), bool)
        parts = []
        for _ in range(n):
            for _ in range(40):
                x, y = rng.randint(0, C - b.w), rng.randint(0, C - b.h)
                if not (occ[y + g:y + g + b.h, x + g:x + g + b.w] & mask).any():
                    occ[y:y + b.h + 2 * g, x:x + b.w + 2 * g] |= fat
                    parts.append((px, x, y))
                    break
            else:
                break
        if len(parts) == n and (n < 3 or (len({x for _, x, _ in parts}) > 1 and len({y for _, _, y in parts}) > 1)):
            return parts
    return None


def cluster_fits(b, n, s=1):
    """Cheap test that n copies of b have room for a loose cluster: at most half of the canvas in gapped boxes."""
    C, g = S // s, gap_min(s)
    return b.w <= C and b.h <= C and n * (b.w + g) * (b.h + g) <= 0.5 * C * C


def profiles(mask):
    """Per column: row of the first and of the last opaque pixel (-1 where the column is empty)."""
    any_ = mask.any(0)
    top = np.where(any_, mask.argmax(0), -1)
    bot = np.where(any_, mask.shape[0] - 1 - mask[::-1].argmax(0), -1)
    return top, bot


# ------------------------------------------------------------------------------------------- captions

def numeral(rng, n, word_p):
    return NUMBER_WORDS[n] if rng.random() < word_p else str(n)


def typed(rng, core, style):
    """A short caption the way people type one: the core, with the style word before or after it."""
    if not style:
        return core
    return rng.choice([f"{core}, {style}", f"{core}, {style}", f"{style} {core}", f"{style} {core}", f"{core} {style}",
                       f"{style}, {core}"])


def sentence(rng, core, style):
    """A long caption: a sentence about the core. The background is transparent in every image of the set."""
    forms = [f"{cap(core)} on a transparent background.", f"{cap(core)}.", f"{cap(core)}, transparent background."]
    if "," in core or ":" in core:   # a core with a clause of its own: nothing is hung on its end
        forms = [f"{cap(core)}.", f"{cap(core)}. Transparent background."]
        if style:
            forms = [f"{cap(core)}. {cap(style)} on a transparent background.", f"{cap(core)}. {cap(style)}.",
                     f"{cap(style)}. {cap(core)}."]
    elif style:
        forms = [f"{cap(core)}. {cap(style)} on a transparent background.", f"{cap(style)} of {core} on a transparent background.",
                 f"{cap(core)} in {style} on a transparent background.", f"{cap(core)}, {style}.",
                 f"{cap(style)}: {core}."]
    return rng.choice(forms)


LAYOUT_TAIL = {"row": ["in a row", "side by side", "in a line"], "column": ["in a column", "in a vertical line"],
               "grid": ["in a grid"], "rows": ["in two rows"], "rows3": ["in three rows"], "cluster": ["scattered"]}


def count_captions(rng, b, n, layout, rows, style):
    sg, pl = b.subject, plural_phrase(b.subject)
    kind = ("single" if n == 1 else "cluster" if layout == "cluster" else "row" if layout == "row"
            else "column" if layout == "column" else "grid" if layout.startswith("grid") else
            "rows3" if len(rows) == 3 else "rows")
    # short
    num = numeral(rng, n, 0.55)
    if n == 1:
        core = rng.choice([f"{num} {sg}", f"{num} {sg}", f"a single {sg}", f"single {sg}", f"just one {sg}"])
    else:
        core = f"{num} {pl}"
        if n == 2 and rng.random() < 0.12:
            core = f"a pair of {pl}"
        if rng.random() < 0.3:
            core += " " + rng.choice(LAYOUT_TAIL[kind])
    short = typed(rng, core, style)
    # long
    W = numeral(rng, n, 0.75)
    if kind == "single":
        cores = [f"one {sg}", f"a single {sg}", f"exactly one {sg}", f"{an(sg)} on its own", f"only one {sg}"]
    elif kind == "row":
        cores = [f"{W} {pl} in a row", f"a row of {W} {pl}", f"{W} {pl} side by side",
                 f"{W} {pl} lined up in a horizontal row", f"{W} identical {pl} in a row",
                 f"{W} {pl} next to each other in a line"]
    elif kind == "column":
        cores = [f"{W} {pl} in a column", f"a column of {W} {pl}", f"{W} {pl} in a vertical line",
                 f"{W} {pl} one above the other", f"{W} {pl} arranged vertically", f"{W} identical {pl} in a column"]
    elif kind == "grid":
        r, c = len(rows), rows[0]
        cores = [f"{W} {pl} in a grid", f"a grid of {W} {pl}", f"{W} {pl} in {NUMBER_WORDS[r]} rows of {NUMBER_WORDS[c]}",
                 f"{W} {pl} arranged in a grid, {NUMBER_WORDS[r]} rows of {NUMBER_WORDS[c]}",
                 f"{W} identical {pl} in a grid"]
    elif kind == "rows":
        a, bb = NUMBER_WORDS[rows[0]], NUMBER_WORDS[rows[1]]
        cores = [f"{W} {pl} in two rows", f"{W} {pl} arranged in two rows",
                 f"{W} {pl}, {a} in the top row and {bb} in the bottom row",
                 f"{W} {pl}: {a} above and {bb} below", f"{W} identical {pl} in two rows"]
    elif kind == "rows3":
        cores = [f"{W} {pl} in three rows", f"{W} {pl}, two at the top, one in the middle and two at the bottom",
                 f"{W} {pl} arranged like the five on a die", f"{W} {pl}, one in the middle and four around it"]
    else:
        cores = [f"{W} {pl} scattered around", f"a group of {W} {pl}", f"a loose cluster of {W} {pl}",
                 f"{W} separate {pl}", f"{W} {pl} spread out", f"{W} identical {pl} scattered apart"]
    long_ = sentence(rng, rng.choice(cores), style)
    return short, long_, (f"{NUMBER_WORDS[n]} {pl}" if n > 1 else f"one {sg}")


def pair_captions(rng, rel, A, B, style):
    """A is the left / upper / supported object, B the right / lower / supporting one."""
    a, b, aa, ab = A.subject, B.subject, an(A.subject), an(B.subject)
    if rel == "left_right":
        shorts = [f"{a} to the left of {ab}", f"{aa} to the left of {ab}", f"{a} left of {b}", f"{aa} left of {ab}",
                  f"{b} to the right of {aa}", f"{ab} to the right of {aa}", f"{b} right of {a}", f"{ab} right of {aa}",
                  f"{a} on the left, {b} on the right"]
        longs = [f"{aa} to the left of {ab}", f"{ab} to the right of {aa}", f"{aa} on the left and {ab} on the right",
                 f"{aa} on the left side and {ab} on the right side", f"{ab} on the right with {aa} to its left",
                 f"{aa} on the left with {ab} to its right"]
    elif rel == "above_below":
        shorts = [f"{a} above {ab}", f"{aa} above {ab}", f"{b} below {aa}", f"{ab} below {aa}", f"{ab} beneath {aa}",
                  f"{a} over {ab}", f"{a} above {b}", f"{b} below {a}"]
        longs = [f"{aa} above {ab}", f"{aa} floating above {ab}, not touching it", f"{ab} below {aa}",
                 f"{aa} at the top and {ab} at the bottom", f"{ab} with {aa} above it", f"{aa} directly above {ab}",
                 f"{ab} beneath {aa}"]
    elif rel == "on_top":
        shorts = [f"{a} on top of {ab}", f"{aa} on top of {ab}", f"{a} on {ab}", f"{aa} on {ab}",
                  f"{ab} with {aa} on top", f"{a} on top of {b}"]
        longs = [f"{aa} on top of {ab}", f"{aa} resting on top of {ab}", f"{aa} sitting on {ab}",
                 f"{ab} with {aa} on top of it", f"{aa} placed on {ab}", f"{aa} standing on top of {ab}"]
    else:  # next_to, named in either order
        if rng.random() < 0.5:
            a, b, aa, ab = b, a, ab, aa
        shorts = [f"{a} next to {ab}", f"{aa} next to {ab}", f"{a} beside {ab}", f"{aa} beside {ab}", f"{aa} and {ab}",
                  f"{a} and {b} side by side", f"{a} and {b}", f"{a} next to {b}"]
        longs = [f"{aa} next to {ab}", f"{aa} beside {ab}", f"{aa} and {ab} side by side",
                 f"{aa} and {ab} next to each other", f"{aa} with {ab} beside it", f"{aa} and {ab}, close together"]
    return typed(rng, rng.choice(shorts), style), sentence(rng, rng.choice(longs), style), f"{A.subject} and {B.subject}"


def facing_captions(rng, b, side, style):
    sg = b.subject
    shorts = [f"{sg} facing {side}", f"{an(sg)} facing {side}", f"{sg}, facing {side}", f"{side}-facing {sg}"]
    longs = [f"{an(sg)} facing {side}", f"{an(sg)} facing to the {side}", f"{an(sg)} that faces {side}",
             f"{an(sg)} turned to the {side}"]
    return typed(rng, rng.choice(shorts), style), sentence(rng, rng.choice(longs), style), sg


def recolor_captions(rng, subject, style):
    shorts = [subject, subject, an(subject), f"one {subject}", f"single {subject}"]
    longs = [an(subject), f"one {subject}", f"a single {subject}"]
    return typed(rng, rng.choice(shorts), style), sentence(rng, rng.choice(longs), style), subject


# ------------------------------------------------------------------------------------------- generators

COUNT_WEIGHT = {1: 5, 2: 16, 3: 22, 4: 24, 5: 19, 6: 14}   # shares aimed at; see generate() for 5 and 6
FRACTIONS = {"count": 0.52, "left_right": 0.13, "above_below": 0.10, "on_top": 0.08, "next_to": 0.08,
             "facing": 0.05, "recolor": 0.04}
MAX_SCALE = 4
MAX_USES_N, MAX_USES_LAYOUT = 8, 3   # count generator: images per (block, N) and per (block, mirrored?, N, layout)
MIN_POOL = 12                         # a count layout is used for an N when this many blocks fit it
MIN_HEAD_COUNT = 3   # the count generator needs a plural: only head nouns with this many blocks (list read by hand)


def licence_ok(a, b):
    """Two blocks go into one image only under one licence, or when one of them is public domain / CC0."""
    return a.license == b.license or a.license in PD_LICENSES or b.license in PD_LICENSES


class Generator:
    def __init__(self, blocks, seed, pairs_out, counts_out, bench):
        self.blocks, self.rng = blocks, random.Random(seed)
        self.pairs_out, self.counts_out, self.bench = pairs_out, counts_out, bench
        heads = Counter(b.head for b in blocks)
        self.weight = [1.0 / math.sqrt(heads[b.head]) for b in blocks]
        self.by_source = defaultdict(list)
        for b in blocks:
            self.by_source[b.source].append(b)
        self.seen = set()
        self.rejects = Counter()
        self.uses = Counter()
        # blocks that can make each (N, layout) at scale 1
        self.count_pool = {}
        countable = [b for b in blocks if heads[b.head] >= MIN_HEAD_COUNT]
        for n, lays in ROW_LAYOUTS.items():
            for name, rows in lays.items():
                ids = [b.id for b in countable if max(rows_size(rows, b.w, b.h, 2)) <= S]
                if len(ids) >= MIN_POOL:
                    self.count_pool[(n, name)] = (ids, [self.weight[i] for i in ids])
            if n >= 2:
                ids = [b.id for b in countable if cluster_fits(b, n)]
                if len(ids) >= MIN_POOL:
                    self.count_pool[(n, "cluster")] = (ids, [self.weight[i] for i in ids])

    def pick_scale(self, fits):
        """Largest scale that fits, sometimes the one below it."""
        ok = [s for s in range(MAX_SCALE, 0, -1) if fits(s)]
        if not ok:
            return None
        return ok[1] if len(ok) > 1 and self.rng.random() < 0.2 else ok[0]

    def caption_ok(self, short, long_):
        return norm(short) not in self.bench and norm(long_) not in self.bench

    def finish(self, made, gen, style_blocks, capfn, **meta):
        """Common end of every generator: pixel dedup, captions (never a benchmark prompt), record."""
        if made is None:
            self.rejects[f"{gen}:no_fit"] += 1
            return None
        img, boxes = made
        ph = hashlib.blake2b(img.tobytes(), digest_size=12).digest()
        if ph in self.seen:
            self.rejects[f"{gen}:duplicate"] += 1
            return None
        style = "pixel art" if all(b.style for b in style_blocks) else None
        if style and self.rng.random() < 0.3:
            style = None   # leaving the style out is still true
        for _ in range(20):
            short, long_, subject = capfn(style)
            if self.caption_ok(short, long_):
                break
            self.rejects[f"{gen}:benchmark_prompt"] += 1
        else:
            return None
        self.seen.add(ph)
        return dict(img=img, boxes=boxes, generator=gen, short=short, long=long_, subject=subject, style=style,
                    blocks=style_blocks, **meta)

    # -- count
    def count(self, n):
        rng = self.rng
        lays = [name for (m, name) in self.count_pool if m == n]
        layout = rng.choices(lays, [LAYOUT_WEIGHT[x] for x in lays])[0]
        ids, weights = self.count_pool[(n, layout)]
        b = self.blocks[rng.choices(ids, weights)[0]]
        if (b.head, n) in self.counts_out:
            self.rejects["count:holdout"] += 1
            return None
        flip = rng.random() < 0.5    # mirrored copies: a second picture of the same count (no caption states a facing)
        px = np.ascontiguousarray(b.px[:, ::-1]) if flip else b.px
        if self.uses[(b.id, n)] >= MAX_USES_N or self.uses[(b.id, flip, n, layout)] >= MAX_USES_LAYOUT:
            self.rejects["count:block_cap"] += 1
            return None
        rows = None
        if layout == "cluster":
            s = self.pick_scale(lambda s: cluster_fits(b, n, s))
            parts = cluster_parts(rng, b, n, s, gap_min(s), px)
            if parts is None:
                self.rejects["count:no_fit"] += 1
                return None
        else:
            rows = ROW_LAYOUTS[n][layout]
            s = self.pick_scale(lambda s: max(rows_size(rows, b.w, b.h, gap_min(s))) * s <= S)
            gaps = [g for g in range(gap_min(s), gap_min(s) + 4) if max(rows_size(rows, b.w, b.h, g)) * s <= S]
            g = rng.choices(gaps, [1, 2, 3, 3][:len(gaps)])[0]    # wider gaps where there is room
            parts = rows_parts(rows, px, g)
        rec = self.finish(render(rng, parts, s), "count", [b],
                          lambda style: count_captions(rng, b, n, layout, rows, style),
                          layout=layout, count=n, relation="", scale=s, mirrored=flip)
        if rec:
            self.uses[(b.id, n)] += 1
            self.uses[(b.id, flip, n, layout)] += 1
        return rec

    # -- two objects
    def partner(self, A, ok):
        """A second block for A: another object (or the same object in another colour), usually from A's source."""
        rng = self.rng
        for _ in range(40):
            pool = self.by_source[A.source] if rng.random() < 0.6 else self.blocks
            B = rng.choice(pool) if pool is not self.blocks else self.blocks[rng.choices(range(len(pool)), self.weight)[0]]
            if B.id == A.id or B.subject == A.subject or not licence_ok(A, B):
                continue
            if B.head == A.head and not (A.subject.split()[0] in COLOURS and B.subject.split()[0] in COLOURS
                                         and A.subject.split()[0] != B.subject.split()[0]
                                         and A.subject.split()[1:] == B.subject.split()[1:]):
                continue
            if tuple(sorted((A.head, B.head))) in self.pairs_out:
                self.rejects["pair:holdout"] += 1
                continue
            if ok(A, B):
                return B
        return None

    def pair(self, rel):
        rng = self.rng
        A = self.blocks[rng.choices(range(len(self.blocks)), self.weight)[0]]
        if rel in ("left_right", "next_to"):
            fits = lambda a, b, s=1: (a.w + b.w + gap_min(s)) * s <= S and max(a.h, b.h) * s <= S
        elif rel == "above_below":
            fits = lambda a, b, s=1: (a.h + b.h + max(2, gap_min(s))) * s <= S and max(a.w, b.w) * s <= S
        else:
            fits = lambda a, b, s=1: (a.h + b.h) * s <= S and a.w <= b.w and b.w * s <= S
        B = self.partner(A, fits)
        if B is None:
            self.rejects[f"{rel}:no_partner"] += 1
            return None
        if rel != "on_top" and rng.random() < 0.5:
            A, B = B, A
        key = (rel, A.id, B.id)
        if key in self.seen:
            self.rejects[f"{rel}:duplicate"] += 1
            return None
        s = self.pick_scale(lambda s: fits(A, B, s))
        C, g0 = S // s, gap_min(s)
        if rel in ("left_right", "next_to"):
            room = C - A.w - B.w
            g = rng.randint(g0, min(room, g0 + (1 if rel == "next_to" else 5)))
            mode = rng.choices(["bottom", "centre", "jitter"], [70, 30, 0] if rel == "next_to" else [50, 30, 20])[0]
            big, small = (A, B) if A.h >= B.h else (B, A)
            if mode == "bottom":
                off = big.h - small.h
            elif mode == "centre":
                off = (big.h - small.h) // 2
            else:   # anywhere with at least half of the smaller one level with the taller one
                off = rng.randint(-(small.h // 2), big.h - small.h + small.h // 2)
                off = max(off, big.h - C) if off < 0 else min(off, C - small.h)
            ya, yb = (0, off) if big is A else (off, 0)
            parts = [(A.px, 0, ya), (B.px, A.w + g, yb)]
        elif rel == "above_below":
            room = C - A.h - B.h
            g = rng.randint(max(2, g0), min(room, max(2, g0) + 4))
            wide, narrow = (A, B) if A.w >= B.w else (B, A)
            if rng.random() < 0.6:
                off = (wide.w - narrow.w) // 2
            else:
                off = rng.randint(-(narrow.w // 2), wide.w - narrow.w + narrow.w // 2)
                off = max(off, wide.w - C) if off < 0 else min(off, C - narrow.w)
            xa, xb = (0, off) if wide is A else (off, 0)
            parts = [(A.px, xa, 0), (B.px, xb, A.h + g)]
        else:
            xa = (B.w - A.w) // 2
            if B.w - A.w >= 2 and rng.random() < 0.4:
                xa = rng.randint(0, B.w - A.w)
            _, bot = profiles(A.mask)
            top, _ = profiles(B.mask[:, xa:xa + A.w])
            both = (bot >= 0) & (top >= 0)
            if both.sum() < max(2, A.w // 2):
                self.rejects["on_top:no_support"] += 1
                return None
            ya = int((top[both] - bot[both]).min()) - 1     # A's rows relative to B's top row; touching, no overlap
            if ya + A.h > max(1, A.h // 4) or (-ya + B.h) * s > S:
                self.rejects["on_top:sinks_in"] += 1
                return None
            parts = [(A.px, xa, ya), (B.px, 0, 0)]
        rec = self.finish(render(rng, parts, s), rel, [A, B], lambda style: pair_captions(rng, rel, A, B, style),
                          layout=rel, count="", relation=rel, scale=s)
        if rec:
            self.seen.add(key)
        return rec

    # -- facing and recolour: every usable block in turn (iterators made in generate())
    def single(self, b, px, s):
        return render(self.rng, [(px, 0, 0)], s)

    def facing(self, b, flip, s):
        side = b.facing if not flip else ("left" if b.facing == "right" else "right")
        px = np.ascontiguousarray(b.px[:, ::-1]) if flip else b.px
        return self.finish(self.single(b, px, s), "facing", [b], lambda style: facing_captions(self.rng, b, side, style),
                           layout="mirrored" if flip else "original", count="", relation=f"facing_{side}", scale=s,
                           mirrored=flip)

    def recolor(self, b, target, s):
        subject = target + b.subject[len(b.colour):]
        return self.finish(self.single(b, recolour(b, target), s), "recolor", [b],
                           lambda style: recolor_captions(self.rng, subject, style),
                           layout=f"{b.colour}_to_{target}", count="", relation="", scale=s)


def single_scales(b):
    return [s for s in range(MAX_SCALE, 0, -1) if max(b.w, b.h) * s <= S]


def generate(blocks, count, seed, pairs_out, counts_out, bench, emit):
    """Makes `count` records and passes each to emit(rec). Returns (per-generator counts, rejects)."""
    G = Generator(blocks, seed, pairs_out, counts_out, bench)
    print("  blocks that fit each count layout at scale 1:")
    for n in ROW_LAYOUTS:
        print(f"    N={n}: " + ", ".join(f"{name} {len(v[0]):,}" for (m, name), v in G.count_pool.items() if m == n))
    rng = G.rng
    made = Counter()
    quota = {k: int(round(count * v)) for k, v in FRACTIONS.items()}
    # facing and recolour first: they are limited by the blocks that qualify
    jobs = []
    for b in blocks:
        if b.facing and (b.head, 1) not in counts_out:
            sc = single_scales(b)
            jobs += [("facing", b, flip, s) for flip in (False, True) for s in sc[:2]]
    rng.shuffle(jobs)
    rec_jobs = []
    for b in blocks:
        if b.colour:
            rec_jobs += [("recolor", b, t, s) for t in HUES if t != b.colour for s in single_scales(b)[:2]]
    rng.shuffle(rec_jobs)
    for gen, todo in (("facing", jobs), ("recolor", rec_jobs)):
        for _, b, x, s in todo:
            if made[gen] >= quota[gen]:
                break
            rec = getattr(G, gen)(b, x, s)
            if rec:
                made[gen] += 1
                emit(rec)
        print(f"  {gen:12s} {made[gen]:7,d} images (quota {quota[gen]:,}; {len(todo):,} possible)", flush=True)
    # the rest in the proportions of FRACTIONS
    rest = [k for k in FRACTIONS if k not in ("facing", "recolor")]
    left = count - made["facing"] - made["recolor"]
    total = sum(FRACTIONS[k] for k in rest)
    for k in rest:
        quota[k] = int(round(left * FRACTIONS[k] / total))
    quota["count"] += left - sum(quota[k] for k in rest)
    # count: a quota per N. 5 and 6 need small blocks and run out of them (MAX_USES_N images per block and N)
    # before their share; what they leave goes to 2, 3 and 4 in the proportions of COUNT_WEIGHT, not to 1.
    wsum = sum(COUNT_WEIGHT.values())
    nq = {n: int(round(quota["count"] * w / wsum)) for n, w in COUNT_WEIGHT.items()}
    for n in (6, 5, 1, 4, 3, 2):
        if n == 4:
            short = quota["count"] - made["count"] - sum(nq[m] for m in (2, 3, 4))
            w234 = sum(COUNT_WEIGHT[m] for m in (2, 3, 4))
            for m in (3, 4):
                nq[m] += int(round(short * COUNT_WEIGHT[m] / w234))
        if n == 2:
            nq[2] = quota["count"] - made["count"]
        got = tries = misses = 0
        while got < nq[n] and misses < 4000:
            tries += 1
            rec = G.count(n)
            if rec:
                got, misses = got + 1, 0
                made["count"] += 1
                emit(rec)
            else:
                misses += 1
        print(f"  count N={n}    {got:7,d} images (wanted {nq[n]:,}; {tries:,} tries)", flush=True)
    if made["count"] < quota["count"]:
        sys.exit(f"count: only {made['count']} of {quota['count']} images; lower --count or raise MAX_USES_N")
    for gen in rest[1:]:
        tries = 0
        while made[gen] < quota[gen]:
            tries += 1
            if tries > 60 * quota[gen] + 5000:
                sys.exit(f"{gen}: gave up after {tries} tries ({made[gen]}/{quota[gen]})")
            rec = G.pair(gen)
            if rec:
                made[gen] += 1
                emit(rec)
        print(f"  {gen:12s} {made[gen]:7,d} images ({tries:,} tries)", flush=True)
    return made, G.rejects


# ------------------------------------------------------------------------------------------- output

INDEX_COLS = ["dst", "src", "group", "source", "caption_source", "category", "quality", "license", "tier",
              "generator", "layout", "count", "relation", "scale", "blocks", "short_caption"]


def sidecar(rec, seed):
    bl = rec["blocks"]
    lic = sorted({b.license for b in bl if b.license})
    return {
        "source": SOURCE,
        "license": " AND ".join(lic),
        "attribution": "Composed by scripts/gen_compositions.py from: " + "; ".join(
            f"{b.dst} ({b.license or 'licence as its source'}{', ' + b.attribution if b.attribution else ''})" for b in bl),
        "origin": f"generated:gen_compositions.py:seed={seed}",
        "name": rec["subject"],
        "tags": ["compositions", rec["generator"], rec["layout"]],
        "generator": rec["generator"],
        "layout": rec["layout"],
        "count": rec["count"] if rec["count"] != "" else None,
        "relation": rec["relation"] or None,
        "scale": rec["scale"],
        "mirrored": bool(rec.get("mirrored", False)),
        "components": [{"path": b.dst, "source": b.source, "subject": b.subject, "license": b.license} for b in bl],
        "boxes": rec["boxes"],
        "description": rec["long"],
        "verbose_description": rec["short"],
        "quality": min(b.quality for b in bl),
        "category": "pixel_art",
        "subject": rec["subject"],
        "has_text": False,
        "fragment": False,
        "caption_source": "generated",
    }


def contact_sheet(items, path, cols=8, scale=5, title=None):
    """items: [(32x32 RGBA array, short, long)]. Each image enlarged with nearest neighbour on a checkerboard,
    both captions under it."""
    import textwrap
    cw, ch, pad = S * scale + 44, S * scale + 76, 6
    rows = (len(items) + cols - 1) // cols
    top = 18 if title else 0
    sheet = Image.new("RGB", (cols * cw + pad, rows * ch + pad + top), (250, 250, 250))
    d = ImageDraw.Draw(sheet)
    if title:
        d.text((pad, 3), title, fill=(0, 0, 0))
    yy, xx = np.mgrid[0:S * scale, 0:S * scale]
    check = np.where(((yy // (scale * 2)) + (xx // (scale * 2))) % 2 == 0, 200, 170).astype(np.uint8)
    bg = Image.fromarray(np.stack([check] * 3, -1), "RGB")
    for i, (img, short, long_) in enumerate(items):
        x, y = pad + (i % cols) * cw, top + pad + (i // cols) * ch
        big = Image.fromarray(img, "RGBA").resize((S * scale, S * scale), Image.NEAREST)
        cell = bg.copy()
        cell.paste(big, (0, 0), big)
        sheet.paste(cell, (x, y))
        ty = y + S * scale + 2
        for line in textwrap.wrap(short, 33)[:2]:
            d.text((x, ty), line, fill=(0, 0, 0))
            ty += 11
        for line in textwrap.wrap(long_, 33)[:4]:
            d.text((x, ty), line, fill=(90, 90, 160))
            ty += 11
    sheet.save(path)


def write_sheets(out, rows, seed, per=48):
    """Random samples for looking at: one sheet per count N, two per relation, facing, recolor, and four mixed."""
    rng = random.Random(f"sheets:{seed}")
    sheets = out / "_sheets"
    sheets.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for r in rows:
        groups[f"count_{r['count']}" if r["generator"] == "count" else r["generator"]].append(r)
    plan = [(k, v, 1 if k.startswith("count") else 2) for k, v in sorted(groups.items())] + [("mixed", rows, 4)]
    n = 0
    for name, recs, k in plan:
        pick = rng.sample(recs, min(len(recs), per * k))
        for j in range(0, len(pick), per):
            items = [(np.asarray(Image.open(out / "images" / r["rel"]).convert("RGBA")), r["short_caption"], r["long"])
                     for r in pick[j:j + per]]
            contact_sheet(items, sheets / f"{name}_{j // per + 1}.png",
                          title=f"compositions / {name} ({len(recs):,} images), random sample, seed {seed}")
            n += 1
    print(f"{n} contact sheets -> {sheets}")


def table(counter, order=None):
    total = sum(counter.values())
    keys = order or sorted(counter, key=lambda k: -counter[k])
    return "\n".join(f"    {str(k):28s} {counter[k]:8,d}  {counter[k] / total:6.1%}" for k in keys if k in counter)


def block_report(blocks, scan, rejects):
    print(f"\nBuilding blocks: {len(blocks):,} from {len({b.source for b in blocks})} sources "
          f"({scan['n_rows']:,} index rows scanned, {len(scan['cands']):,} passed the pixel tests)")
    print(f"  pixel-test rejects: {scan['rejects']}")
    print(f"  text/cap rejects:   {dict(rejects.most_common())}")
    print("  by source:")
    print(table(Counter(b.source for b in blocks)))
    print(f"  distinct subjects {len({b.subject for b in blocks}):,}, distinct head nouns {len({b.head for b in blocks}):,}")
    print("  with a pixel art style word:", sum(b.style is not None for b in blocks),
          "| stated facing:", sum(b.facing is not None for b in blocks),
          "| single-hue (recolourable):", sum(b.colour is not None for b in blocks))
    sizes = Counter((min(15, (b.w + 2) // 3 * 3), min(30, (b.h + 2) // 3 * 3)) for b in blocks)
    print("  content box (w, h rounded up to 3):", ", ".join(f"{w}x{h}:{n}" for (w, h), n in sizes.most_common(14)))
    print("  licences:", dict(Counter(b.license or "(none in sidecar)" for b in blocks).most_common(12)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--data", default=str(DEFAULT_DATA), help="training set the building blocks come from (read only)")
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS), help="benchmark prompts; no caption may equal a "
                                                                    "count/spatial prompt of this file")
    ap.add_argument("--count", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=10, help="processes of the block scan")
    ap.add_argument("--max-per-source", type=int, default=2500)
    ap.add_argument("--max-per-subject", type=int, default=40)
    ap.add_argument("--max-per-source-subject", type=int, default=10)
    ap.add_argument("--rescan", action="store_true", help="ignore the cached block scan (_blocks.pkl)")
    ap.add_argument("--blocks-only", action="store_true", help="scan, print the block statistics and stop")
    ap.add_argument("--dump-heads", action="store_true", help="with --blocks-only: print every head noun and its plural")
    ap.add_argument("--force", action="store_true", help="replace an earlier run in --out")
    ap.add_argument("--no-sheets", action="store_true")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    data = Path(args.data).resolve()
    if out == data or data in out.parents:
        sys.exit("--out must not be inside the training set")
    images = out / "images"
    if images.exists() and any(images.iterdir()) and not args.blocks_only:
        if not args.force:
            sys.exit(f"{images} is not empty; pass --force to replace it")
        if not (out / MARKER).exists():
            sys.exit(f"{out} was not made by this script (no {MARKER}); refusing to replace anything in it")
        shutil.rmtree(images)
        if (out / "_sheets").exists():
            shutil.rmtree(out / "_sheets")
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("made by scripts/gen_compositions.py; images/ and _sheets/ here are replaced by --force\n")

    cache = out / "_blocks.pkl"
    if cache.exists() and not args.rescan:
        scan = pickle.loads(cache.read_bytes())
        print(f"block scan from {cache}")
    else:
        scan = scan_blocks(data, args.procs)
        cache.write_bytes(pickle.dumps(scan, protocol=4))
    blocks, rejects = select_blocks(scan["cands"], args.max_per_source, args.max_per_subject,
                                    args.max_per_source_subject, args.seed)
    block_report(blocks, scan, rejects)
    if args.blocks_only:
        if args.dump_heads:
            heads = Counter(b.head for b in blocks)
            print("\n" + "  ".join(f"{h}/{plural(h)}:{n}" for h, n in heads.most_common()))
        return

    bench = bench_prompts(args.prompts)
    if not bench:
        sys.exit(f"no count/spatial prompts found in {args.prompts}")
    pairs_out, counts_out = make_holdout(blocks, args.seed)
    with open(out / "holdout.jsonl", "w") as fh:
        for a, b in sorted(pairs_out):
            fh.write(json.dumps({"type": "pair", "a": a, "b": b}) + "\n")
        for h, n in sorted(counts_out):
            fh.write(json.dumps({"type": "count", "object": h, "plural": plural(h), "n": n}) + "\n")

    try:
        src_root = images.relative_to(REPO)
    except ValueError:
        src_root = images
    rows, stats, used = [], defaultdict(Counter), Counter()
    fh = open(out / "_index.tsv", "w", newline="")
    w = csv.writer(fh, delimiter="\t", lineterminator="\n")
    w.writerow(INDEX_COLS)

    def emit(rec):
        rel = f"{rec['generator']}/{len(rows):06d}.png"
        dst = images / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rec["img"], "RGBA").save(dst, format="PNG")
        side = sidecar(rec, args.seed)
        Path(f"{dst}.json").write_text(json.dumps(side, ensure_ascii=False))
        row = dict(dst=f"{SOURCE}/{rel}", src=f"{src_root}/{rel}", group="generated", source=SOURCE,
                   caption_source="generated", category=side["category"], quality=side["quality"],
                   license=side["license"], tier="", generator=rec["generator"], layout=rec["layout"],
                   count=rec["count"], relation=rec["relation"], scale=rec["scale"],
                   blocks="|".join(b.dst for b in rec["blocks"]), short_caption=rec["short"])
        w.writerow([row[c] for c in INDEX_COLS])
        row.update(rel=rel, long=rec["long"], heads=[b.head for b in rec["blocks"]])
        rows.append(row)
        for b in rec["blocks"]:
            used[b.id] += 1
        stats["generator"][rec["generator"]] += 1
        if rec["generator"] == "count":
            stats["count_n"][rec["count"]] += 1
            stats["count_layout"][f"{rec['count']} {rec['layout']}"] += 1
        elif rec["relation"]:
            stats["relation"][rec["relation"]] += 1
        stats["scale"][rec["scale"]] += 1
        stats["style"][rec["style"] or "none"] += 1
        stats["quality"][side["quality"]] += 1
        for b in rec["blocks"]:
            stats["block_source"][b.source] += 1
        for key, text in (("short_words", rec["short"]), ("long_words", rec["long"])):
            stats[key][len(text.split())] += 1
        stats["short_chars"][min(80, len(rec["short"]) // 10 * 10)] += 1
        stats["long_chars"][min(140, len(rec["long"]) // 20 * 20)] += 1
        stats["numeral"]["digit" if re.search(r"\d", rec["short"]) else "word" if rec["generator"] == "count" else "n/a"] += 1

    print(f"\ngenerating {args.count:,} images (seed {args.seed})")
    made, gen_rejects = generate(blocks, args.count, args.seed, pairs_out, counts_out, bench, emit)
    fh.close()

    # checks on what was written: hold-outs and benchmark prompts
    for r in rows:
        assert norm(r["short_caption"]) not in bench and norm(r["long"]) not in bench, r
        if r["generator"] == "count":
            assert (r["heads"][0], r["count"]) not in counts_out, r
        elif len(r["heads"]) == 2:
            assert tuple(sorted(r["heads"])) not in pairs_out, r
    with open(out / "blocks.tsv", "w", newline="") as bf:
        bw = csv.writer(bf, delimiter="\t", lineterminator="\n")
        bw.writerow(["path", "source", "subject", "w", "h", "style", "facing", "colour", "license", "uses"])
        for b in blocks:
            bw.writerow([b.dst, b.source, b.subject, b.w, b.h, b.style or "", b.facing or "", b.colour or "",
                         b.license, used[b.id]])

    print(f"\n{len(rows):,} images -> {images}")
    print(f"hold-outs: {len(pairs_out)} object pairs, {len(counts_out)} (object, count) -> {out / 'holdout.jsonl'}")
    print(f"blocks used at least once: {sum(1 for b in blocks if used[b.id]):,} of {len(blocks):,}; "
          f"most used: {max(used.values())} images")
    print(f"rejected tries: {dict(gen_rejects.most_common())}")
    for name, key, order in (("images per generator", "generator", list(FRACTIONS)), ("count N", "count_n", None),
                             ("count N and layout", "count_layout", sorted(stats["count_layout"])),
                             ("relation", "relation", None), ("scale", "scale", sorted(stats["scale"])),
                             ("style word in the captions", "style", None),
                             ("short caption: digit or number word", "numeral", None),
                             ("building-block sources (top 20)", "block_source", None),
                             ("short caption length (words)", "short_words", sorted(stats["short_words"])),
                             ("long caption length (words)", "long_words", sorted(stats["long_words"]))):
        c = stats[key]
        if key == "block_source":
            order = [k for k, _ in c.most_common(20)]
        print(f"  {name}:\n{table(c, order)}")
    summary = {"total": len(rows), "seed": args.seed, "count": args.count, "blocks": len(blocks),
               "holdout_pairs": len(pairs_out), "holdout_counts": len(counts_out),
               "rejected_tries": dict(gen_rejects)}
    summary.update({k: {str(a): b for a, b in sorted(v.items(), key=lambda kv: str(kv[0]))} for k, v in stats.items()})
    (out / "_stats.json").write_text(json.dumps(summary, indent=1) + "\n")
    if not args.no_sheets:
        write_sheets(out, rows, args.seed)


if __name__ == "__main__":
    main()
