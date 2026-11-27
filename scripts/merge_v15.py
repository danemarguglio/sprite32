"""Finish data_v15 (2026-11-25): merge the imported staged sprites and fix captions that contradict the pixels.

  python scripts/import_staged.py --captions ...      # -> data_incoming/_final
  python scripts/find_upscaled.py                     # -> curation/doubled_v15.tsv
  python scripts/audit_captions.py                    # -> curation/audit_v15.tsv
  python scripts/merge_v15.py                         # on ada, from the repo root; rerunnable

data_v15 = hard links of data_v14 + compositions + textless_ui (made by hand with cp -al) + the staged sources
copied here. Left out of the staged sprites:
  - has_text: letters on a sprite whose caption does not spell them teach text on prompts without any;
  - AGPL media licences (the other AGPL source, Deliantra, is held back too).
Caption edits, on the staged sprites and on the data_v14 images alike (a data_v15 sidecar that is edited is
unlinked first, so data_v14 keeps its own):
  - size: a 32x32 image that is a 16x16 / 10x10 / 8x8 sprite at 2x / 3x / 4x says so ("16x16 pixel art"), as the
    Atlas captions do (scripts/import_atlas.py); plain "pixel art" is left to the native 32x32 sprites. 49,500 of
    the data_v14 images were such sprites under plain "pixel art" captions.
  - soft: "pixel art" is taken out of captions of images that are not (anti-aliased edges, edge_blend > 0.26, and
    more than 32 colours on the training view: vector or large art shrunk to 32x32; 52,000 images, 21,000 of them
    Kenney's). sprite32 1.0 drew a median of 104 colours for "pixel art" prompts.
  - background: an image with four opaque corners whose caption names no background, tile or texture gets
    "on a white background" / "on a black background" / "filled background". 1.0 filled the background of 7% of
    its sprites.
Writes curation/clusters_v15.tsv, curation/caption_edits_v15.tsv and data_incoming/_final/_sources.txt.
"""
import csv
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path

FINAL, OUT, V14 = Path("data_incoming/_final"), Path("data_v15"), Path("data_v14")
PIXEL = re.compile(r"\bpixel[ -]?art\b", re.I)
SIZE = re.compile(r"\b\d{1,2}x\d{1,2}\b")
KEYS = ("verbose_description", "description")  # short, long


def tag_size(caption, short, size):
    if SIZE.search(caption):
        return caption
    if PIXEL.search(caption):
        return PIXEL.sub(lambda m: f"{size} pixel art", caption, count=1)
    return f"{caption}, {size} pixel art" if short else f"{caption.rstrip()} {size} pixel art."


def strip_pixel(caption):
    c = re.sub(r"\s*,\s*(?:in )?pixel[ -]?art(?: style)?\s*(?=,|\.|;|$)", "", caption, flags=re.I)
    c = re.sub(r"\s+in (?:a )?pixel[ -]?art style\b", "", c, flags=re.I)
    c = re.sub(r"\bpixel[ -]?art(?: style)?\b\s*[,:]?\s*", "", c, flags=re.I)
    c = re.sub(r"\s{2,}", " ", c).strip(" ,;:")
    c = re.sub(r"\s+([.,;])", r"\1", c)
    c = re.sub(r"\b([Aa])n? (?=[aeiouAEIOU])", lambda m: m.group(1) + "n ", c)
    c = re.sub(r"\b([Aa])n (?=[^aeiouAEIOU\W])", lambda m: m.group(1) + " ", c)
    if caption[:1].isupper() and c[:1].islower():
        c = c[0].upper() + c[1:]
    return c if len(c) >= 3 else caption


def add_bg(caption, short, corner):
    if re.search(r"\bbackground\b", caption, re.I):
        return caption
    phrase = {"white": "on a white background", "black": "on a black background"}.get(corner, "filled background")
    if short:
        return f"{caption}, {phrase}"
    return f"{caption.rstrip()} {phrase[0].upper() + phrase[1:]}."


def load_flags():
    up = {r["path"]: {"2": "16x16", "3": "10x10", "4": "8x8"}[r["factor"]]
          for r in csv.DictReader(open("curation/doubled_v15.tsv"), delimiter="\t")}
    soft, bg = set(), {}
    for r in csv.DictReader(open("curation/audit_v15.tsv"), delimiter="\t"):
        if r["says_pixel"] == "1" and float(r["edge_blend"]) > 0.26 and int(r["colours"]) > 32:
            soft.add(r["path"])
        if r["filled"] == "1" and r["says_bg"] == "0":
            bg[r["path"]] = r["corner"]
    return up, soft, bg


def edit(meta, key, up, soft, bg, n):
    """Apply the caption edits for the image with flag key `key`; returns True if anything changed."""
    before = [meta.get(k) or "" for k in KEYS]
    after = list(before)
    for i in (0, 1):
        if not after[i]:
            continue
        if key in soft:
            after[i] = strip_pixel(after[i])
        elif key in up:
            after[i] = tag_size(after[i], i == 0, up[key])
        if key in bg:
            after[i] = add_bg(after[i], i == 0, bg[key])
    if after == before:
        return False
    n["soft"] += key in soft
    n["size"] += key in up and key not in soft
    n["background"] += key in bg
    meta[KEYS[0]], meta[KEYS[1]] = after
    meta["caption_edit_v15"] = [k for k, s in (("soft", soft), ("size", up), ("background", bg)) if key in s]
    meta["caption_before_v15"] = before
    return True


def main():
    up, soft, bg = load_flags()
    log = open("curation/caption_edits_v15.tsv", "w")
    log.write("path\tedits\tshort_before\tshort_after\n")
    n = Counter()
    # 1. data_v14 images: rewrite the data_v15 sidecar (from the data_v14 one, so reruns start clean)
    for key in sorted((set(up) | soft | set(bg))):
        if not key.startswith("data_v14/"):
            continue
        src = key + ".json"
        dst = str(OUT / key[len("data_v14/"):]) + ".json"
        meta = json.load(open(src))
        if edit(meta, key, up, soft, bg, n):
            if os.path.exists(dst):
                os.unlink(dst)
            json.dump(meta, open(dst, "w"), ensure_ascii=False)
            log.write(f"{dst[:-5]}\t{','.join(meta['caption_edit_v15'])}\t{meta['caption_before_v15'][0]}\t{meta[KEYS[0]]}\n")
            n["old_edited"] += 1
    # 2. staged sprites
    rows = list(csv.DictReader(open(FINAL / "_index.tsv"), delimiter="\t"))
    sources = sorted({r["dst"].split("/")[0] for r in rows})
    for s in sources:  # only folders this script owns
        assert not (V14 / s).exists(), s
        shutil.rmtree(OUT / s, ignore_errors=True)
    drop, kept, keep_paths = Counter(), Counter(), set()
    for r in rows:
        src = FINAL / r["dst"]
        meta = json.load(open(str(src) + ".json"))
        if meta.get("has_text"):
            drop["has_text"] += 1
            continue
        if "AGPL" in meta.get("license", ""):
            drop["agpl"] += 1
            continue
        dst = OUT / r["dst"]
        if edit(meta, str(src), up, soft, bg, n):
            log.write(f"{dst}\t{','.join(meta['caption_edit_v15'])}\t{meta['caption_before_v15'][0]}\t{meta[KEYS[0]]}\n")
            n["new_edited"] += 1
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        json.dump(meta, open(str(dst) + ".json", "w"), ensure_ascii=False)
        kept[r["dst"].split("/")[0]] += 1
        keep_paths.add(r["dst"])
    add = [l.rstrip("\n").split("\t") for l in list(open(FINAL / "clusters_add.tsv"))[1:]]
    size = Counter(c for p, c in add if p in keep_paths)
    with open("curation/clusters_v15.tsv", "w") as fh:
        fh.write(open("curation/clusters.tsv").read())
        fh.writelines(f"{p}\t{c}\n" for p, c in add if p in keep_paths and size[c] > 1)
    (FINAL / "_sources.txt").write_text("\n".join(s for s in sources if kept[s]) + "\n")
    print(f"staged: kept {sum(kept.values())} of {len(rows)}; dropped {dict(drop)}")
    print(f"caption edits: {dict(n)}")
    for s, k in kept.most_common():
        print(f"  {s:<22}{k:>7}")


if __name__ == "__main__":
    main()
