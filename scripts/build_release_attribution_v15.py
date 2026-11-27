#!/usr/bin/env python3
"""Per-image attribution and a per-source licence table for sprite32 1.1, which was trained on data_v15.

data_v15 is the 1.0 set (data_v13) plus six kinds of additions. The rows of the 1.0 images are taken unchanged
from release/attribution.tsv.gz (scripts/build_release_attribution.py); the rest is read here:

  27 staged sources   licence, attribution, origin and licence evidence from each sidecar (scripts/import_staged.py
                      transcribed them from the upstream repository's licence files or per-file records)
  pixel_art_atlas     AI-generated sprites of Angais/pixel-art-atlas-1.4m: one constant licence statement
                      (scripts/import_atlas.py); every 100th sidecar is read to check that it is constant
  rendered_text2      drawn by scripts/gen_rendered_text.py --v2: sidecars
  compositions        put together by scripts/gen_compositions.py from sprites of the 1.0 set: the sidecar names
                      the sprites used; their licence, author and status are looked up in the 1.0 attribution
  textless_ui         drawn by scripts/gen_textless_ui.py; 12,600 of them carry a sprite of the 1.0 set, handled
                      like a composition

Left out: the images on the run's exclude list (curation/exclude_v15.txt), which were never drawn.

Writes (the 1.0 files are not touched)
  release/attribution-1.1.tsv.gz   one row per image: image, source, license, status, author, title, url,
                                   attribution
  release/SOURCES-1.1.md           one row per source folder
  release/sources-1.1.json         the same numbers plus totals by licence family, status and part

status: "verified", "conditions", "stated" and "generated" as in build_release_attribution.py; "composed" (made by
a script in this repository from training sprites; the licence is that of the sprites used); "ai-generated" (made
by another text-to-image model; the licence is the statement recorded for the dataset).

Run where data_v15 is, from the repository root (reads sidecars: use nice):

  nice python3 scripts/build_release_attribution_v15.py --base release/attribution.tsv.gz \
      --train-log outputs_diffusers/v11.train.log --out release
"""

import argparse
import collections
import csv
import gzip
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_release_attribution import FAMILIES, clean, family, upstream  # noqa: E402

csv.field_size_limit(10**9)

ATLAS, COMPOSED = "pixel_art_atlas", ("compositions", "textless_ui")
AI_FAMILY = "AI-generated (dataset dedicated to CC0; the generator's licence terms apply)"
ALL_FAMILIES = FAMILIES + [AI_FAMILY, "Not recorded"]
ATLAS_NOTE = ("AI-generated sprite (Krea 2 Turbo with a pixel-art LoRA, per the dataset card) from "
              "Angais/pixel-art-atlas-1.4m; native 16x16, stored at 2x")
ORDER = {"generated": 0, "verified": 1, "conditions": 2, "stated": 3, "composed": 4, "ai-generated": 5}
WORST = ["generated", "verified", "conditions", "stated"]  # weakest component status of a composed image
TIER_A = {"CC0-1.0", "LicenseRef-PublicDomain", "MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "0BSD", "ISC",
          "Zlib", "Unlicense", "WTFPL", "LicenseRef-AdamBolt-free-use"}  # as in scripts/import_staged.py
PARTS = ["1.0 sources, hand-made", "sources added in 1.1, hand-made", "pixel_art_atlas (AI-generated)",
         "compositions", "rendered text", "textless_ui"]


def part_of(source, staged):
    if source == ATLAS:
        return PARTS[2]
    if source == "compositions":
        return PARTS[3]
    if source in ("rendered_text", "rendered_text2"):
        return PARTS[4]
    if source == "textless_ui":
        return PARTS[5]
    return PARTS[1] if source in staged else PARTS[0]


def tier_status(lic):
    """Public domain / permissive -> verified, anything else -> conditions (import_staged.tier, A against B/C)."""
    return "verified" if all(p in TIER_A for p in re.split(r"\s+(?:AND|OR)\s+", lic)) else "conditions"


def train_shares(path):
    """source -> (training images, share of draws) from the first sampler summary of an hf_train.py log."""
    out, on = {}, False
    for line in open(path, errors="replace"):
        if line.startswith("Source-balanced sampling"):
            if out:
                break
            on = True
            continue
        if on:
            m = re.match(r"\s+(\S+)\s+(\d+) imgs\s+[\d.]+% ->\s+([\d.]+)%", line)
            if not m:
                break
            out[m.group(1)] = (int(m.group(2)), float(m.group(3)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_v15")
    ap.add_argument("--base", default="release/attribution.tsv.gz", help="the 1.0 attribution")
    ap.add_argument("--exclude", default="curation/exclude_v15.txt")
    ap.add_argument("--staged", default="data_incoming/_final/_sources.txt", help="names of the sources added in 1.1")
    ap.add_argument("--train-log", default=None, help="hf_train.py log: adds training images and share of draws")
    ap.add_argument("--out", default="release")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)

    with gzip.open(args.base, "rt", newline="") as f:
        base = {r["image"]: r for r in csv.DictReader(f, delimiter="\t")}
    staged = set(Path(args.staged).read_text().split())
    excluded = {line.strip().split("/", 1)[1] for line in open(args.exclude) if line.strip() and line[0] != "#"}
    shares = train_shares(args.train_log) if args.train_log else {}

    images = []
    for root, dirs, files in os.walk(data):
        dirs.sort()
        rel = os.path.relpath(root, data)
        images += [f"{rel}/{f}" for f in sorted(files) if f.endswith(".png") and rel != "."]
    in_tree = len(images)
    images = [p for p in images if p not in excluded]
    print(f"{in_tree:,} images in {data}, {in_tree - len(images):,} on the exclude list", flush=True)

    def sidecar(i):
        p = images[i]
        src = p.split("/", 1)[0]
        if p in base or (src == ATLAS and i % 100):
            return None
        return json.loads((data / f"{p}.json").read_text())

    with ThreadPoolExecutor(8) as pool:
        sidecars = list(pool.map(sidecar, range(len(images)), chunksize=5000))

    per = collections.defaultdict(lambda: {"n": 0, "lic": collections.Counter(), "status": collections.Counter(),
                                           "up": collections.Counter()})
    fam_status = collections.Counter()
    part = collections.defaultdict(lambda: {"images": 0, "status": collections.Counter()})
    check = collections.Counter()
    atlas_lic = collections.Counter()
    weakest = collections.Counter()
    examples = []
    out.mkdir(exist_ok=True)
    with gzip.open(out / "attribution-1.1.tsv.gz", "wt", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["image", "source", "license", "status", "author", "title", "url", "attribution"])
        for p, sc in zip(images, sidecars):
            src = p.split("/", 1)[0]
            fam = None
            if p in base:
                b = base[p]
                row = [b[k] for k in ("image", "source", "license", "status", "author", "title", "url", "attribution")]
                assert b["source"] == src, p
            elif src == ATLAS:
                if sc is not None:
                    atlas_lic[(sc.get("license"), sc.get("ai_generated"), sc.get("origin"))] += 1
                    check["atlas_sidecars_read"] += 1
                row = [p, src, "CC0-1.0 (dataset dedication; AI-generated with Krea 2 Turbo, Krea 2 Community "
                       "License applies)", "ai-generated", "", "",
                       "https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m", ATLAS_NOTE]
                fam = AI_FAMILY
            elif src in COMPOSED:
                comps = [c["path"] for c in sc.get("components", [])] or ([sc["sprite"]["dst"]] if sc.get("sprite") else [])
                recorded = clean(sc.get("license"))
                if not comps:  # a blank or symbol shape of textless_ui
                    assert src == "textless_ui" and recorded == "CC0-1.0", p
                    row = [p, src, recorded, "generated", "", clean(sc.get("name")), "", clean(sc.get("attribution"))]
                else:
                    rows = [base.get(c) for c in comps]
                    check["composed_component_missing"] += sum(r is None for r in rows)
                    rows = [r for r in rows if r]
                    lic = " AND ".join(sorted({r["license"] for r in rows if r["license"]}))
                    if lic != recorded:
                        check["composed_licence_differs_from_sidecar"] += 1
                        if len(examples) < 12:
                            examples.append((p, recorded, lic))
                    lic = lic or (recorded if recorded != "unknown" else "")
                    check["composed_no_licence"] += not lic
                    weakest[max((r["status"] for r in rows), key=WORST.index, default="none")] += 1
                    author = "; ".join(dict.fromkeys(r["author"] for r in rows if r["author"]))
                    row = [p, src, lic, "composed", author, clean(sc.get("name")), "", clean(sc.get("attribution"))]
            elif src == "rendered_text2":
                assert sc.get("license") == "CC0-1.0" and sc.get("caption_source") == "generated", p
                row = [p, src, "CC0-1.0", "generated", "", clean(sc.get("name")), "", clean(sc.get("attribution"))]
            else:
                assert src in staged, f"{p}: a source that is neither in the 1.0 attribution nor staged"
                lic = clean(sc.get("license"))
                origin = sc.get("origin") or ""
                att = clean(sc.get("attribution"))
                if sc.get("license_evidence"):
                    att += f" [licence read from: {clean(sc['license_evidence'])}]"
                row = [p, src, lic, tier_status(lic), "", clean(sc.get("name")),
                       origin if origin.startswith("http") else "", att]
                check[f"staged_caption_source={sc.get('caption_source')}"] += 1
                check[f"staged_label_model={sc.get('label_model')}"] += 1
            w.writerow(row)
            lic, status, url = row[2], row[3], row[6]
            # the Free Art License is copyleft; family() knows it by name, not by its LicenseRef
            fam = fam or (family(lic.replace("LicenseRef-FAL", "Free Art")) if lic else "Not recorded")
            s = per[src]
            s["n"] += 1
            s["lic"][lic] += 1
            s["status"][status] += 1
            if url:
                s["up"][url if src == ATLAS else upstream(url)] += 1
            fam_status[(fam, status)] += 1
            pt = part[part_of(src, staged)]
            pt["images"] += 1
            pt["status"][status] += 1

    lines = ["# Sources of the training images, sprite32 1.1", "",
             f"{len(images):,} images from {len(per)} source folders (training and validation split; the 1.0 set is "
             "in `SOURCES.md`). One row per folder; the licence and attribution of every image are in "
             "`attribution-1.1.tsv.gz`. *Training images* and *share of draws* are from the training log: how many of "
             "the folder's images were in the training split and how much of the run's 76.8 million draws went to "
             "them. Status: *verified* means the licence was read from the upstream licence file or page; "
             "*conditions* means verified with attribution, share-alike, copyleft or a trademark note; *stated* means "
             "the licence the source or its mirror states, with the upstream page not fetched; *generated* means drawn "
             "by a script in this repository; *composed* means put together by a script in this repository from "
             "training sprites, whose licence it carries; *ai-generated* means made by another text-to-image model, "
             "with the licence statement recorded for the dataset. Licence checking was best effort and is not legal "
             "advice.", "",
             "| Source | Images | Training images | Share of draws | Licences (images) | Status (images) | Upstream | "
             "New in 1.1 |", "|---|---:|---:|---:|---|---|---|---|"]
    summary = {}
    for src, s in sorted(per.items(), key=lambda kv: -kv[1]["n"]):
        lic = "; ".join(f"{k or 'not recorded'} ({v:,})" for k, v in s["lic"].most_common(4))
        if len(s["lic"]) > 4:
            lic += f"; {len(s['lic']) - 4} more"
        status = "; ".join(f"{k} ({v:,})" for k, v in sorted(s["status"].items(), key=lambda kv: ORDER[kv[0]]))
        up = s["up"].most_common(1)
        up = up[0][0] if up and up[0][1] >= 0.5 * s["n"] else ""
        new = part_of(src, staged) != PARTS[0] and src != "rendered_text"
        n_train, share = shares.get(src, (None, None))
        lines.append(f"| {src} | {s['n']:,} | {'' if n_train is None else format(n_train, ',')} | "
                     f"{'' if share is None else f'{share:.1f}%'} | {lic} | {status} | {up} | {'yes' if new else ''} |")
        summary[src] = {"images": s["n"], "training_images": n_train, "share_of_draws_pct": share,
                        "licenses": dict(s["lic"]), "status": dict(s["status"]), "upstream": up, "new_in_1.1": new,
                        "part": part_of(src, staged)}
        part[part_of(src, staged)].setdefault("training_images", 0)
        part[part_of(src, staged)]["training_images"] += n_train or 0
        part[part_of(src, staged)].setdefault("sources", 0)
        part[part_of(src, staged)]["sources"] += 1
    (out / "SOURCES-1.1.md").write_text("\n".join(lines) + "\n")
    by_family, by_status = collections.Counter(), collections.Counter()
    for (fam, status), n in fam_status.items():
        by_family[fam] += n
        by_status[status] += n
    totals = {"images": len(images), "images_in_tree": in_tree, "on_exclude_list": in_tree - len(images),
              "sources": len(per), "training_images": sum(v[0] for v in shares.values()) or None,
              "by_family": {k: by_family[k] for k in ALL_FAMILIES if by_family[k]},
              "by_family_status": {f"{k[0]} | {k[1]}": v for k, v in sorted(fam_status.items())},
              "by_status": {k: by_status[k] for k in ORDER if by_status[k]},
              "by_part": {k: {**part[k], "status": dict(part[k]["status"])} for k in PARTS},
              "composed_by_weakest_component_status": dict(weakest),
              "atlas_sidecars_checked": {" | ".join(map(str, k)): v for k, v in atlas_lic.items()},
              "checks": dict(check), "composed_licence_differs_examples": examples}
    (out / "sources-1.1.json").write_text(json.dumps({"totals": totals, "sources": summary}, indent=1))
    print(json.dumps(totals, indent=1))


if __name__ == "__main__":
    main()
