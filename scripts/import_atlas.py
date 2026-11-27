"""Import Angais/pixel-art-atlas-1.4m (Hugging Face) into a sprite32 data folder, for the vAI run (2026-11-21).

    python scripts/import_atlas.py /data/datasets/pixel-art-atlas-1.4m data_vai/pixel_art_atlas
    python scripts/import_atlas.py --retag data_vai/pixel_art_atlas data_v14/pixel_art_atlas   # v1.1 captions

Every training row becomes <out>/<row_id // 10000>/<row_id>.png, 32x32 RGBA (the native 16x16 scaled 2x with
nearest neighbour), and a .png.json sidecar in the format of data_v13. The dataset's validation split is left out.
All its sprites are AI-generated (Krea 2 Turbo with a pixel art LoRA, per its card); its captions are the
generation prompts and are approximate. The card dedicates the collection to CC0 and notes that Krea's licence
terms still apply.

Captions. The vAI import called every sprite plain "pixel art ...". At 36-42% of the draws that made the phrase
mean this set: 40 of 48 "pixel art" samples of the 1M-step vAI model were 16x16 sprites at double size, against 21
of 48 for sprite32 1.0 (2026-11-24). From v1.1 the captions say what the sprites are, "16x16 pixel art", so the
look can be asked for and "pixel art" alone is left to the 32x32 sources. --retag writes a new folder with those
captions from an existing import: the PNGs are hard links (copies across filesystems), only the sidecars are new.
"""
import glob
import io
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

ORIGIN = "https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m"


OLD = ("pixel art {}", "{}, pixel art sprite")           # vAI import (2026-11-21)
NEW = ("16x16 pixel art {}", "{}, 16x16 pixel art sprite")


def sidecar(caption, subject):
    caption = " ".join(caption.split())
    return {
        "source": "pixel_art_atlas", "collection": "pixel_art_atlas",
        "license": "CC0-1.0 (dataset dedication; AI-generated with Krea 2 Turbo, Krea 2 Community License applies)",
        "license_tier": "AI", "origin": ORIGIN, "ai_generated": True,
        "description": NEW[0].format(caption),
        "verbose_description": NEW[1].format(caption),
        "quality": 4, "category": "pixel_art", "subject": subject,
        "caption_source": "atlas", "has_text": False, "fragment": False,
    }


def convert(args):
    import pyarrow.parquet as pq  # the import only; --retag works without it
    path, out = args
    out = Path(out)
    n = 0
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        for r in pf.read_row_group(rg, columns=["image", "caption", "subject", "row_id"]).to_pylist():
            d = out / str(r["row_id"] // 10000)
            d.mkdir(parents=True, exist_ok=True)
            png = d / f"{r['row_id']}.png"
            im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGBA")
            assert im.size == (16, 16), (path, r["row_id"], im.size)
            im.resize((32, 32), Image.NEAREST).save(png, optimize=False)
            with open(f"{png}.json", "w") as f:
                json.dump(sidecar(r["caption"], r["subject"]), f)
            n += 1
    return path, n


def retag_dir(args):
    src, out = (Path(a) for a in args)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for png in sorted(src.glob("*.png")):
        meta = json.load(open(f"{png}.json"))
        pre, post = OLD[0].format(""), OLD[1].format("")
        assert meta["description"].startswith(pre) and meta["verbose_description"].endswith(post), png
        caption = meta["description"][len(pre):]
        assert meta["verbose_description"] == OLD[1].format(caption), png
        meta["description"], meta["verbose_description"] = NEW[0].format(caption), NEW[1].format(caption)
        dst = out / png.name
        if not dst.exists():
            try:
                os.link(png, dst)
            except OSError:  # another filesystem or btrfs subvolume
                shutil.copyfile(png, dst)
        with open(f"{dst}.json", "w") as f:
            json.dump(meta, f)
        n += 1
    return str(src), n


def retag(src, out):
    """A copy of an import made with the OLD captions, with the NEW ones (PNG hard links + new sidecars)."""
    if Path(out).resolve() == Path(src).resolve():  # e.g. through a symlinked data folder: would rewrite src
        sys.exit(f"{out} is {src}: --retag writes a new folder and must not rewrite the import it reads")
    dirs = sorted(d for d in Path(src).iterdir() if d.is_dir())
    assert dirs, f"no folders in {src}"
    total = 0
    with ProcessPoolExecutor(16) as ex:
        for _, n in ex.map(retag_dir, [(d, Path(out) / d.name) for d in dirs]):
            total += n
    print(f"{total} sprites in {out}")


def main():
    if sys.argv[1] == "--retag":
        return retag(sys.argv[2], sys.argv[3])
    src, out = sys.argv[1], sys.argv[2]
    files = sorted(glob.glob(f"{src}/data/train-*.parquet"))
    assert files, f"no train parquet files in {src}/data"
    total = 0
    with ProcessPoolExecutor(16) as ex:
        for path, n in ex.map(convert, [(f, out) for f in files]):
            total += n
            print(f"{Path(path).name}: {n}", flush=True)
    print(f"{total} sprites in {out}")


if __name__ == "__main__":
    main()
