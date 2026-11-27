"""Builds the folder that goes on Hugging Face: one sub-folder per version with only what sampling needs
(the EMA 0.9999 UNet, the scheduler, run_config.json and, for the fast version, its text encoder), next to the
model card and the data notices from release/.

    python scripts/package_release.py --full outputs_diffusers/sprite32/exports/step_0500000 \
        --fast outputs_diffusers/distill/guide3/export_small \
        --v11 outputs_diffusers/sprite32_v11/exports/step_0600000 --out ../sprite32-release

Only the versions that are named are packaged. With --v11 alone the folder is the update that adds sprite32 1.1 to
a repository that already holds 1.0 and 1.0 fast: sprite32-1.1/ plus the documents that are new or changed for it.
A version can also be given as a folder this script made earlier (it is copied as it is).

    python scripts/package_release.py --v11 outputs/release/sprite32-1.1 --out ../sprite32-release-1.1
"""
import argparse
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WEIGHTS = "unet_ema0.9999"
# README.md (release/MODEL_CARD.md), NOTICE.md and DATASHEET.md cover every version and go into every folder
SHARED = ["NOTICE.md", "DATASHEET.md"]
DOCS_10 = ["SOURCES.md", "attribution.tsv.gz", "sources.json", "samples.md", "samples.png", "samples_fast.png",
           "matching_sets.png"]
DOCS_11 = ["SOURCES-1.1.md", "attribution-1.1.tsv.gz", "sources-1.1.json", "samples-1.1.md", "samples-1.1.png"]


def package(run_dir, out_dir):
    run_dir = Path(run_dir)
    out_dir.mkdir(parents=True)
    shutil.copytree(run_dir / WEIGHTS, out_dir / WEIGHTS)
    shutil.copytree(run_dir / "scheduler", out_dir / "scheduler")
    cfg = json.loads((run_dir / "run_config.json").read_text())
    before = json.dumps(cfg)
    cfg["text_cache_dir"] = None  # the cache of training captions is not shipped
    cfg["ema_decays"] = [float(WEIGHTS.removeprefix("unet_ema"))]  # the one shipped, so it is the default
    llm = Path(cfg["llm_model"])
    if (llm / "config.json").exists():  # a local text encoder: ship it; hf_common.load_run_meta finds it
        shutil.copytree(llm, out_dir / "text_encoder")
        cfg["llm_model"] = "text_encoder"
    if json.dumps(cfg) == before:  # a folder this script made earlier: its file as it is
        shutil.copy(run_dir / "run_config.json", out_dir / "run_config.json")
    else:
        (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", help="export of sprite32 1.0")
    ap.add_argument("--fast", help="export of sprite32 1.0 fast")
    ap.add_argument("--v11", help="export of sprite32 1.1")
    ap.add_argument("--out", required=True, help="folder to create")
    args = ap.parse_args()
    if not (args.full or args.fast or args.v11):
        ap.error("name at least one of --full, --fast, --v11")
    if bool(args.full) != bool(args.fast):
        ap.error("--full and --fast share their documents: give both or neither")
    out = Path(args.out)
    out.mkdir(parents=True)
    docs = list(SHARED)
    if args.full:
        package(args.full, out / "sprite32-1.0")
        package(args.fast, out / "sprite32-1.0-fast")
        shutil.copy(REPO / "LICENSE", out / "LICENSE")
        docs += DOCS_10
    if args.v11:
        package(args.v11, out / "sprite32-1.1")
        docs += DOCS_11
    shutil.copy(REPO / "release" / "MODEL_CARD.md", out / "README.md")
    for name in docs:
        shutil.copy(REPO / "release" / name, out / name)
    todo = [f"{name}: {n}" for name in ["MODEL_CARD.md"] + docs if name.endswith(".md")
            for n in [(REPO / "release" / name).read_text().count("TODO(")] if n]
    if todo:
        print("TODO markers left in the documents:", ", ".join(todo))
    for f in sorted(p for p in out.rglob("*") if p.is_file()):
        print(f"  {f.stat().st_size:>12,}  {f.relative_to(out)}")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{out}: {size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
