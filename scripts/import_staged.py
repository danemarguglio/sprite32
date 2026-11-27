#!/usr/bin/env python3
"""Turn the captioned, staged sprites (data_incoming/<source>/) into training-ready folders.

Run on ada from ~/sprite32. Writes ONLY under --out (default data_incoming/_final):

  <source>/.../x.png        image: longest side <= 32 -> pixel_fit (largest integer nearest-neighbour upscale,
                            centred on a transparent 32x32 canvas); larger -> the staged file copied unchanged
  <source>/.../x.png.json   sidecar in the data_v14 format (`description` = LONG caption, `verbose_description` = SHORT)
  _index.tsv                dst, src, source, license, quality, category, native_size, flags
  clusters_add.tsv          path (relative to the data dir after the merge), cluster (ids above the maximum of
                            curation/clusters.tsv, or an existing id where a recolour_of_v14 partner has one)
  recolour_v14_links.tsv    kept images flagged recolour_of_v14 and the data_v14 images they link to
  import_report.json        every count printed at the end

Selection: caption row present, keep == true, nsfw == false, brand_logo == false, quality >= 3; then the licence
recorded for the file must not be one the source notes exclude (NC, ND, ...).

Rerunnable: every run rebuilds the whole output from candidates.tsv + the captions file and deletes files in the
output source folders that are no longer selected. Cluster ids and paths do not depend on how many captions exist.

  .venv/bin/python scripts/import_staged.py --captions outputs/caption_run/captions_claude-opus-5-5.jsonl
  ... --verify 300            load written images through hf_data and compare with the captioner's render
  ... --sheets DIR            two contact sheets of random kept images (6x nearest, short caption)
  ... --dry-run               counts only

Licences, repository URLs and commits below are transcribed from each data_incoming/<source>/SOURCE.md
(the script checks that every commit / URL it uses still appears in that file).
"""

import argparse
import collections
import csv
import json
import os
import random
import re
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

INC = Path("data_incoming")
LABEL_MODEL = "claude-cli:claude-opus-5-5"

# staged source -> top-level folder (= source name) in the training tree
FOLDER = {"contentdb/sprites": "luanti_sprites", "contentdb/tiles": "luanti_tiles",
          "mc_mods/TinkersConstruct": "tinkers_construct"}

# licence strings that must never be imported, whatever the source says
EXCLUDED_LICENCE = re.compile(r"(^|[^a-z])(nc|nd)([^a-z]|$)|non-?commercial|no-?deriv|all rights reserved|proprietary|"
                              r"other \(|closed|unknown|custom", re.I)

TIER_A = {"CC0-1.0", "LicenseRef-PublicDomain", "MIT", "Apache-2.0", "BSD-3-Clause", "BSD-2-Clause", "0BSD", "ISC",
          "Zlib", "Unlicense", "WTFPL", "LicenseRef-AdamBolt-free-use"}


def tier(lic):
    """A = public domain / permissive, B = attribution only, C = share-alike / copyleft (as in data_v14)."""
    out = "A"
    for part in re.split(r"\s+(?:AND|OR)\s+", lic):
        t = "A" if part in TIER_A else "B" if re.fullmatch(r"CC-BY-\d\.\d", part) else "C"
        out = max(out, t)
    return out


def tsv(path):
    csv.field_size_limit(10 ** 8)
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        return list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))


def source_md(source, *needles):
    """SOURCE.md path of a staged source, after checking the transcribed facts are still in it."""
    p = INC / source / "SOURCE.md"
    text = p.read_text(encoding="utf-8", errors="replace")
    for n in needles:
        if n not in text:
            raise SystemExit(f"{p}: expected to find {n!r}; the staged source changed, update import_staged.py")
    return str(p)


class Drop(Exception):
    """Raised by a resolver when a file's recorded licence is excluded or unusable; .args[0] is the reason."""


# ---------------------------------------------------------------------------------------------------------------
# Per-source resolvers. Each returns a function rel -> dict(license, attribution, origin, license_evidence,
# [license_basis]) where rel is the staged path relative to data_incoming/<source>/.
# license_basis: "per-file" when the licence comes from a per-file / per-package record, else "source".
# ---------------------------------------------------------------------------------------------------------------

def ss13(source, repo, commit, attribution, evidence):
    md = source_md(source, repo, commit, "CC BY-SA 3.0")
    names = {r["file"]: r for r in tsv(INC / source / "names.tsv")}

    def f(rel):
        r = names[rel.removeprefix("sprites/")]
        return dict(license="CC-BY-SA-3.0", attribution=attribution,
                    origin=f"{repo}/blob/{commit}/{r['source_path']} : {r['state']}",
                    license_evidence=f"{md} ({evidence})", license_basis="source")
    return f


def ss14():
    repo, commit = "https://github.com/space-wizards/space-station-14", "c0933c8b66f0bec201cd37c6c15ea339e711059c"
    md = source_md("ss14", repo, commit, "NC excluded")
    names = {r["file"]: r for r in tsv(INC / "ss14/names.tsv")}
    cache = {}

    def f(rel):
        r = names[rel.removeprefix("sprites/")]
        rsi = r["source_path"]
        if rsi not in cache:
            mp = INC / "ss14/raw/Resources/Textures" / rsi / "meta.json"
            try:
                cache[rsi] = json.loads(mp.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                cache[rsi] = None
        meta = cache[rsi]
        if not meta or not str(meta.get("license") or "").strip():
            raise Drop("licence_missing")
        lic = str(meta["license"]).strip()
        cop = " ".join(str(meta.get("copyright") or "").split())
        if EXCLUDED_LICENCE.search(lic):
            raise Drop(f"licence_excluded:{lic}")
        if re.search(r"goon", cop, re.I):  # the collection step excluded RSIs whose copyright mentions goon
            raise Drop("licence_excluded:goon_in_copyright")
        return dict(license=lic, attribution=cop[:1500] or "Space Station 14 contributors (no copyright text in meta.json)",
                    origin=f"{repo}/blob/{commit}/Resources/Textures/{rsi}/{r['state']}.png",
                    license_evidence=f"{md}; Resources/Textures/{rsi}/meta.json (license, copyright)",
                    license_basis="per-file", _no_attr=not cop)
    return f


def contentdb():
    md = source_md("contentdb", "https://content.luanti.org", "media_license")
    images = {r["file"]: r for r in tsv(INC / "contentdb/images.tsv")}
    safe = lambda s: re.sub(r"[^A-Za-z0-9._-]", "_", s)
    pkgs = {}
    for r in tsv(INC / "contentdb/packages.tsv"):
        pkgs[f"{r['author']}__{r['name']}"] = r
        pkgs.setdefault(safe(f"{r['author']}__{r['name']}"), r)
    spdx = {"The Unlicense": "Unlicense"}

    def f(rel):
        im = images[rel]
        lic = im["media_license"].strip()
        if not lic:
            raise Drop("licence_missing")
        if EXCLUDED_LICENCE.search(lic):
            raise Drop(f"licence_excluded:{lic}")
        p = pkgs.get(im["package"])
        if p is None:
            raise Drop("package_record_missing")
        return dict(license=spdx.get(lic, lic),
                    attribution=f"{p['author']}; further credits may be listed in the package's licence/readme file",
                    origin=f"https://content.luanti.org/packages/{p['author']}/{p['name']}/ (release {p['release_id']}) : {im['zip_path']}",
                    license_evidence=f"{md}; data_incoming/contentdb/packages.tsv (ContentDB API media_license={lic}, "
                                     f"package-level; per-file exceptions inside the package were not checked)",
                    license_basis="per-file")
    return f


def names_source(source, prefix=""):
    """names.tsv rows keyed by the staged path relative to the source folder."""
    return {prefix + r["file"]: r for r in tsv(INC / source / "names.tsv")}


def cdda_extra():
    repo, commit = "https://github.com/I-am-Erk/CDDA-Tilesets", "240209968eaca89765ff83b307f95999d2ff993d"
    md = source_md("cdda_extra", repo, commit, "CC-BY-SA 3.0")
    names = names_source("cdda_extra", "sprites/")
    credits = {}

    def f(rel):
        r = names[rel]
        folder = os.path.dirname(r["origin"])
        if folder not in credits:
            try:
                credits[folder] = " ".join((INC / "cdda_extra/_repo" / folder / "credits.txt").read_text(errors="replace").split())
            except OSError:
                credits[folder] = ""
        attr = f"Cataclysm: Dark Days Ahead / {rel.split('/')[1]} tileset contributors"
        if credits[folder]:
            attr += f"; folder credits.txt: {credits[folder]}"
        return dict(license="CC-BY-SA-3.0", attribution=attr, origin=f"{repo}/blob/{commit}/{r['origin']}",
                    license_evidence=f"{md} (LICENSE.txt, readme.md, gfx/*/tileset.txt)", license_basis="source")
    return f


def angband():
    repo, commit = "https://github.com/angband/angband", "c14fa18b0c94c29904ce834f243a5d2af1152935"
    md = source_md("angband", repo, commit, "Creative Commons Attribution 3.0", "Adam Bolt")
    names = names_source("angband", "sprites/")

    def f(rel):
        r = names[rel]
        m = re.match(r"(lib/tiles/\S+\.png) (row \d+ col \d+)", r["origin"])
        origin = f"{repo}/blob/{commit}/{m.group(1)} {m.group(2)}" if m else f"{repo}/tree/{commit} {r['origin']}"
        if rel.startswith("sprites/gervais/"):
            return dict(license="CC-BY-3.0", origin=origin, license_basis="per-file",
                        attribution="David Gervais (32x32 tileset; the sheet also holds tiles by Rob Fiala, Jeff Greene, "
                                    "Thapper and others per graf-dvg.prf, not separable)",
                        license_evidence=f"{md} (docs/copying.rst line 26)")
        if rel.startswith("sprites/adam-bolt/"):
            return dict(license="LicenseRef-AdamBolt-free-use", origin=origin, license_basis="per-file",
                        attribution="Adam Bolt (16x16 tileset)",
                        license_evidence=f"{md} (docs/copying.rst line 24: 'may be redistributed and used for any purpose, "
                                         f"with or without modification')")
        raise Drop("licence_missing")
    return f


def solarus():
    repos = {"solarus-free-resource-pack": ("https://gitlab.com/solarus-games/solarus-free-resource-pack",
                                            "b39fe7a793deb0e202f2de5fa61806c0a45ea532"),
             "voadi": ("https://gitlab.com/voadi/voadi", "197105cb25eb0de1b7e6d4acc25303ece1be479f")}
    md = source_md("solarus_quests", *[x for v in repos.values() for x in v])
    names = names_source("solarus_quests", "sprites/")
    one = {"cc by-sa 4.0": "CC-BY-SA-4.0", "cc-by-sa-4.0": "CC-BY-SA-4.0", "cc-by-sa 4.0": "CC-BY-SA-4.0",
           "cc by 4.0": "CC-BY-4.0", "cc-by-4.0": "CC-BY-4.0", "cc by 3.0": "CC-BY-3.0", "cc-by-3.0": "CC-BY-3.0",
           "cc-0": "CC0-1.0", "cc0": "CC0-1.0", "cc0-1.0": "CC0-1.0", "public domain": "LicenseRef-PublicDomain"}

    def f(rel):
        r = names[rel]
        m = re.match(r"(\S+) (.+?) (@.*?) \| author: (.*?) \| licence: (.*)$", r["origin"])
        if not m or m.group(1) not in repos:
            raise Drop("licence_missing")
        repo, commit = repos[m.group(1)]
        parts = [p.strip().lower() for p in m.group(5).split(",")]
        if any(EXCLUDED_LICENCE.search(p) for p in parts):
            raise Drop(f"licence_excluded:{m.group(5)}")
        if not all(p in one for p in parts):
            raise Drop(f"licence_unrecognised:{m.group(5)}")
        return dict(license=" AND ".join(dict.fromkeys(one[p] for p in parts)), attribution=m.group(4).strip(),
                    origin=f"{repo}/-/blob/{commit}/{m.group(2)} {m.group(3)}",
                    license_evidence=f"{md}; data/project_db.dat of {m.group(1)} (author, license per file: '{m.group(5)}')",
                    license_basis="per-file", _no_attr=not m.group(4).strip())
    return f


def open_icon_library():
    url = "https://downloads.sourceforge.net/project/openiconlibrary/0.11/open_icon_library-standard-0.11.tar.bz2"
    md = source_md("open_icon_library", url, "File List")
    names = names_source("open_icon_library", "sprites/")
    lic_map = {"LGPL-2.1": "LGPL-2.1-only", "LGPL 2.1": "LGPL-2.1-only", "GPLv2": "GPL-2.0-only", "GPLv3": "GPL-3.0-only",
               "CC-BY 3.0": "CC-BY-3.0", "CC-BY-SA-3.0": "CC-BY-SA-3.0", "CC-BY-SA 3.0": "CC-BY-SA-3.0",
               "PD": "LicenseRef-PublicDomain", "GPL": "GPL (version not stated)"}
    # attributions of the sets already in data_v14 (oil_* sidecars); the others have no author in the library's record
    who = {"crystal": "Everaldo Coelho and Crystal Project collaborators", "crystal_clear": "Everaldo Coelho (Crystal Clear)",
           "nuvola": "David Vignoni (Icon King)", "intrigue": "Timothy Edmund Crosley (SimpleInnovation.net)",
           "tango-harm": "harm (gnome-look.org 'Tango mine', content 76316; author name as recorded by Open Icon Library)",
           "echo": "Fedora Echo icon theme artists", "nuovext2": "Alexandre Moore (saki)",
           "wpclipart": "WPClipart (Paul Sherman)", "homemade": "Open Icon Library project"}

    def f(rel):
        r = names[rel]
        m = re.match(r"\S+ (.+?) \| source: (.*?) \| licence: (.*)$", r["origin"])
        if not m:
            raise Drop("licence_missing")
        lics, sets = [], []
        for part in m.group(3).split(";"):
            s, _, l = part.strip().partition(":")
            l = l.strip()
            if EXCLUDED_LICENCE.search(l):
                raise Drop(f"licence_excluded:{l}")
            if l not in lic_map:
                raise Drop(f"licence_unrecognised:{l}")
            lics.append(lic_map[l])
            sets.append(s.strip())
        attr = "; ".join(who.get(s, f"{s} icon set (author not recorded by Open Icon Library)") for s in sets)
        if len(sets) > 1:
            attr = "one of several sets sharing this file name: " + attr
        return dict(license=" AND ".join(dict.fromkeys(lics)), attribution=attr,
                    origin=f"{url}#open_icon_library-standard/{m.group(1)} (source set: {m.group(2)})",
                    license_evidence=f"{md}; LICENSES_full_documentation_std.txt File List ('{m.group(3)}', joined by file name)",
                    license_basis="per-file", _no_attr=any(s not in who for s in sets))
    return f


def wyrmsun():
    repo, commit = "https://github.com/Andrettin/Wyrmsun", "f0330d2a747f6746ea8c067e65cf6c944a4653f3"
    md = source_md("wyrmsun", repo, commit, "graphics/credits.txt")
    names = names_source("wyrmsun")
    ok = {"CC0": "CC0-1.0", "CC-BY-SA-3.0": "CC-BY-SA-3.0", "CC-BY-SA 3.0": "CC-BY-SA-3.0", "CC-BY-4.0": "CC-BY-4.0",
          "CC-BY 4.0": "CC-BY-4.0"}

    def f(rel):
        r = names[rel]
        lic = r["licence"].strip()
        if lic not in ok:  # SOURCE.md: 'GPL 2.0' and 'GPL 2.0 and the CC-BY-SA 3.0' lines were excluded for this source
            raise Drop(f"licence_excluded:{lic}" if lic else "licence_missing")
        who = re.sub(r"^by\s+", "", r["credit"].strip())
        return dict(license=ok[lic], attribution=who or "Wyrmsun contributors (no credit recorded)",
                    origin=f"{repo}/blob/{commit}/{r['origin']}",
                    license_evidence=f"{md}; graphics/credits.txt line for this file ('{r['credit']}', '{lic}')",
                    license_basis="per-file", _no_attr=not who)
    return f


def lazarus():
    repo, commit = "https://gitlab.com/freepascal.org/lazarus/lazarus", "13a425c09df2b9d6803ad2c66a997e8b6e6005dd"
    md = source_md("lazarus_icons", repo, commit, "Roland Hahn")
    names = names_source("lazarus_icons")

    def f(rel):
        r = names[rel]
        lic = r["licence"]
        if not lic.startswith("CC0") or "Roland Hahn" not in lic:
            raise Drop(f"licence_excluded:{lic}" if lic else "licence_missing")
        return dict(license="CC0-1.0", attribution="Roland Hahn (https://www.rhsoft.de/)",
                    origin=f"{repo}/-/blob/{commit}/{r['origin']}",
                    license_evidence=f"{md}; names.tsv licence column ('{lic}')", license_basis="per-file")
    return f


def nethack_variants():
    repos = {"xnethack": ("https://github.com/copperwater/xNetHack", "6eef39403f16f65e13f5d57242ee8d036307687a", "xNetHack"),
             "slashem_extended": ("https://github.com/SLASHEM-Extended/SLASHEM-Extended",
                                  "d6db24039bf358179ded0a9cd3e766e4778e139d", "SLASH'EM Extended"),
             "evilhack": ("https://github.com/k21971/EvilHack", "c444f6a3ab1e9f16d0676961dba86f628e91c6ba", "EvilHack"),
             "dnao": ("https://github.com/Chris-plus-alphanumericgibberish/dNAO",
                      "d512426550448e944f381469e498423b656f2e74", "dNAO")}
    md = source_md("nethack_variants", "NETHACK GENERAL PUBLIC LICENSE", *[x for v in repos.values() for x in v[:2]])
    names = names_source("nethack_variants")

    def f(rel):
        r = names[rel]
        m = re.match(r"(\w+):(\S+?)#(.*)$", r["origin"])
        if not m or m.group(1) not in repos:
            raise Drop("licence_missing")
        repo, commit, title = repos[m.group(1)]
        base = os.path.basename(m.group(2))
        if re.search(r"32al[g2]\.txt$", base):
            who = "Kelly Youngblood, Paul Pliska, John Harris (AllegroHack tiles, per win/share/tile.doc)"
        elif base == "mon32aw.txt":
            who = "Andrew Walker (per win/share/tile.doc)"
        elif re.search(r"(32se|3dse|32fl)\.txt$", base):
            who = "SLASH'EM tile artists (Slash'EM specific high resolution tiles, per win/share/tile.doc)"
        else:
            who = "NetHack DevTeam and contributors; original tiles by Warwick Allison"
        return dict(license="NGPL", attribution=f"{title} contributors; {who}",
                    origin=f"{repo}/blob/{commit}/{m.group(2)}#{m.group(3)}",
                    license_evidence=f"{md} (dat/license: NetHack General Public License, whole tree)", license_basis="source")
    return f


def pixel_dungeon_forks():
    repos = {"watabou": ("https://github.com/watabou/pixel-dungeon", "ca458a28f053612973d5d6059dae5f6f2ca4fcb7",
                         "Oleg Dolya / Watabou (Pixel Dungeon)"),
             "yapd": ("https://github.com/ConsideredHamster/YetAnotherPixelDungeon", "8cfaed92ec3133513acf03b1cb5a13017c3c52c5",
                      "ConsideredHamster (Yet Another Pixel Dungeon); Oleg Dolya / Watabou (Pixel Dungeon)"),
             "summoning": ("https://github.com/TrashboxBobylev/Summoning-Pixel-Dungeon", "5ac5fcdf40afe4477db1e48a916a54b278e25ced",
                           "TrashboxBobylev (Summoning Pixel Dungeon); Evan Debenham (Shattered Pixel Dungeon); "
                           "Oleg Dolya / Watabou (Pixel Dungeon)"),
             "toocruel": ("https://github.com/juh9870/TooCruelPixelDungeon", "c29bd78bc768b932a84a48973db9a8acaaccb091",
                          "juh9870 (Too Cruel Pixel Dungeon); Evan Debenham (Shattered Pixel Dungeon); "
                          "Oleg Dolya / Watabou (Pixel Dungeon)")}
    md = source_md("pixel_dungeon_forks", "GNU GENERAL PUBLIC LICENSE", *[x for v in repos.values() for x in v[:2]])
    names = names_source("pixel_dungeon_forks", "sprites/")

    def f(rel):
        r = names[rel]
        m = re.match(r"_repo_(\w+?)/(\S+)(.*)$", r["origin"])
        if not m or m.group(1) not in repos:  # 'remixed' is held (not imported)
            raise Drop("licence_missing")
        repo, commit, who = repos[m.group(1)]
        return dict(license="GPL-3.0-or-later", attribution=who, origin=f"{repo}/blob/{commit}/{m.group(2)}{m.group(3)}",
                    license_evidence=f"{md} (LICENSE.txt GPL-3 in each fork; source headers: 'either version 3 of the "
                                     f"License, or (at your option) any later version')", license_basis="source")
    return f


def easyrpg_rtp():
    repo, commit = "https://github.com/EasyRPG/RTP", "993d88cbc78c658d348bbfa74a3b424d393d27e5"
    md = source_md("easyrpg_rtp", repo, commit, "Creative Commons Attribution 4.0")
    names = names_source("easyrpg_rtp", "sprites/")
    authors, section = {}, None
    for line in (INC / "easyrpg_rtp/_repo/AUTHORS.md").read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"\*\*.*?`(\w+)`\*\*", line)
        if m:
            section = m.group(1)
            continue
        m = re.search(r"`([^`]+\.png)`\s*\|\s*[^|]*\|\s*(.*?)\s*\|[^|]*$", line)
        if m and section == "CharSet":
            who = re.sub(r"\s*<\s*/?\s*br\s*/?\s*>\s*", "; ", m.group(2))
            authors[m.group(1)] = re.sub(r"\s+", " ", re.sub(r"[├└]\s*", "", who)).strip(" ;")

    def f(rel):
        r = names[rel]
        m = re.match(r"(CharSet/(\S+\.png)) (.*)$", r["origin"])
        who = authors.get(m.group(2)) if m else None
        return dict(license="CC-BY-4.0",
                    attribution=(f"EasyRPG RTP, {m.group(2)}: {who} (numbers = character positions in the sheet; per AUTHORS.md)"
                                 if who else "EasyRPG RTP contributors (see AUTHORS.md)"),
                    origin=f"{repo}/blob/{commit}/{r['origin']}",
                    license_evidence=f"{md} (README.md: all RTP materials CC BY 4.0; AUTHORS.md per-sheet authors, "
                                     f"some parts tagged CC0)", license_basis="source", _no_attr=not who)
    return f


def simple(source, lic, attribution, origin, needles, evidence, prefix="sprites/", names_file="names.tsv", key="origin"):
    """Sources with one licence for every file. origin: function(row) -> str."""
    md = source_md(source, *needles)
    names = {prefix + r["file"]: r for r in tsv(INC / source / names_file)}

    def f(rel):
        return dict(license=lic, attribution=attribution, origin=origin(names[rel]),
                    license_evidence=f"{md} ({evidence})", license_basis="source")
    return f


def resolvers():
    gh = lambda repo, commit: (lambda r: f"{repo}/blob/{commit}/{r['origin']}")
    R = {}
    R["aurora"] = ss13("aurora", "https://github.com/Aurorastation/Aurora.3", "cb39e6c0eadce3131d4fadbc7c248c9746fddcf4",
                       "Aurora.3 (Aurorastation) contributors", "README.md: all assets CC BY-SA 3.0 unless otherwise indicated")
    R["baystation12"] = ss13("baystation12", "https://github.com/Baystation12/Baystation12", "8acfaffd7a2958fced6b99436b874fc6f478b82b",
                             "Baystation 12 contributors", "README.md: non-code sources CC-3-BY-SA unless otherwise indicated")
    R["polaris"] = ss13("polaris", "https://github.com/PolarisSS13/Polaris", "6cd19fe0dec6b5f18b6b18c3eb36af7bf3359f25",
                        "Polaris (PolarisSS13) contributors",
                        "README.md: all assets CC BY-SA 3.0 unless otherwise indicated; ATTRIBUTIONS.md NC files not collected")
    R["burgerstation"] = ss13("burgerstation", "https://github.com/BurgerLUA/burgerstation", "109a1240bd19e97fb99c37e59cdadb4d7b5d9b28",
                              "Burgerstation contributors; CREDITS.txt: sprites taken from AuroraStation, Baystation, "
                              "/tg/station, Citadel Station, Yogstation",
                              "README.md: assets other than code CC BY-SA 3.0 unless otherwise noted")
    R["nebula"] = ss13("nebula", "https://github.com/NebulaSS13/Nebula", "6e7169fa8549bb3878f4c7f439d991689c7e185a",
                       "Nebula (NebulaSS13) contributors; forked from Baystation 12",
                       "README.md: all assets CC BY-SA 3.0 unless otherwise indicated")
    R["ss14"] = ss14()
    cdb = contentdb()  # images.tsv paths are relative to data_incoming/contentdb
    R["contentdb/sprites"], R["contentdb/tiles"] = (lambda rel: cdb("sprites/" + rel)), (lambda rel: cdb("tiles/" + rel))
    R["cdda_extra"] = cdda_extra()
    R["angband"] = angband()
    R["solarus_quests"] = solarus()
    R["open_icon_library"] = open_icon_library()
    R["wyrmsun"] = wyrmsun()
    R["lazarus_icons"] = lazarus()
    R["nethack_variants"] = nethack_variants()
    R["pixel_dungeon_forks"] = pixel_dungeon_forks()
    R["easyrpg_rtp"] = easyrpg_rtp()

    u = "https://unifoundry.com/pub/unifont/unifont-18.0.01/unifont-18.0.01.tar.gz"
    R["unifont_pictographs"] = simple(
        "unifont_pictographs", "GPL-2.0-or-later WITH Font-exception-2.0 OR OFL-1.1", "GNU Unifont 18.0.01 contributors (Unifoundry)",
        lambda r: f"{u}#{r['origin']}", [u, "SIL Open Font License"], "COPYING lines 27-37: dual GPL-2.0+ with font embedding exception / OFL-1.1",
        prefix="")
    c = "6f0c51b26cc013cb6c935046d7d1e6a20bea4179"
    R["enigma"] = simple("enigma", "GPL-2.0-or-later", "Enigma project contributors (graphics credits: doc/manual/enigma.texi)",
                         gh("https://github.com/Enigma-Game/Enigma", c), ["https://github.com/Enigma-Game/Enigma", c, "any later version"],
                         "README lines 89-92: GPL v2 or later, project-wide; no separate graphics licence", prefix="")
    c = "746c3457abb588f71402f79c4d0003d258d2831a"
    R["josm_presets"] = simple(
        "josm_presets", "GPL-2.0-or-later",
        "JOSM contributors (preset icons from various PD/CC0/GPL sources; per-icon source only in SVN commit messages)",
        lambda r, c=c: "https://github.com/JOSM/josm/blob/" + c + "/" + r["origin"].removeprefix("josm "),
        ["https://github.com/JOSM/josm", c, "General Public License v2 or later"], "LICENSE: GPL v2 or later for JOSM and all integral parts; CONTRIBUTION icons section")
    c = "b63ec1faa7ed7589c5d3f2dc19c154ab6e13f800"
    R["nethack"] = simple("nethack", "NGPL", "NetHack DevTeam; original tiles by Warwick Allison (win/share/tile.doc)",
                          gh("https://github.com/NetHack/NetHack", c), ["https://github.com/NetHack/NetHack", c, "NETHACK GENERAL PUBLIC LICENSE"],
                          "dat/license: NetHack General Public License")
    c = "6c99b292e0c3cbb5ab9c76e2c2f83a3ce73b295c"
    R["veloren_icons"] = simple("veloren_icons", "GPL-3.0-only", "Veloren contributors",
                                lambda r, c=c: f"https://gitlab.com/veloren/veloren/-/blob/{c}/{r['origin']}",
                                ["https://gitlab.com/veloren/veloren", c, "Version 3, 29 June 2007"],
                                "LICENSE: GPL version 3, whole repository; no asset-specific notice looked for")
    c = "a75b98d9228ba337dab2fc71e18542cdbf11668d"
    R["ryzom_icons"] = simple(
        "ryzom_icons", "CC-BY-SA-3.0 AND LicenseRef-FAL-1.3",
        "Winch Gate Property Limited (2001-2016), with restoration contributions from Cédric OCHS; restorations (C) 2011-2021 Jan BOON",
        gh("https://github.com/ryzom/ryzomcore_graphics", c), ["https://github.com/ryzom/ryzomcore_graphics", c, "both CC-BY-SA 3.0 and FAL 1.3"],
        "README.md line 5: licensed under both CC-BY-SA 3.0 and FAL 1.3", prefix="")
    c = "b9b4f66fa8790ab5ce1feb1106d06ad7ffa3893f"
    R["rltiles_nh"] = simple("rltiles_nh", "LicenseRef-PublicDomain",
                             "RLTiles, the public domain roguelike tileset (http://rltiles.sf.net)",
                             gh("https://github.com/statico/rltiles", c), ["https://github.com/statico/rltiles", c, "public domain"],
                             "README.md License section and rltiles.sourceforge.net notice: public domain")
    u2 = "https://downloads.sourceforge.net/project/pidgin/Pidgin/2.14.13/pidgin-2.14.13.tar.bz2"
    R["pidgin_pixmaps"] = simple("pidgin_pixmaps", "GPL-2.0-or-later", "Pidgin developers; icons by Hylke Bons (per AUTHORS)",
                                 lambda r: f"{u2}#" + r["origin"].replace(" ", "/", 1).replace("/./", "/"),
                                 [u2, "GPL-2.0-or-later", "Hylke Bons"], "COPYING: GPL v2, package licence; no separate artwork licence")
    c = "612c07a8b3a037ec0b1c7d540a960594726d4526"
    R["ivan"] = simple("ivan", "GPL-2.0-or-later", "Timo Kiviluoto and Iter Vehemens ad Necem contributors",
                       gh("https://github.com/Attnam/ivan", c), ["https://github.com/Attnam/ivan", c, "any later version"],
                       "LICENSING: GPL version 2 or later")
    c = "af32d247cac3495ca430d0effbb88dd5f3250b2c"
    R["browserquest"] = simple("browserquest", "CC-BY-SA-3.0", "Little Workshop (BrowserQuest, Mozilla)",
                               gh("https://github.com/mozilla/BrowserQuest", c), ["https://github.com/mozilla/BrowserQuest", c, "CC-BY-SA 3.0"],
                               "LICENSE / README.md: content CC-BY-SA 3.0")
    c = "a6579594bb7cf10351b351689f870b818c42d70d"
    R["mc_mods/TinkersConstruct"] = simple(
        "mc_mods/TinkersConstruct", "MIT",
        "SlimeKnights (Tinkers' Construct); individual graphics credits in assets/tconstruct/Credits.txt",
        lambda r, c=c: f"https://github.com/SlimeKnights/TinkersConstruct/blob/{c}/{r['repo_path']}",
        ["https://github.com/SlimeKnights/TinkersConstruct", c, "MIT"], "README.md Licenses: code, textures and binaries MIT",
        names_file="images.tsv")
    return R


# ---------------------------------------------------------------------------------------------------------------

def read_captions(path):
    """Last complete row per id. The file may still be growing: an unparsable (half-written) line is skipped."""
    rows, bad, n = {}, 0, 0
    need = ("id", "keep", "nsfw", "brand_logo", "quality", "caption_short", "caption_long")
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                r = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if not isinstance(r, dict) or any(k not in r for k in need):
                bad += 1
                continue
            rows[r["id"]] = r
    return rows, n, bad


def dst_rel(source, staged):
    """<folder>/<staged path under the source folder, without the 'sprites' components>."""
    rel = Path(staged).relative_to(INC / source)
    parts = [p for p in rel.parts if p != "sprites"]
    return "/".join([FOLDER.get(source, source), *parts])


def write_one(task):
    src, dst, meta = task
    from PIL import Image
    from finalize_staging import pixel_fit
    try:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(src) as im:
            im.load()
            size = im.size
            if max(size) <= 32:
                pixel_fit(im).save(dst + ".tmp", format="PNG")
                os.replace(dst + ".tmp", dst)
            else:
                im.convert("RGBA")  # must decode the way the loader will
                shutil.copyfile(src, dst + ".tmp")
                os.replace(dst + ".tmp", dst)
        with open(dst + ".json.tmp", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False)
        os.replace(dst + ".json.tmp", dst + ".json")
        return dst, size, None
    except Exception as e:  # unreadable staged file: reported, not written
        for p in (dst + ".tmp", dst + ".json.tmp"):
            if os.path.exists(p):
                os.remove(p)
        return dst, None, f"{type(e).__name__}: {e}"


SIZE_PHRASE = re.compile(r"\b\d{1,3}\s?[x×]\s?\d{1,3}\b|\b\d{1,3}\s?-?\s?(?:px|pixels?)\b", re.I)
SMALL_WORD = re.compile(r"\b(tiny|small|low[- ]res(olution)?|miniature|mini)\b", re.I)


def table(title, header, rows):
    print(f"\n{title}")
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)] if rows else [len(h) for h in header]
    for r in [header, *rows]:
        print("  " + "  ".join(str(x).ljust(n) if i == 0 else str(x).rjust(n) for i, (x, n) in enumerate(zip(r, w))))


def cluster_rows(kept, existing_clusters, work):
    """clusters_add rows [(dst, id)], recolour link rows, and a stats dict."""
    stats = {}
    max_id = max(existing_clusters.values()) if existing_clusters else 0
    base = max_id + 1
    stats["existing_max_id"] = max_id
    groups = collections.defaultdict(list)
    for k in kept:
        groups[k["cluster"]].append(k)
    # recolour_of_v14: staged index -> data_v14 partners (same test as _tools_curate/decide.py)
    links, link_rows = collections.defaultdict(list), []
    flagged = [k for k in kept if "recolour_of_v14" in k["flags"]]
    stats["kept_flagged_recolour_of_v14"] = len(flagged)
    need = [work / "pairs_train_recol.npz", work / "table.tsv", work / "train_paths.json"]
    if flagged and all(p.exists() for p in need):
        import numpy as np
        q = np.load(need[0])
        ok = (q["nmin"] < 920) & (q["ham"] <= 0.10 * q["nmin"] + 1) & (q["corr"] >= 0.94)
        with open(need[1], encoding="utf-8", errors="replace") as fh:
            next(fh)
            staged_paths = [line.split("\t", 1)[0] for line in fh]
        train_paths = json.load(open(need[2]))["paths"]
        want = {k["src"]: k for k in flagged}
        for i, j, c, h in zip(q["i"][ok].tolist(), q["j"][ok].tolist(), q["corr"][ok].tolist(), q["ham"][ok].tolist()):
            k = want.get(staged_paths[i])
            if k is not None:
                tp = train_paths[j]
                links[k["dst"]].append((c, tp, existing_clusters.get(tp)))
                link_rows.append((k["dst"], tp, f"{c:.4f}", h, existing_clusters.get(tp, "")))
        n_match = sum(1 for k in flagged if len(links[k["dst"]]) == int(re.search(r"recolour_of_v14=(\d+)", k["flags"]).group(1)))
        stats["flagged_with_links_found"] = sum(1 for k in flagged if links[k["dst"]])
        stats["flagged_link_count_equals_flag"] = n_match
        stats["flagged_with_partner_in_clusters_tsv"] = sum(1 for k in flagged if any(c is not None for _, _, c in links[k["dst"]]))
        stats["distinct_v14_partners"] = len({t for v in links.values() for _, t, _ in v})
        stats["distinct_v14_partners_in_clusters_tsv"] = len({t for v in links.values() for _, t, c in v if c is not None})
    elif flagged:
        stats["recolour_join"] = "skipped: _curate/_work pair files not found"
    rows, n_new, n_joined = [], 0, 0
    for cid, members in sorted(groups.items()):
        existing = [(c, e) for m in members for c, _, e in links.get(m["dst"], ()) if e is not None]
        if existing:
            use = max(existing)[1]  # the partner with the highest correlation decides
            n_joined += 1
        elif len(members) >= 2:
            use = base + int(cid.lstrip("c"))
            n_new += 1
        else:
            continue
        rows += [(m["dst"], use) for m in members]
    stats.update(new_clusters=n_new, clusters_joined_to_existing_id=n_joined, rows=len(rows),
                 new_id_range=[min((i for _, i in rows if i >= base), default=None), max((i for _, i in rows), default=None)])
    return sorted(rows), sorted(link_rows), stats


def render_view(path, staged=False):
    """uint8 premultiplied RGBA 32x32: exactly outputs/caption_run/render.py (staged=True) or the loader's view."""
    import numpy as np
    from PIL import Image
    from torchvision import transforms
    from finalize_staging import pixel_fit
    from hf_data import premultiply_alpha
    tf = transforms.Compose([transforms.Resize(32, interpolation=transforms.InterpolationMode.LANCZOS), transforms.CenterCrop(32)])
    im = Image.open(path)
    return np.asarray(tf(premultiply_alpha(pixel_fit(im) if staged else im)), dtype=np.uint8)


def verify(out, index_rows, n, seed):
    import numpy as np
    import torch
    from hf_data import ImageDataset, scan_image_paths
    found = {p.relative_to(out.resolve()).as_posix() for p in scan_image_paths(str(out))}
    listed = {r[0] for r in index_rows}
    print(f"\nverify: loader scan finds {len(found):,} images under {out}; index lists {len(listed):,}; "
          f"only in scan {len(found - listed)}, only in index {len(listed - found)}")
    missing_side = sum(1 for d in listed if not (out / (d + ".json")).exists())
    print(f"verify: images without sidecar: {missing_side}")
    rng = random.Random(seed)
    sample = rng.sample(index_rows, min(n, len(index_rows)))
    ds = ImageDataset(str(out), image_size=32, include_captions=True, image_paths=[out.resolve() / r[0] for r in sample])
    worst, bad_shape, no_cap, by_size = 0.0, 0, 0, collections.Counter()
    for i, r in enumerate(sample):
        for key in ("description", "verbose_description"):
            ds.caption_keys = [key]
            x, cap = ds[i]
            if not cap:
                no_cap += 1
        if tuple(x.shape) != (4, 32, 32) or x.dtype != torch.float32:
            bad_shape += 1
            continue
        ref = torch.from_numpy(render_view(r[1], staged=True).astype(np.float32) / 255).permute(2, 0, 1)
        d = float((((x * 0.5 + 0.5) - ref).abs().max()) * 255)
        worst = max(worst, d)
        by_size["<=32" if max(map(int, r[6].split("x"))) <= 32 else ">32"] += 1
    print(f"verify: {len(sample)} random images through hf_data.ImageDataset: wrong shape/dtype {bad_shape}, "
          f"empty caption (either key) {no_cap}, max |loader - captioner render| = {worst:.4f} on the 0-255 scale "
          f"({dict(by_size)})")
    return dict(scan=len(found), index=len(listed), sample=len(sample), bad_shape=bad_shape, empty_caption=no_cap,
                max_diff_255=worst, missing_sidecar=missing_side)


def sheets(out, index_rows, sheet_dir, seed, n_sheets=2, cols=8, rows=6):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    sheet_dir.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 11)
    except OSError:
        font = ImageFont.load_default()
    rng = random.Random(seed)
    sample = rng.sample(index_rows, min(n_sheets * cols * rows, len(index_rows)))
    cw, ch, s = 204, 264, 192
    paths = []
    for k in range(n_sheets):
        part = sample[k * cols * rows:(k + 1) * cols * rows]
        sheet = Image.new("RGB", (cols * cw, rows * ch), (40, 40, 44))
        dr = ImageDraw.Draw(sheet)
        for i, r in enumerate(part):
            x0, y0 = (i % cols) * cw + 6, (i // cols) * ch + 6
            a = render_view(out / r[0]).astype(np.float32) / 255
            yy, xx = np.mgrid[0:32, 0:32]
            bg = np.where(((yy // 4 + xx // 4) % 2)[..., None] == 0, 0.62, 0.50)
            rgb = a[..., :3] + (1 - a[..., 3:4]) * bg
            tile = Image.fromarray((rgb.clip(0, 1) * 255).round().astype(np.uint8)).resize((s, s), Image.NEAREST)
            sheet.paste(tile, (x0, y0))
            meta = json.load(open(out / (r[0] + ".json")))
            text, line, lines = meta["verbose_description"], "", []
            for word in text.split():
                if dr.textlength(line + " " + word, font=font) > s and line:
                    lines.append(line)
                    line = word
                else:
                    line = (line + " " + word).strip()
            lines.append(line)
            lines = lines[:3] + [f"[{r[2]} q{r[4]} {r[6]}]"]
            for j, l in enumerate(lines):
                dr.text((x0, y0 + s + 3 + j * 13), l, fill=(235, 235, 235) if j < len(lines) - 1 else (150, 190, 150), font=font)
        p = sheet_dir / f"import_staged_sheet_{k + 1}.png"
        sheet.save(p)
        paths.append(str(p))
    print("contact sheets:", ", ".join(paths))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--run", default="outputs/caption_run/run.jsonl", help="id -> staged path (written by render.py)")
    ap.add_argument("--candidates", default="data_incoming/_curate/candidates.tsv")
    ap.add_argument("--out", default="data_incoming/_final")
    ap.add_argument("--data-dir", default="data_v14", help="existing training tree: only its folder names are read")
    ap.add_argument("--clusters", default="curation/clusters.tsv", help="existing cluster file: read only")
    ap.add_argument("--min-quality", type=int, default=3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--verify", type=int, default=0, metavar="N")
    ap.add_argument("--sheets", default=None, metavar="DIR")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.workers = max(1, min(args.workers, 12))

    out = Path(args.out)
    res_out = out.resolve()
    for forbidden in (Path(args.data_dir), Path("curation"), Path("data"), Path("outputs")):
        f = forbidden.resolve()
        if res_out == f or f in res_out.parents:
            raise SystemExit(f"--out must not be inside {forbidden}")
    if not (INC / "_curate").is_dir():
        raise SystemExit("run from the repository root on ada (data_incoming/_curate not found)")

    cand = tsv(args.candidates)
    by_path = {r["path"]: r for r in cand}
    id_path = {}
    with open(args.run) as fh:
        for line in fh:
            r = json.loads(line)
            id_path[r["id"]] = r["path"]
    caps, n_lines, n_bad = read_captions(args.captions)
    cap_by_path, unknown_id = {}, 0
    for i, c in caps.items():
        p = id_path.get(i)
        if p is None or p not in by_path:
            unknown_id += 1
        else:
            cap_by_path[p] = c
    print(f"candidates {len(cand):,}; caption lines {n_lines:,} (unparsable/incomplete {n_bad}, distinct ids {len(caps):,}, "
          f"ids not in run.jsonl/candidates {unknown_id}); candidates with a caption row {len(cap_by_path):,}")

    existing_top = {p.name.lower() for p in Path(args.data_dir).iterdir() if p.is_dir()}
    sources = sorted({r["source"] for r in cand})
    folders = {s: FOLDER.get(s, s) for s in sources}
    clash = sorted(f for f in folders.values() if f.lower() in existing_top or "/" in f)
    if clash or len(set(folders.values())) != len(folders):
        raise SystemExit(f"source folder names collide with {args.data_dir} or each other: {clash or folders}")

    R = resolvers()
    missing = [s for s in sources if s not in R]
    if missing:
        raise SystemExit(f"no licence resolver for sources: {missing}")

    RULES = ["no_caption", "keep_false", "nsfw", "brand_logo", f"quality_lt_{args.min_quality}", "empty_caption"]
    first = collections.Counter()      # (source, first failing rule)
    indep = collections.Counter()      # rule -> rows failing it, counted independently among captioned rows
    lic_drop = collections.Counter()   # (source, reason)
    basis = collections.Counter()      # (source, licence basis)
    no_attr = collections.Counter()
    kept, dsts = [], {}
    for r in cand:
        s, c = r["source"], cap_by_path.get(r["path"])
        if c is None:
            first[s, "no_caption"] += 1
            continue
        q = c.get("quality")
        short, long_ = str(c.get("caption_short") or "").strip(), str(c.get("caption_long") or "").strip()
        fails = [name for name, bad in (("keep_false", c.get("keep") is not True), ("nsfw", c.get("nsfw") is not False),
                                        ("brand_logo", c.get("brand_logo") is not False),
                                        (RULES[4], not (isinstance(q, int) and not isinstance(q, bool) and q >= args.min_quality)),
                                        ("empty_caption", not short or not long_)) if bad]
        for name in fails:
            indep[name] += 1
        if fails:
            first[s, fails[0]] += 1
            continue
        rel = Path(r["path"]).relative_to(INC / s).as_posix()
        try:
            lic = R[s](rel)
        except Drop as e:
            lic_drop[s, e.args[0]] += 1
            continue
        except KeyError:
            lic_drop[s, "no_names_row"] += 1
            continue
        if EXCLUDED_LICENCE.search(lic["license"]):
            lic_drop[s, f"licence_excluded:{lic['license']}"] += 1
            continue
        dst = dst_rel(s, r["path"])
        if dst in dsts or not dst.lower().endswith(".png"):
            raise SystemExit(f"destination collision or bad extension: {dst} <- {r['path']} / {dsts.get(dst)}")
        dsts[dst] = r["path"]
        basis[s, lic.pop("license_basis")] += 1
        if lic.pop("_no_attr", False):
            no_attr[s] += 1
        meta = {"source": folders[s], "license": lic["license"], "license_tier": tier(lic["license"]),
                "license_evidence": lic["license_evidence"], "attribution": lic["attribution"], "origin": lic["origin"],
                "name": r["name"], "description": long_, "verbose_description": short, "quality": q,
                "category": c.get("category"), "subject": c.get("subject"), "has_text": bool(c.get("has_text")),
                "fragment": bool(c.get("fragment")), "label_model": LABEL_MODEL, "caption_source": "opus",
                "native_size": r["native_size"], "flags": r["flags"], "staged_path": r["path"]}
        kept.append(dict(src=r["path"], dst=dst, source=s, cluster=r["cluster"], flags=r["flags"], meta=meta))
    if len({k["dst"].lower() for k in kept}) != len(kept):
        raise SystemExit("destination paths differ only by case")

    report = {"captions_file": args.captions, "caption_lines": n_lines, "caption_lines_unparsable": n_bad,
              "candidates": len(cand), "candidates_with_caption": len(cap_by_path), "kept_selected": len(kept)}

    # ---- write ----
    failed = []
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        tasks = [(k["src"], str(out / k["dst"]), k["meta"]) for k in kept]
        with Pool(args.workers) as pool:
            for dst, size, err in pool.imap_unordered(write_one, tasks, chunksize=256):
                if err:
                    failed.append((dst, err))
        bad = {d for d, _ in failed}
        kept = [k for k in kept if str(out / k["dst"]) not in bad]
        # remove files from an earlier run that are no longer selected (only inside our own source folders)
        want = {k["dst"] for k in kept} | {k["dst"] + ".json" for k in kept}
        stale = 0
        for folder in sorted(set(folders.values())):
            base = out / folder
            if not base.is_dir():
                continue
            for p in sorted(base.rglob("*"), reverse=True):
                if p.is_file() and p.relative_to(out).as_posix() not in want:
                    p.unlink()
                    stale += 1
                elif p.is_dir() and not any(p.iterdir()):
                    p.rmdir()
        report["stale_files_removed"] = stale
        print(f"written {len(kept):,} images + sidecars under {out} ({len(failed)} unreadable staged files skipped, "
              f"{stale} stale files removed)")
        for d, e in failed[:10]:
            print("  unreadable:", d, e)
    report["unreadable"] = len(failed)
    report["kept"] = len(kept)

    index_rows = [(k["dst"], k["src"], k["meta"]["source"], k["meta"]["license"], k["meta"]["quality"], k["meta"]["category"],
                   k["meta"]["native_size"], k["meta"]["flags"]) for k in sorted(kept, key=lambda k: k["dst"])]

    existing_clusters = {}
    with open(args.clusters) as fh:
        next(fh)
        for line in fh:
            p, cid = line.rstrip("\n").split("\t")
            existing_clusters[p] = int(cid)
    crow, lrow, cstats = cluster_rows(kept, existing_clusters, INC / "_curate/_work")
    if set(dsts) & set(existing_clusters):
        raise SystemExit("a destination path is already listed in the existing cluster file")
    report["clusters"] = cstats

    if not args.dry_run:
        for name, header, rows_ in (("_index.tsv", "dst\tsrc\tsource\tlicense\tquality\tcategory\tnative_size\tflags", index_rows),
                                    ("clusters_add.tsv", "path\tcluster", crow),
                                    ("recolour_v14_links.tsv", "dst\tv14_path\tcorr\tmask_hamming\tv14_cluster", lrow)):
            with open(out / (name + ".tmp"), "w", encoding="utf-8") as fh:
                fh.write(header + "\n")
                for r in rows_:
                    if any("\t" in str(x) or "\n" in str(x) for x in r):
                        raise SystemExit(f"tab or newline in a {name} field: {r}")
                    fh.write("\t".join(str(x) for x in r) + "\n")
            os.replace(out / (name + ".tmp"), out / name)

    # ---- report ----
    kept_src = collections.Counter(k["source"] for k in kept)
    n_cand = collections.Counter(r["source"] for r in cand)
    rows_ = []
    for s in sources:
        ld = sum(v for (a, _), v in lic_drop.items() if a == s)
        rows_.append([f"{s} -> {folders[s]}" if folders[s] != s else s, n_cand[s], *[first[s, x] for x in RULES], ld, kept_src[s]])
    tot = ["total", len(cand), *[sum(first[s, x] for s in sources) for x in RULES], sum(lic_drop.values()), len(kept)]
    table("Per source (each image counted under the FIRST rule it fails, in column order)",
          ["source", "candidates", *RULES, "licence_drop", "kept"], rows_ + [tot])
    report["per_source"] = {r[0]: dict(zip(["candidates", *RULES, "licence_drop", "kept"], r[1:])) for r in rows_ + [tot]}
    table("Rules counted independently (captioned candidates failing each rule, overlaps included)",
          ["rule", "images"], [[x, indep[x]] for x in RULES[1:]])
    report["rules_independent"] = {x: indep[x] for x in RULES[1:]}
    table("Licence drops", ["source", "reason", "images"], [[s, why, n] for (s, why), n in sorted(lic_drop.items())] or [["-", "-", 0]])
    report["licence_drops"] = {f"{s} | {why}": n for (s, why), n in sorted(lic_drop.items())}
    qh = collections.Counter(k["meta"]["quality"] for k in kept)
    table("Quality (kept)", ["quality", "images"], [[q, qh[q]] for q in sorted(qh)])
    lh = collections.Counter(k["meta"]["license"] for k in kept)
    table("Licence (kept)", ["licence", "tier", "images"], [[l, tier(l), n] for l, n in lh.most_common()])
    ch = collections.Counter(k["meta"]["category"] for k in kept)
    table("Category (kept)", ["category", "images"], [[c, n] for c, n in ch.most_common()])
    table("Licence basis (kept): per-file/per-package record vs the source's blanket verdict; no_attr = no author recorded",
          ["source", "per-file", "source verdict", "no_attr"],
          [[s, basis[s, "per-file"], basis[s, "source"], no_attr[s]] for s in sources])
    report.update(quality={str(q): n for q, n in qh.items()}, licence=dict(lh), category={str(c): n for c, n in ch.items()},
                  licence_basis={s: {"per-file": basis[s, "per-file"], "source": basis[s, "source"], "no_attr": no_attr[s]} for s in sources})
    small = collections.defaultdict(lambda: [0, 0, 0])
    for k in kept:
        if max(map(int, k["meta"]["native_size"].split("x"))) <= 20:
            v = small[k["source"]]
            v[0] += 1
            v[1] += bool(SIZE_PHRASE.search(k["meta"]["verbose_description"]))
            v[2] += bool(SMALL_WORD.search(k["meta"]["verbose_description"]))
    tot_s = [sum(v[i] for v in small.values()) for i in range(3)]
    table("Kept images with native longest side <= 20 px; short captions with a size phrase (NxN / N px) or a smallness word",
          ["source", "kept<=20px", "size phrase", "share", "tiny/small word", "share"],
          [[s, v[0], v[1], f"{v[1] / v[0]:.1%}", v[2], f"{v[2] / v[0]:.1%}"] for s, v in sorted(small.items())]
          + [["total", tot_s[0], tot_s[1], f"{tot_s[1] / max(tot_s[0], 1):.1%}", tot_s[2], f"{tot_s[2] / max(tot_s[0], 1):.1%}"]])
    report["small_native"] = {s: dict(kept=v[0], size_phrase=v[1], small_word=v[2]) for s, v in small.items()}
    print("\nClusters:", json.dumps(cstats))

    if not args.dry_run:
        if args.verify:
            report["verify"] = verify(out, index_rows, args.verify, args.seed)
        if args.sheets:
            sheets(out, index_rows, Path(args.sheets), args.seed)
        with open(out / "import_report.json", "w") as fh:
            json.dump(report, fh, indent=1)
        print(f"\noutput: {out}/  (_index.tsv {len(index_rows):,} rows, clusters_add.tsv {len(crow):,} rows, "
              f"recolour_v14_links.tsv {len(lrow):,} rows, import_report.json)")


if __name__ == "__main__":
    main()
