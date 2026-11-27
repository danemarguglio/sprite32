---
tags: [text-to-image, diffusion, pixel-art, icons, sprites]
library_name: sprite32
pipeline_tag: text-to-image
license: apache-2.0
---

# sprite32

Text to 32x32 RGBA sprites: pixel art, icons, emoji-style images and short rendered text. Trained from
scratch. Code: https://github.com/danemarguglio/sprite32

Try it online: https://sprite32.com

![48 sprites drawn by sprite32 1.1](samples-1.1.png)

Hand-picked from 16 seeds per prompt; `samples-1.1.md` lists the prompts and seeds. `samples.png` and
`samples_fast.png` are the same prompts from 1.0 and 1.0 fast (`samples.md`).

This repository holds three models:

- **sprite32 1.1** (`sprite32-1.1/`), the current one. It spells short strings far more often than 1.0,
  follows counts and positions ("three coins", "a key to the left of a chest") and puts fewer unwanted letters
  on signs and buttons. **Its training set includes 1,391,483 AI-generated sprites** (11.5% of what the model
  was shown during training); 1.0 has none. See [Training data and licences](#training-data-and-licences).
- **sprite32 1.0** (`sprite32-1.0/`), the first release, trained on 660k images, none of them made by
  another image model. It still scores better than 1.1 on FID against the held-out set.
- **sprite32 1.0 fast** (`sprite32-1.0-fast/`), distilled from 1.0: a much smaller text encoder and 12 UNet
  passes per image instead of 70. There is no fast version of 1.1.

| | 1.1 | 1.0 | 1.0 fast |
|---|---:|---:|---:|
| Text encoder | Qwen3-4B, frozen, not included | Qwen3-4B, frozen, not included | Qwen3-0.6B, fine-tuned, included |
| Sampling | DPM-Solver++ 2M, 35 steps, guidance 3 | DPM-Solver++ 2M, 35 steps, guidance 3 | DPM-Solver++ 2M, 12 steps, guidance built in |
| One sprite on an RTX 5090 / on a 16-core CPU | 1.0 s (1.0 timed the same way: 0.94 s) / not measured | 0.88 s / 4.0 s | 0.16 s / 0.70 s |
| Peak GPU memory | about the same as 1.0 (8.7 GiB allocated against 8.6, measured together) | 9.1 GiB | 2.6 GiB |
| Download, text encoders included | about 8.8 GB | about 8.7 GB | about 2.3 GB |
| Parameters, UNet with text adapter | 160.4M | 143.5M | 143.5M |
| AI-generated images in the training set | 1,391,483 of 2,603,774 | none | none (distilled from 1.0) |

```sh
git clone https://github.com/danemarguglio/sprite32 && cd sprite32
pip install -r requirements.txt
hf download danemarguglio/sprite32 --include "sprite32-1.1/*" --local-dir weights
python hf_sample.py weights/sprite32-1.1 --prompts "pixel art cow, side view" --n 8 --seed 1 --out cow.png
python hf_sample.py weights/sprite32-1.1 --prompts 'a wooden sign that says "SHOP"' --n 8 --seed 1 --out shop.png
```

Put a string that should be written in double quotes: 1.1 reads it out of the prompt and is also given it
character by character. For 1.0 download `sprite32-1.0/*` instead. For the fast version download
`sprite32-1.0-fast/*` and add `--steps 12`.

## What it is

- **Image model:** a diffusers `UNet2DConditionModel` with three levels (128 / 256 / 512 channels, two blocks
  per level, self- and cross-attention at every level, QK-norm attention). It works on 32x32 premultiplied
  RGBA and is trained with EDM preconditioning and learned uncertainty weighting. With the text adapter it has
  143.5M parameters in 1.0 and 160.4M in 1.1.
- **Text side:** token states of `Qwen/Qwen3-4B` (up to 63 tokens) go through a two-block adapter into
  cross-attention; the pooled state of `openai/clip-vit-base-patch32` is added to the embedding stream. Both
  are frozen and are downloaded from their own repositories under their own licences. 1.0 uses the
  second-to-last layer of Qwen3-4B; 1.1 uses the average of all its layers (below).
- **Labels:** quality and category labels were used in training; sampling uses quality 5 and no category.
- **Files, 1.1:** `unet_ema0.9999/` (612 MB, fp32), `scheduler/`, `run_config.json`.
  **Files, 1.0:** `unet_ema0.9999/` (548 MB, fp32), `scheduler/`, `run_config.json`.

## What changed in 1.1

The UNet is the one of 1.0. The changes are in what the text side gives it and in the training data.

- **Character tokens.** A subword text encoder names a string without spelling it, and 1.0 wrote held-out
  strings one character off about as often as it got them right. In 1.1 the string a prompt asks to be written
  is taken out of the prompt (the first quoted string, or the words after "says", "that reads", "labelled",
  "the word" and the like; `hf_chars.py`) and given to the text adapter as up to 16 extra tokens, one per
  character. The same rule was applied to the training captions, and 10% of the captions were trained without
  their characters so that prompts the rule misses still work.
- **All layers of the text encoder.** The token states are the average of all Qwen3-4B transformer layers,
  each scaled to unit RMS per token first, instead of the second-to-last layer.
- **One-token prompts.** 1.1 ignores a prompt that is a single token of the text encoder ("sword"): on the
  benchmark's one- to three-word prompts without a style it scored 0.438 where 1.0 scores 0.898. The text
  encoder therefore turns such a prompt into "a sword" or "an apple" before encoding it (`llm_short_fix` in
  `run_config.json`, on in the shipped folder; `hf_text.py`). With that those prompts score 0.967.
- **Training data.** The 1.0 set plus five additions (numbers are training images and their share of the
  76.8 million draws of the run):

  | Part | Training images | Share of draws |
  |---|---:|---:|
  | The hand-made sources of 1.0 | 594,449 | 57.5% |
  | 27 newly added hand-made sources (open-source games, Luanti content, icon sets) | 86,169 | 9.5% |
  | `pixel_art_atlas`: **AI-generated** 16x16 sprites from the dataset Angais/pixel-art-atlas-1.4m | 1,391,483 | 11.5% |
  | `compositions`: counts and positions put together by a script from sprites of the 1.0 set | 148,445 | 9.5% |
  | Rendered text: strings drawn with bitmap fonts by a script (1.0 had 60,000 such images) | 343,639 | 9.1% |
  | `textless_ui`: buttons, signs and speech bubbles drawn by a script, without wording | 39,589 | 2.9% |

  The AI-generated sprites are more than half of the images and were weighted down to 11.5% of the draws.
  They are stored at double size and every one of their captions says "16x16 pixel art", so that plain "pixel
  art" stays with the hand-made 32x32 art.
- **Captions.** 147,140 training captions were edited by rule, with no model involved: a size tag on small
  sprites stored at 2x to 4x ("16x16 pixel art", 88,900 captions), "pixel art" removed from anti-aliased
  images (52,248), and a filled background named (12,509). The images of the 27 new sources were captioned by
  a vision-language model (their sidecars record `claude-opus-5-5`); nothing else was recaptioned.
- **Longer run.** 600,000 steps instead of 500,000.

## The fast version

Two changes to sprite32 1.0, both made by training against it rather than against the data:

- **Text encoder.** `Qwen/Qwen3-0.6B` (596M parameters) was fine-tuned for 30,000 steps to produce, together
  with a copy of the adapter, what the UNet gets from Qwen3-4B. It uses the same tokenizer. It only ever saw
  the training captions, so prompts that read very differently are less covered than the numbers below show;
  that has not been measured. The CLIP vector is unchanged.
- **One pass per step.** Guidance normally takes two UNet passes per step, one with the caption and one
  without. A copy of the UNet was trained for 40,000 steps to give the guided result from the caption pass
  alone. The guidance is fixed at 3 and cannot be changed when sampling.

After that, 12 steps score about the same as 35 (FID 6.83 / 7.39 against 7.02 / 7.64 with Qwen3-4B as the
text encoder); 8 steps are visibly worse (11.28 / 10.65).

Files: the same as 1.0 plus the fine-tuned Qwen3-0.6B (1.2 GB, fp16), which is a modified copy of an
Apache-2.0 model.

## Matching sets

Two prompts that differ in one word normally give two unrelated sprites. `scripts/consistent.py` draws a set
from one template so that only the filled-in part changes:

![four templates, each drawn with separate seeds and as a matched set](matching_sets.png)

```sh
python scripts/consistent.py weights/sprite32-1.0-fast --steps 12 --tries 16 \
    --template "red stop sign with a white {}" --word GAME --out game/
```

Nothing is retrained for this. All sprites of a set start from the same noise. Through the early, noisy
steps, where shape and colours are decided, every sprite is steered by the average of what the prompts ask
for, so they all get the same frame. For the last steps each follows its own prompt, and the letter or item
appears. The script does this for several seeds, checks with the model itself which sprites fit their own
prompt better than the other prompts (for letters: better than any other letter or digit), and keeps a set
where the most sprites pass and the fewest pixels differ.

Letters and colours work best. Items that differ in shape share less: in the badge row the key came out as
something else. The figure is from the fast version, 16 seeds tried per set. With 1.1 the
script has only been spot-checked (one set of four letters on a red sign came out right).

## Training

**1.1**

- 600,000 steps at batch 128 on one RTX 5090 (about 26 hours of training time), bf16, learning rate 1e-4 with
  a 4,000-step warmup and a cosine tail from step 450,000 to 10%.
- 2,603,774 training images and 26,303 validation images (`DATASHEET.md`). Each image has a short and a long
  caption; one is drawn at random. Captions are dropped 10% of the time for guidance, and the character tokens
  of a caption 10% of the time.
- Sources are sampled with weight (source size)^0.7, times 0.33 for the AI-generated set, 0.6 for the two
  rendered-text sets, 1.3 for the compositions and 0.4 for one source of full-canvas block textures. Each
  image is capped at 150 expected draws over the run and each cluster of near-duplicates at 200. Flat black
  icons are drawn in another colour half of the time, with the colour word changed in the caption.

**1.0**

- 500,000 steps at batch 128 on one RTX 5090 (20.3 hours), bf16, learning rate 1e-4 with a 4,000-step warmup
  and a cosine tail from step 375,000 to 10%.
- 653,980 training images and 6,605 validation images. Captions and caption dropout as above, without
  character tokens.
- Sources are sampled with weight (source size)^0.7, with the same caps and the same recolouring.

## Evaluation

Held-out set: 5,000 images that were never trained on, with long and short captions (`BENCHMARK.md` in the
code repository). It is the same set for every model. It was drawn from the first collection of 1.0, so none
of the sources added later is represented in it, and that includes everything added in 1.1. One run each, so
small differences between the columns may be noise.

### 1.1 against 1.0

Both models on the EMA 0.9999 weights that are shipped. FID and CLIP score are from 10,000 samples with the
benchmark script's sampler (Heun, 20 steps, guidance 3); the text, seed and copy rows are from
`scripts/bench_extra.py` with the sampler of the table at the top (35 steps).

| Measure | 1.1 | 1.0 |
|---|---:|---:|
| FID, long captions | 8.15 | 6.83 |
| FID, short captions | 8.56 | 7.47 |
| FID, long / short, held-out captions edited the way 1.1's training captions were | 7.00 / 7.55 | |
| CLIP score, long / short | 26.91 / 26.45 | 26.92 / 26.35 |
| Held-out strings spelled exactly (60 strings, 1,376 samples) | 73.9% | 41.3% |
| ...with the labels the site sends (quality 5, no category) | 66.6% | 35.8% |
| ...in three prompt forms as a person types them | 70.1% | 29.6% (23% to 36% by form) |
| Strings spelled exactly in at least one sample | 100% | 85% |
| Seed pairs that are near-identical (50 prompts, 8 seeds) | 3.0% | 3.6% |
| Samples within RMSE 10 of a training image, training captions | 2.9% | 4.4% |
| ...of which the caption's own image | 1.15% | 2.1% |
| Samples within RMSE 10 of a training image, held-out captions | 2.55% | 3.3% |

- **FID is worse in 1.1.** A perfect model would score about 6.5 against a reference of this size, and 1.0 is
  close to that. Part of the gap is caption style: 1.1 was trained on captions that say "16x16 pixel art" for
  small sprites, leave "pixel art" off anti-aliased images and name filled backgrounds, and the held-out
  captions do not. With the held-out captions edited by the same rules (584 of the 5,000 change) 1.1 scores
  7.00 / 7.55, which is still behind 1.0.
- **Spelling by length, 1.1:** two characters 31%, three 58%, four 83%, five or more 82%. In 1.0 five or more
  characters were right 16% of the time.
- **Near copies** were compared with the 660,585 images of the 1.0 set only, using 1.0's captions. The images
  added in 1.1 are not in that comparison. The 1.0 column of the last four rows is from 1.0's own run of the
  same script (the table further down). For scale, 16.3% of the real held-out images are within RMSE 10 of a
  training image.

Hit rate: 413 prompts as a user types them, 16 seeds each, every sprite checked against the prompt by a
vision-language model that answers yes/no questions without seeing the prompt (`scripts/bench_hit.py`; Heun,
35 steps, guidance 3). Both models were measured on the EMA 0.99998 weights of their runs, not on the EMA
0.9999 weights that are shipped. 1.1 is measured with the one-token fix that the shipped folder has on; it
changes only the row of one- to three-word prompts and, through it, the first three rows.

| Share of sprites that match the prompt | 1.1 | 1.0 |
|---|---:|---:|
| All 413 prompts (95% interval over prompts) | 0.899 (0.879 to 0.919) | 0.793 (0.762 to 0.823) |
| Prompts with a match among 16 seeds | 0.978 | 0.954 |
| Chance of a match among 4 seeds | 0.967 | 0.909 |
| Counts, one to six | 0.912 | 0.509 |
| Two objects and a relation | 0.940 | 0.680 |
| Rare subjects | 0.734 | 0.548 |
| Signs, labels, buttons described without wording | 0.904 | 0.704 |
| Actions | 0.893 | 0.824 |
| UI elements and tiles | 0.743 | 0.730 |
| Common game items | 0.984 | 0.976 |
| One to three words, no style | 0.967 | 0.898 |
| ...the same without the one-token fix (all 413 prompts: 0.853) | 0.438 | |
| Sprites with writing nobody asked for | 2.2% | 9.9% |
| "pixel art" prompts: colours per sprite, median (real 32px pixel art: 8) | 76 | 104 |
| "pixel art" prompts: filled background | 12.2% | 15.7% |
| Prompts without a style word that come out as pixel art | 48% | 15% |

The judge agrees with hand labels on 91% of sprites; it is weakest on relations (78%), where it accepts
objects that are not there. The counts and relations are where 1.1 gains most, and they are what the
`compositions` part of its training set was built to teach: no caption of that set equals a prompt of this
benchmark, but the kind of prompt is the same.

### 1.0 against 1.0 fast

10,000 samples per model with its own sampler settings from the table at the top.

| Measure | 1.0 | 1.0 fast |
|---|---:|---:|
| FID, long captions | 6.61 | 6.88 |
| FID, short captions | 7.31 | 7.52 |
| CLIP score, long / short | 27.03 / 26.52 | 27.00 / 26.42 |
| Held-out strings spelled exactly (60 strings, 1,376 samples) | 41.1% | 39.5% |
| Strings spelled exactly in at least one sample | 85% | 80% |
| Seed pairs that are near-identical (50 prompts, 8 seeds) | 3.6% | 0.9% |
| Samples within RMSE 10 of a training image, training captions | 4.4% | 3.2% |
| ...of which the caption's own image | 2.1% | 1.4% |
| Samples within RMSE 10 of a training image, held-out captions | 3.3% | 3.0% |

The held-out set was drawn before the last 137,618 images were added to the 1.0 training set, so those
sources are not represented in it either.

## Limitations

All three:

- 32x32 only. The output is small and the model is not a general image generator.
- **Logos and characters:** some icon sets in the training data contain product logos and some game art
  depicts existing characters. The model can draw things that resemble them; trademarks and character rights
  stay with their owners.
- **Low variety on some prompts:** a few emoji prompts (a gradient folder icon, a running man emoji) give
  nearly the same image for every seed.

1.1:

- **AI-generated training data.** 1,391,483 of the 2,603,774 training images (53.4% of the images, 11.5% of
  the draws) were made by another text-to-image model. Their captions are that model's prompts and are
  approximate. Anyone who needs a model trained only on hand-made and script-drawn images should use 1.0.
- **FID** is behind 1.0 on the held-out set (8.15 / 8.56 against 6.83 / 7.47), and the held-out set contains
  nothing from the sources added in 1.1, so it says little about them.
- **One-token prompts** ("sword") are ignored by the UNet and only work through the fix in the text encoder.
  Without it the one- to three-word prompts of the benchmark score 0.438 instead of 0.967, and all prompts
  0.853 instead of 0.899. Code that feeds the UNet without `hf_text.py` has to add the article itself.
- **Two-character strings** are spelled exactly 31% of the time, three-character strings 58%.
- **Counts** are right for 86%, 94%, 77%, 100%, 91% and 86% of the sprites asked for one to six objects, and
  counts above three still vary by seed on some prompts: a quick check of "five red apples in a row" with the
  serving sampler gave three to six apples over 8 seeds.
- **Spelling needs the string to be found.** A string that is not in quotes and does not follow one of the
  words the parser knows gets no character tokens.
- **Pixel art is still not palette-clean:** a median of 76 colours on "pixel art" prompts where real 32px pixel
  art has 8.
- **Reproducing training images:** about 1% of samples from training captions are near-copies of that
  caption's own image, measured against the 1.0 part of the set only.

1.0 and 1.0 fast:

- **Spelling:** wrong text is usually legible with one wrong, missing or swapped character ("HELP!" comes out
  as "HEP!"). Five-character strings are spelled exactly 16% of the time (fast: 22%); two- to four-character
  strings 32% to 58% (fast: 28% to 55%).
- **Counts and positions** are often not followed, and 9.9% of the sprites that should carry no writing have
  some (the 1.0 column of the hit-rate table above).
- **Reproducing training images:** about 2% of samples from training captions are near-copies of that
  caption's own image. In a review of 87 near-copies they were rendered text (which the caption fully
  specifies), simple one-colour icons, tile sprites, and frames of one character set from OpenGameArt that
  has many near-identical frames.
- **Fast version:** on the 48 prompts of the sample sheet it had fewer usable seeds than the full model for
  some subjects (a wizard, a robot, a fox, a rain cloud, a lava tile) and wrote "HEEP" for HELP on all 16
  seeds. That is one hand-picked set of prompts, judged by eye.

## Training data and licences

Licence checking was best effort for both versions. The training images are not redistributed with the
model.

### 1.1

2,630,077 images in 301 source folders (2,603,774 for training, 26,303 for the validation loss):

- **AI-generated: 1,405,308 images (53.4%), 1,391,483 of them in the training split, 11.5% of the draws.**
  They are the training split of the Hugging Face dataset
  [Angais/pixel-art-atlas-1.4m](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m). Its card says
  that all sprites are AI-generated, made from text prompts with Krea 2 Turbo and a pixel-art LoRA, and that
  the captions describe what the generator was asked to draw. The card dedicates the sprites, captions and
  collection to CC0 1.0 as far as its author can waive rights, and says the release does not override the
  Krea 2 Community License, its commercial-use provisions or Krea's acceptable use policy. That statement is
  recorded as it stands; nothing about it was checked further, and what Krea 2 Turbo itself was trained on is
  not known here. The sprites are native 16x16, stored doubled to 32x32, and captioned "16x16 pixel art".
- **Hand-made, from the 1.0 set: 600,585 images (22.8%)** in 269 folders, with the licence status they had in
  1.0.
- **Hand-made, new: 87,069 images (3.3%)** from 27 sources: Space Station 13 and 14 codebases, Luanti
  (Minetest) content, Cataclysm: DDA tilesets, roguelikes, open-source games and icon sets. Their licences
  were read from the upstream repositories' licence files or per-file records; 74,792 carry attribution,
  share-alike or copyleft conditions.
- **Drawn by scripts in the code repository: 374,515 images (14.2%)**: 347,115 rendered strings and 27,400
  blank or symbol-only UI shapes.
- **Composed by scripts from training sprites: 162,600 images (6.2%)**: the 150,000 compositions and 12,600
  UI shapes that carry a sprite. Each is built from one or two sprites of the 1.0 set and carries their
  licence; two different sprites were only combined under one licence or when one of them is public domain or
  CC0. 54,063 of them use a sprite whose licence is "stated" only.

By how the licence is known: 12.1% of the images have a licence read from the upstream licence file or page,
9.6% are verified with conditions (attribution, share-alike, copyleft or a trademark note), 4.5% carry the
licence stated by the source or its mirror without the upstream page being fetched, 14.2% are generated, 6.2%
composed and 53.4% AI-generated.

For 1.0, sources that ask not to be used for AI training were left out where that was known. That does not
hold for 1.1: Aurora.3, which the data notes of 1.0 list as left out for that reason, is one of the 27 added
sources (10,270 images, 1.1% of the draws), taken under the CC BY-SA 3.0 statement in its README.
It was collected on 2026-11-24 under the licence stated in the repository at that commit. What the 1.0 note
was based on is not recorded; the project's README and contributing guide, read on 2026-11-27, say nothing
about AI or training.

- `SOURCES-1.1.md`: licences, counts and share of draws per source.
- `attribution-1.1.tsv.gz`: licence, status, author, title and URL for every image.
- `sources-1.1.json`: the same totals in machine-readable form.

### 1.0

The training images come from 270 source folders under public-domain, permissive, attribution, share-alike
and GPL-family licences, plus 60,000 text images drawn by a script in the code repository. 46% of the images
have a licence read from the upstream licence file or page, 27% are verified with conditions (attribution,
share-alike, copyleft or a trademark note), 18% carry the licence stated by the source or its mirror without
the upstream page being fetched, and 9% are generated. Sources that ask not to be used for AI training were
left out where that was known.

No images generated by another text-to-image model are in the training set of 1.0. The fast version was
distilled from 1.0 (above).

- `SOURCES.md`: licences and counts per source.
- `attribution.tsv.gz`: licence, author, title and URL for every training image.

### Both

- `NOTICE.md`: what the attribution, share-alike and GPL sources are, and what is and is not claimed.
- `DATASHEET.md`: what is in each set and how it was collected and filtered.

## Licence

Weights and code: Apache-2.0. The training data is not redistributed with the model and keeps its own
licences; `NOTICE.md` lists the attribution, share-alike and GPL sources and what follows for samples that
reproduce a training image. For 1.1 it also covers the AI-generated set and the terms its dataset card
points to.
