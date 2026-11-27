# Benchmark

The holdout and the prompt grid were built on 2026-11-04 and are **frozen**, so scores stay comparable
between runs. The training set was built in two rounds whose folders keep their working names: `data_v12/` is
the first collection, which the holdout is drawn from, and `data_v13/` is what sprite32 1.0 was trained on.
Neither the images nor the lists under `curation/`, which name them, are in the repository.

## Files

| File | What |
|------|------|
| `curation/holdout.txt` | 5,000 held-out images (`data_v12/` paths), the reference |
| `outputs/benchmark/eval/real_stats_holdout.npz` | Inception statistics of the holdout (RGBA over white) |
| `curation/prompt_grid.json` / `.txt` | 50-prompt grid (`.txt`: one prompt per line) |
| `curation/text_prompts.jsonl` | held-out strings and layouts for the text metric |
| `scripts/benchmark.sh` | runs everything below for a list of run directories |
| `scripts/bench_extra.py` | text accuracy, seed diversity, near copies |
| `curation/hit_prompts.jsonl` | 413 prompts with yes/no checks for the hit rate |
| `scripts/bench_hit.py` | hit rate: sample, judge, score, pixel statistics |

## Held-out set

- **Drawn from** the captioned images of `data_v12/` that existed on 2026-11-04 (351,872 labels: all
  sliced sprites and Openclipart, 56k of the 238k named-set images). Sources added later are not represented.
- **Stratified** by (source, category). A stratum's share is its kept-label count times candidates/labeled
  for its source (`data_v12/_stats.json`), so the named sets, labeled only about a quarter at the time, get
  their expected final share. Strata of 12 or more images get at least 3; no stratum gives up more than half
  its images.
- **Deterministic**: within a stratum the images with the lowest salted hash of their path are taken, with
  no RNG state.
- **Size 5,000.** Measured against a second disjoint stratified 5k set (same rule, other salt): real-vs-real
  FID is 8.88 at 5k vs 5k, 13.4 at 5k vs 2.5k and 17.4 at 2.5k vs 2.5k, a finite-sample bias of about
  21,700 x (1/N1 + 1/N2). The spread over 3 resamples was 0.03-0.08. So against this reference with 10k
  generated samples, **a perfect model scores about 6.5**. The offset is the same for every model and does
  not change rankings.
- Composition (28 sources; 127 of 200 (source, category) strata represented): iconify_mono 1,581,
  iconify_color 647, oga_ccby3 547, opengameart_cc0 410, openclipart 326, oga_ccby4 311, oga_mixed 277,
  itch_cc0_more 168, oga_ogaby3 151, itch_cc0 141, kenney_extra 127, dcss 65, and 3-45 each from the 16
  small sets. By category: icon 2,809, pixel_art 857, game_sprite 816, emoji 214, tile_or_texture 75,
  ui_element 59, text 55, other 48, abstract 43, photo 12, logo 6, scene 6.

The training tree `data_v13/` was built without the holdout, and checked to hold no holdout path and no
pixel-identical copy of a holdout image, so the training config needs no exclude list.

## Reference statistics (done once)

```sh
python hf_eval.py --precompute --holdout_list curation/holdout.txt \
    --stats_path outputs/benchmark/eval/real_stats_holdout.npz
```

The holdout images go through the training loader (premultiplied RGBA, resize and centre crop to 32x32), are
composited over white and rounded to 8 bits, the same as generated samples.

## Running it

```sh
scripts/benchmark.sh full=outputs_diffusers/sprite32/exports/step_0500000
# results: outputs/benchmark/runs/results.txt
# env: EMA=0.9999 N=10000 STEPS=20 R=<output dir> STATS=<npz> PY=<interpreter> QUICK=1 EXTRA=1
```

Per run directory:

```sh
X="--holdout_list curation/holdout.txt --stats_path $STATS --num_samples 10000 --num_steps 20 --amp"
# prompted FID with the long and short held-out captions, guidance 1 and 3 (QUICK=1: guidance 3 only)
python hf_eval.py RUN_DIR $X --caption_key description         --guidance_scale 3.0 --keep_dir R/name_long_g3.0
python hf_eval.py RUN_DIR $X --caption_key verbose_description --guidance_scale 3.0 --keep_dir R/name_short_g3.0
# unconditional FID (empty caption; skipped with QUICK=1)
python hf_eval.py RUN_DIR $X
# grid: 50 prompts as columns, 6 seeds as rows, the same noise for every model
python hf_sample.py RUN_DIR --sampler heun --steps 35 --guidance 3.0 --prompts ... --n 6 --seed 0 --out R/grid_name.png
# CLIP score of the kept prompted samples
python scripts/clip_prompt_score.py R/name_long_g3.0 R/name_short_g3.0
# EXTRA=1
python scripts/bench_extra.py run RUN_DIR --name name --out R/extra_name
```

The key names are inverted in the sidecars: `description` is the long caption, `verbose_description` the short
one. FID samples use the Heun sampler and each caption's own quality and category labels. `hf_train.py` runs
the script with `QUICK=1` at every export when the config has `benchmark_exports: true` (`benchmark_ema`,
`benchmark_stats`, `benchmark_extra`).

## Prompt grid

`curation/prompt_grid.json` lists, per prompt, `kind` (short/long), `category`, `origin` (hand/holdout)
and, for held-out captions, the real `image`. It holds 30 hand-written prompts and the short and long captions
of 10 held-out images (quality >= 4), one per group: 3D emoji, flat emoji, colour icon, mono icon, 3D icon,
clip art, roguelike tile (dcss), game sprite, pixel art and tile/texture. The hand-written prompts cover the
same groups plus UI.

## Text, seeds and copies (`scripts/bench_extra.py`)

`scripts/bench_extra.py run RUN_DIR --out DIR` prints `<name> <metric> <value>` lines and writes `summary.json`
plus a sheet per part.

- **Text** (`text_exact`, `text_exact_short`, `text_exact_long`, per layout and length, `text_any_seed`): the
  60 held-out strings of the rendered-text set in 172 layouts (`curation/text_prompts.jsonl`, frozen;
  `bench_extra.py prompts` wrote it), 4 seeds each, read by `scripts/text_reader.py`. The reader matches the
  sample against the target, the other held-out strings and one-character edits of the target, drawn in the
  generator's own fonts; a sample is exact when the target is the best match with score >= 0.8. On 1,000 real
  renders it scores 95.4% (plain 99%, label 82%, dialog_box 83%), which is the ceiling of the metric. It only
  knows the generator's fonts: correct text in another letter shape counts as wrong.
  `text_exact` gives each caption its layout's own quality and category labels, which a user never sends. Since
  2026-11-24 two more scores use what the site sends (quality 5, no category): `text_site_exact`, the same
  short captions, and `text_typed_exact`, the 60 strings in three typed forms (`TYPED_PROMPTS`:
  `pixel art text that says "X"`, `a sign that says X`, `the word X in white pixel letters`; per form
  `text_typed_exact_0..2`), 4 seeds each. Both also come per length (`..._len5` = five or more characters).
  sprite32 1.0 (500k, EMA 0.9999), run 2026-11-24: `text_exact` 41.3%, `text_site_exact` 35.8%,
  `text_typed_exact` 29.6% (23.3 / 29.2 / 36.3% by form); five or more characters 16.2%, 6.5% and 13.6%.
  Other runs before that date have only `text_exact`.
- **Seed diversity** (`seed_rmse`, `seed_rmse_min_prompt`, `seed_pairs_near`): the prompt grid at 8 seeds,
  quality 5, no category; mean pairwise RMSE between seeds of a prompt (premultiplied RGBA, 0-255), the lowest
  prompt, and the share of seed pairs within RMSE 10.
- **Near copies** (`copy_train_near`, `copy_train_near5`, `copy_train_own_image`, `copy_holdout_near`,
  `copy_real_holdout_near`): 2,000 training captions and 2,000 holdout captions sampled with their own labels;
  share of samples within RMSE 10 (and 5) of any training view, using the pixel cache written by
  `scripts/cluster.py` (`outputs/cluster/pixels.npy`). `copy_real_holdout_near` is the same share for
  the real holdout images (`curation/holdout_near.tsv`), i.e. what an ideal model would score on the
  holdout captions: 0.1634.

## Hit rate (`scripts/bench_hit.py`)

FID is at its floor (6.61 against about 6.5), so it no longer separates models. The hit rate is what a user
gets: the share of seeds whose sprite matches the prompt.

- **Prompts** (`curation/hit_prompts.jsonl`, frozen 2026-11-24): 413 prompts as a user of the site types
  them, 189 with "pixel art" in them, 28 naming another style, 196 naming none. Twelve groups of 32 to 36:
  `common` game items; `rare` subjects an icon set has and sprite sheets do not (five each of animals,
  instruments, tools, vehicles, foods, professions, mythical creatures); `style` (ten subjects as pixel art,
  flat icon and emoji, plus line and 3D icons); `binding` (two colours on two parts); `count` (one to six, six
  prompts each); `spatial` (two objects and a relation); `action` (facing, pointing, doing); `character` (two
  or three attributes); `bare` (one to three words, no style); `ui` (tiles and interface elements); `notext`
  (signs, labels, books, screens, buttons described without wording); `tricky` ("tiny", "cute", "8-bit", "for
  my game inventory"). No rendered-text spelling: the text metric above scores that. Each prompt carries its
  checks as questions with the expected answer (`{"q": "Is the handle blue?", "a": "yes"}`, a number for
  counts, `"no"` for "Does the image contain letters, digits or written words?"). The file is written from the
  tables in the script (`bench_hit.py prompts`), which were typed by hand before any sample existed.
- **Sampling**: every prompt at 16 seeds, Heun 35 steps, guidance 3, quality 5 and no category (what the site
  sends), fp32. The noise of a sample depends only on (prompt id, seed), so models are compared on the same
  noise. `sample()` takes a `rewrite` function for the prompt and a `denoiser` for the sampler.
- **Judge**: `Qwen/Qwen3.5-9B` at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, local, greedy. One
  sprite per request, shown 8x nearest-neighbour over white and over dark grey; it gets the questions and
  never the prompt, plus "is this a deliberate drawing of something" (`complete`). Answers are cached per
  (image hash, question) in `DIR/judge/`, so a rerun sends nothing and an interrupted run resumes.
- **Hit**: every check has its expected answer and the sprite is a drawing. `hit_any` is the share of prompts
  with a hit among the 16 seeds; `hit_best_of_4/8` the chance that 4 or 8 of them contain one.
- **Style** is measured, not judged. Enlarged, every sprite looks like pixel art to the judges (46% agreement
  with hand labels for the local one, 77% for Claude), so `edge_blend` counts how many strong colour
  transitions pass through an in-between pixel: a sprite is pixel art at 0.26 or less. That holds for 92% of
  the holdout's native 32x32 pixel art, 1% of its emoji and 3% of its colour icons, and agrees with 91% of the
  hand labels. `style_ok` is therefore only "pixel art when asked, not pixel art when another style was
  asked"; flat icon, emoji and 3D icon are not told apart. The judge's style word stays in `judged.jsonl`.

### Choosing the judge

`outputs/benchmark/hit/calibration/` holds 384 sprites of sprite32 1.0 (4 prompts per group by hash of the
id, seeds 0-7) labelled by hand from 8x sheets (`labels.jsonl`; `labels.html` shows them for correction and
exports the file; `bench_hit.py agree` compares a judge with them). 77% of them are hits. Agreement on
hit / miss:

| Judge | View | Accuracy | Precision | Recall |
|-------|------|----------|-----------|--------|
| Qwen3.5-9B | 1 sprite, white + dark, 8x | **0.909** | 0.922 | 0.963 |
| Qwen3.5-9B | 1 sprite, white only | 0.872 | 0.913 | 0.922 |
| Qwen3.5-9B | 1 sprite, 16x | 0.859 | 0.906 | 0.912 |
| Qwen3.5-9B | 4 / 8 / 16 sprites per picture | 0.885 / 0.898 / 0.904 | | |
| Qwen3-VL-8B-Instruct | 1 sprite | 0.875 | 0.940 | 0.895 |
| gemma-4-12B-it | 1 sprite | 0.878 | 0.919 | 0.922 |
| claude-sonnet-5-5 (CLI) | 8 / 16 per picture | 0.885 / 0.893 | 0.947 / 0.941 | 0.902 / 0.919 |
| claude-sonnet-5-5 (CLI) | 1 sprite (96 of the 384) | 0.865 | 0.929 | 0.890 |

One standard error is 0.015, so the judges and the layouts are not separated; the local model is the default
because it is frozen, free and repeats (the same answers on a second run without the cache). Grids did not
cost accuracy, they only save requests, which a local judge does not need. Per group the default judge
agrees on 0.91-1.00 except `spatial` 0.78 (it accepts objects that are not there: precision 0.77), `ui` 0.78
(too strict on tiles: recall 0.71), `bare` 0.81 and `action` 0.84. By kind of question: subject 0.93,
attribute 0.95, count 0.88, relation 0.78, action 0.88, text 0.98, complete 0.94. It calls 80% hits where
the labels have 77%. The labels are one annotator's and saw the prompt; the judge does not.

### Running it

```sh
python scripts/bench_hit.py sample RUN_DIR --out outputs/benchmark/hit/NAME    # GPU, 20 min
python scripts/bench_hit.py judge outputs/benchmark/hit/NAME                   # GPU with 22 GB free, 40 min
python scripts/bench_hit.py score outputs/benchmark/hit/NAME                   # metric lines, summary.json, sheets/
python scripts/bench_hit.py pixels outputs/benchmark/hit/NAME                  # no judge
```

`score --seed_range 0 8` scores a subset of seeds. `sheets/sheet_<group>.png` has a row per prompt and a
column per seed, framed green for a hit and red for a miss, with a yellow dot where the style is wrong. Keep
the judge's batch size (4): padding can flip an answer in bf16.

### sprite32 1.0 (500k, EMA 0.99998), 2026-11-25

`hit` **0.793** (95% interval over prompts 0.762-0.823), `hit_any` 0.954, `hit_best_of_4` 0.909,
`hit_best_of_8` 0.937.

| common | rare | style | binding | count | spatial | action | character | bare | ui | notext | tricky |
|--------|------|-------|---------|-------|---------|--------|-----------|------|----|--------|--------|
| 0.976 | 0.548 | 0.948 | 0.941 | 0.509 | 0.680 | 0.824 | 0.923 | 0.898 | 0.730 | 0.704 | 0.840 |

- `subject_ok` 0.840, `attribute_ok` 0.886, `relation_ok` 0.736, `action_ok` 0.845, `complete` 0.999.
- Counts by number, 1 to 6: 0.990, 0.708, 0.509, 0.635, 0.094, 0.042.
- `no_text_violations` 0.099 of the sprites that should carry no writing; 31% of those prompts have one.
- `style_ok` 0.960 (pixel art 0.956, the others 0.97-1.00), `hit_and_style` 0.775. Without a style word the
  model does not draw pixel art: `bare_pixel_art_share` 0.049, `unstyled_pixel_art_share` 0.153.
- **Noise.** Seeds 0-7 score 0.795 and seeds 8-15 0.791. Between two 16-seed runs of one model the standard
  deviation of the difference is 0.005 overall and 0.01-0.025 per group, so 0.01 overall or 0.05 in a group is
  a real difference between models; the interval over prompts above is for another prompt set, not for that.

`pixels`, samples asked for pixel art (3,024) against the holdout's native 32x32 pixel art (691):

| | colours (median) | 16 colours or fewer | half-transparent pixels | orphan colours | crisp | hard edges |
|---|---|---|---|---|---|---|
| real pixel art | 8 | 69% | 4.2% | 7.4% | 75% | 92% |
| sprite32 1.0, "pixel art" prompts | 104 | 1.8% | 9.5% | 21% | 7.5% | 96% |
| sprite32 1.0, no style named | 415 | 0.2% | 32% | 65% | 0.4% | 15% |

Orphan colours are opaque pixels whose colour fewer than 3 pixels have; crisp is at most 2% half-transparent
and 10% orphan pixels. The model gets the edges of pixel art and not its palette. 7% of the samples
outside the `ui` group have an opaque background (all four corners; real pixel art 0.3%).

### sprite32 1.1 (600k), 2026-11-27

Hit rate with the settings of the 1.0 run above (EMA 0.99998, Heun, 35 steps), `llm_short_fix` on (a one-token
prompt gets an article; without it `hit` is 0.853 and `bare` 0.438, every other group the same):

| | hit | common | rare | count | spatial | action | bare | ui | notext | unwanted text |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.793 | 0.976 | 0.548 | 0.509 | 0.680 | 0.824 | 0.898 | 0.730 | 0.704 | 9.9% |
| 1.1 | 0.899 | 0.984 | 0.734 | 0.912 | 0.940 | 0.893 | 0.967 | 0.743 | 0.904 | 2.2% |

95% interval of `hit` over prompts: 0.879-0.919 (1.0: 0.762-0.823). `hit_any` 0.978, `hit_best_of_4` 0.967.

The export benchmark (EMA 0.9999, Heun, 20 steps, 10,000 samples): FID 8.15 / 8.56 long / short (1.0: 6.83 /
7.47), CLIP score 26.91 / 26.45, `text_exact` 73.9%, `text_site_exact` 66.6%, `text_typed_exact` 70.1%,
`copy_train_near` 2.9% (against the 1.0 training images only: `bench_extra.py` still reads `data_v13`).
147,140 training captions of 1.1 were edited (`scripts/merge_v15.py`: size tags, "pixel art" taken off smooth
images, backgrounds named) and the held-out captions were not. With the same edits applied to the held-out
captions (584 of 5,000 change) the FID is 7.00 / 7.55, so most of the gap to 1.0 is the caption style.
