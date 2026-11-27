#!/usr/bin/env python3
"""Turns what a person types into a prompt that looks like a training caption.

The model was trained on captions that name a style and spell the subject out ("pixel art brown dog sprite",
"red remote control with antenna, pixel art"). A typed prompt usually does neither: "a dog" comes out as soft
clip art, and a rare subject drawn as pixel art loses the part that makes it recognisable. Three ways to close
the gap, cheapest first:

  style   rules only: "pixel art" is put in front when the prompt names no style. Nothing else changes.
  llm     the Qwen3-4B that the sampler already holds as its frozen text encoder writes the caption, from a
          system prompt and a few real training captions (FEWSHOT). It is the bare encoder (AutoModel); the
          output embedding of Qwen3 is tied to the input embedding, so the next token is read off the last
          hidden state with the embedding matrix and no second copy of the weights is loaded.
  claude  the same instructions through the local `claude` CLI (scripts/vlm_curate.py's convention). A
          reference for how much a stronger writer would add; nothing in the sampler uses it.

Measured 2026-11-25 on sprite32 1.0 with scripts/bench_hit.py (231 prompts x 8 seeds, hit rate 77.7% as typed):
style 77.5%, llm short 80.2%, llm long 80.7% (+3.0, interval -0.8 to +6.9: not clear of zero). What `style`
changes is the look: sprites of prompts that name no style measured as pixel art go from 19% to 93%. The LLM's
gain is on rare subjects (61% -> 73%); it costs on prompts that say which way something faces, and Qwen3-4B
sometimes picks odd colours ("pink burger") that the model then draws faithfully.

Target forms, as in the training set: short (under 12 words) or long (one or two sentences, under 40 words:
the text encoder reads 63 tokens).

What a rewrite may not do is checked in code after the model has answered (`broke`), and a rewrite that fails
falls back to `style`: every colour and number the person gave is still there, no lettering is asked for that
the person did not ask for, and the length fits. A prompt that asks for rendered text (a quoted string, "says",
"the word") never goes to a model: the string has to reach the sampler exactly as typed.

  python scripts/prompt_rewrite.py --mode style "a dog" "saxophone emoji"
  python scripts/prompt_rewrite.py --mode llm --form long "narwhal" "pixel art four gold coins in a row"
"""

import argparse
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

STYLE = re.compile(r"\bpixel|\b(8|16)[- ]?bit\b|\bemoji|\bflat\b|\bvector\b|\b3d\b|\bisometric\b|\bline (icon|art)\b"
                   r"|\boutlined?\b|\bglyph\b|\bcartoon|\bclip ?art\b|\brealistic\b|\bphoto|\bhand[- ]drawn\b"
                   r"|\bsketch|\bwatercolou?r\b|\bglossy\b|\blow[- ]poly\b|\bvoxel\b|\bsilhouette\b|\blogo\b", re.I)
WANTS_TEXT = re.compile(r"[\"“”]|'[^']+'|\bsays?\b|\bsaying\b|\b(the )?(word|text|letters?|number|digits?)\b"
                        r"|\b(that )?reads?\b|\blabell?ed\b|\bwritten\b|\bspell(s|ed|ing)\b", re.I)
LETTERING = re.compile(r"[\"“”]|\b(text|word|words|letter|letters|lettering|says|reads|label|labelled|labeled"
                       r"|written|caption)\b", re.I)
COLOURS = ("red orange yellow green blue purple violet pink brown black white gray grey gold golden silver "
           "cyan teal magenta navy tan cream beige maroon turquoise lime indigo bronze copper").split()
NUMBERS = "one two three four five six seven eight nine ten eleven twelve".split()
SAME = {"grey": "gray", "gray": "grey", **{w: str(i) for i, w in enumerate(NUMBERS, 1)},
        **{str(i): w for i, w in enumerate(NUMBERS, 1)}}  # "4 stars" -> "four stars" keeps the count

SYSTEM = {
    "short": "You rewrite what a person typed into a caption for a 32x32 sprite generator, in the style of the "
             "examples. Keep every colour, number, position and art style the person gave. If no art style is "
             "named, make it pixel art. Name the one or two visible parts that make the subject recognisable at "
             "a tiny size, such as a unicorn's single horn or a trumpet's flared bell. Do not add other objects, "
             "and never add text or letters. Reply with the caption only, under 12 words.",
    "long": "You rewrite what a person typed into a caption for a 32x32 sprite generator, in the style of the "
            "examples. Keep every colour, number, position and art style the person gave. If no art style is "
            "named, make it pixel art. Describe the subject, its colours and the visible parts that make it "
            "recognisable at a tiny size, such as a unicorn's single horn or a trumpet's flared bell, then the "
            "style and the background (transparent unless the person asks for another). Do not add other "
            "objects, and never add text or letters. Reply with the caption only: one or two plain sentences, "
            "under 40 words.",
}
# (typed, short caption, long caption): the captions are training captions, the typed side is how a person
# would have asked for that image.
FEWSHOT = [
    ("helmet", "pixel art steel knight helmet",
     "A pixel art steel knight's great helm with eye slits and a visor, shaded in grays. White background."),
    ("a whale", "gray blue whale, pixel art sprite",
     "A small gray whale with cyan highlights and dark outline, pixel art sprite on a transparent background."),
    ("three sapphires", "three blue sapphire gems, pixel art",
     "Three sparkling blue faceted sapphire gems of different sizes with dark shadows, pixel art on a transparent "
     "background."),
    ("dinosaur emoji", "green long-neck dinosaur emoji",
     "A green sauropod dinosaur with a long neck and tail, yellow belly, in emoji style on a transparent background."),
    ("red remote control", "red remote control with antenna, pixel art",
     "A red and black remote control with an antenna that has a blue tip, plus a small screen. Pixel art on a "
     "transparent background."),
    ("peasant facing left", "purple-haired peasant man facing left, pixel art",
     "Pixel art sprite of a purple-haired peasant man in a brown-red tunic, facing left. Transparent background."),
    ("kiln", "gray stone kiln with fire inside, pixel art",
     "A gray dome-shaped stone kiln with orange fire glowing in its opening, in pixel art with a black outline on a "
     "transparent background."),
    ("flat redo icon", "dark gray curved redo arrow icon",
     "A solid dark gray arrow curving up and to the right, like a redo or forward icon. Flat style on a "
     "transparent background."),
    ("electric guitar", "brown electric guitar, pixel art",
     "A reddish-brown electric guitar with a dark gray neck lying diagonally, in pixel art style on a transparent "
     "background."),
    ("five bees", "five small bees flying, pixel art",
     "Five small orange and brown striped bees with beige wings, spread across a transparent background. Pixel art."),
]
MAX_WORDS = {"short": 16, "long": 45}  # a little over what the instructions ask for


def wants_text(prompt):
    return bool(WANTS_TEXT.search(prompt))


def add_style(prompt, suffix=False):
    """`prompt` with "pixel art" when it names no style: in front (after a leading article), or as ", pixel art"
    at the end, which is the more common place in the short training captions."""
    prompt = " ".join(prompt.split())
    if not prompt or STYLE.search(prompt):
        return prompt
    if suffix:
        return f"{prompt.rstrip('.')}, pixel art"
    return "pixel art " + re.sub(r"^(a|an|the)\s+", "", prompt, flags=re.I)


def broke(typed, caption, form):
    """Why `caption` is not an allowed rewrite of `typed`, or None."""
    low, src = caption.lower(), typed.lower()
    words = set(re.findall(r"[a-z0-9]+", low))
    for w in re.findall(r"[a-z0-9]+", src):
        if (w in COLOURS or w in NUMBERS or w.isdigit()) and w not in words and SAME.get(w) not in words:
            return f"dropped {w!r}"
    if LETTERING.search(caption) and not LETTERING.search(typed):
        return "asks for lettering"
    if not caption or len(caption.split()) > MAX_WORDS[form]:
        return "length"
    if STYLE.search(typed) and not re.search(r"\bpixel", src) and re.search(r"\bpixel", low):
        return "changed the style"
    return None


def clean(reply):
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    reply = " ".join((reply.strip().splitlines() or [""])[0].strip().strip('"').split())
    if len(re.findall(r"pixel art", reply, flags=re.I)) > 1:  # "pixel art key, pixel art": keep the first
        m = re.search(r"pixel art", reply, flags=re.I)
        reply = reply[:m.end()] + re.sub(r",? *(in )?pixel art( style)?", "", reply[m.end():], flags=re.I)
    return reply


def chat(typed, form):
    k = 1 if form == "short" else 2
    msgs = [{"role": "system", "content": SYSTEM[form]}]
    for ex in FEWSHOT:
        msgs += [{"role": "user", "content": ex[0]}, {"role": "assistant", "content": ex[k]}]
    return msgs + [{"role": "user", "content": typed}]


def qwen_generate(enc, chats, max_new=72):
    """Greedy replies of hf_text.LLMEncoder's model to a batch of chats. enc.model is the bare Qwen3Model, whose
    last hidden state is already normalised; the tied head is the embedding matrix."""
    import torch
    tok, model = enc.tokenizer, enc.model
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for m in chats]
    tok.padding_side = "left"  # generation continues from the last position
    try:
        batch = tok(texts, return_tensors="pt", padding=True).to(model.device)
    finally:
        tok.padding_side = "right"  # what LLMEncoder relies on
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    head = model.get_input_embeddings().weight
    ids, mask, past = batch.input_ids, batch.attention_mask, None
    kv = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"  # renamed in 5.x
    done = torch.zeros(len(chats), dtype=torch.bool, device=ids.device)
    new = []
    with torch.no_grad():
        for _ in range(max_new):
            out = model(input_ids=ids, attention_mask=mask, use_cache=True, **{kv: past})
            past = getattr(out, kv)
            ids = (out.last_hidden_state[:, -1] @ head.T).argmax(-1, keepdim=True)
            done |= torch.isin(ids[:, 0], torch.tensor(sorted(stop), device=ids.device))
            new.append(ids.masked_fill(done[:, None], tok.pad_token_id))
            if done.all():
                break
            mask = torch.cat([mask, torch.ones_like(ids)], 1)
    return tok.batch_decode(torch.cat(new, 1), skip_special_tokens=True)


def claude_generate(chats, model="claude-sonnet-5"):
    """One `claude -p` call per chat: no tools, settings or saved session. The few-shot goes into the message."""
    out = []
    for msgs in chats:
        shots = "\n".join(f"typed: {a['content']}\ncaption: {b['content']}"
                          for a, b in zip(msgs[1:-1:2], msgs[2:-1:2]))
        r = subprocess.run(["claude", "-p", "--model", model, "--tools", "", "--system-prompt", msgs[0]["content"],
                            "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
                            "--disable-slash-commands"],
                           input=f"{shots}\ntyped: {msgs[-1]['content']}\ncaption:", capture_output=True,
                           text=True, timeout=300, cwd="/tmp")
        out.append(r.stdout)
    return out


def rewrite(prompts, mode="style", form="short", text=None, report=None, batch=8):
    """The prompts to sample from. mode: none | style | llm | claude. text: the sampler's hf_text.LLMText, whose
    Qwen does the writing for mode llm (None: one is loaded). report: a list that gets one dict per prompt with
    the model's raw answer and why it was not used, if it was not."""
    prompts = [" ".join(p.split()) for p in prompts]
    floor = prompts if mode == "none" else [add_style(p) for p in prompts]
    out, todo = list(floor), []
    if mode in ("llm", "claude"):
        todo = [i for i, p in enumerate(prompts) if p and not wants_text(p)]
    replies = []
    if todo and mode == "llm":
        # only a stock Qwen can write: the fast model's encoder is a fine-tuned stand-in, so Qwen3-4B is loaded
        # next to it (8 GB more)
        stock = str(getattr(text, "spec", {}).get("model", "")).startswith("Qwen/")
        enc = text._llm() if stock else load_qwen()
        for i in range(0, len(todo), batch):
            replies += qwen_generate(enc, [chat(prompts[j], form) for j in todo[i:i + batch]])
    elif todo:
        replies = claude_generate([chat(prompts[j], form) for j in todo])
    why = {}
    for j, reply in zip(todo, replies):
        cap = clean(reply)
        if STYLE.search(prompts[j]) and not re.search(r"\bpixel", prompts[j], re.I):
            # the examples end in "pixel art" and the model copies that onto an emoji or a flat icon
            cap = re.sub(r",? *\b(in )?pixel art( style| sprite)?\b", "", cap, flags=re.I).strip(" ,")
        why[j] = (cap, broke(prompts[j], cap, form))
        if why[j][1] is None:
            out[j] = cap
    if report is not None:
        report.extend({"typed": p, "prompt": out[i], "raw": why.get(i, (None,))[0],
                       "rejected": why[i][1] if i in why else ("text" if mode in ("llm", "claude") else None)}
                      for i, p in enumerate(prompts))
    return out


def load_qwen(name="Qwen/Qwen3-4B", device=None):
    sys.path.insert(0, str(REPO))
    from hf_common import pick_device
    from hf_text import LLMEncoder
    return LLMEncoder(name, device or pick_device())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prompts", nargs="+")
    ap.add_argument("--mode", default="style", choices=["none", "style", "llm", "claude"])
    ap.add_argument("--form", default="short", choices=["short", "long"])
    ap.add_argument("--json", action="store_true", help="one JSON object per prompt, with the raw model answer")
    args = ap.parse_args()
    report = []
    for r in (rewrite(args.prompts, args.mode, args.form, report=report), report)[1]:
        print(json.dumps(r, ensure_ascii=False) if args.json else r["prompt"])


if __name__ == "__main__":
    main()
