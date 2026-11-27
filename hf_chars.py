"""Character tokens for the string a sprite should spell (config: char_tokens = how many, 0/absent = off).

The frozen LLM gives the UNet subword states, which name a string without spelling it: at 500k steps sprite32 1.0
wrote held-out strings one character off ("HEEP" for "HELP") about as often as it got them right. With char_tokens
the string is also given character by character: find_text() takes it out of the caption, char_ids() turns it into
ids, and hf_common.CharTokens (inside the TextAdapter) turns those into extra cross-attention tokens.

The string is always taken from the caption, in training and in sampling alike, so the model never sees characters
that the prompt would not also give it. scripts/gen_rendered_text.py --v2 writes its captions so that find_text()
returns the rendered string for every one of them.

The ids travel inside the text encoder's (ctx, mask, pooled) result, so nothing between the text encoder and the
UNet has to know about them: hf_text.LLMText appends char_tokens rows to ctx whose first element is the id, and
TextAdapter.forward cuts them off again. Ids are below 128, exact in fp16 and bf16.

torch is imported inside the functions that need it: scripts/gen_rendered_text.py uses find_text() without it.
"""

import re

N_IDS = 97  # 0 = no character, 1..95 = printable ASCII (space..~), 96 = any other character
MAX_WORDS = 4

_QUOTED = [re.compile(r'"([^"\n]{1,40})"'), re.compile(r"“([^”\n]{1,40})”"),
           # single quotes only where they cannot be apostrophes: opened after a space or at the start,
           # closed before a space, punctuation or the end
           re.compile(r"(?:^|(?<=[\s(]))'([^'\n]{1,40})'(?=$|[\s,.;:!?)])")]
# Without quotes a string is only taken after one of these words, and only if it looks like a literal
# (_literal), so that "a text document icon" or "the number of coins" give nothing.
_AFTER = re.compile(r"\b(?:says|saying|reads|reading|labelled|labeled|marked|spells|spelling|text|word|words|"
                    r"letter|letters|number|numeral|digit|digits|characters)\s+", re.I)
# After these the following words are the string whatever their case ("a sign that says hello"), up to a
# comma, a full stop or one of _STOP.
_SAYS = re.compile(r"\b(?:says|saying|that reads|labelled|labeled|spells|spelling|the word)\s+", re.I)
_STOP = {"in", "on", "with", "and", "at", "inside", "over", "against", "written", "above", "below", "under",
         "of", "for", "is", "to", "that", "from", "the", "a", "an"}
_TRAIL = ",.;"


def _literal(token):
    """A token that is written out rather than described: no lowercase letters ("HELP!", "42", "$15"), or
    letters next to digits ("x7", "3rd", "Lv.5")."""
    if not token or not all(33 <= ord(c) <= 126 for c in token):
        return False
    return not any(c.islower() for c in token) or any(c.isdigit() for c in token)


def _run(tokens, ok):
    """The leading tokens that pass ok(), at most MAX_WORDS; a token ending in , . ; ends the run."""
    out = []
    for tok in tokens[:MAX_WORDS]:
        core = tok.rstrip(_TRAIL)
        if not core or not ok(core):
            break
        out.append(core)
        if core != tok:
            break
    return " ".join(out)


def find_text(caption):
    """The string a caption asks to be written, or None. In order: the first quoted string ("..." or '...');
    the words after says / saying / that reads / labelled / spells / the word, up to punctuation or a
    preposition; a literal-looking run (capitals, digits, symbols) after text / word / letters / number etc."""
    for pat in _QUOTED:
        m = pat.search(caption)
        if m and m.group(1).strip():
            return m.group(1).strip()
    m = _SAYS.search(caption)
    if m:
        got = _run(caption[m.end():].split(), lambda t: t not in _STOP)
        if got:
            return got
    for m in _AFTER.finditer(caption):
        got = _run(caption[m.end():].split(), _literal)
        if got:
            return got
    return None


def char_ids(captions, n):
    """(B, n) LongTensor of character ids of find_text(caption), 0-padded; strings longer than n are cut."""
    import torch
    ids = torch.zeros(len(captions), n, dtype=torch.long)
    for i, c in enumerate(captions):
        s = find_text(c) if c else None
        if s:
            codes = [ord(ch) - 31 if 32 <= ord(ch) <= 126 else N_IDS - 1 for ch in s[:n]]
            ids[i, : len(codes)] = torch.tensor(codes)
    return ids


def pack(ctx, mask, ids):
    """Append the ids to a text encoder's (ctx, mask) as extra rows (see the module docstring)."""
    import torch
    tail = ctx.new_zeros(ctx.shape[0], ids.shape[1], ctx.shape[2])
    tail[:, :, 0] = ids.to(ctx.device, ctx.dtype)
    return torch.cat([ctx, tail], 1), torch.cat([mask, (ids > 0).to(mask.device, mask.dtype)], 1)


def unpack(ctx, mask, n):
    """Inverse of pack: (ctx, mask) of the text tokens, and the ids (B, n)."""
    return ctx[:, :-n], mask[:, :-n], ctx[:, -n:, 0].float().round().long()
