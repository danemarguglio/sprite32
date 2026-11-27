# Notice on the training data's licences

This says what the models were trained on and which conditions those works carry. It is not legal advice, and
licence checking was best effort (`DATASHEET.md`).

The sections up to "Trademarks and characters" give the numbers of the training set of sprite32 1.0 and 1.0
fast. sprite32 1.1 was trained on that set plus more; what is added is in the section "sprite32 1.1" at the
end, and what the earlier sections say in practice applies to it as well.

The model weights do not contain the training images, and the images are not distributed with the model.
Whether training on a work makes the weights or the outputs a derivative of it is not settled, and differs
by country. This file therefore states the conditions the sources carry and leaves the conclusion to the user.

## Attribution

149,929 training images are under attribution licences (CC BY 3.0 / 4.0, OGA-BY) and 155,562 under permissive
licences that ask for their notice to be kept. `attribution.tsv.gz` gives the licence, author, title and URL
of every training image, and `SOURCES.md` lists each source with its licence. Together they are the credit
for these works.

## Share-alike and copyleft

118,466 training images (17.9%) are under share-alike or copyleft licences. The larger groups:

| Source | Licence | Images |
|---|---|---:|
| Space Station 13 codebases (tgstation, vgstation13, paradise, shiptest) | CC BY-SA 3.0 | 34,223 |
| OpenGameArt entries under CC BY-SA 3.0 / 4.0 | CC BY-SA | 15,358 |
| Cataclysm: DDA tilesets | CC BY-SA 3.0 / 4.0 | 12,734 |
| Papirus icon theme | GPL-3.0 | 6,140 |
| OpenMoji | CC BY-SA 4.0 | 3,906 |
| Mulberry Symbols | CC BY-SA 4.0 | 3,239 |
| Luanti (Minetest) games and mods | CC BY-SA, LGPL, GPL | 2,699 |
| OpenGameArt entries under GPL-2.0 / GPL-3.0 | GPL | 2,258 |
| Crossfire | GPL-2.0-or-later | 2,039 |
| OpenTTD OpenGFX | GPL-2.0 | 1,364 |
| KDE Oxygen | LGPL-3.0-or-later | 1,265 |

The remaining sources with share-alike or copyleft images are in `SOURCES.md` (176 sources in all).

What this means in practice:

- If a sample closely reproduces one of these images, treat that sample as the original work under its
  licence. About 2% of samples from training captions are near-copies of the caption's own training image
  (`MODEL_CARD.md`); `attribution.tsv.gz` can be searched by source and title.
- If you hold the view that share-alike or copyleft terms reach a model trained on such works, then the
  compatible choices for the weights are the share-alike licences themselves, and the mix of CC BY-SA and
  GPL-family sources has no single licence that satisfies both. A model without that question would be one
  retrained without the 118,466 images.
- The weights are released under Apache-2.0. That does not settle the question above.

## Licences stated but not checked upstream

117,598 images (17.8%) carry the licence that the source or its mirror states, without the upstream page
having been fetched. Nearly all are OpenGameArt entries (CC BY 3.0 / 4.0, CC0, OGA-BY) taken from a mirror
that records each entry's licence, author and URL.

## Trademarks and characters

Some icon sets include product and company logos, and some game art depicts existing characters. The
licences above cover the drawings only.

## sprite32 1.1

The numbers below are for the whole 1.1 training set (2,630,077 images), the 1.0 images included.
`attribution-1.1.tsv.gz` and `SOURCES-1.1.md` are the per-image and per-source records.

### AI-generated images

1,405,308 images (53.4% of the set; 11.5% of what the model was shown in training) are AI-generated sprites
from the dataset [Angais/pixel-art-atlas-1.4m](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m).
Its card says they were made with Krea 2 Turbo and a pixel-art LoRA, dedicates the sprites, captions and
collection to CC0 1.0 to the extent of the rights its author can waive, and says the release does not
override the Krea 2 Community License, its commercial-use provisions or Krea's acceptable use policy.

- That statement is recorded as the card gives it. It was not checked further.
- What the generating model was trained on is not known here, and nothing is claimed about it.
- sprite32 1.0 and 1.0 fast were trained without any AI-generated images.

### Attribution

199,086 images are under attribution licences and 161,597 under permissive licences that ask for their
notice to be kept. That includes 43,705 and 2,967 images that a script composed from such sprites.
`attribution-1.1.tsv.gz` gives the licence, author, title and URL of every image; for a composed image the
attribution column names the sprites it is built from.

### Share-alike and copyleft

267,159 images (10.2% of the set, and 21.8% of the images that are not AI-generated) are under share-alike or
copyleft licences: the 118,466 of 1.0, 69,340 from the sources added in 1.1 and 79,353 composed by a script
from share-alike or copyleft sprites of the 1.0 set. The larger added groups:

| Source | Licence | Images |
|---|---|---:|
| Compositions built from share-alike or copyleft sprites | as the sprites | 73,738 |
| Space Station 13 codebases (Aurora.3, Baystation12, Polaris, burgerstation, Nebula) | CC BY-SA 3.0 | 26,280 |
| Luanti (Minetest) ContentDB packages | CC BY-SA, LGPL, GPL | 25,820 |
| Textless UI shapes carrying a share-alike or copyleft sprite | as the sprite | 5,615 |
| Space Station 14 | CC BY-SA 3.0 / 4.0 | 4,745 |
| Further Cataclysm: DDA tilesets | CC BY-SA 3.0 | 4,477 |
| NetHack and variants | NetHack General Public License | 1,485 |
| Solarus resource packs | CC BY-SA 4.0 | 1,469 |
| Enigma | GPL-2.0-or-later | 1,400 |

The rest are in `SOURCES-1.1.md`. AGPL-licensed media were left out. What the section "Share-alike and
copyleft" above says in practice holds here with these numbers: a model without that question would be one
retrained without the 267,159 images.

### Licences stated but not checked upstream

The same 117,598 images as in 1.0. In addition 54,063 composed images are built from at least one of them.

### Near copies

About 1% of 1.1's samples from training captions are near-copies of the caption's own training image
(`MODEL_CARD.md`). That was measured against the images of the 1.0 set only; samples were not compared with
the images added in 1.1.
