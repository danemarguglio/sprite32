# The sample sheet of sprite32 1.1

`samples-1.1.png` is sprite32 1.1 at 35 steps, shown at 4x over white, with guidance 3 and quality 5, which
are the defaults of `hf_sample.py`. The prompts are the 48 of the 1.0 sheets (`samples.md`), in the same
places, so the three sheets can be compared square by square.

These are picked, not typical. Each prompt was drawn with seeds 1 to 16 and one seed was chosen by eye. The
16 candidates of a prompt were drawn in one batch and the chosen seed was then drawn again on its own, which
is what the command below does; a sprite drawn alone can differ a little from the same seed drawn in a batch,
and the sheet shows the ones drawn alone. None of the picks is a near-copy of a training image: against all
2,642,962 images of the 1.1 training folder the closest is at RMSE 24 on the 0-255 scale, and the benchmark
counts 10 or less as a copy.

To redraw one:

```sh
python hf_sample.py weights/sprite32-1.1 --n 1 --seed 10 --out wizard.png \
    --prompts "pixel art wizard in a purple robe holding a staff"
```

| Row | Column | Prompt | Seed, 1.1 | Seed, 1.0 |
|---:|---:|---|---:|---:|
| 1 | 1 | pixel art wizard in a purple robe holding a staff | 10 | 9 |
| 1 | 2 | pixel art treasure chest with gold coins | 14 | 5 |
| 1 | 3 | glossy 3D rocket icon | 5 | 3 |
| 1 | 4 | pixel art green frog | 6 | 11 |
| 1 | 5 | red stop sign that reads "STOP", pixel art | 1 | 12 |
| 1 | 6 | pixel art green slime monster | 2 | 4 |
| 1 | 7 | blue diamond gem, game icon | 1 | 6 |
| 1 | 8 | face with tears of joy emoji | 13 | 6 |
| 2 | 1 | pixel art battle axe with a double blade | 1 | 2 |
| 2 | 2 | pixel art floating eyeball monster with tentacles | 13 | 12 |
| 2 | 3 | pixel art cobblestone tile | 6 | 6 |
| 2 | 4 | pixel art button that reads PLAY, navy blue | 2 | 6 |
| 2 | 5 | cute orange fox, flat cartoon | 9 | 8 |
| 2 | 6 | pixel art gold crown with jewels | 12 | 11 |
| 2 | 7 | glossy blue globe icon | 2 | 2 |
| 2 | 8 | green rounded play button | 5 | 10 |
| 3 | 1 | A pixel art sprite of a dwarf with a long orange beard and a horned iron helmet, holding a hammer. He has a black outline and faces forward on a transparent background. | 2 | 10 |
| 3 | 2 | red health potion in a round glass flask, game item | 2 | 8 |
| 3 | 3 | A stylized image depicts a sunflower against a dark green background. The sunflower has bright yellow petals forming a roughly circular shape around a dark brown circular center. | 2 | 7 |
| 3 | 4 | gold circle badge labelled 777, pixel art | 1 | 13 |
| 3 | 5 | pixel art robot, gray with red eyes | 16 | 13 |
| 3 | 6 | pixel art hamburger | 8 | 13 |
| 3 | 7 | flat camera icon | 2 | 7 |
| 3 | 8 | pixel art lava tile | 2 | 9 |
| 4 | 1 | butterfly with blue wings | 10 | 3 |
| 4 | 2 | pixel art treasure chest monster with teeth | 1 | 1 |
| 4 | 3 | golden key, game item | 6 | 11 |
| 4 | 4 | wooden sign on a post saying 'SHOP' | 1 | 3 |
| 4 | 5 | smiling sun emoji, glossy 3D style | 1 | 11 |
| 4 | 6 | flat cloud icon with rain drops | 7 | 16 |
| 4 | 7 | pixel art vampire with a black cape | 3 | 3 |
| 4 | 8 | pixel art checkbox with a green check mark | 8 | 10 |
| 5 | 1 | pixel art bomb with a lit fuse | 2 | 4 |
| 5 | 2 | green baby dragon sprite, pixel art | 8 | 15 |
| 5 | 3 | tiny black text HELP on cyan background, pixel font | 5 | 5 |
| 5 | 4 | brown owl, cartoon clip art | 2 | 3 |
| 5 | 5 | pixel art spell book with a purple cover | 7 | 2 |
| 5 | 6 | green alien face emoji | 1 | 2 |
| 5 | 7 | A glossy 3D-rendered orange basketball with black seams, on a transparent background. | 1 | 11 |
| 5 | 8 | pixel art fire elemental monster | 2 | 6 |
| 6 | 1 | pixel text 'FIRE' in orange | 1 | 7 |
| 6 | 2 | pixel art cactus in a clay pot | 2 | 3 |
| 6 | 3 | pixel art cherries | 2 | 7 |
| 6 | 4 | A top-down pixel art tile of green grass with small yellow flowers. | 5 | 10 |
| 6 | 5 | party popper emoji | 2 | 13 |
| 6 | 6 | "START" button, cream with brown outline | 1 | 5 |
| 6 | 7 | black line icon of a shopping cart | 5 | 3 |
| 6 | 8 | pixel art hourglass | 7 | 10 |

Row 5, column 3 uses the prompt of the 1.0 sheet. 1.0 fast has another word there (`samples.md`).
