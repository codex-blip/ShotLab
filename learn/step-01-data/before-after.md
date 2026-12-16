# Before and after: Step 1

Before this step there was no model, so this is the starting line. The three chances were picked by the rule written in
Step 0 (fixed random seed, one per distance band) and stay the same for the whole project. Scores: `reports/three-chances.csv`.

| Chance | v0 says | What happened | Would a fan agree? |
|---|---|---|---|
| **Close.** Jonathan Tah heads a corner from 9 metres. Leverkusen against Hoffenheim, March 2024. | 14% | No goal | Probably too high. It was a header in a crowd, and v0 sees neither. |
| **Middle.** Daniel James shoots from 16 metres, right of centre. Wales against Denmark, Euro 2020. | 11% | No goal | Too high again. Many Danish defenders were between him and the goal. |
| **Far.** Philippe Coutinho tries from 25 metres. Barcelona against Valencia, December 2020. | 3% | No goal | Yes. Long shots rarely go in. |

All three missed. That does not make v0 wrong: at 14%, 11% and 3%, three misses are the most likely result.

## Claude's ten guesses against v0

| # | Chance | Guess | v0 |
|---|---|---|---|
| 1 | Tap-in, goalkeeper beaten | 0.80 | 0.51 |
| 2 | One-on-one | 0.35 | 0.13 |
| 3 | Header, two defenders tight | 0.10 | 0.19 |
| 4 | Long shot | 0.03 | 0.03 |
| 5 | Tight angle | 0.06 | 0.07 |
| 6 | Winger cutting inside | 0.04 | 0.04 |
| 7 | Free kick over the wall | 0.07 | 0.04 |
| 8 | Volley through a crowd | 0.05 | 0.11 |
| 9 | Free header, goalkeeper out of position | 0.50 | 0.22 |
| 10 | Rebound, goalkeeper on the ground | 0.45 | 0.16 |

They agree where position is the whole story (4, 5, 6). They disagree most where the goalkeeper is beaten (1, 2, 9, 10) or the
box is crowded (3, 8). Those are exactly the things v0 cannot see. There is no true answer here: the chances are invented.
