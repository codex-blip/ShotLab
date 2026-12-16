# Decision report

| No. | Step | Decision | Status |
|---|---|---|---|
| D-001 | 0 | Predict the goal probability of a single shot | taken |
| D-002 | 0 | Use StatsBomb Open Data | taken |
| D-003 | 0 | Expect log loss to be the main metric, confirm in Step 5 | taken |
| D-004 | 0 | Leave out penalties | taken |
| D-005 | 0 | Use Python 3.13, not the machine's default 3.15 | taken |
| D-006 | 0 | Invent the ten guess chances and give them full coordinates | taken |
| D-007 | 0 | Keep raw StatsBomb records out of everything we commit or publish | taken |
| D-008 | 0 | Claude fills in the ten guesses, labelled as Claude's | taken |

## D-001: Predict the goal probability of a single shot
Step: 0          Status: taken
Question:        What should the model predict? Everything else depends on this.
Options:         (a) goal probability per shot; (b) goal or no goal; (c) match result; (d) goals per team
Chosen:          (a), as the plan sets out.
Evidence:        Judgement. The notebook's invented five-shot example shows why (b) loses information: two
                 models with equal accuracy (80%) have Brier scores of 0.0937 and 0.1700.
Why not others:  (b) says "no goal" for almost every shot. (c) has one label per match, so far less data.
                 (d) hides which chances were good.
Cost or risk:    We ignore dangerous attacks that end without a shot.
Would change if: The question became "who wins?" or "how dangerous was this attack?"
In simple words: Most shots miss, so a yes/no answer is nearly always "no". A probability tells a good chance
                 from a bad one even when both miss.

## D-002: Use StatsBomb Open Data
Step: 0          Status: taken
Question:        Which data can support this model, legally and free of charge?
Options:         (a) StatsBomb Open Data; (b) scraped shot data from a website; (c) paid data; (d) simulated data
Chosen:          (a), as the plan sets out.
Evidence:        Checked on 2026-12-16 from the repository's match lists: 3,961 matches, 2,651 men's and 1,310
                 women's. The licence (last updated 8 September 2023) was read in full. That script was a
                 one-off; Step 1 recounts with committed code.
Why not others:  (b) has unclear rights and usually no player positions. (c) costs money. (d) can only teach us
                 what we put in.
Cost or risk:    Not a random sample: many seasons contain only one club's matches. Non-commercial use only, and
                 StatsBomb may withdraw access at any time.
Would change if: A free source offered player positions for full recent seasons.
In simple words: It is free, it shows where the defenders and goalkeeper stood, and it includes a professional
                 model's score to compare against. The price is a lot of Barcelona.

## D-003: Expect log loss to be the main metric, confirm in Step 5
Step: 0          Status: taken
Question:        How do we score a probability when we only ever see goal or no goal?
Options:         (a) log loss; (b) Brier score; (c) AUC; (d) accuracy
Chosen:          (a), provisionally. Step 5 tests the alternatives properly.
Evidence:        Judgement, plus arithmetic. If a shot rated 1% goes in, log loss charges -ln(0.01) = 4.61 while
                 the Brier score charges 0.98, close to its maximum of 1.
Why not others:  (b) is a sound choice, but is gentler on confident mistakes about rare events. (c) checks only
                 the order of shots, so doubling every probability would go unnoticed. (d) rewards always
                 saying "no goal".
Cost or risk:    One very confident mistake can dominate the average, and the unit is hard to picture.
Would change if: Step 5 shows a few extreme shots decide our comparisons.
In simple words: We want probabilities that mean what they say. Log loss punishes a model hardest when it was
                 sure and wrong.

## D-004: Leave out penalties
Step: 0          Status: taken
Question:        Should penalties be training and test shots like any other?
Options:         (a) exclude; (b) include; (c) include with a penalty flag
Chosen:          (a), as the plan sets out.
Evidence:        Judgement. Effect on the score: not measured yet.
Why not others:  (b) mixes two different problems. (c) works, but every model gets the penalties right for free,
                 which makes all of them look better.
Cost or risk:    Team totals in Match Story must say that penalties are missing or add them separately.
Would change if: We wanted one number for a team's whole match.
In simple words: Every penalty is the same kick from the same spot. Including them would flatter the score
                 without teaching the model anything about open play.

## D-005: Use Python 3.13, not the machine's default 3.15
Step: 0          Status: taken
Question:        Which Python can install every library the plan needs?
Options:         (a) 3.15, the machine's default; (b) 3.14; (c) 3.13
Chosen:          (c). The project accepts 3.13 and 3.14.
Evidence:        Checked on 2026-12-16 with `uv pip compile --only-binary :all:`. On 3.15 CatBoost (1.2.10) had
                 no prebuilt package. On 3.13 and 3.14 each of the 11 libraries checked resolved, and on 3.13
                 they also resolved together.
Why not others:  (a) breaks Step 8. (b) would also work; 3.13 is the more established choice.
Cost or risk:    We miss newer language features, none of which we need.
Would change if: CatBoost ships for 3.15 and we need something from it.
In simple words: One library we need in Step 8 does not support the newest Python yet, so we pinned a version
                 that supports everything.

## D-006: Invent the ten guess chances and give them full coordinates
Step: 0          Status: taken
Question:        Which chances should the owner guess, and how can every later version score them?
Options:         (a) text only; (b) real shots from the data; (c) invented chances with coordinates
Chosen:          (c). Each has shooter, defenders, goalkeeper, body part and situation.
Evidence:        Judgement. A test checks that the stated distance matches the coordinates within 0.5 m.
Why not others:  (a) cannot be scored by a model. (b) would copy raw records into git, and a remembered goal
                 would spoil the guess.
Cost or risk:    There is no true answer. We can compare guesses with models, not say who was right.
Would change if: We wanted to measure the owner's forecasting skill, which needs real outcomes.
In simple words: I guessed the same ten pictures that every model scores. They are made up, so nobody could
                 remember the result.

## D-007: Keep raw StatsBomb records out of everything we commit or publish
Step: 0          Status: taken
Question:        What does the licence allow us to show?
Options:         (a) ignore only `data/`; (b) also keep raw rows out of notebooks, reports, API and app;
                 (c) publish nothing
Chosen:          (b). We publish charts, averages and our own model's numbers.
Evidence:        The user agreement, clause 1.2.1, bans providing the data "to any external or third party".
                 The introduction allows sharing analysis and conclusions. Clause 1.4 requires the StatsBomb logo.
Why not others:  (a) misses that an executed notebook can print raw rows into git. (c) is stricter than the
                 agreement asks.
Cost or risk:    Our reading, not legal advice. Whether Match Story may show StatsBomb's xG per shot is still
                 open, and will be asked before it is built.
Would change if: StatsBomb gives written permission or changes the terms.
In simple words: We can share what we learned from the data, but not the data itself. That includes tables
                 hiding inside notebooks.

## D-008: Claude fills in the ten guesses, labelled as Claude's
Step: 0          Status: taken
Question:        The owner chose not to guess. Should the guess column stay empty?
Options:         (a) leave it empty; (b) Claude fills it in under the owner's name; (c) Claude fills it in with a
                 `guessed_by` column
Chosen:          (c), at the owner's request.
Evidence:        Judgement. The guesses were written before any model existed, without looking anything up.
Why not others:  (a) is not what the owner asked for. (b) would be dishonest.
Cost or risk:    The comparison in Step 15.3 is no longer "a fan against the models". Claude has read about
                 expected goals, so its guesses are not an ordinary fan's gut feeling.
Would change if: The owner writes their own guesses. Those replace the number and the name in `guessed_by`.
In simple words: The guesses are the AI's, not mine, and the file says so.
