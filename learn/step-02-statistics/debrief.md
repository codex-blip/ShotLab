# Step 2 debrief: which patterns are real?

Numbers come from [notebook.ipynb](notebook.ipynb) and the runs E007 to E014 in `reports/`. Examples marked "invented" are for
checking by hand.

## 1. In one paragraph

We can now say how sure we are of a number. v0's lead over "always say the average" is **not luck**. Headers look as good as shots
with the foot, until you compare the same place: then they score about a third as often. And after 100 shots, we still cannot tell
a good finisher from a lucky one.

## 2. What was done

1. **2.1** Goal rate by distance, by view of the goal and by body part.
2. **2.2** A bootstrap from scratch, redrawing shots or whole matches.
3. **2.3** Headers against feet, overall and from the same squares.
4. **2.4** Training matches against later matches.
5. **2.5** Simulated strikers, then 41 real ones: first 50 shots against the next 50.
6. **Break it:** 100 features made of pure noise.
7. **App:** the Explore page, and intervals on the Scoreboard.

## 3. The ideas behind it

### Idea A: the bootstrap

**1. What it is.** A way to see how much a number would move if we had watched other matches. We cannot, so we reshuffle the ones we have.

**2. A football picture.** Write every match on a card and put the cards in a bag. Draw one, note it, *put it back*, and repeat until you have
as many as you started with. Some matches come up twice, some never. Compute the goal rate. Do all of that 2,000 times.

**3. A tiny worked example** (invented).

| Match | Goals | Shots |
|---|---|---|
| A | 2 | 10 |
| B | 0 | 12 |
| C | 1 | 8 |
| D | 3 | 10 |

The real rate is 6/40 = 15%.

| Redraw | Goals / shots | Rate |
|---|---|---|
| A, A, C, D | 8 / 38 | 21.1% |
| B, B, C, A | 3 / 42 | 7.1% |
| D, B, A, C | 6 / 40 | 15.0% |

With four matches the rate jumps around. That jumping is our uncertainty.

**4. How it works inside.** Add up each match once. Draw matches with replacement. Add up the drawn ones and compute the number. Sort the 2,000
answers and cut 2.5% off each end. What is left is the **95% interval**.

**5. The maths.** For independent shots with goal chance `p`, one shot varies by

```
p(1-p)^2 + (1-p)p^2 = p(1-p)
```

An average of `n` shots varies `n` times less, so its typical error, the **standard error**, is

```
SE = sqrt( p(1-p) / n )        interval = p ± 1.96 SE
```

With p = 0.1 and n = 100: SE = 0.03, so roughly 4% to 16%. To halve the error you need **four times** the shots.

If shots in a match are alike, with correlation `c` and `m` shots per match, the spread is multiplied by `1 + (m - 1)c`. With c = 1, a match with 25
copies of one shot is worth a single shot. The bootstrap over matches handles this without knowing `c`.

**6. Why we used it here.** One method for every number: rates, distances, differences between models.

| Number | Match interval compared with shot interval |
|---|---|
| Goal rate | 1.08 times as wide |
| Average distance | 1.22 times |
| Share of shots by Barcelona | 4.02 times |

**7. What else we could have used.** The formula above, when shots really are independent and the number is a simple average.

**8. Where it breaks.** It only knows the matches we have. No reshuffling will show it an under-11s game. And it measures luck, not mistakes: v0's
emptiest squares look *steady* because they copy their neighbours (E014).

**9. In our code.** `src/shotlab/evaluation/bootstrap.py:27`.

**Two old results behind it.** The **law of large numbers**: an average settles at the truth as you collect more. The **central limit theorem**: averages
of many samples form a bell shape around the truth, whatever the single values look like. That is where the 1.96 comes from.

### Idea B: confounding and Simpson's paradox

**1. What it is.** Two groups are compared, but something else also differs between them, and that something drives the result.

**2. A football picture.** A goalkeeper at a top club concedes less than one at a weak club. Better goalkeeper? Or better defenders in front of him?

**3. A tiny worked example** (invented).

| | Close | Far | Overall |
|---|---|---|---|
| Feet | 4 of 10 = 40% | 5 of 90 = 5.6% | 9 of 100 = **9%** |
| Headers | 8 of 40 = 20% | 0 of 10 = 0% | 8 of 50 = **16%** |

Headers lose from close *and* from far, and still win overall, because most of them are close. A pattern that flips when you split it is
**Simpson's paradox**.

**4. How it works inside.** Split the pitch into squares. Compare feet and headers inside each. Then average the squares, giving each the weight it has
among headers.

**5. The maths.** With `H_s` headers in square `s`, and `f_s` the goal rate of feet there:

```
feet from the headers' places = sum over s of ( H_s × f_s ) / sum over s of H_s
```

For the example: (40 × 0.40 + 10 × 0.056) / 50 = 33%, against 16% for headers.

**6. What we found** (E009, open play).

| | Feet | Headers |
|---|---|---|
| Overall | 10.1% | 10.8% |
| Average distance | 19.2 m | 9.2 m |
| From the headers' places | **29.6%** (28.4 to 30.6) | **10.8%** (10.1 to 11.5) |

**7. What else we could have used.** A regression with distance and body part together (Step 4). An experiment is best, but nobody will let us tell
players when to head the ball.

**8. Where it breaks.** We only removed what we measured. Headers follow crosses, often with a defender close. A shot with the foot from the same spot may be a
calm tap-in. So: a strong pattern, **not** proof that the head is to blame.

**9. In our code.** `headers_or_feet`, `src/shotlab/explore.py:149`.

### Idea C: hypothesis tests, and testing too often

**1. What it is.** A test asks: "if this feature had nothing to do with goals, how often would chance alone look at least this convincing?" That share
is the **p-value**. Below 0.05 is usually called "significant".

**2. A football picture.** An octopus "predicts" eight matches correctly. Amazing, until you ask how many animals were guessing.

**3. A tiny worked example.** The chance that one useless feature passes is 5%. For 100 useless features:

```
expected to pass       = 100 × 0.05    = 5
chance of at least one = 1 - 0.95^100 = 99.4%
```

**4. How it works inside.** Compute the correlation `r` between the feature and goals. Pure chance gives values around 0 with a spread of `1/sqrt(n)`. See how
far out ours is.

**5. The maths.** `z = r × sqrt(n)`, and the p-value is the area of the bell curve beyond `±z`. **Bonferroni:** with `k` tests, use the limit `0.05 / k`.

**6. What we found** (E012). Of 100 random columns, **7** were "significant". After Bonferroni, 0. Of the 7, none passed again on new matches.

**7. What else we could have used.** Bootstrap intervals, which also show the *size* of an effect. That matters more: later shots are closer by 1.0 m,
certainly real, but only 0.13 standard deviations. The **effect size** says "small" where the p-value only says "real".

**8. Where it breaks.** A p-value is not the chance that the pattern is false. And "not significant" does not mean "no effect".

**9. In our code.** `p_value` and `random_features`, `src/shotlab/explore.py:345`.

### Idea D: regression to the mean

**1. What it is.** Extreme results are usually followed by less extreme ones, because part of the extreme was luck.

**2. A football picture.** A striker scores 12 in 10 games, signs for a big club, and "loses his form". Maybe nothing changed except the luck.

**3. A worked example, from our data** (E011, 41 players with 100 or more shots).

| | First 50 shots | Next 50 shots |
|---|---|---|
| Best quarter | 21.8% | 18.0% |
| Everyone | 13.7% | 14.2% |
| Worst quarter | 5.6% | 9.2% |

**4. How it works inside.** What we see is talent + position + luck. Choosing the best also chooses the luckiest, and luck does not carry over.

**5. The maths.** If two sets of 50 shots agree with correlation `r`, the best guess for a player is

```
next = average + r × (first - average)
```

For the best quarter: 14.2 + 0.44 × (21.8 - 13.7) = 17.7%. It was 18.0%.

A player's own record deserves as much weight as the average player's after `50 × (1 - r) / r` shots. Here that is **65**, with an interval from 29 to 193. This is
the *same formula* as the strength in v0's squares.

**6. So how many shots does a striker need?** About 65 for his goal rate to count as much as the average, and several hundred to be sure. A striker who is
truly 13% is ahead of one who is truly 10% only 75% of the time after 100 shots each, and 93% after 500 (simulation).

**But:** take away *where* he shoots from, and the correlation drops to 0.24 (-0.02 to 0.48). Part of "finishing" was position (E013).

**7. What else we could have used.** Empirical Bayes, which does this mixing for every player at once. That is Step 11.

**8. Where it breaks.** 41 players is few, and they are mostly regular starters in strong teams.

**9. In our code.** `first_and_next`, `src/shotlab/explore.py:263`.

### The view of the goal

From a spot `b` units back from the goal line and `s` units to the side, the posts are at `s - 4` and `s + 4`. The angle between them is
`atan((s + 4) / b) - atan((s - 4) / b)`. Four units straight in front: 45 + 45 = 90 degrees. Step 4 uses it as a feature.

## 4. Decisions

| No. | Chosen | Tested or judgement |
|---|---|---|
| D-017 | Redraw whole matches for every interval | Tested |
| D-018 | Body part goes into v2 | Tested as a pattern, not yet in a model |
| D-019 | No reweighting; always show the parts | Tested, the choice is judgement |
| D-020 | No player ratings before Step 11 | Tested |
| D-021 | Seven zones with counts; 30-shot rule stays | Rule tested, zones are judgement |
| D-022 | No choosing features by p-value | Tested |

## 5. Results

On 436 validation matches, log loss, with 95% intervals over matches (E008):

| | Value | Interval |
|---|---|---|
| v0 | 0.3019 | 0.2889 to 0.3152 |
| StatsBomb | 0.2728 | 0.2600 to 0.2854 |
| v0's lead over the average | **0.0352** | 0.0300 to 0.0407 |
| StatsBomb's lead over v0 | **0.0291** | 0.0246 to 0.0333 |

The first two intervals almost touch, yet the lead is certain. Some matches are hard for *every* model, and that shared part disappears when you compare the two on the same
shots.

There is no new model in this step, so v0's score did not change.

**Right on average, wrong in the parts** (E010), goals per 100 shots compared with v0:

| Matches | Difference | Interval |
|---|---|---|
| All validation | -0.2 | -0.8 to 0.4 |
| World Cups and Euros | **-1.6** | -2.4 to -0.9 |
| Bundesliga (Leverkusen) | 0.0 | -1.8 to 1.9 |
| La Liga (Barcelona) | **+1.7** | 0.6 to 2.7 |

## 6. What went wrong

- **Headers:** I expected half the goal rate of feet from the same place. It was about a third.
- **Intervals:** I expected matches to widen the goal rate's interval by 10-20%. It was 8%.
- **Strikers:** I expected a correlation below 0.3. It was 0.44. Only then did I think of position, and added E013. That run was planned *after* seeing a result, so treat it
  as a hint, not a proof.
- **Drift:** I expected "no change from the same place". True in total, false for two of the three groups.
- **Angle:** I expected "wider is always better". The very narrowest angles break the rule, because they include shots from beside the post.
- **A close call:** v0's emptiest squares have narrower intervals than busier ones. Trusting the interval would have removed a good safety rule.

## 7. Code tour

1. `src/shotlab/evaluation/bootstrap.py:27`: the whole bootstrap, a few lines.
2. `tests/test_bootstrap.py`: copied shots fool one version and not the other.
3. `src/shotlab/explore.py:149`: headers against feet from the same squares.
4. `src/shotlab/explore.py:263`: first 50 shots against the next 50.
5. `app/explore.js`: the new page.

## 8. Can I explain this?

1. How does a bootstrap work, and why do you redraw matches instead of shots?
2. Headers and feet have the same goal rate. Why is that misleading?
3. You test 100 features and 7 are significant. What do you say?
4. A striker scored from 11 of his first 50 shots. What do you expect from the next 50?
5. Your model's total is nearly perfect. Why is that not enough?

Answers on request.
