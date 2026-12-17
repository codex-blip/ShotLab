# Step 4 debrief: what is the probability of a goal?

Numbers come from [notebook.ipynb](notebook.ipynb) and the runs E021 to E027 in `reports/`. Examples marked "invented" are for checking by hand.

## 1. In one paragraph

We now have a real model. v2 knows the distance, the angle to the goal and how the ball is struck. On matches it never saw, it closes **44% of the gap** (37% to 52%) between a model that knows only the distance and StatsBomb's professional model.
Visitors can slide between v0, v1 and v2 and watch a header turn a 23% chance into a 9% chance.

## 2. What was done

1. **4.1** Sigmoid, log loss and its slope, coded from scratch, with gradient descent and Newton's method.
2. **4.2** v1: distance only. This is the 0% mark.
3. **4.3** Eight further clues, added one at a time under a rule written beforehand. Six stayed. That is v2.
4. **4.4** Ridge (L2) and lasso (L1), with all matches and with only 20.
5. **4.5** Every weight read as odds, with an interval from 500 refits.
6. **4.6** The same model as a scikit-learn pipeline. The weights agree within 0.0001.
7. **App:** version slider, shot controls, and "gap closed" on the Scoreboard.

## 3. The ideas behind it

### Idea A: logistic regression

**1. What it is.** A straight line that predicts *log-odds*, then a bend that turns the answer into a chance. It can never go below 0% or above 100%.

**2. A football picture.** Bookmakers use odds: "1 to 4" means one goal for every four misses, a 20% chance. A header does not *subtract* a fixed number of percent. It *cuts the odds* to about a third, wherever you shoot from.

**3. A tiny worked example** with v2's real weights: a shot with the foot from 11 metres, right in front of the goal. The goal looks 36.9 degrees wide.

| | Sum | |
|---|---|---|
| Start | | -0.785 |
| Distance | -0.1260 × 10.97 | -1.383 |
| Angle | 0.0265 × 36.87 | +0.977 |
| **Log-odds** | | **-1.19** |
| Odds | e^-1.19 | 0.304 |
| **Chance** | 0.304 / 1.304 | **23.3%** |

As a header, add -1.13: log-odds -2.32, odds 0.098, chance **8.9%**.

**4. How it works inside.** Chance → odds → log-odds stretches the range 0 to 1 into "any number". A straight line is allowed to give any number. The sigmoid walks the same way back.

| Chance | Odds | Log-odds |
|---|---|---|
| 50% | 1 | 0 |
| 20% | 0.25 | -1.39 |
| 2% | 0.02 | -3.89 |

**5. The maths.** For clues `x`, weights `w` and start `b`:

```
z = b + w·x                      log-odds
p = 1 / (1 + e^(-z))             chance (the sigmoid)
```

From `z = ln(p / (1 - p))`: `e^z = p / (1 - p)`, so `p = e^z / (1 + e^z) = 1 / (1 + e^(-z))`.

**6. Why we used it.** The straight line of Step 3 called 74 real goals impossible. v1 uses the same single clue and never does that.

**7. What else we could have used.** Cutting the straight line off at 0%: it would still call real goals impossible. Trees (Step 6), which find bends by themselves.

**8. Where it breaks.** Each clue adds a fixed amount to the log-odds. It cannot discover that two clues together mean something special, unless we write that clue ourselves. v1 also has too little information right in front of the goal.

**9. In our code.** `sigmoid` and `Curve`, `src/shotlab/scratch/logistic.py:16`. In the browser: `chance`, `app/model.js:40`.

### Idea B: log loss and its slope

**1. What it is.** The price of a prediction: -ln(the chance you gave to what really happened). Also called **cross-entropy**.

**2. A football picture.** A pundit who says "99% no goal" and is wrong should lose more respect than one who said "70%".

**3. A tiny worked example** (invented). Shots from 5, 10, 12 and 20 metres: goal, miss, goal, miss. Start with both knobs at 0, so every chance is 50%.

| Metres | Happened | Chance | Miss (chance - happened) | Miss × metres |
|---|---|---|---|---|
| 5 | 1 | 0.5 | -0.5 | -2.5 |
| 10 | 0 | 0.5 | +0.5 | +5 |
| 12 | 1 | 0.5 | -0.5 | -6 |
| 20 | 0 | 0.5 | +0.5 | +10 |
| **Average** | | | **0** | **1.625** |

The start stays at 0. With learning rate 0.01, the distance knob becomes 0 - 0.01 × 1.625 = **-0.01625**. The chances are now 48.0%, 45.9%, 45.1% and 41.9%, and the log loss fell from 0.693 to 0.672.

**4. How it works inside.** Exactly the walk of Step 3: miss times clue, averaged, step the other way.

**5. The maths.** For one shot with `y` = 1 (goal) or 0:

```
loss = -[ y ln p + (1 - y) ln(1 - p) ] = ln(1 + e^z) - y z
d loss / dz = e^z / (1 + e^z) - y = p - y
d loss / dw = (p - y) x                      because dz/dw = x
```

**Where does log loss come from?** The probability of seeing all our results is `p` for every goal times `1 - p` for every miss. Making that product as large as possible is the same as making the sum of -ln as small as possible: **maximum likelihood**, as in Step 3.

**Convexity.** For one weight, the slope of the slope is `p (1 - p) x²`, which is never negative. So the valley is **one bowl**, and every way of walking down ends at the same height.

**6. Why we used it.** It rewards honest chances. Step 5 explains why it is our main metric.

**7. What else.** Squared error: with the sigmoid it is no longer one bowl, and it hardly punishes "0.1%" for a shot that goes in.

**8. Where it breaks.** One confident mistake can dominate. A chance of exactly 0% for a goal costs infinitely much.

**9. In our code.** `objective` and `slope`, `src/shotlab/scratch/logistic.py:39` and `:45`.

### Idea C: Newton's method

**1. What it is.** Gradient descent feels only how steep the ground is. Newton also feels how fast the steepness changes, and jumps to where the ground should be flat.

**2. A football picture.** Passing to a running team-mate: a beginner corrects a little every time. An expert sees how the run bends and plays the ball to where it will end.

**3. A tiny worked example.** Take the bowl `350b² - 70b + 5` (three matches with 5, 10 and 15 shots and 0, 2 and 1 goals, starting amount 0). Its slope is `700b - 70` and its bend is `700`. From b = 0 the jump is 70 / 700 = 0.1. That is the bottom, in
**one** jump. Log loss is not a bowl of exactly that kind, so it needs a few.

**4-5. How it works inside, and the maths.** `w ← w - H⁻¹ × slope`, with bend `H = X' D X / n`, where `D` holds `p(1 - p)` for every shot. Unsure shots bend the valley most.

**6. What we found** (E021). Newton: 8 jumps. Gradient descent: 38 steps with standardised distance. With raw metres it was still a hair above the bottom after 5,000.

**7-8. Alternatives and limits.** Every jump solves a system of equations, which is hopeless with millions of knobs. Neural networks therefore walk.

**9. In our code.** `newton`, `src/shotlab/scratch/logistic.py:64`.

### Idea D: reading weights as odds

`e^weight` is what the clue multiplies the odds by, **with everything else the same** (E025):

| Clue | Odds times | Football sense? |
|---|---|---|
| One metre further away | 0.88 (0.87 to 0.89) | Yes |
| 10 degrees more goal to aim at | 1.30 (1.27 to 1.34) | Yes |
| Header instead of foot | 0.32 (0.28 to 0.37) | Yes. Step 2 pointed the same way |
| Duel won in the air | 0.44 (0.38 to 0.51) | Yes, an opponent was right there |
| First-time shot | 0.80 (0.75 to 0.87) | Yes, after a second thought, see below |
| Counter-attack | 1.81 (1.59 to 2.04) | Yes, probably because fewer defenders are back |
| Direct free kick | 2.60 (2.16 to 3.12) | Surprising, see below |

- **First-time shots** score *more* often overall: 13.6% against 7.7% (feet, open play). But they are taken from closer, 16.3 against 21.2 metres. From the same spot they are harder. This is the **confounding** of Step 2, and the regression did the "comparing like with like" for us.
- **Free kicks** from 23 metres are compared with open-play shots from 23 metres. Our guess: those often have a defender close in front. The model cannot see defenders, so "free kick" would get their credit. Step 9 can test that.
- **Odds are not chances.** Odds times 0.32 took the chance from 23.3% to 8.9%, which is 0.38 times.

In our code: `as_odds`, `src/shotlab/models/v2.py:203`.

### Idea E: lasso (L1), and why it creates zeros

**1. What it is.** Ridge charges `weight²`. Lasso charges the plain size `|weight|`.

**2. A football picture.** Ridge asks every player to take a pay cut in proportion to the salary. Lasso charges every player the same fee, and those who bring in less than the fee leave the squad.

**3. A tiny worked example** (invented). Alone, a clue would get weight `g`. Now add a cost: lasso minimises `½(w - g)² + |w|`, ridge `½(w - g)² + ½w²`.

| Alone | Lasso gives | Ridge gives |
|---|---|---|
| 3 | 2 | 1.5 |
| 0.5 | **0** | 0.25 |

**4-5. How it works inside, and the maths.** Ridge's pull is in proportion to `w`: it fades as `w` gets small and never quite finishes the job. Lasso's pull is equally strong everywhere, so a weak clue is pulled all the way and stays at 0.

```
w = sign(g) × max(|g| - fee, 0)
```

We walk downhill, apply this after every step, and add momentum so that it does not crawl.

**6. What we found** (E024). Lasso dropped "after a dribble" first, then a column of pure random numbers. Then it began dropping good clues. It never scored better than ridge, so we use ridge (D-032).

**7-8. Alternatives and limits.** Good with hundreds of doubtful clues. Of two copies it keeps one, more or less at random.

**9. In our code.** `shrink` and `lasso_regression`, `src/shotlab/scratch/logistic.py:93` and `:98`.

**The scikit-learn translation.** We charge per average shot, scikit-learn for the sum:

```
ours:          average loss + ridge × Σw²
scikit-learn:  Σ loss + (alpha / 2) × Σw²        so  alpha = 2 × shots × ridge
older setting: C = 1 / alpha                      a large C means a small penalty
```

### Idea F: perfect separation

Invented: goals from 5 and 8 metres, misses from 20 and 25. A steeper curve is always a little better, so the knob grows for ever: -0.09, -0.55, -0.90 after 100, 10,000 and 100,000 steps. There is no bottom. With a ridge penalty there is one again.

It is not only theory. With samples of 20 real matches, 43 of 200 had no answer without a penalty. It even hit my own first worked example for this step.

### Idea G: one family

Linear, Poisson and logistic regression are **generalised linear models**: a straight line plus a bend that suits the answer. Amounts: no bend. Counts: the exponential. Yes or no: the sigmoid. In all three, the slope is built from "(predicted - real) × clue".

## 4. Decisions

| No. | Chosen | Tested or judgement |
|---|---|---|
| D-029 | v0 and v1 are marks on the ruler; the gate starts at v2 | Tested that v1 loses to v0 |
| D-030 | The page opens on v0 until v2 passes the gate in Step 5 | Judgement |
| D-031 | Six clues in, two out. Replaces part of D-018 | Tested |
| D-032 | Small ridge penalty, no lasso | Tested |
| D-033 | No claim to beat StatsBomb on free kicks | Tested |
| D-034 | One model, three calculators, held together by tests | Tested |

## 5. Results

On 436 validation matches, 10,798 shots, 1,139 goals (E026):

| Version | Log loss | Brier | Gap closed |
|---|---|---|---|
| v1, distance only | 0.3067 | 0.0878 | 0% |
| v0, zones | 0.3019 | 0.0864 | 14% (9% to 20%) |
| **v2** | **0.2918** | **0.0837** | **44% (37% to 52%)** |
| StatsBomb | 0.2728 | 0.0779 | 100% |

v2 against v0, on the same shots: -0.0101 (-0.0134 to -0.0069). Clear.

**What improved most:** headers, where v0 expected 9.9 goals per 100 too many and v2 1.1; and free kicks, from 4.2 too few to 0.2 too few.

**What did not improve:**

- In World Cups and Euros v2 still expects 1.6 goals per 100 shots too many, the same as v0.
- Over all shots v2 expects 1,197 goals against 1,139 scored. v0 expected 1,161. Single chances are judged better, but the total is further off. v0's error in La Liga (1.6 too few) used to hide part of the tournament error. In v2 it is only 0.8.

## 6. What went wrong

- **Headers do not need their own distance effect.** In Step 2 I decided to test one (D-018) and expected it to matter. It did not, so D-031 drops it.
- **First-time shots:** I expected higher odds. They are lower from the same spot.
- **Duels in the air:** I expected nothing. They saved more log loss than free kicks, counters or first-time shots.
- **Free kicks:** v2 beat StatsBomb there, which looked too good. I expected Barcelona to be the reason. Half wrong: leaving Barcelona's shots out of training changes almost nothing (2.60 to 2.56), but the lead itself is within the noise.
- **My lasso was far too slow.** I stopped the first run after more than ten minutes and added momentum. The runs saved before came out identical afterwards.
- **scikit-learn changed:** `C` is being replaced by `alpha`, so the plan's question is answered for both.
- **One button said "Free header".** The data only says whether a duel was won, not that nobody was near. Renamed.

## 7. Code tour

1. `src/shotlab/scratch/logistic.py:39`: log loss, its slope, and the walk.
2. `tests/test_logistic.py`: the slope checked with tiny steps, and everything against scikit-learn.
3. `src/shotlab/features/shot.py:29`: the clues, one line each.
4. `src/shotlab/models/v2.py:107`: every clue has to earn its place.
5. `app/model.js:40`: the whole model in the browser, held to Python by `tests/test_app_model.py`.

## 8. Can I explain this?

1. Why log-odds, and not simply a straight line for the chance?
2. Your header weight is -1.13. Explain it to a coach.
3. First-time shots score more often. Why does your model lower their odds?
4. Why does L1 create zeros and L2 not?
5. Your model did better than StatsBomb on free kicks. Do you believe it?

Answers on request.
