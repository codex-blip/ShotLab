# Step 3 debrief: do better chances lead to more goals?

Numbers come from [notebook.ipynb](notebook.ipynb) and the runs E015 to E020 in `reports/`. Examples marked "invented" are for checking by hand.

## 1. In one paragraph

Yes. How good a team's chances are tells us far more about its goals than how many shots it takes. But a single match stays mostly luck: even perfect knowledge of every
chance would explain only about a third of the ups and downs. And a straight line is the wrong tool for a single shot, because it gives chances below 0%.

## 2. What was done

1. **3.1** Least squares coded twice: as a formula, and by walking downhill. Both match scikit-learn.
2. **3.2** How big the misses are, and how small they could possibly be.
3. **3.3** First half of the 2015/16 season against the second, 80 teams.
4. **3.4** Four features that repeat each other, with and without ridge.
5. **3.5 Break it:** a straight line for single shots.
6. **App:** the Teams page.

## 3. The ideas behind it

### Idea A: least squares

**1. What it is.** Drawing the straight line that misses the points by as little as possible.

**2. A football picture.** You guess a team's goals from its shots. Your rule: "a starting amount, plus a bit for every shot". Least squares finds the best starting amount and the best bit.

**3. A tiny worked example** (invented). Three matches:

| Shots | Goals | Shots minus average (10) | Goals minus average (1) | Product | Shots part squared |
|---|---|---|---|---|---|
| 5 | 0 | -5 | -1 | 5 | 25 |
| 10 | 2 | 0 | 1 | 0 | 0 |
| 15 | 1 | 5 | 0 | 0 | 25 |

Slope = 5 / 50 = **0.1 goals per shot**. The line passes through the averages, so start = 1 - 0.1 × 10 = **0**.

| Shots | Line says | Really | Miss (residual) | Squared |
|---|---|---|---|---|
| 5 | 0.5 | 0 | -0.5 | 0.25 |
| 10 | 1.0 | 2 | +1.0 | 1.00 |
| 15 | 1.5 | 1 | -0.5 | 0.25 |

**4. How it works inside.** The misses add up to 0. Misses times shots also add up to 0 (-2.5 + 10 - 7.5). So nothing about shots is left in the misses. That is how you know that the line is the
best one.

**5. The maths.** Call the features `X` (one row per match), the goals `y`, the numbers we look for `w`. We want the smallest

```
L(w) = average of (y - Xw)^2
```

At the lowest point the slope of `L` is zero in every direction:

```
-2 X'(y - Xw) / n = 0      so      X'X w = X'y
```

`X'` is `X` turned on its side. The equation says: the misses `y - Xw` stand at a right angle to every feature. So `Xw` is the shadow (**projection**) of `y` on everything the features can express.

**Why squares?** If misses follow a bell curve, the chance of seeing our data is a product of terms `exp(-miss^2 / (2 s^2))`. Making that as large as possible is the same as making the
sum of squared misses as small as possible. This is called **maximum likelihood**.

**6. What we found** (E015, scored on matches the line had not seen).

| Line based on | MAE | RMSE | R squared |
|---|---|---|---|
| Always the average | | 1.169 | 0 |
| Shots | 0.873 | 1.127 | 0.07 |
| v0's chances | 0.847 | 1.085 | 0.14 |
| StatsBomb's chances | 0.757 | 0.966 | 0.32 |

Better chances: yes. One extra shot is worth only 0.063 goals, and with the same total chances more shots even go with slightly fewer goals.

**7. What else we could have used.** Trees (Step 6), when the pattern bends or jumps.

**8. Where it breaks.** A few extreme points pull the line. It cannot bend. It does not know that goals cannot be negative. A slope is not a cause: losing teams shoot more.

**9. In our code.** `least_squares`, `src/shotlab/scratch/linear.py:31`.

### Idea B: three ways to measure a miss

For the example above, with misses -0.5, +1 and -0.5:

- **MAE**, average size of a miss: (0.5 + 1 + 0.5) / 3 = 0.67 goals. Easy to explain.
- **RMSE**, root of the average squared miss: sqrt(1.5 / 3) = 0.71. Big misses count more.
- **R squared**, share of the ups and downs explained: 1 - 1.5 / 2 = 0.25. Zero means no better than the average. On new data it can even be negative.

**Why is 0.3 a good R squared here?** A shot with chance `p` has variance `p(1 - p)`. Added up over a match that is luck nobody can predict. If StatsBomb's chances were exactly right, R squared would stop at
**0.35**. They reach 0.32 (E016). Always ask what the ceiling is before calling a score bad.

### Idea C: walking downhill (gradient descent)

**1. What it is.** Start anywhere, feel which way is down, take a step, repeat.

**2. A football picture.** A free-kick taker in training. Too high? Aim a bit lower. Too far left? A bit to the right. Small corrections, until it fits. Corrections that are too big make the ball fly further off
each time.

**3. A tiny worked example.** The three matches again, starting with start = 0 and slope = 0. The misses (line minus real) are 0, -2 and -1.

```
slope of L for the start:  2 × average(0, -2, -1)               = -2
slope of L for the slope:  2 × average(0×5, -2×10, -1×15) = 2 × -11.67 = -23.3
```

With learning rate 0.1 the new slope would be 2.33. The right answer is 0.1, so this step jumps right over the valley.

**4. How it works inside.** The direction comes from the slope, the size from the **learning rate**. The largest safe rate depends on the steepest direction of the valley.

**5. The maths.**

```
w  ←  w - rate × 2 X'(Xw - y) / n          safe if  rate < 1 / (largest eigenvalue of X'X / n)
```

**Conditioning.** If the valley is steep one way and flat the other, the safe step for the steep side is tiny for the flat side. The steepest divided by the flattest is the **condition number**. Giving every
feature average 0 and spread 1 (**standardising**) makes the valley rounder.

**6. What we found.** With raw shots, the best learning rate we tried needed 3,278 steps. Standardised, it needed **1**. A rate 5% above the limit exploded.

**7. What else we could have used.** The formula, whenever there is one. From Step 4 on there is none.

**8. Where it breaks.** A wrong learning rate, features on very different scales, and valleys with several lowest points (neural networks).

**9. In our code.** `gradient_descent`, `src/shotlab/scratch/linear.py:47`.

### Idea D: features that repeat each other, and ridge

**1. What it is.** If two features say the same thing (**collinearity**), the line cannot tell which one deserves the credit. **Ridge** adds a cost for large numbers, so the credit is shared.

**2. A football picture.** Two strikers always play together and the team scores. Who is responsible? You cannot know from the results.

**3. A tiny worked example** (invented). Feature B is an exact copy of feature A, and the truth is `2 × A`. These all predict the same: 2A + 0B, 1A + 1B, 50A - 48B. Ridge counts the squares: 4, 2 and 4,804. It picks 1 and 1.

**4. How it works inside.** Minimise the average squared miss plus `penalty × (sum of squared coefficients)`. The start amount is not punished.

**5. The maths.**

```
(X'X / n + penalty × I) w = X'y / n
```

For one standardised feature this is the plain answer divided by `1 + penalty`. scikit-learn's `alpha` is `n × penalty`, because it adds up the misses where we average them.

**6. What we found** (E018). Distance and "units back from goal" have a correlation of 0.94.

| Penalty | Small samples in which "further away" looks good | Brier on other matches |
|---|---|---|
| 0 | 64% | 0.0828 |
| 0.1 | 14% | 0.0827 |
| 1 | 0% | 0.0837 |

The predictions were fine all along. The *explanations* were nonsense.

**7. What else we could have used.** Dropping features, which loses information here. L1, which sets some coefficients to exactly zero (Step 4).

**8. Where it breaks.** A large penalty hurts the predictions. And ridge only makes sense when all features have the same scale.

**9. In our code.** The same function, with `penalty`. `related_features`, `src/shotlab/models/linear_shot.py:38`.

### Idea E: counts, and Poisson

Goals are counts: 0, 1, 2. A bell curve around 1.2 gives some chance to -1 goals. The **Poisson distribution** is made for counts. With an average of `m` goals:

```
chance of k goals = e^(-m) × m^k / k!
m = 1.2:   0 goals 30%,   1 goal 36%,   2 goals 22%
```

**Poisson regression** predicts `ln(m)` with a line, so `m` is never negative.

| Goals | Really | Bell around the line | Poisson around the line |
|---|---|---|---|
| 0 | 32.9% | 21.6% | 36.7% |
| 1 | 35.5% | 33.6% | 31.7% |
| 2 | 18.7% | 25.0% | 17.8% |

A surprise: full Poisson *regression* missed by more than the straight line (RMSE 0.997 against 0.966, E020). It assumes that each extra chance *multiplies* goals. Chances already add up to goals, so here adding is
right. In our code: `poisson_regression`, `src/shotlab/scratch/linear.py:73`.

### What predicts the rest of the season?

E017, 80 teams, correlation with goals in the second half:

| First half | Correlation | Lead over goals |
|---|---|---|
| Goals | 0.67 (0.42 to 0.80) | |
| Shots | 0.65 (0.48 to 0.76) | -0.01 (-0.15 to 0.18) |
| v0's chances | 0.71 (0.55 to 0.81) | 0.04 (-0.05 to 0.19) |
| StatsBomb's chances | 0.76 (0.59 to 0.86) | 0.09 (0.01 to 0.21) |

This is regression to the mean again (Step 2): goals contain more luck than chances do, and luck does not repeat. But with 80 teams we can only say that for StatsBomb's chances, and only just.

## 4. Decisions

| No. | Chosen | Tested or judgement |
|---|---|---|
| D-023 | StatsBomb xG may describe teams, never feed our shot model | Judgement. This settles open question 6 |
| D-024 | Teams page with our own chances and a luck band | Tested |
| D-025 | No ranking from one season | Tested |
| D-026 | Related features stay, with a small penalty | Tested |
| D-027 | No straight line for single shots | Tested |
| D-028 | Goals from shots only; two club names merged | Judgement |

## 5. Results

There is no new version in this step, so the Scoreboard did not change. The straight line for single shots was tried on training matches and dropped:

| Scored on matches not seen | Brier |
|---|---|
| Always the average | 0.0904 |
| Straight line, distance only | 0.0848 |
| v0 | 0.0821 |
| Straight line, all four features | 0.0819 |

The difference between the last two is tiny and has no interval: **not measured yet**.

## 6. What went wrong

- **Two clubs had two names.** In 20 team-matches the event files say "Marseille" or "Caen" and the match list uses the full club name. Without our check those teams would have had 0 shots in those matches.
- **Shots:** I expected 0.1 goals per extra shot and an R squared of 0.10. It was 0.063 and 0.07.
- **Poisson:** I expected a tie with the line. It was worse on average misses. The variant "Poisson around the line" was added after seeing that.
- **The four-feature line:** I expected it to lose to v0. It matches v0.
- **Second half of the season:** I expected no certain difference. StatsBomb's lead just clears zero.
- **v0 expects too many goals** in these leagues: 3,785 against 3,569. The Teams page says so.

## 7. Code tour

1. `src/shotlab/scratch/linear.py:31`: least squares and ridge in a few lines.
2. `src/shotlab/scratch/linear.py:47`: walking downhill.
3. `tests/test_linear.py`: the hand example, and the checks against scikit-learn.
4. `src/shotlab/teams.py:58`: from shots to one row per team and match.
5. `src/shotlab/models/linear_shot.py:83`: impossible chances.

## 8. Can I explain this?

1. What does "least squares" minimise, and why squares?
2. Your R squared is only 0.3. Is the model bad?
3. What happens when the learning rate is too large, and why does standardising help?
4. Your model says that shooting from further away is better. What is going on?
5. Why not use linear regression for the chance of a goal?

Answers on request.
