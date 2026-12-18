# Step 5 debrief: how do we prove one version is better?

Numbers come from [notebook.ipynb](notebook.ipynb) and the runs E028 to E031 in `reports/`. Examples marked "invented" are for checking by hand.

## 1. In one paragraph

We now have a judge. A new version goes live only if, on the same shots as the live version, its log loss is lower and the whole 95% interval of the difference is below zero. v2 passed (-0.0101, -0.0134 to
-0.0069) and is now what visitors see first. The Scoreboard has a chart that the build draws from the saved results, and the Teams page now uses v2's chances.

## 2. What was done

1. **5.1** "Never a goal" is 89.5% accurate. So is every model, give or take a few tenths.
2. **5.2** ROC AUC from scratch, by ranking, with ties counted as half.
3. **5.3** Log loss, Brier, precision-recall and reliability, side by side.
4. **5.4** The paired, match-level gate, with tests that a version cannot pass against itself or with a tiny lucky gain.
5. **5.5** Bias and variance on simulated shots.
6. **5.6** Learning and validation curves with grouped cross-validation.
7. **App:** v2 promoted, Scoreboard chart, Teams page on v2.

## 3. The ideas behind it

### Idea A: why accuracy fails

**1. What it is.** Accuracy is the share of shots where "goal" or "no goal" was right.

**2. A football picture.** A pundit who says "no goal" before every shot is right nine times out of ten, and has told you nothing.

**3. A tiny example** (invented). 10 shots, 1 goal. "Never a goal" scores 9 out of 10. A model that gives the goal 40% and every miss 5% also says "no goal" every time at a 50% threshold, so it also scores 9 out of 10.
Yet it clearly knew more.

**4-5. Inside.** Accuracy throws the chance away and keeps only "above or below 50%". Hardly any shot is above 50% (v2: 2%), so almost all the information is lost.

**6. What we found** (E028). Accuracy: never a goal 0.895, v1 0.895, v0 0.897, v2 0.897, StatsBomb 0.902.

**8. Where it breaks.** Whenever one answer is much more common than the other.

**9. In our code.** `accuracy`, `src/shotlab/evaluation/metrics.py`.

### Idea B: ROC AUC

**1. What it is.** Pick a random goal and a random miss. AUC is the chance that the model gave the goal the higher number.

**2. A football picture.** A scout ranks shots from "most dangerous" to "least". AUC asks only whether the goals sit high in the ranking, not whether the numbers are right.

**3. A tiny worked example** (invented). Goals got 0.9 and 0.4, misses 0.5, 0.2 and 0.1. Of the 2 × 3 = 6 goal-miss pairs, the goal wins 5 (only 0.4 against 0.5 is lost). AUC = 5/6 = 0.83.

**4. How it works inside.** Sort all shots and give them ranks 1, 2, 3... The goals' ranks add up to (pairs won) + (the goals' ranks among themselves). In the example: ranks of 0.9 and 0.4 are 5 and 3, sum 8; minus 1 + 2 = 3; leaves 5 pairs won.

**5. The maths.** With `G` goals and `M` misses: `AUC = (sum of the goals' ranks - G(G+1)/2) / (G × M)`. Tied values share their average rank, so a tie counts as half a win.

**6. What we found** (E028). v1 0.722, v0 0.727, v2 0.764 (0.749 to 0.779), StatsBomb 0.798.

**7-8. Where it breaks.** AUC only looks at the order. We stretched v2's log-odds by 2 and squashed them by 2: AUC stayed exactly 0.764, but the chances became wrong, and log loss rose from 0.292 to 0.385 and 0.360.
A model can rank perfectly and still say 90% for shots that go in 10% of the time.

**9. In our code.** `ranks` and `roc_auc`, `src/shotlab/evaluation/metrics.py`.

### Idea C: precision-recall and reliability

- **Precision-recall:** go down the ranking. Precision = share of the chosen shots that were goals. Recall = share of all goals found so far. Guessing gives a precision equal to the goal rate, 10.5%. Average precision: v0 0.26, v2 0.32, StatsBomb 0.41.
  Saito and Rehmsmeier argue that this view is more honest than ROC when the "yes" answers are rare, as here.
- **Reliability:** sort the shots by their chance, cut them into 10 groups of equal size, and compare "predicted" with "scored" in each group. v2's groups sit close to the diagonal. Only its top group is too confident: 39% said, 35% scored.

### Idea D: why log loss is the main score (proper scoring rules)

A scoring rule is **proper** if you get the best expected score by saying exactly what you believe. Log loss and Brier are proper. Accuracy and AUC are not: accuracy rewards rounding to 0 or 1, AUC ignores the numbers.

Invented example: a shot truly goes in 20% of the time. Your expected log loss if you say `q`:

| You say | Expected log loss: 0.2 × -ln(q) + 0.8 × -ln(1 - q) |
|---|---|
| 10% | 0.545 |
| **20%** | **0.500** |
| 40% | 0.592 |

Saying the truth wins. Between the two proper rules, log loss punishes confident mistakes harder, which matters for rare goals. Brier is easier to explain. We report both and decide by log loss (D-035).

### Idea E: the paired, match-level gate

**1. What it is.** Score both versions on the same shots, take the difference shot by shot, and put a match-level bootstrap interval around its average.

**2. A football picture.** Two strikers take turns at the same 100 penalties-from-play, in the same wind. Comparing them shot by shot removes the wind.

**3. A tiny example** (invented). Three matches; v2 minus v0 per match: -0.02, -0.01, +0.005. Their own scores swing a lot from match to match, because some matches are harder, but the differences barely do.

**4. How it works inside.** `losses(new) - losses(old)` for every shot, then the bootstrap from Step 2, redrawing whole matches 2,000 times. Pass only if the average is below zero and so is the top of the interval.

**6. What we found** (E029). The intervals of v0's and v2's own scores overlap: 0.289 to 0.315 and 0.279 to 0.304. The paired difference is -0.0101 (-0.0134 to -0.0069), clearly below zero.

**8. Where it breaks.** We use the validation matches every time. Each look wears them out a little, and with many looks one version will pass by luck. The final test, used once in Step 13, is the cure.

**9. In our code.** `gate`, `src/shotlab/evaluation/gate.py`. Tests: `tests/test_judge.py`.

### Idea F: bias and variance

**1. What it is.** Train the same kind of model on many different training sets. **Bias** is how far its *average* answer is from the truth. **Variance** is how much its answers jump between training sets.

**2. A football picture.** A striker who always hits the left post has bias. One who sprays the ball everywhere has variance.

**6. What we found** (E030, simulated with an invented true curve, 200 sets of 600 shots). The straight line in log-odds has bias 0.00010, degree 2 only 0.00003. Variance hardly grew with the degree (0.00033 to 0.00035).
I expected it to grow clearly. The small ridge penalty keeps the extra bends calm.

**7. Also explain: double descent.** With far more knobs than data points, error can fall again after the classic peak, as in big neural networks. Not something our 8-knob models meet.

### Idea G: learning and validation curves, and nested cross-validation

- **Learning curve** (E031): v2's log loss on matches not seen, by number of training matches: 78 matches 0.2772, 312 matches 0.2739, 1,559 matches 0.2736. Flat after about 300. More of the same data will not help v2.
- **Validation curve:** adding distance², distance³ and so on saves at most 0.0003. Real, perhaps, but tiny and untested through the gate (D-037).
- **Nested cross-validation:** if you choose a setting (like the penalty) with cross-validation, the winning score is a little flattering, because it was also the selection criterion. Nested CV puts the choosing inside each outer fold. Our choices were tiny (6 penalties, all within 0.00001), so we did not need it here. With Optuna in Step 9 we will.
- **Multiple comparisons:** E027 looked at 5 groups and found one "win". With 20 looks, one 95% interval will miss by luck alone. We name how many looks there were.

## 4. Decisions

| No. | Chosen | Tested or judgement |
|---|---|---|
| D-035 | Log loss decides; accuracy is not used; AUC and Brier are reported | Tested |
| D-036 | v2 promoted; the app opens on the newest promoted version; Teams uses it | Tested |
| D-037 | No extra distance bends; the next gain must come from new information | Tested |
| D-038 | The gate runs on all validation matches, with a breakdown beside it | Judgement. Settles open question 3 |

## 5. Results

| Version | Log loss | AUC | Gap closed | Status |
|---|---|---|---|---|
| v0 | 0.3019 | 0.727 | 14% | Reference |
| v1 | 0.3067 | 0.722 | 0% | Reference |
| **v2** | **0.2918** | **0.764** | **44%** | **Live** |
| StatsBomb | 0.2728 | 0.798 | 100% | Target |

No new model in this step. What changed is that v2 is now officially better than v0, and the site says so.

## 6. What went wrong

- **The variance did not explode** for high degrees in the simulation. I expected a classic U shape. The penalty and 600 shots prevented it. The chart shows what happened, not the textbook.
- **Extra bends helped a hair**, where I expected nothing.
- **More data:** I expected a gain of less than 0.001 from 70% to 100% of the matches. It was 0.00005, so even less.
- **A line edit broke the Teams page** for a moment (it removed the error check). The browser check caught it before anything was committed.

## 7. Code tour

1. `src/shotlab/evaluation/gate.py`: the whole promotion rule in a few lines.
2. `src/shotlab/evaluation/metrics.py`: `ranks` and `roc_auc`, AUC without drawing a curve.
3. `tests/test_judge.py`: AUC by hand, and three ways a version must fail the gate.
4. `src/shotlab/site.py`: the Scoreboard chart, drawn from `scoreboard/versions.json`.

## 8. Can I explain this?

1. Your model is 89.7% accurate. Is that good?
2. Two models have the same AUC. Can one be much better?
3. Why compare versions shot by shot instead of comparing their two intervals?
4. Why do you not keep tuning until the validation score improves?
5. Would collecting twice as many matches improve v2?

Answers on request.
