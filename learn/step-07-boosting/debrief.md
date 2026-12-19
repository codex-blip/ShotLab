# Step 7 debrief: what if each tree fixes the last one's mistakes?

Numbers come from [notebook.ipynb](notebook.ipynb) and the runs E039 to E042 in `reports/`. Examples marked "invented" are for checking by hand.

## 1. In one paragraph

Boosting adds small trees one after another, each fitted to what the trees before it still get wrong. We wrote a booster from scratch and showed it gives the same chances as
XGBoost's exact method (largest gap 9.3e-08). Then, at the owner's request, the library took over. The best XGBoost setting (depth 3, learning rate 0.1, half the shots per tree, 88 trees)
had the best cross-validated score so far, but on validation it beat v3 by only 0.0006 (−0.0017 to +0.0005). That is not clearly better, so it was **rejected**, and v3 stays live.

## 2. What was done

1. **7.1** Stumps boosted on a simulated curve, round by round.
2. **7.2** Leftovers are negative gradients; any loss works through its slope.
3. **7.3** Gradient and Hessian of log loss, the leaf weight and the split gain, with one split on paper.
4. **7.4** Our booster with `max_depth`, `eta`, `reg_lambda`, `gamma` and `min_child_weight` (`src/shotlab/scratch/boost.py`), checked against XGBoost.
5. **7.5** Early stopping and subsampling, and every other knob, measured one at a time.
6. **7.6** XGBoost against v3 at the gate, with the new group check (D-043). Rejected.
7. **App:** the Scoreboard lists the rejected booster; the chart calls only v3 "Live".

## 3. The ideas behind it

### Idea A: boosting

**1. What it is.** A sum of small trees. Each new tree is fitted to the leftovers of the sum so far, and only a fraction (`eta`) of it is kept.

**2. A football picture.** A coach reviews the match and fixes the worst mistake. Next week, the next worst. After a season of small fixes, the team is much better, though no single
session changed everything.

**3. A tiny example** (simulated, notebook section 1). One stump leaves a mean squared leftover of 0.784; 3 stumps 0.375; 10 stumps 0.198; 100 stumps 0.078.

**5. The maths.** Leftover = `y − prediction` = `−g`, the negative slope of the squared loss. For log loss, `g = p − y` and `h = p(1 − p)`. A leaf moves the log-odds by `−G / (H + λ)`.
A question is worth `G_L²/(H_L + λ) + G_R²/(H_R + λ) − G²/(H + λ)`, which must be above `gamma`.

**3b. One split on paper** (invented). 4 shots at 5, 10, 20 and 30 m, the first two goals, start at 50%: g = −0.5, −0.5, +0.5, +0.5 and h = 0.25 each. "Closer than 15 m?":
1/1.5 + 1/1.5 − 0 = 1.333. The close shots' log-odds go up by 0.3 × 0.667 = 0.2.

**6. What we found** (E039). Our booster and XGBoost's exact method: largest gap 9.3e-08 on 48,326 shots. Ours took 10.1 s, XGBoost 0.8 s.

**9. In our code.** `best_question`, `grow` and `boost`, `src/shotlab/scratch/boost.py`. Tests: `tests/test_boost.py`.

### Idea B: shrinkage and overfitting

**6. What we found** (E040, one fold). Learning rate 1 with depth-10 trees: best after 3 trees (0.2824), then 0.338 after 50, while the training loss falls to 0.155. Learning rate 0.1 with
depth 3: best after 70 trees (0.2699), and only 0.2722 after 500. Small steps make mistakes small and early stopping safe.

### Idea C: which knobs matter

**6. What we found** (E041, cross-validated on training matches, one knob at a time).
- Depth matters most: depth 3 is best, depth 8 is +0.0032 worse.
- Lambda, gamma and min_child_weight hardly matter here (within 0.0004).
- Half the shots per tree (`subsample` 0.5) helps by 0.0002.
- "Further away is never better" as a monotone constraint costs nothing (−0.00007).
- Chosen: eta 0.1, depth 3, subsample 0.5, 88 trees, 0.27239. That beats v2 (0.2736) and the forest (0.27384).

### Idea D: words worth knowing

- **Bagging vs boosting:** side by side on redrawn data, averaged (cuts variance), against one after another on leftovers (cuts bias).
- **AdaBoost:** the first booster; it re-weights the shots the last trees got wrong.
- **Histogram splits:** sort each clue into about 256 bins first. Much faster, almost the same trees. Step 8.
- **Missing values:** XGBoost learns which way a missing clue goes at every question.
- **Monotonic constraints:** promise that a clue only ever pushes one way.

### Idea E: the gate

**6. What we found** (E042, validation). Booster 0.2893, v3 0.2899, v2 0.2918, StatsBomb 0.2728. Booster minus v3 −0.0006 (−0.0017 to +0.0005): not clearly better, so rejected.
Clearly worse in no group, and clearly better than v3 on direct free kicks (−0.0058). Against v2 it would have passed (−0.0025).

## 4. Decisions

| No. | Chosen | Tested or judgement |
|---|---|---|
| D-044 | Stop building from scratch; libraries from here on | The owner's choice, after E039 |
| D-045 | Reject the XGBoost candidate; v3 stays live | Tested |

## 5. Results

| Version | Log loss | AUC | Gap closed | Status |
|---|---|---|---|---|
| v2 | 0.2918 | 0.764 | 44% | Passed against v0 |
| **v3 (forest)** | **0.2899** | **0.766** | **50%** | **Live** |
| Booster (XGBoost) | 0.2893 | 0.768 | 51% | Rejected against v3 |
| StatsBomb | 0.2728 | 0.798 | 100% | Target |

## 6. What went wrong

- **My expectation for E039 said "within 0.000001".** It was 9.3e-08, so right.
- **E040:** I expected the wild booster to be best after 1 or 2 trees and worse than 0.35 after 50. It was best after 3, and 0.338 after 50. The training loss fell to 0.155, not below 0.15.
- **E041:** I expected 300 to 800 trees. The best needed only 88 to 110 at eta 0.1. I expected a best score of about 0.2735; it was 0.2724, better than I thought.
- **E042:** I expected a small gain over v3 with an interval through zero, and no free-kick problem against v2. Both right.
- **A stopped run.** The first Step 7 run was stopped halfway when the owner asked to skip the from-scratch candidate. Nothing it computed was lost: E039 and E040 had been recorded and
  repeat exactly.
- **The chart called v2 "Live"** next to v3 since Step 6. Fixed: only the newest promoted version is live.

## 7. Code tour

1. `src/shotlab/scratch/boost.py`: `weight` and `best_question` hold all of XGBoost's maths.
2. `tests/test_boost.py`: the hand example and the match with XGBoost.
3. `src/shotlab/models/boosted.py`: the knob search and the gate.
4. `src/shotlab/evaluation/gate.py`: `kinds_of_shot` and the group check (D-043).

## 8. Can I explain this?

1. Why is "fit the leftovers" the same as "step downhill"?
2. Why does a learning rate of 1 with deep trees go wrong so fast?
3. What is the difference between a forest and a booster?
4. The booster had the best cross-validated score. Why is it not live?

Answers on request.
