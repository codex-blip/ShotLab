# Step 6 debrief: what can a straight line not see?

Numbers come from [notebook.ipynb](notebook.ipynb) and the runs E032 to E038 in `reports/`. Examples marked "invented" are for checking by hand.

## 1. In one paragraph

A decision tree asks yes/no questions about a shot and gives each final group its own goal rate. One tree on its own memorises and wobbles. A random forest grows 200 trees, each
on a redraw of the shots and each looking at only 3 random clues per question, and averages them. With the same seven clues as v2, the forest beat v2 on the validation matches by 0.0019
per shot (0.0002 to 0.0038), so it passed the gate and is now **v3**, the version visitors see first. It is clearly worse than v2 on direct free kicks, and the app says so. The whole forest
runs in the browser.

## 2. What was done

1. **6.1** The best split of 8 invented shots, by hand, with Gini and entropy: "closer than 12 m?".
2. **6.2** A decision tree from scratch (`src/shotlab/scratch/tree.py`), checked against scikit-learn, then grown until it memorised.
3. **6.3** Bagging and random features: a forest from scratch, with out-of-bag predictions.
4. **6.4** The pitch as each model sees it, in the notebook and on the Explore page.
5. **6.5** Impurity against permutation importance, with two random decoys.
6. **App:** pitch maps on Explore; v3 in the Lab, with a free-kick warning; the Scoreboard and Teams page on v3.

## 3. The ideas behind it

### Idea A: a decision tree and its best question

**1. What it is.** A flowchart of yes/no questions about the clues. At the bottom, each leaf gives the share of its training shots that went in.

**2. A football picture.** A scout's checklist: "inside the box? Header? First time?" Every answer narrows the group, and the scout remembers how often that kind of shot went in.

**3. A tiny worked example** (invented, the notebook's section 1). 8 shots at 4, 6, 8, 11, 13, 17, 22 and 27 m; the shots at 4, 6 and 11 m went in. "Closer than 12 m?" puts 3 goals in 4
shots on one side and 0 in 4 on the other.

**4. How it works inside.** Gini impurity of a group with goal share p is `2p(1-p)`: the chance that two shots drawn from it disagree. All 8 shots: p = 3/8, Gini 0.469. After the split:
(4 × 0.375 + 4 × 0) / 8 = 0.1875. Gain 0.281, the largest of all 7 possible cuts; "closer than 7 m?" comes second with 0.260. Entropy picks the same cut.

**5. The maths.** Gain = impurity(parent) − Σ (shots in child / shots in parent) × impurity(child). The code sorts the shots once and counts the goals cumulatively, so all cuts are scored in
one pass.

**6. What we found** (E032). With the same settings, our tree and scikit-learn's give exactly the same chance to 99.8% of validation shots; AUC 0.7597 for both.

**7. Also explain: greedy search.** The tree takes the best question now and never goes back. A worse first question can sometimes lead to better ones later; checking all trees is far too slow.

**8. Where it breaks: ties.** Sometimes two questions remove exactly the same impurity. Our code takes the first clue in the list; scikit-learn shuffles the clues first. That is the 0.2%.
`tests/test_tree.py` finds such a tie and shows the trees are identical without ties.

**9. In our code.** `gini`, `entropy`, `best_split` and `grow`, `src/shotlab/scratch/tree.py`.

### Idea B: a tree that learns too much

**1. What it is.** With no depth limit, a tree keeps splitting until every leaf is pure.

**2. A football picture.** A scout who remembers that "the shot from 13.4 m on a Tuesday by a left-footer" went in, and now rates every such shot at 100%.

**6. What we found** (E033, grouped cross-validation on training matches). Depth 4: 0.276 on its own shots, 0.280 on other matches. No limit: 6,729 leaves, 0.032 on its own shots, 5.05 on
other matches, because 98% of its answers are exactly 0% or 100% and a goal from a "0%" leaf costs as much as hundreds of ordinary shots. The best single tree (depth 6, at least 200 shots per
leaf) scored 0.2758, worse than v2's 0.2736.

**7. Also explain: why trees cannot extrapolate.** A leaf can only repeat rates it has seen. Trained on shots between 5 and 25 m (simulated), a tree says 57% at 2 m where the truth is 70%;
the logistic curve continues its line and says 71%.

### Idea C: the random forest

**1. What it is.** Many trees, each grown on a bootstrap redraw of the shots and allowed to look at only a few random clues per question, averaged.

**2. A football picture.** Ask 200 scouts who each watched a different random set of matches and who each may only use a few criteria per decision. Their average beats any one of them.

**3. A tiny example** (invented). Three trees say 20%, 30% and 10% for a shot. The forest says 20%. If one tree's quirk made it say 30%, the others pull it back.

**4. How it works inside.** If each tree's answer wobbles by σ² and two trees correlate by ρ, the average of B trees wobbles by `ρσ² + (1 − ρ)σ²/B`. More trees shrink only the second part.
Making trees less alike (smaller ρ) shrinks the first. Random clues per question do that.

**6. What we found** (E034). Best: 3 clues per question, at least 100 shots per leaf: 0.27384, about level with v2's 0.2736 on the same folds. 1 tree 0.308; 25 trees 0.2742; 100 and 200 trees
the same to 0.00002. Correlation between two trees' answers: 0.79 with 1 clue per question, 0.86 with all 7.

**7. Also explain: out-of-bag error.** Each tree misses about 37% of the shots (`(1 − 1/n)^n ≈ 1/e`). Scoring each shot only with the trees that never saw it gives a free test: 0.27372,
within 0.0002 of cross-validation. It redraws shots, not matches, so we still choose by grouped cross-validation (D-039).

**9. In our code.** `forest` and `predict_forest`, `src/shotlab/scratch/tree.py` (from scratch); `src/shotlab/models/forest.py` (scikit-learn, for the searches).

### Idea D: which clues matter

- **Impurity importance:** add up how much each clue lowered the impurity, across all trees. A random number got 3.6%, more than counter-attacks (1.1%) and free kicks (0.4%), because it
  offers thousands of cut points and some look useful by luck (E035).
- **Permutation importance:** shuffle one clue on matches the forest has not seen and watch the log loss. Random number +0.00008, angle +0.033, distance +0.026, header +0.011.
- Angle beats distance in both. They carry much of the same information, so they share the credit. Importance does not say whether a clue raises or lowers the chance: SHAP, Step 10.

### Idea E: the gate, and looking at the parts

**6. What we found** (E036 to E038). On validation: v2 0.2918, single tree 0.2919, forest 0.2899, StatsBomb 0.2728. Forest minus v2: −0.0019 (−0.0038 to −0.0002): passed. Gap closed
50% (43% to 57%), against v2's 44%. The published copy in the app gives the same chances as scikit-learn (largest gap 7.8e-08) and the same verdict.

By group (E038): World Cups and Euros −0.0025, Leverkusen −0.0036, Barcelona −0.0007, headers −0.0002, **direct free kicks +0.0087 (0.0008 to 0.0171)**: clearly worse. v3 expects 35 goals
from 557 free kicks; 41 went in, and v2 expected 40.

**8. Where it breaks.** Free kicks are about 5% of shots. A forest that may look at only 3 random clues per question rarely gets to ask "free kick?" before its leaves are too small to split.

## 4. Decisions

| No. | Chosen | Tested or judgement |
|---|---|---|
| D-039 | Forest settings by grouped cross-validation: 3 clues per question, 100 shots per leaf, 200 trees | Tested |
| D-040 | Permutation importance, not impurity importance | Tested |
| D-041 | Promote the forest as v3, and warn about free kicks | Tested |
| D-042 | The browser walks all 200 trees; float32 thresholds keep it exact (revisits D-034) | Tested |
| D-043 | From Step 7, the gate also fails a version that is clearly worse in one of five groups | Judgement, written before any Step 7 result |

## 5. Results

| Version | Log loss | AUC | Gap closed | Status |
|---|---|---|---|---|
| v0 | 0.3019 | 0.727 | 14% | Reference |
| v1 | 0.3067 | 0.722 | 0% | Reference |
| v2 | 0.2918 | 0.764 | 44% | Passed against v0 |
| One tree | 0.2919 | 0.763 | 44% | Not a candidate |
| **v3 (forest)** | **0.2899** | **0.766** | **50%** | **Live** |
| StatsBomb | 0.2728 | 0.798 | 100% | Target |

## 6. What went wrong

- **I expected the forest to be rejected** (a gain of about 0.001 with an interval through zero). It gained 0.0019 and the interval stayed below zero. In cross-validation it was level with
  v2, so part of the win may be luck in which matches ended up in validation.
- **I expected the random number to take more than 5% of the impurity importance.** It took 3.6%. The trap is real, but smaller than I guessed, because leaves of 100 shots limit the
  lucky cuts.
- **I expected the best forest to use 2 or 3 clues and leaves of 50 to 100.** It did (3 and 100). But I also expected it to beat v2 by about 0.001 in cross-validation, and it was
  0.0002 *behind* (0.27384 against 0.2736). The win showed up only on validation.
- **I expected distance to be the most important clue in both measures.** Angle came first in both.
- **I expected a fully grown tree to score worse than 0.4 on other matches.** It scored 5.05, far worse, because of the exact 0% and 100% answers.
- **Free kicks got worse,** which I had not thought about at all until the breakdown that D-038 asks for. That is why we look at the parts.
- **A notebook sentence was wrong:** I wrote that the forest climbs faster than v2 near the goal. The numbers show the opposite (6 m: forest 46%, v2 53%). Fixed before committing.

## 7. Code tour

1. `src/shotlab/scratch/tree.py`: the whole tree and forest in about 170 lines.
2. `tests/test_tree.py`: the hand example, the scikit-learn check, and the tie.
3. `src/shotlab/models/v3.py`: how 200 trees become four lists each, and the float32 trick.
4. `app/model.js`: `leaf` and `forestChance`, the same walk in the browser.
5. `app/maps.js`: the three pitch maps.

## 8. Can I explain this?

1. Why does a tree with no limit do so badly on new matches, when it is almost perfect on its own?
2. Why does a forest let each question look at only a few clues?
3. What is out-of-bag error, and why do we not use it to choose settings?
4. A random column gets 3.6% importance. What does that tell you about impurity importance?
5. v3 passed the gate but is worse on free kicks. Why did it still go live?

Answers on request.
