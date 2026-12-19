# Step 6 on one page

**Decision tree:** yes/no questions about the clues; each leaf gives the goal rate of its training shots.

**Best question:** the one that lowers the impurity the most. Gini = `2p(1-p)`, entropy = `-p log2 p - (1-p) log2 (1-p)`. They nearly always agree.

**Greedy:** best question now, never reconsidered.

**Overfitting:** no depth limit gives 6,729 leaves, 0.032 on its own shots and 5.05 on other matches. Limit the depth and the leaf size.

**Cannot extrapolate:** beyond the training data a tree repeats its last leaf.

**Random forest:** many trees, each on a bootstrap redraw, each question allowed only a few random clues; average them.
Wobble of the average = `ρσ² + (1-ρ)σ²/B`. More trees shrink the second part; less alike trees shrink the first.

**Out-of-bag:** each tree misses about 37% of shots, so each shot can be scored by the trees that never saw it. A free test, but it redraws shots, not matches.

**Importance:** impurity importance gives a random number 3.6%. Permutation importance on unseen matches gives it nothing. Use permutation (then SHAP, Step 10).

| On validation | Log loss | Gap closed |
|---|---|---|
| v2 (logistic) | 0.2918 | 44% |
| One tree | 0.2919 | 44% |
| **v3 (forest, live)** | **0.2899** | **50%** |
| StatsBomb | 0.2728 | 100% |

Forest minus v2: −0.0019 (−0.0038 to −0.0002). Passed. Worse on direct free kicks: +0.0087 (0.0008 to 0.0171).

**Pitfalls**

- Trusting a deep tree's 0% and 100%.
- Choosing settings with out-of-bag error when shots from one match are linked.
- Reading impurity importance as "what matters".
- Looking only at the overall score: always check the parts.
