# Step 3 on one page

**Least squares:** the line with the smallest average squared miss. Solve `X'X w = X'y`. The misses then have nothing left to do with the features.

**Walking downhill:** `w ← w - rate × slope`. Too small a rate is slow, too large a rate explodes. Standardise the features first.

**Measuring misses**

| | Meaning |
|---|---|
| MAE | Average size of a miss, in goals |
| RMSE | The same, but big misses count more |
| R squared | Share of the ups and downs explained; 0 is "always the average" |

**Know the ceiling:** even perfect chances would give R squared 0.35 for goals in one match. StatsBomb reaches 0.32, v0 0.14, counting shots 0.07.

**Collinearity:** features that repeat each other keep the prediction good and make the coefficients meaningless. **Ridge** adds `penalty × sum of w²` and shares the credit.

**Counts:** goals are 0, 1, 2... Use a Poisson distribution, not a bell curve.

**Use linear regression when** the answer is an amount and the pattern is roughly straight.
**Avoid it when** the answer is a probability: ours went below 0% from 29 metres on, and 74 "impossible" shots were goals.

**Pitfalls**

- Reading a slope as a cause. Losing teams shoot more.
- Calling a score bad without asking what is possible.
- Reading single coefficients when features are related.
- Joining tables by name. Two clubs were spelled two ways.
