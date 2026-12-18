# Step 5 on one page

| Score | Asks | Use it? |
|---|---|---|
| Accuracy | Right "goal / no goal" at 50%? | No. "Never a goal" gets 89.5% |
| ROC AUC | Do goals get higher numbers than misses? | To compare rankings. Blind to wrong numbers |
| Average precision | Of the shots called likely, how many went in? | When goals are rare. Guessing scores 0.105 |
| Brier | Average squared miss of the chance | Yes, easy to explain |
| **Log loss** | -ln(chance given to what happened) | **Main score.** Proper, punishes confident mistakes |

**Proper scoring rule:** your best expected score comes from saying what you truly believe.

**AUC by ranking:** `(sum of goals' ranks - G(G+1)/2) / (G × M)`. Ties count half.

**The gate:** same shots, difference shot by shot, interval by redrawing whole matches. Live only if the whole interval is below zero. v2 against v0: -0.0101 (-0.0134 to -0.0069). Passed.

**Bias:** wrong on average. **Variance:** jumps with the training set. More knobs: less bias, usually more variance.

**Learning curve:** v2 is flat after about 300 matches. Gains now need new information, such as defenders.

**Pitfalls**

- Comparing two intervals instead of the paired difference.
- Tuning on the validation set until it looks good. It wears out.
- Reporting the one group out of many that looked best.
- Trusting accuracy on rare events.
