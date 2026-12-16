# Step 0 on one page

**Supervised learning:** learn a rule from examples with known answers. Features go in, a prediction comes out,
the label tells us how good it was.

**Probability vs yes/no:** most shots miss, so "no goal" is nearly always right and nearly always useless.

- Brier score = average of (p - y)², with y = 1 for a goal and 0 otherwise. Lower is better.
- A flat 10% and a careful model can have the same accuracy and very different Brier scores.
- One shot can never prove a probability right or wrong. Groups of similar shots can.

**Parameters vs hyperparameters:**

| | Parameter | Hyperparameter |
|---|---|---|
| Set by | the data | us, before learning |
| Our example | goal rate in each zone | number of zones |
| How to choose | fit to training shots | compare on shots the model has not seen |

**Pitfalls**

- Trusting training error. It improves as the model memorises.
- Believing a 0% or 100% that comes from a few shots.
- Choosing a setting on the same shots you report the final score on.

**When to use a counting model:** as a first baseline with one or two features and plenty of shots per zone.
