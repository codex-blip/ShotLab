# Step 2 on one page

**Bootstrap:** draw as many matches as you have, putting each back. Compute the number. Repeat 2,000 times. Keep the middle 95%.

- Redraw the unit that belongs together: **matches**, not shots.
- Standard error of a rate: `sqrt(p(1-p)/n)`. Half the error needs four times the shots.
- It measures luck, not mistakes in the model.

**Comparing two models:** compare them shot by shot on the same matches. v0 leads the average by 0.035 (0.030 to 0.041). Not luck.

**Confounding:** something else differs between the groups. Compare like with like.

| Open play | Feet | Headers |
|---|---|---|
| Overall | 10.1% | 10.8% |
| From the same squares | 29.6% | 10.8% |

A pattern that flips when you split it is **Simpson's paradox**. Even a fair comparison shows a pattern, not a cause.

**p-value:** how often pure chance would look at least this convincing. 100 useless tests give about 5 "discoveries". **Bonferroni:** divide the limit by the
number of tests. Also ask how *big* the effect is.

**Regression to the mean:** extremes are partly luck. Best quarter of strikers: 21.8%, then 18.0%.

- `next = average + r × (first - average)`
- Equal weight for own record and average after `50(1 - r)/r` shots: about 65 here, but the interval is 29 to 193.

**Pitfalls**

- A perfect total that hides two opposite errors: tournaments -1.6, La Liga +1.7 goals per 100 shots.
- Reading a steady number as a correct one.
- Planning a test after seeing the result and calling it proof.
