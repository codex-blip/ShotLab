# Step 4 on one page

**Logistic regression:** a straight line for log-odds, bent by the sigmoid.

```
log-odds = start + weight × clue + ...        chance = 1 / (1 + e^(-log-odds))
odds = chance / (1 - chance)                  20% is odds of 0.25
```

**Learning:** make the average log loss small. Slope for one clue = average of `(chance - what happened) × clue`. It is one bowl. No formula gives the bottom, so walk (gradient descent) or jump (Newton).

**Reading a weight:** `e^weight` multiplies the odds, with everything else the same.

| v2 | Odds times |
|---|---|
| One metre further away | 0.88 |
| 10 degrees more goal to aim at | 1.30 |
| Header | 0.32 |
| Duel won in the air | 0.44 |
| First-time shot | 0.80 |
| Counter-attack | 1.81 |
| Direct free kick | 2.60 |

**Penalties:** ridge (L2) shrinks everything a bit. Lasso (L1) pushes useless clues to exactly zero. scikit-learn: `alpha = 2 × shots × ridge`, and `C = 1 / alpha`.

**Result:** v2 closes 44% (37% to 52%) of the gap to StatsBomb. v0: 14%. v1: 0% by definition.

**Use it when** the answer is yes or no and you want a small model you can explain.
**Avoid it when** clues work together in ways you cannot write down. Trees find those by themselves (Step 6).

**Pitfalls**

- Reading odds as chances, or weights as causes.
- Forgetting "everything else the same": first-time shots score more often, but are harder from the same spot.
- No penalty and few shots: perfect separation, and no answer.
- Trusting one good-looking group out of five.
