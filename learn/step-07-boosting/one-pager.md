# Step 7 on one page

**Boosting:** add small trees one after another; each is fitted to what the sum so far still gets wrong. Keep only `eta` of each.

**Gradient:** the leftover is the negative slope of the loss. Log loss: `g = p − y`, `h = p(1 − p)`.

**Leaf:** moves the log-odds by `−G / (H + λ)`. **Split gain:** `G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)`, must beat `gamma`.

| Knob | What it does | Here |
|---|---|---|
| eta | Size of each step | 0.1 (0.3 is worse) |
| max_depth | Size of each tree | 3; depth 8 is +0.0032 worse |
| reg_lambda, gamma, min_child_weight | Brakes on leaves and splits | Hardly matter |
| subsample | Share of shots each tree sees | 0.5 helps by 0.0002 |
| rounds | Number of trees | 88, chosen by cross-validation |

**Bagging vs boosting:** side by side and averaged (forest, less variance) against one after another (booster, less bias).

**The gate:** booster minus v3 −0.0006 (−0.0017 to +0.0005). Rejected; v3 stays live.

**Pitfalls**

- Learning rate 1 with deep trees: best after 3 trees, then memorising.
- Choosing the number of trees on the validation matches.
- Reading the best cross-validated setting as proven better: 27 settings were tried.
