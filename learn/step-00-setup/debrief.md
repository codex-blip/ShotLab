# Step 0 debrief: setup and map

Numbers in the ideas section come from [notebook.ipynb](notebook.ipynb). Its shots are invented or simulated, so
nothing here is a finding about football.

## 1. In one paragraph

There is now a working project: an installable Python package, tests, a CI workflow, a written problem statement,
a concept map, a decision report and ten chances for you to guess. There is no model, no match data and no app yet.

## 2. What was done

1. **Checked the plan against the source.** Match counts, licence, pitch coordinates and library support.
2. **0.1 Skeleton.** Package layout, tests, CI and a short `CLAUDE.md`.
3. **0.2 Guesses.** Ten invented chances in `learn/my-guesses.csv`, each with coordinates every model can score.
4. **0.3 Problem.** `docs/problem.md`: input, output, users, what counts as improvement, what is forbidden.
5. **0.4 Concept map.** `docs/concept-map.md` links each topic to the step that first needs it.
6. **0.5 Decisions.** D-001 to D-007 in `docs/decisions.md`.

## 3. The ideas behind it

### Idea A: supervised learning

**1. What it is.** You show the computer many past examples together with the right answers. It finds a rule that
it can use on new examples.

**2. A football picture.** A young scout watches thousands of shots and is told after each one whether it went in.
Nobody explains why. After a while the scout can look at a new chance and say "those usually go in".

**3. A tiny worked example.** Six invented shots:

| Distance (m) | 5 | 7 | 10 | 14 | 20 | 26 |
|---|---|---|---|---|---|---|
| Goal? | 1 | 0 | 1 | 0 | 0 | 0 |

Cut at 12 metres and count. Closer: 2 goals from 3 shots = 0.667. Further: 0 from 3 = 0. For a new shot from
9 metres, the model answers 0.667.

**4. How it works inside.**
1. Choose the features (distance) and the label (goal or not).
2. Choose a family of rules ("one goal rate per zone").
3. Choose a score that says how wrong a rule is.
4. Pick the numbers inside the rule that make the score best on the training shots.
5. Test the rule on shots it has not seen.

**5. The maths.** Take one zone with `n` shots. Let `y_i` be 1 if shot `i` was a goal and 0 if not. We want one
number `p` for the whole zone that makes the average squared gap smallest:

```
L(p)  = (1/n) * sum (p - y_i)^2
dL/dp = (1/n) * sum 2(p - y_i)
      = 2p - (2/n) * sum y_i
```

At the lowest point the slope is zero:

```
2p = (2/n) * sum y_i
p  = (1/n) * sum y_i = goals / shots
```

The second derivative is 2, which is positive, so this is a minimum. Counting the goal rate is therefore not a
shortcut: it is the best answer under this score.

**6. Why we use it here.** We have past shots with known results, and the link from position to goal is too messy
to write down by hand.

**7. What else we could use.** A formula from an expert, which is better with almost no data. Unsupervised
learning, which groups shots by similarity without labels, when nobody knows the answers.

**8. Where it breaks.** It assumes new shots resemble the training shots. Ours lean towards Barcelona and 2015/16.
It also learns links, not causes, and copies any mistake in the labels.

**9. In our code.** Notebook section 2. The first real use is v0 in Step 1.

### Idea B: a probability instead of yes or no

**1. What it is.** Instead of saying "goal" or "no goal", the model says how likely a goal is. That keeps the
difference between a decent chance and a hopeless one.

**2. A football picture.** A striker misses from 6 metres, then from 35. "No goal" describes both. Any fan knows
that only one of them deserves head in hands.

**3. A tiny worked example.** Five invented shots. Only A went in.

| Shot | Result | Careful model | Squared gap | Flat model | Squared gap |
|---|---|---|---|---|---|
| A | 1 | 0.45 | 0.3025 | 0.10 | 0.8100 |
| B | 0 | 0.20 | 0.0400 | 0.10 | 0.0100 |
| C | 0 | 0.03 | 0.0009 | 0.10 | 0.0100 |
| D | 0 | 0.35 | 0.1225 | 0.10 | 0.0100 |
| E | 0 | 0.05 | 0.0025 | 0.10 | 0.0100 |
| **Average** | | | **0.0937** | | **0.1700** |

With a 50% threshold both models say "no goal" five times, so both are 80% accurate. The average squared gap,
called the **Brier score**, prefers the careful model.

**4. How it works inside.**
1. The model outputs a number between 0 and 1 for each shot.
2. We compare that number with what happened, 1 or 0.
3. We average over many shots, because one shot can never prove a probability wrong.
4. A yes/no answer, if somebody needs one, comes last, by choosing a threshold.

**5. The maths.** Suppose the true chance of a goal is `q` and the model says `p`. The outcome is 1 with
probability `q` and 0 with probability `1 - q`. The expected squared gap is:

```
E = q(1 - p)^2 + (1 - q)(0 - p)^2
  = q(1 - 2p + p^2) + (1 - q)p^2
  = q - 2qp + qp^2 + p^2 - qp^2
  = q - 2qp + p^2
  = (p^2 - 2qp + q^2) + (q - q^2)
  = (p - q)^2 + q(1 - q)
```

- `(p - q)^2` is our mistake. It is zero only when `p = q`, so the honest answer is the best answer. A score with
  this property is called **proper**. Step 5 returns to this.
- `q(1 - q)` is pure chance. No model can remove it, which is why a perfect model still has an error above zero.

**6. Why we use it here.** Most shots miss. A yes/no model would say "no goal" almost every time and teach us
nothing.

**7. What else we could use.** A yes/no classifier, when the only thing that matters is one fixed decision. A
ranking, when you only need the best ten chances and not how good they are.

**8. Where it breaks.** A probability is only useful if it is honest: 30% chances should go in about 30% of the
time. Step 10 checks that. People also read 30% as "will not happen".

**9. In our code.** Notebook section 3. D-001 and D-003 record the choice.

### Idea C: parameters and hyperparameters

**1. What it is.** Parameters are the numbers a model learns from data. Hyperparameters are the settings you choose
before it starts learning.

**2. A football picture.** The coach picks the formation before kick-off: that is the hyperparameter. The players
then find their exact positions during the match: those are the parameters. You cannot judge a formation only by
how it looks in training against your own reserves.

**3. A tiny worked example.** Use the six shots from idea A, then test on three new ones: 5.5 m (miss), 9.5 m (goal)
and 13 m (miss).

| Setting | Predictions | Squared gaps | Brier |
|---|---|---|---|
| 1 zone | 0.333, 0.333, 0.333 | 0.111, 0.444, 0.111 | 0.222 |
| 2 zones | 0.667, 0.667, 0 | 0.444, 0.111, 0 | **0.185** |
| 6 zones (copy the nearest old shot) | 1, 1, 0 | 1, 0, 0 | 0.333 |

Six zones make no mistakes at all on the training shots and are the worst on the new ones.

**4. How it works inside.**
1. Choose a few candidate settings.
2. For each setting, learn the parameters on the training shots.
3. Score each one on shots kept aside.
4. Keep the setting with the best score there.
5. Report the final result on a third set, because the second one helped you choose.

**5. The maths.** Let `h` be the hyperparameter, `w` the parameters and `L` the average error.

```
w*(h) = the w that minimises L_train(w, h)            learning
h*    = the h that minimises L_validation(w*(h), h)   choosing
```

If you chose `h` with `L_train` instead, finer zones could never lose: splitting a zone in two and keeping the same
rate on both sides gives the same training error, and adjusting the two rates can only lower it. So training error
always votes for more zones.

The simulation shows it. Averages over 300 training sets of 400 simulated shots:

| Zones | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| Training shots | 0.1507 | 0.1307 | 0.1236 | 0.1206 | 0.1176 | 0.1128 | 0.1035 | 0.0866 |
| New shots | 0.1492 | 0.1322 | 0.1264 | **0.1262** | 0.1285 | 0.1337 | 0.1458 | 0.1707 |

Too few zones is **underfitting**. Too many is **overfitting**. Four and eight zones are almost tied, so "8 is best"
is weaker than it looks. Even the true curve scores 0.1228, which is the pure-chance part from idea B.

**6. Why we use it here.** v0 in Step 1 is exactly this model on a pitch, so zone size is our first real
hyperparameter.

**7. What else we could use.** Cross-validation, which reuses the data several times and is better when shots are
scarce (Step 5). A rule of thumb, when the setting hardly matters.

**8. Where it breaks.** Try enough settings and one will win on the validation shots by luck. That is why the final
test set stays locked until Step 13.

**9. In our code.** Notebook section 4, functions `fit_zones` and `predict_zones`.

## 4. Decisions

| No. | Chosen | Dropped | Tested or judgement |
|---|---|---|---|
| D-001 | Probability per shot | Yes/no, match result, team goals | Judgement |
| D-002 | StatsBomb Open Data | Scraped, paid, simulated data | Counts and licence checked |
| D-003 | Log loss, for now | Brier, AUC, accuracy | Judgement, tested in Step 5 |
| D-004 | No penalties | Include, include with a flag | Judgement |
| D-005 | Python 3.13 | 3.15, 3.14 | Tested |
| D-006 | Invented chances with coordinates | Text only, real shots | Judgement |
| D-007 | No raw records in anything published | Ignore only `data/`, publish nothing | Our reading of the licence |

## 5. Results

There is no model, so there is no before and after. Model quality: **not measured yet**.

- The tests, the linter and the notebook pass on this machine.
- The CI workflow has **not** run. It needs a GitHub repository, which does not exist yet.

## 6. What went wrong

- **The default Python would have failed in Step 8.** CatBoost has no prebuilt package for 3.15. Found by checking
  every library now instead of then (D-005).
- **A small git trap.** The usual ignore rule `data/` would also have hidden our own code in `src/shotlab/data/`. The
  rule is now `/data/`, and tests fail if either mistake returns. Both mistakes were made on purpose to check.
- **The first chance map hid players.** In the crowded header, defender markers covered the shooter. The markers are
  now smaller and the shooter is drawn on top.
- **The plan has weak spots.** They are listed in `PROGRESS.md` with a proposal for each.

## 7. Code tour

1. `docs/problem.md`: the whole project on one page.
2. `src/shotlab/pitch.py:20`: distance to goal, and why "metres" is only approximate.
3. `tests/test_skeleton.py:17`: the test that stops licensed data from entering git.
4. `tests/test_guesses.py:33`: checks the words of each chance against its coordinates.
5. `notebook.ipynb`, section 4: `fit_zones`, a complete learning algorithm in four lines.

## 8. Can I explain this?

1. Why does the project predict a probability and not goal or no goal?
2. A shot your model rated at 5% went in. Is the model wrong?
3. What is the difference between a parameter and a hyperparameter in your first model?
4. Why can you not choose the number of zones by looking at the training error?
5. Why does even a perfect expected-goals model have an error above zero?

Answers on request.

---

**Added on 2026-12-16, after the debrief:** the GitHub repository now exists and the first CI run passed.
