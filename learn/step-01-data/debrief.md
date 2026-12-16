# Step 1 debrief: data we can trust, and a live page

Numbers come from [notebook.ipynb](notebook.ipynb) and the runs E001 to E006 in `reports/`.

## 1. In one paragraph

We now have 59,962 real shots from 2,385 matches, a written judgement on every field, a locked final test, and a first model,
v0, with a web page. v0 knows one thing: where the shot was taken from.

## 2. What was done

1. **1.1 Download and parse.** One fixed version of the data, saved compressed. The parser stops if it meets a field nobody
   has judged.
2. **1.2 Leakage audit.** [docs/leakage-audit.md](../../docs/leakage-audit.md) labels every field and says why.
3. **1.3 Splits and lock.** Whole matches only. The final test was not even downloaded.
4. **1.4 Break it.** The same model, allowed to see where the ball ended up.
5. **1.5 v0 and the app.** Goal rate by position, a Shot Lab page and a Scoreboard page.

| Split | Matches | Shots without penalties | Goals |
|---|---|---|---|
| Train | 1,949 | 48,326 | 4,855 |
| Validation | 436 | 10,798 | 1,139 |
| Final test | 231 | not downloaded | not downloaded |

## 3. The ideas behind it

### Idea A: leakage

**1. What it is.** The model gets information that it would not have in real life. It looks brilliant in the test and fails
when you use it.

**2. A football picture.** A friend "predicts" the result of every match, and is always right. Then you notice that they are
watching a live stream and you are 30 seconds behind.

**3. A tiny worked example.** Five invented shots:

| Shot | Taken from | Ball ended | Goal? |
|---|---|---|---|
| A | 8 m | in the net | 1 |
| B | 9 m | goalkeeper's hands | 0 |
| C | 8 m | over the bar | 0 |
| D | 22 m | in the net | 1 |
| E | 25 m | a defender's leg | 0 |

Using "taken from", close shots score 1 of 3 and far shots 1 of 2. That is weak, but honest. Using "ball ended in the net", you are
right five times out of five, and you have learned nothing about chances.

**4. How it works inside.** Leaks come in through three doors.
- **Target leakage:** a field describes the result. Examples: `end_location`, `deflected`, `duration`.
- **Group leakage:** things that belong together are split up. Two shots from one match share teams, weather and referee. If one is
  in training and the other in the test, the test is no longer new. So we split by match.
- **Time leakage:** the model learns from the future. We train on matches up to June 2016 and validate on later ones.

**5. The maths.** A model is meant to learn

```
P(goal | what was known at the strike)
```

With a leaked field `L` it learns `P(goal | known, L)` instead. If `L` is fixed by the result, then for a shot that misses
`P(goal | known, L) = 0`, whatever the chance was really worth. The formula is correct. It answers a question nobody asked.

**6. Why it matters here.** We want to judge chances. A field from after the strike tells us about the finish.

Our own demonstration, same recipe both times, scored on matches the model had not seen:

| What the model sees | Log loss | Brier |
|---|---|---|
| Nothing, always the average | 0.3261 | 0.0904 |
| Where the shot was taken (E001) | 0.2873 | 0.0821 |
| Where the ball ended (E002) | 0.1672 | 0.0582 |

All 4,855 goals ended in one strip at the goal mouth. Of the 33,662 shots that ended elsewhere, none was a goal.

**7. What else we could do.** Delete suspicious fields by instinct: quick, but it misses things and nobody can check it. Look
for scores that are too good: useful, but only finds big leaks. We use a written audit plus that alarm.

**8. Where it breaks.** The audit is our judgement. Small leaks can hide in fields like `open_goal`, where a person may have
decided after seeing the ball go in. We marked those "unsure" and do not use them (D-012).

**9. In our code.** `src/shotlab/data/fields.py` holds the audit. `load_shots` in `src/shotlab/data/load.py` returns safe fields only.

### Idea B: selection bias and missing data

**1. What it is.** Our data is not a fair sample of all football. Some things are in it too often, and some are missing for a
reason.

**2. A football picture.** You judge a striker only from his highlights video. Every shot you see goes in.

**3. A tiny worked example.** A team takes 100 corners. Two swing dangerously towards goal and are recorded as *shots*; one goes in.
The other 98 are recorded as *passes*. In a table of shots, corners have a 50% goal rate. In real life it is 1%.

**4. How it works inside.** Ask of every dataset: who decided what gets in, and would the answer change if they had decided
differently?

**5. The maths.** Let `S` mean "the case is in our table". We can only measure `P(goal | S)`. We want `P(goal)`. They are equal only
when being in the table has nothing to do with scoring. For missing values there are three cases:
- **Completely at random:** the camera failed by accident. Harmless, only less data.
- **At random, given what we see:** long shots show fewer players because the camera is zoomed in. We can correct for it, because we
  know the distance.
- **Not at random:** the value is missing because of the value itself. A goalkeeper caught far from goal is outside the picture.
  This cannot be fixed by ignoring it.

**6. Why it matters here.**
- 79% of the training shots come from one season, 2015/16.
- Barcelona take 12% of the training shots and score 15.5% of them. In matches without Barcelona the rate is 9.4%.
- Near the corner flags there are 45 shots, and 10 of those are direct corners with 3 goals. That is the corner example above.
- On average 12.6 of the 21 other players are visible. In 47 shots the opposing goalkeeper is not, and 27.7% of those went in.

**7. What else we could do.** Weight the rare matches more, or drop Barcelona. Step 2 first checks how much the groups differ.

**8. Where it breaks.** You can only correct for what you recorded. Nobody can tell you about shots that never got into the data.

**9. In our code.** Notebook, section 4. The app greys out squares with fewer than 30 shots (`app/lab.js`, D-015).

### Idea C: borrowing from the neighbours

**1. What it is.** When a square on the pitch has few shots, we do not trust it alone. We mix it with the bigger square around it.

**2. A football picture.** A striker scores twice in his first two games. You do not expect a goal every game for ever. You
mix what you saw with what strikers usually do. After 100 games you trust his own record.

**3. A tiny worked example.** The surrounding area scores 10%. Strength is 100, so that opinion counts as 100 shots.

| Square | Own shots | Own goals | Plain rate | Mixed rate |
|---|---|---|---|---|
| Quiet | 2 | 2 | 100% | (2 + 100 × 0.10) / (2 + 100) = 11.8% |
| Busy | 1,000 | 500 | 50% | (500 + 100 × 0.10) / (1,000 + 100) = 46.4% |

The quiet square stops shouting 100%. The busy one hardly moves.

**4. How it works inside.** Start with the average of all shots. Cut the pitch into squares of 40 units and mix each with that average.
Cut each into four and mix each with its parent. Repeat down to 2.5 units, about 2.3 metres.

**5. The maths.** With `n` shots, `g` goals, parent rate `r` and strength `s`:

```
rate = (g + s*r) / (n + s)
     = n/(n+s) * (g/n)  +  s/(n+s) * r
```

It is a weighted average of the square's own rate `g/n` and the parent's rate `r`. The weights add up to 1. As `n` grows, the first
weight goes to 1 and the square speaks for itself. At `n = 0` the rate is simply `r`.

**6. Why we used it here.** With 2.5-unit squares, strength 1 scores 0.29012 and strength 100 scores 0.28727. The size (2.5) and the
strength (100) are hyperparameters. We chose them with **cross-validation**: split the training matches into five groups, hide one,
learn from four, score the hidden one, and repeat for all five. Step 5 explains it in full.

**7. What else we could have used.** Plain counting, when every square is busy. A smooth curve such as logistic regression, which is
Step 4 and copes better with empty areas.

**8. Where it breaks.** If the whole neighbourhood is empty, the parent knows nothing either. Near the corner flag v0 says 9.2%, because the
parent square is full of shots from the middle. It also jumps at the edges of squares.

**9. In our code.** `ZoneModel.fit` in `src/shotlab/models/zones.py`.

### Data licences, briefly

Free to download does not mean free to share. We may publish our analysis, not for money, with StatsBomb's name and logo. We may not pass on their
records. So the app holds only goal rates and counts per square, and the code downloads the data from the source.

### The paper: Kaufman, Rosset and Perlich, "Leakage in Data Mining" (KDD 2011)

- They define leakage as bringing in information about the answer that "should not be legitimately available".
- Their most common rule is a **no-time-machine requirement**: a model may only use what was known before the thing it predicts.
- They advise deciding what is legitimate *before* modelling, and keeping learning and predicting strictly apart.
- A warning sign is a result that is too good to be true. In one medical competition, the patient number itself predicted cancer,
  because patients from different sources had been numbered in blocks.

**What we took from it:** the question in our audit, a written list made before the first model, and the alarm in rule 8 of the plan.
[Paper (PDF)](https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf)

## 4. Decisions

| No. | Chosen | Tested or judgement |
|---|---|---|
| D-009 | Final test events are not downloaded | Judgement, lock tested |
| D-010 | 35 matches without a split stay out | Judgement |
| D-011 | Matches from before 2000 stay in | Tested, no difference |
| D-012 | "Unsure" fields are forbidden for now | Judgement from the documentation |
| D-013 | `end_location` dropped | Tested |
| D-014 | Nested squares for v0 | Partly tested |
| D-015 | Weak squares are grey in the app | Judgement |
| D-016 | Static site on GitHub Pages | Judgement |

## 5. Results

On 436 validation matches, 10,798 shots (run E004):

| | Log loss | Brier |
|---|---|---|
| Always the average rate | 0.3371 | 0.0944 |
| **v0** | **0.3019** | **0.0864** |
| StatsBomb | 0.2728 | 0.0779 |

- v0 predicted 1,160.6 goals in total. There were 1,139.
- Uncertainty: **not measured yet**. Step 2 builds the intervals, Step 5 the gate.
- Gap closed: **not measured yet**. It needs the distance-only model from Step 4.

**A check that our parsing is right.** Without La Liga, our validation set has 6,514 shots and StatsBomb scores 0.2511. The plan's trial
run reported the same two numbers.

## 6. What went wrong

- **My expectations were off.** I expected squares of 5 units; 2.5 won. I expected the cheating model under 0.15; it got 0.167, because our
  squares ignore height and a ball over the bar looks like a goal from above. I expected v0 near 0.28 on validation; it got 0.302,
  because I forgot that our set includes La Liga, which the plan's trial run did not.
- **The strict check stopped the first parse.** Three corner kicks were taken 0.1 to 0.2 units over the line. They are real, and one was
  a goal. The check now allows half a unit.
- **The best strength was the largest I had tried.** That can mean the true best lies further out, so I searched further. 200 ties and
  larger is worse.
- **The first map was embarrassing.** Corner flags looked more dangerous than the edge of the box. The app now greys out what it cannot know.
- **The data repository had moved** to a new owner name. Same files, same licence.

## 7. Code tour

1. `src/shotlab/data/fields.py`: the audit. Read the reasons.
2. `src/shotlab/data/splits.py:36`: `assign_split`, the rules for every match, and the lock below it.
3. `src/shotlab/data/load.py:40`: the only door to the data.
4. `src/shotlab/models/zones.py:50`: the whole learning algorithm.
5. `app/model.js`: the same lookup again, in the browser.

## 8. Can I explain this?

1. What is leakage, and how would you notice it?
2. Why do you split by match and not by shot?
3. Your data is full of Barcelona. Why is that a problem, and what can you still claim?
4. A square has 2 shots and 2 goals. What does v0 say, and why not 100%?
5. Why is `open_goal` forbidden when it would clearly help?

Answers on request.
