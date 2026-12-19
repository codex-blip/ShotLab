# Decision report

| No. | Step | Decision | Status |
|---|---|---|---|
| D-001 | 0 | Predict the goal probability of a single shot | taken |
| D-002 | 0 | Use StatsBomb Open Data | taken |
| D-003 | 0 | Expect log loss to be the main metric, confirm in Step 5 | taken; confirmed by D-035 |
| D-004 | 0 | Leave out penalties | taken |
| D-005 | 0 | Use Python 3.13, not the machine's default 3.15 | taken |
| D-006 | 0 | Invent the ten guess chances and give them full coordinates | taken |
| D-007 | 0 | Keep raw StatsBomb records out of everything we commit or publish | taken |
| D-008 | 0 | Claude fills in the ten guesses, labelled as Claude's | taken |
| D-009 | 1 | Do not even download the final test's events | taken |
| D-010 | 1 | Leave out the 35 men's matches that fit no split | taken |
| D-011 | 1 | Keep the 35 training matches from before 2000 | taken |
| D-012 | 1 | Treat every "unsure" field as forbidden | taken |
| D-013 | 1 | Drop `end_location` as an input | dropped |
| D-014 | 1 | Build v0 from nested squares that borrow from their surroundings | taken |
| D-015 | 1 | Grey out squares with fewer than 30 shots in the app | taken |
| D-016 | 1 | Host a static site on GitHub Pages and compute in the browser | taken |
| D-017 | 2 | Redraw whole matches, not shots, for every interval | taken |
| D-018 | 2 | Body part must be in the model from v2, with its own effect of distance | taken; the distance part replaced by D-031 |
| D-019 | 2 | Do not reweight the training data for drift; report every kind of match | taken |
| D-020 | 2 | Rate no player's finishing before Step 11 | taken |
| D-021 | 2 | Show seven named zones with plain counts and intervals; keep the 30-shot rule | taken |
| D-022 | 2 | Do not choose features by p-value | taken |
| D-023 | 3 | Allow StatsBomb xG to describe teams, never near the shot model | taken |
| D-024 | 3 | Judge teams by our own chances, and draw a band for luck | taken |
| D-025 | 3 | Do not rank teams or inputs from one season | taken |
| D-026 | 3 | Keep related features, use a small penalty, do not read single coefficients | taken |
| D-027 | 3 | Drop linear regression for single shots | dropped |
| D-028 | 3 | For teams, count goals from shots only, and merge two club spellings | taken |
| D-029 | 4 | v0 and v1 are reference points; the promotion gate starts at v2 | taken |
| D-030 | 4 | v2 is provisional, and the app opens on v0 until v2 passes the gate | taken |
| D-031 | 4 | Add clues one at a time; drop "after a dribble" and the separate distance effect for headers | taken |
| D-032 | 4 | Use a small ridge penalty of 0.0001, not lasso | taken |
| D-033 | 4 | Do not claim to beat StatsBomb on free kicks | taken |
| D-034 | 4 | scikit-learn fits the official version, the browser repeats the sum, and a test compares them | taken; extended by D-042 |
| D-035 | 5 | Log loss decides; accuracy is not used; AUC and Brier are reported | taken; confirms D-003 |
| D-036 | 5 | Promote v2; open the app on the newest promoted version; Teams uses it | taken |
| D-037 | 5 | No extra bends in distance; the next gain must come from new information | taken |
| D-038 | 5 | Run the gate on all validation matches, with a breakdown beside it | taken |
| D-039 | 6 | The forest candidate: 3 clues per question, at least 100 shots per leaf, 200 trees, chosen by grouped cross-validation | taken |
| D-040 | 6 | Report permutation importance on unseen matches; show impurity importance only beside a random decoy | taken |
| D-041 | 6 | Promote the forest as v3, and say where it is worse | taken |
| D-042 | 6 | The browser walks the published trees; float32 thresholds keep it exact | taken; revisits D-034 |
| D-043 | 6 | From Step 7, a version also fails the gate if it is clearly worse in one of the five D-038 groups | taken; extends D-038 |
| D-044 | 7 | Stop building models from scratch; libraries do the work from Step 7 on | taken; the owner's choice |
| D-045 | 7 | Reject the XGBoost candidate; v3 stays live | taken |

## D-001: Predict the goal probability of a single shot
Step: 0          Status: taken
Question:        What should the model predict? Everything else depends on this.
Options:         (a) goal probability per shot; (b) goal or no goal; (c) match result; (d) goals per team
Chosen:          (a), as the plan sets out.
Evidence:        Judgement. The notebook's invented five-shot example shows why (b) loses information: two
                 models with equal accuracy (80%) have Brier scores of 0.0937 and 0.1700.
Why not others:  (b) says "no goal" for almost every shot. (c) has one label per match, so far less data.
                 (d) hides which chances were good.
Cost or risk:    We ignore dangerous attacks that end without a shot.
Would change if: The question became "who wins?" or "how dangerous was this attack?"
In simple words: Most shots miss, so a yes/no answer is nearly always "no". A probability tells a good chance
                 from a bad one even when both miss.

## D-002: Use StatsBomb Open Data
Step: 0          Status: taken
Question:        Which data can support this model, legally and free of charge?
Options:         (a) StatsBomb Open Data; (b) scraped shot data from a website; (c) paid data; (d) simulated data
Chosen:          (a), as the plan sets out.
Evidence:        Checked on 2026-12-16 from the repository's match lists: 3,961 matches, 2,651 men's and 1,310
                 women's. The licence (last updated 8 September 2023) was read in full. That script was a
                 one-off; Step 1 recounts with committed code.
Why not others:  (b) has unclear rights and usually no player positions. (c) costs money. (d) can only teach us
                 what we put in.
Cost or risk:    Not a random sample: many seasons contain only one club's matches. Non-commercial use only, and
                 StatsBomb may withdraw access at any time.
Would change if: A free source offered player positions for full recent seasons.
In simple words: It is free, it shows where the defenders and goalkeeper stood, and it includes a professional
                 model's score to compare against. The price is a lot of Barcelona.

## D-003: Expect log loss to be the main metric, confirm in Step 5
Step: 0          Status: taken
Question:        How do we score a probability when we only ever see goal or no goal?
Options:         (a) log loss; (b) Brier score; (c) AUC; (d) accuracy
Chosen:          (a), provisionally. Step 5 tests the alternatives properly.
Evidence:        Judgement, plus arithmetic. If a shot rated 1% goes in, log loss charges -ln(0.01) = 4.61 while
                 the Brier score charges 0.98, close to its maximum of 1.
Why not others:  (b) is a sound choice, but is gentler on confident mistakes about rare events. (c) checks only
                 the order of shots, so doubling every probability would go unnoticed. (d) rewards always
                 saying "no goal".
Cost or risk:    One very confident mistake can dominate the average, and the unit is hard to picture.
Would change if: Step 5 shows a few extreme shots decide our comparisons.
In simple words: We want probabilities that mean what they say. Log loss punishes a model hardest when it was
                 sure and wrong.

## D-004: Leave out penalties
Step: 0          Status: taken
Question:        Should penalties be training and test shots like any other?
Options:         (a) exclude; (b) include; (c) include with a penalty flag
Chosen:          (a), as the plan sets out.
Evidence:        Judgement. Effect on the score: not measured yet.
Why not others:  (b) mixes two different problems. (c) works, but every model gets the penalties right for free,
                 which makes all of them look better.
Cost or risk:    Team totals in Match Story must say that penalties are missing or add them separately.
Would change if: We wanted one number for a team's whole match.
In simple words: Every penalty is the same kick from the same spot. Including them would flatter the score
                 without teaching the model anything about open play.

## D-005: Use Python 3.13, not the machine's default 3.15
Step: 0          Status: taken
Question:        Which Python can install every library the plan needs?
Options:         (a) 3.15, the machine's default; (b) 3.14; (c) 3.13
Chosen:          (c). The project accepts 3.13 and 3.14.
Evidence:        Checked on 2026-12-16 with `uv pip compile --only-binary :all:`. On 3.15 CatBoost (1.2.10) had
                 no prebuilt package. On 3.13 and 3.14 each of the 11 libraries checked resolved, and on 3.13
                 they also resolved together.
Why not others:  (a) breaks Step 8. (b) would also work; 3.13 is the more established choice.
Cost or risk:    We miss newer language features, none of which we need.
Would change if: CatBoost ships for 3.15 and we need something from it.
In simple words: One library we need in Step 8 does not support the newest Python yet, so we pinned a version
                 that supports everything.

## D-006: Invent the ten guess chances and give them full coordinates
Step: 0          Status: taken
Question:        Which chances should the owner guess, and how can every later version score them?
Options:         (a) text only; (b) real shots from the data; (c) invented chances with coordinates
Chosen:          (c). Each has shooter, defenders, goalkeeper, body part and situation.
Evidence:        Judgement. A test checks that the stated distance matches the coordinates within 0.5 m.
Why not others:  (a) cannot be scored by a model. (b) would copy raw records into git, and a remembered goal
                 would spoil the guess.
Cost or risk:    There is no true answer. We can compare guesses with models, not say who was right.
Would change if: We wanted to measure the owner's forecasting skill, which needs real outcomes.
In simple words: I guessed the same ten pictures that every model scores. They are made up, so nobody could
                 remember the result.

## D-007: Keep raw StatsBomb records out of everything we commit or publish
Step: 0          Status: taken
Question:        What does the licence allow us to show?
Options:         (a) ignore only `data/`; (b) also keep raw rows out of notebooks, reports, API and app;
                 (c) publish nothing
Chosen:          (b). We publish charts, averages and our own model's numbers.
Evidence:        The user agreement, clause 1.2.1, bans providing the data "to any external or third party".
                 The introduction allows sharing analysis and conclusions. Clause 1.4 requires the StatsBomb logo.
Why not others:  (a) misses that an executed notebook can print raw rows into git. (c) is stricter than the
                 agreement asks.
Cost or risk:    Our reading, not legal advice. Whether Match Story may show StatsBomb's xG per shot is still
                 open, and will be asked before it is built.
Would change if: StatsBomb gives written permission or changes the terms.
In simple words: We can share what we learned from the data, but not the data itself. That includes tables
                 hiding inside notebooks.

## D-008: Claude fills in the ten guesses, labelled as Claude's
Step: 0          Status: taken
Question:        The owner chose not to guess. Should the guess column stay empty?
Options:         (a) leave it empty; (b) Claude fills it in under the owner's name; (c) Claude fills it in with a
                 `guessed_by` column
Chosen:          (c), at the owner's request.
Evidence:        Judgement. The guesses were written before any model existed, without looking anything up.
Why not others:  (a) is not what the owner asked for. (b) would be dishonest.
Cost or risk:    The comparison in Step 15.3 is no longer "a fan against the models". Claude has read about
                 expected goals, so its guesses are not an ordinary fan's gut feeling.
Would change if: The owner writes their own guesses. Those replace the number and the name in `guessed_by`.
In simple words: The guesses are the AI's, not mine, and the file says so.

## D-009: Do not even download the final test's events
Step: 1          Status: taken
Question:        How do we make sure nobody peeks at the final test before Step 13?
Options:         (a) download it and promise not to look; (b) download it behind a code lock; (c) do not download it
Chosen:          (c) and (b) together. The downloader, parser and loaders all refuse the split, and match scores are
                 dropped from every match list. The lock opens only when `reports/final-exam.json` exists.
Evidence:        Tests check that the downloader and all three loaders raise an error.
Why not others:  (a) relies on discipline. (b) alone leaves the answers on the disk.
Cost or risk:    StatsBomb could withdraw the data before Step 13. We also cannot confirm the plan's "about 5,800
                 shots" yet, only the 231 matches.
Would change if: StatsBomb announced that the data was going away.
In simple words: The exam paper is not hidden in a drawer. It is not in the building.

## D-010: Leave out the 35 men's matches that fit no split
Step: 1          Status: taken
Question:        Ligue 1 2021/22 (26), MLS 2023 (6) and three Champions League finals fit no split. Use them?
Options:         (a) leave out; (b) add to validation; (c) add to train
Chosen:          (a), as proposed in PROGRESS.md.
Evidence:        Judgement.
Why not others:  (b) would add 32 more matches of one or two star teams. (c) would train on matches later than the
                 validation ones, which breaks "learn from the past, predict the future".
Cost or risk:    A few hundred shots unused.
Would change if: We needed more recent data for a drift check in Step 10.
In simple words: They did not fit the plan, and squeezing them in would have made the test less fair.

## D-011: Keep the 35 training matches from before 2000
Step: 1          Status: taken
Question:        Football in 1958 was different. Do old matches hurt the model?
Options:         (a) keep; (b) drop
Chosen:          (a)
Evidence:        Run E003. Without them, the cross-validated log loss on modern shots changes by between -0.00008 and
                 +0.00014 per fold, with no consistent direction. They hold 1,198 of 48,326 shots.
Why not others:  (b) makes no measurable difference, and the plan includes them.
Cost or risk:    Tested only with v0. A richer model could react differently.
Would change if: Step 2 or a later model shows that they behave differently.
In simple words: We tested it. They are too few to matter either way, so we kept to the plan.

## D-012: Treat every "unsure" field as forbidden
Step: 1          Status: taken
Question:        Some fields may have been filled in after seeing the result. Can we use them?
Options:         (a) allow; (b) forbid; (c) forbid until tested
Chosen:          (c), for `technique`, `one_on_one`, `open_goal`, `under_pressure` and `off_camera`.
Evidence:        The official documentation (v4.0.0) defines "Lob" by the ball's flight, defines pressure by overlapping
                 events, and does not describe `one_on_one`. Shots marked `open_goal` went in 75% of the time (notebook,
                 section 2), which fits a real open goal and also fits a biased judgement.
Why not others:  (a) risks a hidden leak. (b) may throw away useful, honest information.
Cost or risk:    Early versions ignore details a fan would mention.
Would change if: Step 9 can rebuild the same facts from player positions, which do not depend on the result.
In simple words: If we cannot show that we knew it before the kick, we do not use it.

## D-013: Drop `end_location` as an input
Step: 1          Status: dropped
Question:        What happens if a model may look at where the ball ended up?
Options:         (a) use it; (b) drop it
Chosen:          (b). It was tried only to demonstrate leakage.
Evidence:        Runs E001 and E002, same recipe. Log loss falls from 0.2873 to 0.1672, far below anything honest. All
                 4,855 training goals ended in one strip at the goal mouth (notebook, section 3).
Why not others:  (a) is impossible in real use: nobody knows where the ball will end before it is struck.
Cost or risk:    None.
Would change if: Never, for this question.
In simple words: It got a brilliant score by reading the answer. That is the kind of score to be afraid of.

## D-014: Build v0 from nested squares that borrow from their surroundings
Step: 1          Status: taken
Question:        How do we give a goal rate for every position when many squares have few shots?
Options:         (a) plain counting; (b) pull every square towards the overall average; (c) pull each square towards the
                 bigger square around it; (d) a smooth curve
Chosen:          (c), squares of 2.5 units, strength 100, left and right mirrored.
Evidence:        Runs E001 and E005, five folds of whole training matches. 2.5 with strength 100 had the lowest log loss
                 (0.28727). Strength 200 ties, and larger values are worse. 2.5 with strength 1, close to (a), scores
                 0.29012. Mirroring and (b) were not tested.
Why not others:  (a) says 0% or 100% where shots are rare. (b) ignores that a square's neighbours know more than the
                 whole pitch does. (d) is Step 4.
Cost or risk:    Where a whole region is empty, it repeats the average of a huge square. Near the corner flag v0 says 9.2%,
                 more than is believable.
Would change if: v1 or v2 replaces it.
In simple words: A square with many shots speaks for itself. A square with few asks the area around it.

## D-015: Grey out squares with fewer than 30 shots in the app
Step: 1          Status: taken
Question:        The map showed corner-flag areas as more dangerous than the edge of the box. What do we show?
Options:         (a) show everything; (b) hide weak squares and label the number a weak guess; (c) adjust the model by hand
Chosen:          (b)
Evidence:        Only 45 of 48,326 training shots came from near a corner flag. Squares with 30 or more shots hold 98.1% of
                 all shots (notebook, section 4).
Why not others:  (a) misleads visitors. (c) would be painting the result we want.
Cost or risk:    The limit of 30 is a judgement.
Would change if: Step 2's intervals give a better rule for "too few".
In simple words: Where the model does not know, the app says so.

## D-016: Host a static site on GitHub Pages and compute in the browser
Step: 1          Status: taken
Question:        Where does the live page run?
Options:         (a) GitHub Pages, static; (b) FastAPI on a hosting service; (c) wait until there is a better model
Chosen:          (a). Python exports the model as a small file and the browser looks up the answer.
Evidence:        In a one-off check at 2,004 positions, browser and Python differed by at most 0.00005, which is rounding.
Why not others:  (b) needs another account, may cost money or sleep, and adds nothing for a lookup table. (c) breaks the
                 plan's "live from Step 1".
Cost or risk:    Every model must exist twice, in Python and in JavaScript, until an API arrives. Large models may not fit.
Would change if: A later model is too big or too complicated for the browser. Step 14 needs the API anyway.
In simple words: The first model is just a table of numbers, so a simple free web page is enough.

## D-017: Redraw whole matches, not shots, for every interval
Step: 2          Status: taken
Question:        Every number needs an interval. What do we treat as one independent piece of evidence?
Options:         (a) a formula; (b) bootstrap over shots; (c) bootstrap over matches; (d) bootstrap over teams or seasons
Chosen:          (c), 2,000 redraws, the middle 95%.
Evidence:        Run E008. For the goal rate, matches give an interval 1.08 times as wide as shots. For the share of shots taken
                 by Barcelona, 4.0 times. A test shows that copied shots fool (b) and not (c).
Why not others:  (a) needs a new formula for every number. (b) is too sure of itself when shots in a match are alike, and we cannot
                 know in advance when that is. (d) has too few units, and is stricter than (c).
Cost or risk:    Matches of one team are still treated as independent, so intervals may be a little too narrow.
Would change if: A check by team gave clearly wider intervals.
In simple words: Shots from one match belong together, so we redraw matches. For goals it hardly matters. For other numbers it matters a
                 lot.

## D-018: Body part must be in the model from v2, with its own effect of distance
Step: 2          Status: taken; the separate effect of distance was tested in Step 4 and replaced by D-031
Question:        Headers and feet score equally often overall. Can we ignore the difference?
Options:         (a) ignore it; (b) one fixed penalty for headers; (c) let distance work differently for headers
Chosen:          Use body part, and test (b) against (c) in Step 4.
Evidence:        Run E009, open play. Overall: headers 10.8%, feet 10.1%, a difference that could be luck. From the same squares: headers
                 10.8%, feet 29.6%. Headers are far behind in every distance band with 100 or more shots.
Why not others:  (a) trusts the overall number, which hides the gap.
Cost or risk:    It is a pattern, not a cause. Crosses and crowded boxes may explain part of it.
Would change if: Player positions in Step 9 explain the gap.
In simple words: Headers look fine only because they are taken from close to the goal.

## D-019: Do not reweight the training data for drift; report every kind of match
Step: 2          Status: taken
Question:        Validation matches are later and of other kinds. Should training be adjusted to look like them?
Options:         (a) leave it; (b) weight modern shots more; (c) drop Barcelona's matches; (d) a separate model per competition
Chosen:          (a), and show every result per kind of match as well as in total.
Evidence:        Run E010. Later shots are 1.0 m closer (18.04 to 17.04), 0.13 standard deviations. Over all validation shots v0 is off by
                 -0.2 goals per 100 shots, and the interval includes zero. World Cups and Euros: -1.6. La Liga: +1.7. Both exclude zero.
Why not others:  (b) and (c) tune the training data to the validation set, and throw away evidence. (d) leaves too few shots each.
Cost or risk:    Known errors of about 1.6 goals per 100 shots stay in v0 for both groups.
Would change if: Better features do not shrink these group errors by Step 9.
In simple words: The total looked perfect because two mistakes cancelled out. So we always look at the parts.

## D-020: Rate no player's finishing before Step 11
Step: 2          Status: taken
Question:        Can we already say who finishes well?
Options:         (a) publish conversion rates; (b) publish goals minus expected goals; (c) wait
Chosen:          (c)
Evidence:        Runs E011 and E013, 41 players with 100 or more shots. First 50 against next 50 shots: correlation 0.44 for the goal rate.
                 After taking away v0's expected goals it is 0.24, with an interval from -0.02 to 0.48.
Why not others:  (a) mixes up where a player shoots from with how well. (b) cannot be told apart from luck with this many shots.
Cost or risk:    The app shows nothing about players yet.
Would change if: Step 11's method gives honest intervals per player.
In simple words: After 100 shots, a good record is still partly luck and partly good positions.

## D-021: Show seven named zones with plain counts and intervals; keep the 30-shot rule
Step: 2          Status: taken
Question:        What does the Explore page show, and do intervals replace the rule from D-015?
Options:         (a) small squares again; (b) seven zones a fan would name; and: keep the 30-shot limit, or use interval width
Chosen:          (b), left and right added together, with the 30-shot limit.
Evidence:        Run E014. Squares with under 30 shots have *narrower* intervals (median 105% of the rate) than squares with 30 to 99 shots
                 (141%), because they copy the area around them. Width would call our weakest squares reliable.
Why not others:  (a) leaves too few headers per square. Interval width fails for the reason above.
Cost or risk:    The zone borders and the number 30 are judgement.
Would change if: A model appears whose intervals grow where data is missing.
In simple words: A number that copies its neighbours looks steady. Steady is not the same as right.

## D-022: Do not choose features by p-value
Step: 2          Status: taken
Question:        How do we decide later which features stay?
Options:         (a) keep every feature with p below 0.05; (b) the same with Bonferroni; (c) keep what improves the score on unseen matches
Chosen:          (c), through the gate in Step 5.
Evidence:        Run E012. Of 100 columns of pure noise, 7 were below 0.05 and 0 survived Bonferroni. None of the 7 repeated on validation.
Why not others:  (a) lets noise in. (b) keeps noise out, but with 48,326 shots it also passes real effects too small to matter.
Cost or risk:    Every candidate needs a full training run.
Would change if: We had too many candidates to train.
In simple words: Try enough useless things and some will look useful. So we ask whether they help on new matches.

## D-023: Allow StatsBomb xG to describe teams, never near the shot model
Step: 3          Status: taken
Question:        Step 3.3 of the plan asks us to compare goals, shots and StatsBomb xG as predictors. Rule 3 says it is a benchmark only.
Options:         (a) skip it; (b) use it only to describe teams; (c) use it freely
Chosen:          (b). It is added up per team and match, and used as a comparison. The model of a single shot never sees it.
Evidence:        Judgement. `load_shots`, the only source for shot models, does not return the field.
Why not others:  (a) drops a question the plan asks. (c) would mean copying StatsBomb's model instead of building ours.
Cost or risk:    StatsBomb may have learned from these matches, so its team results may be flattering.
Would change if: The licence or the plan said otherwise.
In simple words: We may compare teams with the professional numbers. Our own model must not learn from them.

## D-024: Judge teams by our own chances, and draw a band for luck
Step: 3          Status: taken
Question:        What does the Teams page show?
Options:         (a) goals against shots; (b) goals against StatsBomb's chances; (c) goals against v0's chances
Chosen:          (c), with a band for what luck alone would give, and totals per season only.
Evidence:        Run E015, R squared on unseen matches: shots 0.07, v0 0.14, StatsBomb 0.32. v0 beats shots by 0.068 (0.053 to 0.084).
Why not others:  (a) explains less. (b) explains most, but would publish StatsBomb's model instead of ours.
Cost or risk:    v0 sees only positions and expects about 6% too many goals in these leagues (3,785 against 3,569).
Would change if: A better version of our model is promoted. The page then uses that one.
In simple words: Chances tell us more than shots, and the grey band stops us from calling luck a talent.

## D-025: Do not rank teams or inputs from one season
Step: 3          Status: taken
Question:        Which first-half number predicts second-half goals best, and how firmly do we say so?
Options:         (a) announce a ranking; (b) report correlations with intervals and say what is uncertain
Chosen:          (b)
Evidence:        Run E017, 80 teams. StatsBomb chances 0.76, goals 0.67. Lead 0.09 (0.01 to 0.21). v0's chances and shots do not clearly beat
                 goals. Leaving out the three giants lowers every number and keeps StatsBomb first.
Why not others:  (a) says more than 80 teams can show. Three inputs were compared with goals, so one may clear zero by luck.
Cost or risk:    A less exciting headline.
Would change if: More full seasons were available. The open data has only these four leagues in full before our split date.
In simple words: Good chances look like the better guide to the future, but 80 teams are too few to be sure.

## D-026: Keep related features, use a small penalty, do not read single coefficients
Step: 3          Status: taken, tested again and confirmed in D-032
Question:        Distance, angle and position say nearly the same thing. Is that a problem?
Options:         (a) keep only one; (b) keep all, no penalty; (c) keep all with a small ridge penalty
Chosen:          (c)
Evidence:        Run E018. Without a penalty, "further away" looked good for scoring in 64% of 500 fits on 20 matches. With penalty 0.1 it was
                 14%. Brier on other matches: 0.0828 without, 0.0827 with 0.1, and 0.0837 with 1.
Why not others:  (a) loses information: with all four the Brier score is 0.0819, with distance alone 0.0848 (E019). (b) predicts well but
                 its coefficients mean nothing.
Cost or risk:    One more hyperparameter. Too large a penalty hurts.
Would change if: Step 4 finds no difference with far more matches.
In simple words: Features that repeat each other do not spoil the prediction. They spoil the explanation.

## D-027: Drop linear regression for single shots
Step: 3          Status: dropped
Question:        Can a straight line give the chance of a goal?
Options:         (a) yes; (b) yes, cut off at 0% and 100%; (c) no, use a curve that stays between them
Chosen:          (c), Step 4.
Evidence:        Run E019. On distance alone, 8.8% of shots got a chance below 0%, and 74 of those were goals. With four features it was 1.4% and 10
                 goals, with a Brier score of 0.0819, about the same as v0's 0.0821.
Why not others:  (a) gives impossible answers. (b) would say exactly 0% for shots that do go in, which log loss punishes without limit.
Cost or risk:    None. The features move on to Step 4.
Would change if: Never, for single shots.
In simple words: The right clues with the wrong shape: a straight line does not know that a chance cannot be below zero.

## D-028: For teams, count goals from shots only, and merge two club spellings
Step: 3          Status: taken
Question:        Which goals belong to a team's chances?
Options:         (a) final scores; (b) goals from shots, without penalties and own goals
Chosen:          (b)
Evidence:        Judgement. v0 gives no chance to penalties and own goals, so counting them would compare different things. We also never store
                 match scores (D-009).
Why not others:  (a) mixes in goals that no chance in our table explains.
Cost or risk:    Totals differ from league tables. In 20 team-matches the event files say "Marseille" or "Caen" while the match list uses the full
                 club name. Our check stopped the run, and we now merge the names.
Would change if: The app shows real results in Step 11.
In simple words: We compare goals from chances with the chances themselves.

## D-029: v0 and v1 are reference points; the promotion gate starts at v2
Step: 4          Status: taken
Question:        The plan makes distance-only v1 the 0% mark. But v0 knows the position, so v1 could lose to it. Does v1 then fail the gate?
Options:         (a) put v1 through the gate and reject it; (b) treat v0 and v1 as fixed marks; (c) make v0 the 0% mark
Chosen:          (b)
Evidence:        Run E022: v1 is worse than v0 by 0.0026 log loss (0.0016 to 0.0034) in cross-validation. Run E026: 0.0048 (0.0029 to 0.0069) on validation.
Why not others:  (a) would reject a version that was never meant to be live. (c) would change the headline number of the plan after seeing results.
Cost or risk:    v0 sits at 14% on the scale, so "0%" is not our very first model. The Scoreboard explains it.
Would change if: Nothing. A ruler that moves is not a ruler.
In simple words: One model marks the bottom of the ruler. It does not need to win.

## D-030: v2 is provisional, and the app opens on v0 until v2 passes the gate
Step: 4          Status: taken
Question:        The version slider arrives now, the promotion gate in Step 5. What does a visitor see first?
Options:         (a) v2 at once; (b) v0 first, with v2 on the slider and marked "provisional"; (c) hide v2
Chosen:          (b)
Evidence:        Judgement. v2's lead over v0 looks clear (E026: -0.0101, -0.0134 to -0.0069), but the tested gate does not exist yet.
Why not others:  (a) breaks our own rule the first time it matters. (c) hides the work.
Cost or risk:    For one step the page opens on a worse model.
Would change if: v2 passes in Step 5. Then the page opens on it.
In simple words: The new player looks better in training, but the manager has not picked the team yet.

## D-031: Add clues one at a time; drop "after a dribble" and the separate distance effect for headers
Step: 4          Status: taken; replaces the distance part of D-018
Question:        Which simple facts about a shot belong in v2?
Options:         Angle, header, separate distance effect for headers, direct free kick, first-time shot, counter-attack, duel won in the air, after a dribble
Chosen:          All except the separate distance effect and the dribble. Rule, written before the run: keep a clue only if the 95% interval of its gain
                 on matches not seen, redrawing whole matches, stays clear of zero.
Evidence:        Run E023, log loss saved: header 0.0104, angle 0.0026, duel 0.0011, free kick 0.0010, counter 0.0008, first time 0.0004 (0.0001 to 0.0006).
                 Dropped: distance for headers 0.00003 (-0.00006 to 0.00013), dribble -0.00001 (-0.00003 to 0.00001).
Why not others:  Only 35 training shots are marked as coming after a dribble. And for headers, one metre costs about the same share of the odds as for feet.
Cost or risk:    The order matters: a later clue gets credit only for what the earlier ones missed. We tried one order. The first-time clue only just passed.
Would change if: Player positions (Step 9) take over the credit of some clues.
In simple words: Every clue has to earn its place on matches the model has not seen. Six did, two did not.

## D-032: Use a small ridge penalty of 0.0001, not lasso
Step: 4          Status: taken; confirms D-026
Question:        How much should large knobs cost, and which kind of penalty?
Options:         (a) none; (b) ridge (L2); (c) lasso (L1)
Chosen:          (b) with 0.0001, the largest value tried that costs less than 0.00001 log loss. Rule written before the run.
Evidence:        Run E024. All matches: 0.27355 without and with it, 0.27630 with 0.01. Samples of 20 matches: 43 of 200 had no answer without a penalty.
                 Lasso removed the dribble and a random column first, then good clues, and never scored better.
Why not others:  (a) can fail when a clue separates goals from misses perfectly. (c) is for throwing out clues, and D-031 already did that.
Cost or risk:    None that we can measure.
Would change if: We had hundreds of clues. Then lasso earns its place.
In simple words: A safety belt. We hardly feel it with 48,000 shots, and it saves us with few.

## D-033: Do not claim to beat StatsBomb on free kicks
Step: 4          Status: taken
Question:        v2 scored better than StatsBomb on the 557 direct free kicks in validation. Real, luck or leak?
Options:         (a) announce it; (b) investigate and report the uncertainty
Chosen:          (b)
Evidence:        Run E027. v2 minus StatsBomb: -0.0057 (-0.0198 to 0.0057), so it could be luck. Barcelona scored 24 of the 41 goals, and for everyone else the
                 difference is +0.0009 (-0.0187 to 0.0146). Without Barcelona's shots in training, the free-kick odds stay at 2.56 instead of 2.60.
Why not others:  (a) is how people fool themselves: we looked at five groups, and one looked good.
Cost or risk:    None.
Would change if: Many more free kicks were available.
In simple words: When something looks too good, look again. This lead is too small to tell from luck.

## D-034: scikit-learn fits the official version, the browser repeats the sum, and a test compares them
Step: 4          Status: taken
Question:        There are now three places that can compute a chance: our own code, scikit-learn and the app. Which one counts?
Options:         (a) our own code everywhere; (b) a scikit-learn pipeline for training, published as a few weights; (c) a server for the app
Chosen:          (b). Our own code stays as the proof that we understand it, and tests hold all three together.
Evidence:        Tests: our weights are within 0.0001 of scikit-learn's, and the browser is within 0.000000001 of Python on 505 invented shots.
Why not others:  (a) is slower to extend. (c) costs money and upkeep for a sum of eight numbers.
Cost or risk:    A tree model (Step 6) will be more than eight numbers, so this must be looked at again.
Would change if: A later model is too large for the browser.
In simple words: One model, three calculators, and a test that shouts if they ever disagree.

## D-035: Log loss decides; accuracy is not used; AUC and Brier are reported
Step: 5          Status: taken; confirms D-003
Question:        Which score decides whether a version is better?
Options:         (a) accuracy; (b) ROC AUC; (c) Brier score; (d) log loss
Chosen:          (d), with AUC, Brier and average precision shown beside it.
Evidence:        Run E028. Accuracy: never a goal 0.895, v2 0.897, StatsBomb 0.902. Stretching v2's log-odds by 2 keeps AUC at 0.764 but raises log loss
                 from 0.292 to 0.385.
Why not others:  (a) cannot tell a model from "never a goal". (b) ignores whether the numbers are right, and the app shows numbers. (c) is proper
                 too, but punishes a confident miss on a rare goal much less.
Cost or risk:    Log loss is harder to explain than Brier, and one shot given almost 0% can dominate it.
Would change if: The app showed only a ranking, never a number.
In simple words: We show people a number, so we score whether the number is right, not only whether the order is.

## D-036: Promote v2; open the app on the newest promoted version; Teams uses it
Step: 5          Status: taken; carries out D-030 and D-024
Question:        v2 faced the gate against v0. What changes if it passes?
Options:         (a) keep v0 first anyway; (b) open on the newest promoted version, and use it on the Teams page
Chosen:          (b)
Evidence:        Run E029: v2 minus v0 -0.0101 (-0.0134 to -0.0069), passed.
Why not others:  (a) would make the gate meaningless.
Cost or risk:    Teams page numbers changed: v2 expects 3,731 goals in 2015/16 against 3,569 scored, v0 expected 3,785.
Would change if: A later version passes the gate against v2.
In simple words: v2 earned its place, so it is the one people see first.

## D-037: No extra bends in distance; the next gain must come from new information
Step: 5          Status: taken
Question:        Would more data or a more flexible shape help v2?
Options:         (a) collect more matches; (b) add distance squared and higher powers; (c) leave v2 and add new kinds of information
Chosen:          (c)
Evidence:        Run E031. Learning curve: 312 training matches 0.2739, 1,559 matches 0.2736. Extra powers of distance save at most 0.0003 (degree 6),
                 measured once, without an interval.
Why not others:  (a) would hardly move the score with these features. (b) is tiny, and trees (Step 6) find bends by themselves.
Cost or risk:    We may leave 0.0003 behind.
Would change if: A model with more knobs, such as one with defender positions, shows a learning curve that is still falling.
In simple words: v2 has learned what these clues can tell it. To do better it needs to see more of the pitch.

## D-038: Run the gate on all validation matches, with a breakdown beside it
Step: 5          Status: taken; settles open question 3
Question:        206 of the 436 validation matches are Barcelona's or Leverkusen's. Should the gate use a balanced subset?
Options:         (a) all matches; (b) leave out La Liga; (c) weight competitions equally
Chosen:          (a), and every result is also shown per kind of match (E026, E006).
Evidence:        Judgement. v2 beats v0 in each of the three groups (E026: 0.2647 against 0.2724, 0.3070 against 0.3134, 0.3240 against 0.3381).
Why not others:  (b) and (c) are choices made after seeing which groups are hard, and they shrink the data.
Cost or risk:    A version that helps only Barcelona matches could pass.
Would change if: A version passes overall but gets worse in one group, with an interval.
In simple words: Score everything, but always look at the parts too.

## D-039: The forest candidate: 3 clues per question, at least 100 shots per leaf, 200 trees, chosen by grouped cross-validation
Step: 6          Status: taken
Question:        Which single tree or forest should face the gate against v2, and how do we choose its settings?
Options:         (a) the best single tree; (b) a forest tuned by out-of-bag error; (c) a forest tuned by grouped cross-validation on training matches
Chosen:          (c), with max_features 3, min_samples_leaf 100 and 200 trees. The single tree is shown but not a candidate.
Evidence:        Runs E033 and E034. Best single tree 0.2758 against v2's 0.2736 in the same folds (E031). Best forest 0.27384 out of 16 settings; 100 and 200 trees
                 differ by 0.00002. Out-of-bag 0.27372.
Why not others:  (a) is clearly worse and jumpy. (b) redraws shots, not matches, so two shots from one match can sit on both sides; here it agreed, but we
                 keep one rule for all models.
Cost or risk:    16 settings were tried, so the winner's cross-validated score flatters it slightly. The gate on validation is the honest test.
Would change if: The forest is used with clues where matches matter more, such as team strength.
In simple words: Grow many trees, let each see only a few clues at a time, and choose the settings on matches the forest did not learn from.

## D-040: Report permutation importance on unseen matches; show impurity importance only beside a random decoy
Step: 6          Status: taken
Question:        How do we say which clues a tree model leans on?
Options:         (a) impurity importance, which scikit-learn gives for free; (b) permutation importance on held-out matches; (c) SHAP (Step 10)
Chosen:          (b) now, (c) from Step 10. (a) only next to a random column, to show its trap.
Evidence:        Run E035. A random number gets 3.6% impurity importance, more than counter-attacks (1.1%) and free kicks (0.4%). Shuffling it on unseen matches
                 costs +0.00008 log loss; shuffling the angle costs +0.033.
Why not others:  (a) rewards clues with many cut points, even pure noise. (c) comes later and also says in which direction a clue pushes.
Cost or risk:    Permutation importance splits the credit between related clues: distance and angle share it.
Would change if: Nothing in this project. SHAP adds to it.
In simple words: To see if a clue matters, scramble it and watch how much worse the model gets.

## D-041: Promote the forest as v3, and say where it is worse
Step: 6          Status: taken; carries out D-030
Question:        The forest passed the gate against v2. It is clearly worse on direct free kicks. Does it go live?
Options:         (a) keep v2 live; (b) promote v3 and warn about free kicks; (c) a mix: v3 for open play, v2 for free kicks
Chosen:          (b). The app opens on v3, the Lab warns when v3 is used for a direct free kick, the Scoreboard lists the weakness, and Teams uses v3.
Evidence:        Run E036: forest minus v2 -0.0019 (-0.0038 to -0.0002), passed. E037: the published copy gives the same chances as scikit-learn and the same
                 verdict. E038: free kicks +0.0087 (0.0008 to 0.0171); v3 expects 35 goals from 557, 41 scored, v2 expected 40. Other groups ahead or level.
Why not others:  (a) would change the rule after seeing the result. (c) is a new model designed by looking at validation, so it would need its own test on
                 fresh matches.
Cost or risk:    The gain is small and only just clears the line. In cross-validation on training matches the forest was level with v2 (0.27384 against 0.2736).
                 Five groups were looked at, so one could be off by luck.
Would change if: A boosted model (Step 7) passes the gate, including the new group check (D-043).
In simple words: v3 won by the rules we set before the match, so it plays. But we tell everyone it is weak at free kicks.

## D-042: The browser walks the published trees; float32 thresholds keep it exact
Step: 6          Status: taken; revisits D-034
Question:        D-034 said a tree model would need a new plan for the browser. How does the app compute v3's chances?
Options:         (a) publish all 200 trees as JSON and walk them in app/model.js; (b) publish a grid of chances for every position and kind of shot;
                 (c) a server; (d) fewer trees
Chosen:          (a). Each tree is four lists (clue, threshold, right child, leaf chance); the left child is always the next node. Thresholds are stored as the
                 largest float32 at or below scikit-learn's, so "clue <= threshold" gives the same answer with 9 digits.
Evidence:        Run E037: 56,090 nodes, 0.94 MB (about a third of that over the network, compressed). Largest gap to scikit-learn 7.8e-08, from rounding the leaf chances to 6 decimals.
                 tests/test_app_model.py: browser within 0.000000001 of Python on 505 invented shots. tests/test_v3.py checks the float32 rule.
                 The Lab repaints 768 squares in about 0.1 s.
Why not others:  (b) is only exact at the grid points. (c) costs money and upkeep. (d) would be a different model that has not faced the gate.
Cost or risk:    The page loads 1 MB more. A boosted model with thousands of trees might be too big.
Would change if: A later model is over about 5 MB, or the Lab gets slow on a phone.
In simple words: We send the whole forest to your browser, and a test checks that it gives exactly the same answers as Python.

## D-043: From Step 7, a version also fails the gate if it is clearly worse in one of the five D-038 groups
Step: 6          Status: taken; extends D-038 and D-030
Question:        v3 passed overall but is clearly worse on free kicks. Should the gate look at groups?
Options:         (a) no change; (b) fail a version that is clearly worse (whole interval above zero) in any of the five groups; (c) require a gain in every group
Chosen:          (b), for every candidate from Step 7 on. Written down here, before any Step 7 result exists. Groups: World Cups and Euros, Bundesliga
                 (Leverkusen), La Liga (Barcelona), headers, direct free kicks.
Evidence:        Judgement, prompted by E038.
Why not others:  (a) would let a version get clearly worse at something visitors can choose in the Lab. (c) is too strict: small groups rarely show a clear gain.
Cost or risk:    With five looks, a fine version fails by luck now and then (each look has about a 2.5% chance of a false "clearly worse").
                 Applying it to v3 now would mean changing the rule after seeing the result, so v3 is not judged by it.
Would change if: The groups change, for example when the final test set is opened in Step 13.
In simple words: From now on, a new version must not be clearly worse at any of the five kinds of shots we check.

## D-044: Stop building models from scratch; libraries do the work from Step 7 on
Step: 7          Status: taken; the owner's choice (2026-12-19)
Question:        The plan has the from-scratch booster face the gate and run in the app. Is that still worth the time?
Options:         (a) keep using our booster for the candidate and the app; (b) keep it only as the check, use XGBoost for everything else
Chosen:          (b). The owner asked: "skip xgboost from scratch". Our booster stays in src/shotlab/scratch/boost.py with its tests.
Evidence:        Run E039: our booster and XGBoost's exact method differ by at most 9.3e-08 on 48,326 training shots; ours took 10.1 s, XGBoost 0.8 s.
Why not others:  (a) is slower and adds nothing once the two are shown to agree.
Cost or risk:    The plan's line "the live model runs on our own algorithm" is dropped.
Would change if: The owner asks for it back.
In simple words: We proved our version works the same, then switched to the fast library.

## D-045: Reject the XGBoost candidate; v3 stays live
Step: 7          Status: taken; carries out D-030 and D-043
Question:        The best XGBoost setting faced the gate against v3. Does it go live?
Options:         (a) promote it; (b) reject it and list it on the Scoreboard
Chosen:          (b)
Evidence:        Run E041: chosen setting eta 0.1, depth 3, subsample 0.5, 88 trees; cross-validated 0.27239 (v2 0.2736, forest 0.27384). Run E042 on
                 validation: 0.2893 against v3's 0.2899; difference -0.0006 (-0.0017 to +0.0005), so not clearly better. Clearly worse in no group;
                 clearly better than v3 on direct free kicks (-0.0058). Against v2 it would pass (-0.0025, -0.0039 to -0.0011).
Why not others:  (a) breaks the rule: the interval includes zero.
Cost or risk:    v3's free-kick weakness stays live, although the booster fixes it.
Would change if: A later candidate (Step 8 or 9) beats v3 clearly. Free kicks are the first thing to check.
In simple words: Slightly better is not proven better, so the forest keeps its place.
