# Glossary

| Term | Plain meaning | Step |
|---|---|---|
| Supervised learning | Learning a rule from examples where the right answer is already known | 0 |
| Feature | One fact about a shot that the model may use, such as distance | 0 |
| Label (target) | The known answer we want to predict: goal or no goal | 0 |
| Model | A rule that turns features into a prediction | 0 |
| Training | Choosing the numbers inside the model so it fits the known examples | 0 |
| Expected goals (xG) | The probability that a shot becomes a goal, judged before we know the result | 0 |
| Threshold | The probability at which we decide to answer "goal" instead of "no goal" | 0 |
| Accuracy | The share of yes/no answers that were right | 0 |
| Brier score | The average squared gap between the probability and what happened; lower is better | 0 |
| Log loss | A score that punishes confident mistakes very hard; lower is better (in full in Step 4) | 0 |
| Parameter | A number the model learns from the data | 0 |
| Hyperparameter | A setting we choose before the model starts learning | 0 |
| Overfitting | Memorising the training examples, noise included, and doing worse on new ones | 0 |
| Underfitting | Being too simple to catch the real pattern | 0 |
| Validation data | Examples kept away from training and used to compare models | 0 |
| Noise | The part of the result that the features cannot explain | 0 |
| Leakage | The model sees information it would not have in real use | 1 |
| Target leakage | A field that describes the result is used to predict the result | 1 |
| Group leakage | Things that belong together, such as shots of one match, land on both sides of a split | 1 |
| Time leakage | The model learns from things that happened after the moment it predicts | 1 |
| Selection bias | The data is not a fair sample, because something decided what got in | 1 |
| Missing completely at random | A value is missing by pure accident | 1 |
| Missing at random | Whether a value is missing depends only on things we can see | 1 |
| Missing not at random | A value is missing because of what it would have been | 1 |
| Smoothing | Mixing a small sample with a bigger, steadier one so that it stops jumping around | 1 |
| Cross-validation | Hiding one part of the training data at a time and scoring the model on it (in full in Step 5) | 1 |
| Baseline | The simplest model, used to check that anything more complicated is worth it | 1 |
| Benchmark | A fixed outside result that we compare ourselves with, here StatsBomb's model | 1 |
| Bootstrap | Redrawing our own data many times to see how much a number moves | 2 |
| 95% interval | The range that holds the middle 95% of those redrawn answers | 2 |
| Standard error | The typical error of an average; four times the data halves it | 2 |
| Law of large numbers | An average settles at the truth as more data comes in | 2 |
| Central limit theorem | Averages of many samples form a bell shape around the truth | 2 |
| Confounder | Something else that differs between two groups and drives the result | 2 |
| Simpson's paradox | A pattern that changes or flips when the data is split into groups | 2 |
| Standardising | Comparing two groups as if both had shot from the same places | 2 |
| p-value | How often pure chance would look at least this convincing | 2 |
| Multiple testing | Testing so many things that some look real by chance | 2 |
| Bonferroni correction | Dividing the limit for "significant" by the number of tests | 2 |
| Effect size | How big a difference is, not only whether it is real | 2 |
| Regression to the mean | Extreme results tend to be followed by more normal ones | 2 |
| Drift | New data looks different from the data the model learned from | 2 |
| Linear regression | Predicting an amount with a starting value plus a fixed bit per feature | 3 |
| Least squares | Choosing the line with the smallest average squared miss | 3 |
| Coefficient | How much the prediction changes when one feature goes up by 1 | 3 |
| Residual | What really happened minus what the model said | 3 |
| MAE | The average size of a miss | 3 |
| RMSE | Like MAE, but big misses count more | 3 |
| R squared | The share of the ups and downs that the model explains | 3 |
| Gradient descent | Finding the best numbers by taking small steps downhill | 3 |
| Learning rate | How big those steps are | 3 |
| Standardised feature | A feature shifted and scaled to average 0 and spread 1 | 3 |
| Condition number | How stretched the valley is; a large one means slow steps and shaky coefficients | 3 |
| Collinearity | Features that say nearly the same thing | 3 |
| Ridge (L2 penalty) | Adding a cost for large coefficients | 3 |
| Maximum likelihood | Choosing the numbers that make the data we saw most probable | 3 |
| Poisson distribution | The chances of 0, 1, 2... events when we know the average | 3 |
| Logistic regression | A straight line for log-odds, bent so that the answer is always a chance between 0% and 100% | 4 |
| Odds | Goals per miss: a chance of 20% is odds of 1 to 4, or 0.25 | 4 |
| Log-odds | The logarithm of the odds; it can be any number, so a straight line can predict it | 4 |
| Sigmoid | The S-shaped curve that turns log-odds back into a chance | 4 |
| Cross-entropy | Another name for log loss | 4 |
| Odds ratio | What a clue multiplies the odds by, with everything else the same | 4 |
| Newton's method | Finding the bottom with big jumps, using how the valley bends | 4 |
| Convex | Shaped like one bowl, so walking downhill cannot get stuck in a wrong valley | 4 |
| Lasso (L1 penalty) | A cost for the size of each coefficient that can push useless ones to exactly zero | 4 |
| Perfect separation | A clue splits goals and misses without any mistake, so the coefficient grows for ever | 4 |
| Generalised linear model | A straight line plus a bend: linear, logistic and Poisson regression are all examples | 4 |
| Pipeline | Preparing the data and fitting the model as one object, so nothing from new data leaks into the preparation | 4 |
| Gap closed | How far we are from distance-only (0%) to StatsBomb (100%), in log loss | 4 |
| Accuracy | The share of yes/no answers that were right; useless when one answer is rare | 5 |
| ROC AUC | The chance that a random goal got a higher number than a random miss | 5 |
| Precision | Of the shots we picked, the share that were goals | 5 |
| Recall | Of all goals, the share we picked | 5 |
| Average precision | The area under the precision-recall steps; guessing scores the goal rate | 5 |
| Reliability plot | Predicted chance against the share that went in, in groups | 5 |
| Calibrated | When a model says 20%, about 20% go in | 5 |
| Proper scoring rule | A score that is best, on average, when you say exactly what you believe | 5 |
| Promotion gate | Our rule for letting a new version go live: better on the same shots, with the whole interval | 5 |
| Paired comparison | Comparing two models shot by shot on the same data, so shared noise cancels | 5 |
| Bias | How far a model's average answer is from the truth | 5 |
| Variance | How much a model's answer jumps between training sets | 5 |
| Learning curve | Score on unseen data against the amount of training data | 5 |
| Validation curve | Score on unseen data against one setting of the model | 5 |
| Nested cross-validation | Choosing settings inside each outer fold, so the final score is not flattered by the choosing | 5 |
| Double descent | Error falling again when a model has far more knobs than data points | 5 |
| Decision tree | A model that asks yes/no questions about the clues and gives each final group its own goal rate | 6 |
| Leaf | A final group of a tree; its chance is the share of its training shots that went in | 6 |
| Gini impurity | The chance that two shots drawn from a group disagree, 2p(1-p); 0 for a pure group | 6 |
| Entropy | How mixed a group is, in bits; 1 at 50%, 0 for a pure group | 6 |
| Greedy search | Taking the best step now and never going back | 6 |
| Tied split | Two questions that remove exactly the same impurity; which one wins depends on the order they are tried | 6 |
| Bagging | Training each model on a bootstrap redraw of the data and averaging them | 6 |
| Random forest | Many trees, each on a redraw and each question limited to a few random clues, averaged | 6 |
| max_features | How many clues, chosen at random, each question of a forest's tree may look at | 6 |
| Out-of-bag (OOB) | Scoring each shot only with the trees that did not see it during training | 6 |
| Impurity importance | How much each clue lowered the impurity across all trees; flatters clues with many cut points | 6 |
| Permutation importance | How much worse the model gets on unseen data when one clue is shuffled | 6 |
| Extrapolation | Predicting outside the range of the training data; trees cannot, they repeat the nearest leaf | 6 |
| Boosting | Adding small models one after another, each fitted to what the sum so far gets wrong | 7 |
| Stump | A tree with a single question | 7 |
| Gradient (g) | The slope of the loss for one shot; for log loss p - y | 7 |
| Hessian (h) | How fast that slope changes; for log loss p(1-p) | 7 |
| Learning rate (eta), shrinkage | The share of each new tree that is kept | 7 |
| Early stopping | Stopping when the score on held-out data has not improved for a while | 7 |
| Subsample | The share of shots each tree sees, drawn at random | 7 |
| Monotonic constraint | A promise that a clue only pushes one way, e.g. further away is never better | 7 |
| Histogram splits | Sorting each clue into bins before searching for questions; faster than exact | 7 |
