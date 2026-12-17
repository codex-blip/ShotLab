# Progress

**Current step:** 4, built, tested and committed. Steps 3 and 4 are not pushed. Step 2 is live at <https://codex-blip.github.io/ShotLab/>.
**Next action:** answer questions, push when the owner allows it. Step 5 starts only after the owner types `next`.

## Done

- **Step 0:** skeleton, tests, CI, problem statement, concept map, decisions, guess chances, debrief.
- **Step 1:** pinned download, strict parser, leakage audit, match splits, final-test lock, leakage demo, v0, Shot Lab
  page, Scoreboard page, decisions D-009 to D-016, notebook and debrief.
- **Step 2:** bootstrap from scratch, goal rates by distance, angle and body part, headers against feet, drift, strikers,
  random features (runs E007 to E014), Explore page, intervals on the Scoreboard, decisions D-017 to D-022, notebook and debrief.
- **Step 3:** least squares, gradient descent, ridge and Poisson from scratch, checked against scikit-learn; goals against
  chances for 80 teams (runs E015 to E020), Teams page, decisions D-023 to D-028, notebook and debrief.
- **Step 4:** logistic regression, Newton, ridge and lasso from scratch, checked against scikit-learn; v1 (distance) and v2 (seven
  clues, 44% of the gap closed) as pipelines, runs E021 to E027, version slider and shot controls in the app, decisions D-029 to
  D-034, notebook and debrief.

## Needed from the owner

| What | Needed by |
|---|---|
| Allow the push that publishes the Teams page and the version slider | Now |
| Register with StatsBomb at the address in their licence. They ask every user to. | Now |
| Optional: replace Claude's guesses in `learn/my-guesses.csv` with your own (D-008) | Any time |

## Open questions about the plan

| # | Issue | Proposal | Decide by |
|---|---|---|---|
| 3 | 206 of 436 validation matches are Barcelona's or Leverkusen's, and La Liga has the highest log loss (E006) | Keep the gate on all matches, and show a breakdown beside it | Step 5 |
| 4 | Ligue 1 2022/23 in the final test is 32 matches, all PSG's | Call it a PSG test in every write-up | Step 13 |
| 5 | May Match Story show StatsBomb's xG for single shots? (licence clause 1.2.1) | Show only match totals for StatsBomb, per-shot numbers for our own model | Step 11 |
| 7 | Step 10.4 needs separate calibration data and no split provides it | Hold out whole matches from train | Step 10 |

Settled: the 35 matches without a split (D-010), the 35 from before 2000 (D-011), StatsBomb xG for teams (D-023),
v1 as a reference point (D-029), "provisional" until the gate (D-030).

## Notes for the next session

- The data repository moved from `statsbomb/open-data` to `hudl/open-data`. Files and licence are identical. The version is
  pinned in `src/shotlab/data/download.py`.
- `data/` takes 0.7 GB. Raw event files stay compressed there, so later steps can read new fields without a download.
- A run id in `reports/experiments.csv` never changes its result. Commit `src/` before recording a run.
- The plan's trial run left La Liga out of its 6,514 test shots. Our validation set has 10,798, so our log loss is higher.
- Every push to `main` republishes the live page, if the tests pass.
- `src/shotlab/explore.py` runs all of Step 2 in about 15 seconds and rewrites `app/data/explore.json`.
- v0 expects 1.6 goals per 100 shots too many in tournaments and 1.7 too few in La Liga (E010). Watch both groups in every
  later version.
- Join on club names only through `SAME_CLUB` in `src/shotlab/teams.py`: Marseille and Caen are spelled two ways.
- v2 does not fix the World Cup and Euro error (still 1.6 too many, E026), and its total is 5% too high. Watch both in Step 5.
- If v2 passes the gate: open the app on it (`state.version` in `app/lab.js`), and use its chances on the Teams page (D-024).
- `src/shotlab/models/v2.py` takes about 10 minutes. Run `models.v0` first: it rewrites `versions.json` with v0 only.
- scikit-learn 1.10 replaces `C` by `alpha = 1 / C`.
- `tests/test_app_model.py` needs Node. It is skipped without it, except in CI, where it must run.
- CI does not run notebooks or anything that needs `data/`.
