# Progress

**Current step:** 7, built, tested and committed. Live at <https://codex-blip.github.io/ShotLab/>.
**Next action:** the owner asked (2026-12-18) for Steps 5 to 15 back to back, pushing after each step, and to stop before Step 13.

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
- **Step 5:** AUC, precision-recall and reliability from scratch, the paired match-level gate, bias and variance, learning and
  validation curves (runs E028 to E031). v2 passed the gate and is live. Scoreboard chart drawn from saved results. Decisions D-035
  to D-038.
- **Step 6:** decision tree and random forest from scratch, checked against scikit-learn (runs E032 to E038). The forest passed the
  gate against v2 and is live as v3, with all 200 trees running in the browser. It is clearly worse on direct free kicks, and the
  app says so. Pitch maps on Explore. Decisions D-039 to D-043.
- **Step 7:** gradient booster from scratch, matching XGBoost exact within 1e-7 (E039); then XGBoost only, at the owner's request
  (D-044). Best setting cross-validated 0.27239, but on validation not clearly better than v3 (E042): rejected, listed on the
  Scoreboard. Decisions D-044 and D-045.

## Needed from the owner

| What | Needed by |
|---|---|
| Register with StatsBomb at the address in their licence. They ask every user to. | Now |
| Optional: replace Claude's guesses in `learn/my-guesses.csv` with your own (D-008) | Any time |

## Open questions about the plan

| # | Issue | Proposal | Decide by |
|---|---|---|---|
| 4 | Ligue 1 2022/23 in the final test is 32 matches, all PSG's | Call it a PSG test in every write-up | Step 13 |
| 5 | May Match Story show StatsBomb's xG for single shots? (licence clause 1.2.1) | Show only match totals for StatsBomb, per-shot numbers for our own model | Step 11 |
| 7 | Step 10.4 needs separate calibration data and no split provides it | Hold out whole matches from train | Step 10 |

Settled: the 35 matches without a split (D-010), the 35 from before 2000 (D-011), StatsBomb xG for teams (D-023),
v1 as a reference point (D-029), "provisional" until the gate (D-030),
the gate on all validation matches (D-038).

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
- The app opens on the newest promoted version listed in `scoreboard/versions.json`. The Teams page uses `LIVE` in `teams.py`.
- Order of runs: `models.v0`, `models.v2`, `judge` (it promotes v2), `models.forest`, `models.v3` (it publishes and promotes v3),
  then `teams`, then `models.boosted` (about 20 minutes) and `models.boosted board`. `models.forest` takes about 15 minutes,
  `teams` more than 10.
- From Step 7, the gate also checks the five D-038 groups (D-043): pass `kinds_of_shot(shots)` to `gate`.
- The owner asked to skip from-scratch models (D-044). From Step 8, use libraries.
- v3 expects 35 goals from 557 direct free kicks, 41 were scored (E038). Watch free kicks in Step 7.
- `src/shotlab/models/v2.py` takes about 10 minutes. Run `models.v0` first: it rewrites `versions.json` with v0 only.
- scikit-learn 1.10 replaces `C` by `alpha = 1 / C`.
- `tests/test_app_model.py` needs Node. It is skipped without it, except in CI, where it must run.
- CI does not run notebooks or anything that needs `data/`.
