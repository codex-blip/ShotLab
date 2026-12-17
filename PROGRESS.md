# Progress

**Current step:** 3, built, tested and committed, not pushed. Step 2 is live at <https://codex-blip.github.io/ShotLab/>.
**Next action:** answer questions, push when the owner allows it. Step 4 starts only after the owner types `next`.

## Done

- **Step 0:** skeleton, tests, CI, problem statement, concept map, decisions, guess chances, debrief.
- **Step 1:** pinned download, strict parser, leakage audit, match splits, final-test lock, leakage demo, v0, Shot Lab
  page, Scoreboard page, decisions D-009 to D-016, notebook and debrief.
- **Step 2:** bootstrap from scratch, goal rates by distance, angle and body part, headers against feet, drift, strikers,
  random features (runs E007 to E014), Explore page, intervals on the Scoreboard, decisions D-017 to D-022, notebook and debrief.
- **Step 3:** least squares, gradient descent, ridge and Poisson from scratch, checked against scikit-learn; goals against
  chances for 80 teams (runs E015 to E020), Teams page, decisions D-023 to D-028, notebook and debrief.

## Needed from the owner

| What | Needed by |
|---|---|
| Allow the push that publishes the Teams page | Now |
| Register with StatsBomb at the address in their licence. They ask every user to. | Now |
| Optional: replace Claude's guesses in `learn/my-guesses.csv` with your own (D-008) | Any time |

## Open questions about the plan

| # | Issue | Proposal | Decide by |
|---|---|---|---|
| 1 | v0 knows position, v1 knows only distance, so v1 may lose to v0 and fail the gate | Treat v0 and v1 as reference points; the gate starts at v2 | Step 4 |
| 2 | The version slider arrives in Step 4, the gate in Step 5 | Label versions "provisional" until Step 5 | Step 4 |
| 3 | 206 of 436 validation matches are Barcelona's or Leverkusen's, and La Liga has the highest log loss (E006) | Keep the gate on all matches, and show a breakdown beside it | Step 5 |
| 4 | Ligue 1 2022/23 in the final test is 32 matches, all PSG's | Call it a PSG test in every write-up | Step 13 |
| 5 | May Match Story show StatsBomb's xG for single shots? (licence clause 1.2.1) | Show only match totals for StatsBomb, per-shot numbers for our own model | Step 11 |
| 7 | Step 10.4 needs separate calibration data and no split provides it | Hold out whole matches from train | Step 10 |

Settled: the 35 matches without a split (D-010), the 35 from before 2000 (D-011), StatsBomb xG for teams (D-023).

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
- scikit-learn is a dev dependency so far, used only to check our own code. Step 4 needs it in the main list.
- CI does not run notebooks or anything that needs `data/`.
