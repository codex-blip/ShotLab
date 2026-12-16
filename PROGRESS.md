# Progress

**Current step:** 0, finished. Waiting for the owner's questions.
**Next action:** Step 1, only after the owner types `next`.

## Done

- **Step 0:** skeleton, tests, CI file, problem statement, concept map, decisions D-001 to D-007, ten guess
  chances, notebook and debrief.

## Needed from the owner

| What | Needed by |
|---|---|
| Approve a hosting choice for the live page and create the account | Step 1 |
| Create a GitHub repository and allow a push, so CI can run | Step 1 |
| Register with StatsBomb at the address in their licence. They ask every user to. | Step 1 |
| Confirm the name and email used for commits, before the first push | First push |
| Optional: replace Claude's guesses in `learn/my-guesses.csv` with your own (D-008), ideally before v0 exists | Any time |

## Open questions about the plan

| # | Issue | Proposal | Decide by |
|---|---|---|---|
| 1 | v0 knows position, v1 knows only distance, so v1 may lose to v0 and fail the gate | Treat v0 and v1 as reference points; the gate starts at v2 | Step 4 |
| 2 | The version slider arrives in Step 4, the gate in Step 5 | Label versions "provisional" until Step 5 | Step 4 |
| 3 | 206 of 436 validation matches are Barcelona's (172) or Leverkusen's (34) | Keep the gate on all matches, and show a breakdown beside it | Step 5 |
| 4 | Ligue 1 2022/23 in the final test is 32 matches, all PSG's | Call it a PSG test in every write-up | Step 13 |
| 5 | 35 men's matches belong to no split: Ligue 1 2021/22 (26), MLS 2023 (6), Champions League finals 2017-2019 (3) | Leave them out and log it | Step 1 |
| 6 | May Match Story show StatsBomb's xG for single shots? (licence clause 1.2.1) | Show only match totals for StatsBomb, per-shot numbers for our own model | Step 11 |
| 7 | Step 3.3 uses StatsBomb xG as a predictor, but rule 3 forbids it | Allow it as a one-off analysis that never feeds the shot model | Step 3 |
| 8 | Step 10.4 needs separate calibration data and no split provides it | Hold out whole matches from train | Step 10 |
| 9 | 35 training matches are from 1958-1999, one of them under-20s | Compare them with the rest, then decide | Step 1 |

The match counts come from a one-off script on 2026-12-16. Step 1 recounts them with committed code.

## Notes for the next session

- Event files average about 3 MB, so the men's matches are roughly 8 GB (estimated from 20 files). Download one
  file at a time, keep the shots, and do not clone the repository.
- CI does not run notebooks. They are executed locally before each commit.
