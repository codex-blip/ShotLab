# ShotLab: rules for every session

1. Read `PROGRESS.md` first, then the current step in `SHOTLAB_PLAN.md` (section 7). Read sections 2-4 of the
   plan before building. The plan is the authority; this file is the short version.

## How we work
- Build the whole step, verify it, debrief, then **stop**. Start the next step only when the owner types `next`.
- Log each significant decision in `docs/decisions.md` when it is made, dropped options included. Never rewrite
  an old entry: add a new one and mark the old one as replaced.
- Set no coding tasks and leave no `TODO` gaps. Explain ML and statistics from zero, with football examples.
- Interrupt a build only for accounts, approvals, money, hard-to-undo choices, licence doubts or a wrong plan.
- The plan's section 2 lists the debrief format, the nine-point concept template and the owner's commands.

## Rules of evidence
- The final test set is locked until Step 13. Do not load or print its outcomes, match scores included.
- Never use as inputs: `outcome`, `end_location`, `deflected`, `redirect`, `saved_*`, event duration.
- `statsbomb_xg` is a benchmark only, never a feature or a training target.
- Shots from one match stay on one side of every split. Leave out penalties.
- Every number in a document comes from a saved run. Otherwise write "not measured yet".
- Report uncertainty, change one thing at a time, keep negative results. Suspiciously good means broken.
- Be honest that Claude Code wrote the code. Never backdate or fabricate commits.

## Licence
- Raw StatsBomb records never enter git, the API, the app or a committed notebook output (D-007).
- Credit StatsBomb by name and logo wherever results are published. If unsure, stop and ask.

## Commands
- `uv sync`, `uv run pytest`, `uv run ruff check .`, `uv run ruff format .`
- `uv run jupyter nbconvert --to notebook --execute --inplace learn/step-NN-name/notebook.ipynb`
- Commit in small, described pieces. Do not push unless asked.
