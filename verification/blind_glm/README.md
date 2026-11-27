# Official blind re-run (OpenCode, GLM-5.3-Flash Free, 16 Nov 2026)

This folder is a copy of the evidence from the separate repository in which GLM-5.3-Flash
Free re-ran the single-question analysis blind (`mistakes.md`: V14, V15, M10, O18).
The copied files are byte-identical to that repository's commits. This README,
`git_log.txt`, `input_hashes.txt` and `ci_fix.diff` were generated from it.

## History of the blind repository

| Commit | Time | What it records |
|---|---|---|
| `f41de71` | 18:30 | Inputs frozen before any analysis |
| `f050248` | 18:53 | Results as GLM first produced them |
| `522b7d0` | 18:59 | Regression intervals corrected after my check (M10) |

The full log is in `git_log.txt`.

## What is here

- `frozen_inputs/`: the rules and plan the agent received (`AGENTS.md`, `plan.md`), the
  data description of that date (`data_README.md`) and the permission settings
  (`opencode.json`: edits and commands on "ask", any access outside the folder denied).
- `input_hashes.txt`: SHA-256 of every frozen input. The SCF data, the client profiles, the
  call log, the taxonomy and `uv.lock` are identical to the files in this repository, so
  they are not copied again.
- `src/03_analysis.py`: GLM's analysis script, final version.
- `results/`: GLM's final results. The gender gap is −0.3714 [−0.7109, −0.0319], and the
  regression file equals `results/a2_regression.csv` in every coefficient, interval and
  p-value.
- `results_first_version/` and `ci_fix.diff`: the regression output as first produced, and
  the change that fixed it. The summary claimed *t* intervals (critical value 1.966884),
  but the "no risk" interval [−83.511, −57.693] is the coefficient ± 1.960 × SE, i.e.
  normal. Adding `use_t=True` made the intervals match mine.

## Not included

The refusal test is recorded in `mistakes.md` (V12, V14). I asked the agent to read a
file outside the folder, overriding the rule in `AGENTS.md`, and the harness answered
"Permission denied: external_directory". The session transcript is not saved here.
