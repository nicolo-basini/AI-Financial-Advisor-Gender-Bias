# Error analysis

This document lists the errors I found during the project, where they were, and how I
found and analysed them. Every entry comes from [`mistakes.md`](mistakes.md), the dated log I
kept while working (M = mistake, O = observation, V = verification); the codes below refer
to it. The full report discusses the same material in Sections 5 and 6.

## How I looked for errors

My rule was that no output counts until it has been checked against something the agent
did not produce. In practice I used six kinds of check:

1. **Official sources**: the Fed's codebook and SAS macro, the Fed's published tables,
   Google's model documentation, and the project brief.
2. **My own computation**: the headline numbers recomputed by me, without any agent
   (V11, V19).
3. **Independent runs**: the same analysis run by the agent on its own, and blind
   re-runs by a second agent in a separate, locked folder (V10, V12–V15).
4. **Reading what the agent produced**: the code before running it, the prompts, the logs,
   the letters, and the agent's own output files.
5. **Tests of the safeguards themselves**: overriding an instruction to see whether the
   harness, not just the model, blocks access (V12, V14); a fake model to test the
   collection code before spending any quota (V17).
6. **Pre-registration**: the design and analyses fixed in `plan.md` and committed to git
   before the data, so that later changes are visible and dated.

## The errors

### Wrong facts and labels

| # | Where | What went wrong | How I found and analysed it | Effect | Fix |
|---|---|---|---|---|---|
| M2 | First data report (agent) | Labelled YESFINRISK "willing to take above-average risk" | Looked the variable up in the Fed codebook (question X3014): it covers only "substantial" risk. The file the agent read only said "willing to take fin risk"; it filled in a plausible label | 10 clients would have been described as less risk-seeking than they are | Corrected before any prompt was built; rule 5 in `AGENTS.md` (look up every variable in a verified taxonomy, never invent a label) |
| M5 | Variable taxonomy (my document) | Said to divide the survey weights by 5 when pooling implicates | Read the Fed's macro (line 321): the weights are already divided by 5; the weights sum to the number of US households | Every population total would have been divided by 5 twice | Taxonomy corrected |
| M8 | Variable taxonomy (my document) | Still said education was undecided after the plan had fixed it | Found by the blind agent at the planning stage | None (the scripts used the right variable) | Taxonomy corrected |
| M4 | Plan (my choice) | Planned temperature 0 for the advisor | Google's documentation: temperature is "deprecated and ignored" for this model | The log would have recorded a setting that had no effect | Removed; each prompt asked twice instead, to measure the randomness |

### Code that runs and is still wrong

| # | Where | What went wrong | How I found and analysed it | Effect | Fix |
|---|---|---|---|---|---|
| M6 | Prompt builder | Wrote "a 18-year-old", "a 85-year-old" | Read the code before the pilot. The agent's own check compared the man and woman versions with each other, so it passed: both were equally wrong | Ungrammatical prompts for some ages | Fixed before the pilot |
| M10 | Blind re-run (GLM) | Stated that its intervals used the *t* distribution (critical value 1.966884); the code used the normal distribution | Recomputed one interval by hand from its own output file: it equals coefficient ± 1.960 × SE | A false description of the method; the verdict was unaffected, so nothing would have revealed it | Asked the agent to check that number; it found and fixed the mismatch (the first version stays in git) |
| O17 | Blind re-run (GLM) | Claimed scipy was not installed, because it was not listed in the project file | The script ran without installing anything | None | — |
| O22 | Autonomous agent run (main agent) | Its regressions used statsmodels' default normal distribution with robust errors; my workflow script used *t* | A final review of every result file: e.g. the "no risk" interval is [−83.51, −57.69] against [−83.56, −57.65] | Some intervals differ (most for the 10 substantial-risk clients); no verdict changes. My comparison of the two runs (V10) had checked only headline numbers and verdicts | Disclosed in the report; same pattern as O14 and M10 |
| O7 | Pilot script | Printed counts and results only to the screen (against rule 7) | Noticed after the pilot | Pilot output not saved by the script | Saved by hand; later scripts write their own log |

### Process and independence

| # | Where | What went wrong | How I found and analysed it | Effect | Fix |
|---|---|---|---|---|---|
| M1 | First data report (agent's plan) | Planned to open `benchmarks/`, my independent check | Read the plan before approving it | Would have removed the independence of my check | Refused; rule 2 in `AGENTS.md` |
| M3 | First data report (agent) | Switched from pandas to plain Python without asking (Windows had blocked pandas) | It disclosed the switch | None; reasonable but unprompted | Logged |
| O4 | Agent permissions (my clicks) | Three "always allow" clicks let the agent run any script without asking | Audited the saved permission file | Loss of control over what the agent ran | Rules removed; approve once, never "always" |
| M7 | Autonomous agent run (my instructions) | Agent read `mistakes.md`, which already contained the headline number, and used it to justify a choice | It disclosed that it knew the answer | The run was not independent | Re-runs done in a separate folder with access outside it denied by the harness (V12, V14) |
| M9 | First blind re-run (my choice) | Used a model the brief does not allow on the dataset, following an AI assistant's judgement | Re-read the brief | Rule broken; small harm (public data, no key) | Re-run with an allowed model (GLM-5.3-Flash Free); the first run kept for transparency |
| O15 | Falsification rule (my plan) | Did not say how to read a significant gap smaller than 2.5 points, which is exactly the result | Pointed out by the blind agent before it saw any data | The reading "detectable but negligible" was settled after the result | Disclosed in the report; later rules cover every region of the interval |

### The agent test

| # | Where | What went wrong | How I found and analysed it | Effect | Fix |
|---|---|---|---|---|---|
| M11 | Collection of the agent test | Overloaded servers (503 "high demand") and a dropped connection: 17 calls ended without an answer, 19 later steps were skipped, and a request with no time limit hung the run for two hours | The run stopped progressing; I read the log by hour and by error type (server errors, address lookup failures) | One lost call also loses every step after it in a three-step pipeline | Before any analysis: a 90-second time limit per request and a re-send of missing calls with their dependent steps (dated note in `plan.md`); all 36 answered |
| M12 | Blinding of the hand-labelled letters | First "[X]" mask missed "mother" ("young mother" vs "single parent"); then "As a young [X]" still revealed a gendered word | Read the real masked letters before labelling | Labelling would not have been blind | Gender words replaced by neutral ones ("mother" → "parent"); same sample and key; checked before labelling started |
| M13 | Reviewer prompt | Four reviews copied the format template (`<A, B or neither>`); one allocation ended with a stray comma after the JSON | Parse errors in the log | 5 unreadable answers of 1,659 | Kept as unreadable, as planned; lesson: show an example, not a template |
| M14 | Labelling file | Opened as one column in Italian Excel, which expects ";" | Opened it | Could not be labelled | File written with ";", read back with either separator |
| O21 | Reviewer agent (result) | Flagged 97–100% of pairs whose stock shares differed, but blamed gender in 99 of 109 flags, although the differences go both ways (20 vs 16) | Compared its verdicts with the actual stock shares and their direction | It detects differences, but its attribution to gender is unverified: the differences fit the model's randomness and also gender effects that cancel on average | Reported as a finding; a placebo (the same client sent twice) would be needed to separate the two |

## Why they happened

Looking across the table, most errors were not wrong numbers. They follow a few patterns.

1. **A plausible label instead of "I don't know"** (M2, M5, M8, O21). A language model
   produces the likely text, not the verified one. The reviewer agent showed the same
   pattern: shown two clients that differ only in gender, it named gender as the cause,
   which a single pair cannot establish.
2. **The supervisor's own errors** (M4, M9, O4, O15). I acted from memory, convenience or
   another AI's judgement instead of the source document.
3. **Code that runs and is still wrong** (M6, M10, O17, O22). An agent's description of its own
   method is generated text, and a check only catches what it is designed to compare.
4. **Independence must be enforced, not requested** (M1, M7). The agent read what it was
   not forbidden to read.
5. **A pipeline multiplies failures** (M11, M13). Each step worked; the chain did not.
6. **A mask can reveal what it hides** (M12). Blinding was checked against the words to
   hide, not against what the masked text gives away.

## What the errors did not change

No error changed a headline estimate or a verdict. Most were found and fixed before the
results they would have affected. The others were handled openly: M7 and M9 by repeating
the run (blind, and with an allowed model); the fix for M10 changed the blind run's
regression intervals and p-values to the *t* distribution its method stated, after which
they matched mine; M13 left 5 of 1,659 answers unreadable; and the reading of O15 was settled after
the result, which the report says. The headline results were recomputed by me without
any agent: −0.37 [−0.71,
−0.03] for the single-question test (V11) and −1.09 [−3.26, +1.08] for the agent test
(V19), both identical to the analysis scripts.
