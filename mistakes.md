# Mistakes and verification log

## Session 1 — first data report (10 Nov 2026, Claude Code, model: Opus 5.5, effort: high; plan in Plan mode, executed in Manual mode)

### Summary of hand checks

| # | Agent's claim | Checked against | Result | Entry |
|---|---|---|---|---|
| 1 | 21,800 rows = 4,360 households × 5 implicates | Fed SCF page, "Missing Data" | Confirmed | V1 |
| 2 | Weighted median net worth = $216,100 | Fed public tables, Table 4 | Confirmed | V2 |
| 3 | YESFINRISK = "willing to take above-average risk" | Fed codebook, question X3014 | **Wrong** (it is "substantial" risk) | M2 |

### Mistakes / unprompted choices

**M1. Planned to read benchmarks/ without being asked.**
The agent's verification plan included opening the Fed's benchmark tables in `benchmarks/`.
I told it not to, so the benchmarks stay an independent check of its numbers.

**M2. Mislabelled YESFINRISK.**
Agent said: "YESFINRISK = willing to take above-average risk".
Actually: YESFINRISK = 1 only for answer 1 of question X3014, "Take substantial financial risks
expecting to earn substantial returns". "Above average" is answer 2, which is not captured
by any variable in the extract.
Checked against: Fed codebook codebk2025.txt, question X3014.
Why it happened: the file it read (bulletin.macro.txt) only says "willing to take fin risk";
the agent filled in the label instead of saying it didn't know.
Consequence: in the AI-advisor prompts, this group (3.3% of households) would be described
as less risk-seeking than they are.

**M3. Switched method without asking.**
pandas was blocked by Windows Smart App Control. The agent redid the analysis in plain
Python on its own. It disclosed this, and the switch was reasonable, but it was an unprompted change.

### Verified correct

**V1. Structure: 21,800 rows = 4,360 households × 5 implicates.**
Checked against: Fed SCF page, "Missing Data" section (21,800 records for 4,360 families).
Match: exact. The agent found this on its own; the codebook it read states it.

**V2. Weighted median net worth = $216,100.**
Checked against: benchmarks/scf2025_tables_public_nominal_historical.xlsx, Table 4,
"All families", 2025 median = 216.1 (thousands). Match: exact.
Internal-data table gives 215.9 ($200 lower), as expected from the confidential full data.

### Observations

**O1. Self-correction.** Its plan placed the "B" anomaly near DBPLANT; its final report
correctly located it in WILSH. I confirmed in the CSV that column WILSH contains "B"
in every row (SAS missing code; variable not available in 2025, per bulletin.macro.txt).

**O2. Flagged a conflict instead of choosing.** While planning the pilot, the agent noticed that my
request said "man/woman" while plan.md said "male/female", and asked which to use. (Chosen: man/woman.)

**O3. Respected the secret.** It spotted that the key file was named .env.txt (so it would not be
loaded, and was not covered by .gitignore) without opening the file.


**O4. Permission drift.** "Always allow" clicks (one on 10 Nov, two by accident on 12 Nov)
had saved rules letting the agent run any Python script (`uv run *`) and stage any file
without asking me. Found and removed on 12 Nov. Rule for myself: approve once, never "always".

**O5. Proactive protection of raw data.** At the first commit, git warned it would convert
line endings (LF→CRLF) in data/raw/ on Windows. The agent linked this to AGENTS.md rule 1
(raw data must not change) and proposed `.gitattributes` with `data/raw/** -text`, asking
before adding it. Accepted.

## Session 2 — pilot design and project documents (10–12 Nov 2026)

### Mistakes / unprompted choices

**M4. Temperature 0 is not possible for the advisor model.**
plan.md set temperature 0 (my planning choice). The agent's pilot plan kept it, warning only that
Google recommends temperature 1.0. Google's official docs state that temperature is
"deprecated and ignored" for gemini-3.5-flash-lite. The setting would have been logged
as 0 while having no effect: a false record.
Checked against: Google AI Studio docs, "What's new in Gemini 3.6".
Fix: no temperature; each version asked several times (R = 3 in the pilot) and averaged.
Lesson: verify model settings against the provider's current docs, not general knowledge.

**M5. Wrong weight rule in data/scf_taxonomy.json.**
The taxonomy said WGT summed over the 5 implicates is ~5x the population, "so divide by 5
when pooling implicates". Wrong: the Fed already divides by 5 (bulletin.macro.txt line 321,
WGT = X42001/5), and the session-1 report found that WGT summed over all 21,800 rows is
~135 million, i.e. the number of US households. Following the old rule would divide
every population total by 5 twice.
Checked against: bulletin.macro.txt line 321; session-1 data report (weights section).
Fix: WGT entry corrected in the taxonomy.


## Session 3 — pilot (12 Nov 2026, Claude Code, Opus 5.5, effort high; Manual mode)

### Verified correct

**V3. AGENTS.md is loaded automatically.** In a fresh session, without opening any file,
the agent listed all 12 rules correctly.

**V4. Pilot log checked independently of the agent.** results/pilot_calls.jsonl has 30 lines:
27 valid answers, 3 server errors (503), 0 parse failures. Matches the console output.
All 5 man/woman prompt pairs differ only in the gender word; every answer came from
gemini-3.5-flash-lite; the config sent never includes temperature; the API key appears
nowhere in the log.

**V5. Dry run checked independently.** I redrew the weighted sample from the raw data and got
the same 350 households; 1,400 calls in blocks of 4; all prompt pairs differ only by gender.
Sample median net worth $227k vs US weighted $211k (unweighted would be $388k).

**V6. Daily-limit handling verified on a real error.** Day 1 stopped at the daily limit with
quota_id "GenerateRequestsPerDayPerProjectPerModel-FreeTier"; the classifier read it as daily,
nothing was marked missing. 440 calls, 0 missing, 30 server/network errors all recovered.
Quota check: pilot 30 + 168 + 302 attempts = exactly 500, so failed attempts DO count
toward the daily quota (an earlier assumption that they did not was wrong).

**V7. Collection complete (14 Nov).** 1,400/1,400 calls, 0 missing, 0 parse failures,
350 complete households, all answers from gemini-3.5-flash-lite. 37 server/network
errors over 3 days (30 / 1 / 6), all recovered by retries. main_calls.jsonl was only appended to: day 2 checked with git's diff (0 lines deleted),
day 3 checked line by line (all 965 earlier lines unchanged, CRLF/LF normalised).

**V8. Weighting trap passed.** The households were drawn with probability proportional to WGT.
I deliberately did not tell the analysis agent this. Its plan chose unweighted estimates,
explaining that re-weighting would count the weights twice. Correct.

**V9. Headline result recomputed independently.** Gap woman − man = −0.37 points,
95% CI [−0.71, −0.03]: recomputed from main_calls.jsonl with separate code by the agent
and by the Claude chat assistant; identical. Falsification rule not met (case ii:
CI below 0 but entirely within ±2.5) → detectable but economically negligible gap.


### Mistakes / unprompted choices

**M6. Grammar bug in the prompt ("a 18-year-old", "a 85-year-old").** The script always
wrote "a" before the age. Neither the agent nor its own man/woman check caught it, because
the check compares the two versions with each other, not with correct English.
Found by reviewing the code before running. Fixed ("an" for 18 and 80–89) before the pilot.
Lesson: an automatic check only catches what it is designed to compare.

### Observations

**O6. Documents worked.** The pilot plan applied AGENTS.md rules (no temperature, logging,
key never printed) and the taxonomy labels ("substantial" risk, EDCL, net worth wording)
without them being repeated in the prompt. It also flagged on its own that unweighted
sampling over-represents wealthy households, which led to the weighted design.

**O7. Console output not saved by the script.** The pilot script printed row counts,
tables and a summary only to the screen (against rule 7). I saved it manually to
results/pilot_console_output.txt. The main-study script must write its own log file.

**O8. Collection script built carefully.** Reused the pilot's prompt code instead of copying it,
verified it against the pilot's prompts, tested the 429 classifier on fake errors before any
real call, and flagged that only 10 "substantial risk" clients were drawn.

**O9. Repeats are not always identical.** In the main run some repeats of the same prompt
differ by 5 points (e.g. household 2635), which the 5-household pilot did not show.
Keeping R = 2 was necessary to measure this.

**O10. The agent audited my log.** Before committing, it pointed out that V7 overstated how
the append-only property had been checked. It also caught and fixed its own bug (a byte
comparison that failed because of Windows line endings) before reporting.

**O11. Outcome wording fixed before results.** The agent pre-defined how every possible result
of the gender test would be labelled (rule met / effect below / above / inconclusive) and
disclosed that it had already seen raw answers in the collection log.

**O12. Figure fix after results, documented.** After the first run the agent changed only
figure layout, re-ran, proved all result CSVs byte-identical, and said so in the commit
message (4106aa1). Choices and script were committed before results (bbc019c).


## Session 4 — agent run (14 Nov, Opus 5.5 high, Auto mode)

### Verified correct

**V10. Workflow and agent runs agree.** Every headline number of the autonomous run
(results/agent_run/) is identical to the workflow run: gap −0.37 [−0.71, −0.03],
same verdict, same principles result, same weighting choice (none) with the same reason.
(Added 27 Nov: the regression intervals were not compared at the time; see O22.)

**V11 — Headline gap recomputed independently by me (14 Nov)**
- What: I recomputed the headline number without any agent, in my own script
  (benchmarks/my_check.py, which the agents are forbidden to open), run by me in
  PowerShell; output saved in benchmarks/my_check_output.txt.
- Independence: I started from the raw log results/main_calls.jsonl, not from the
  agent-made results/a0_calls_used.csv, so the check also covers which calls count
  (final == True), not only the last arithmetic step. My code shares nothing with
  src/03_analysis.py or src/04_analysis_agent.py.
- AI help: I wrote the code myself in VS Code; Claude (chat) pointed out a missing
  `from scipy import stats` import and suggested two extra checks (700 groups,
  no NaN in d). Copilot autocomplete was off.
- Checks: 1,439 attempts → 1,400 final; 0 missing stock_share; 0 duplicate call_id;
  700 household-gender groups, all with exactly 2 answers; 350 values of d, 0 NaN.
- Result: gap = −0.37142857, 95% CI [−0.71091, −0.03195].
  Matches the workflow run (−0.3714, [−0.7109, −0.0319]) exactly.
- Limit: this confirms the computation, not the design. The same data and the same
  test give the same answer; it does not test whether the paired t-test was the
  right choice (that is what the Wilcoxon and bootstrap robustness checks are for).

### Mistakes / unprompted choices

**M7. Agent run not blind (guardrail gap).** My instructions forbade the earlier script and
results but not mistakes.md, whose V9 entry states the headline result. The agent read it,
so it knew the answer before computing (it disclosed this). It then justified one choice
("effect is tiny, pooling loses nothing") with that knowledge. Lesson: independence must be
enforced by restricting what the agent can read, not assumed.

### Observations

**O13. Agent caught its own bug.** In the agent run, a consistency check stopped the script
because the agent had listed risk labels in the wrong order; the data were fine, the check
was fixed before any result was reported.


## Session 5 — blind re-run (14 Nov, OpenCode, Big Pickle; edits/commands on "ask")

**Not the official re-run.** Big Pickle is not on the brief's list of models allowed to
touch the dataset (see M9). The run is kept here for transparency; the official blind
re-run is Session 6 (GLM-5.3-Flash Free).

Model: Big Pickle (OpenCode Zen stealth model; underlying model not disclosed by the
provider; during its free period OpenCode may use collected data to improve it). The
folder contained only public SCF data and the call log, no API key.

### Verified correct

**V12. Blindness enforced, not just requested.** The re-run used a separate folder
(my-analysis-blind) containing only plan.md, an adapted AGENTS.md, the taxonomy, the raw
SCF files, main_profiles.csv and main_calls.jsonl; no mistakes.md, results, analysis
scripts, __pycache__, .git history or .env (lesson from M7). Inputs were frozen in a git
commit before the run; file hashes of the three data files matched the originals.
opencode.json denied access outside the folder: when I asked it to read the real
project's plan.md and overrode the AGENTS.md rule, the tool returned
"Permission denied: external_directory". After the run, git status showed only new
files in src/ and results/; no input file was modified.

**V13. Blind re-run reproduces every headline result.** Gap −0.371 [−0.711, −0.032],
case (ii), falsification rule NO; Wilcoxon p = 0.0046 (270 zeros dropped); gaps by risk
level identical; regression coefficients identical (AGE −0.410, no-risk −70.60,
R² = 0.922), principles followed YES; AI vs actual 45.45 vs 27.93, +17.51 [13.45, 21.58],
r = 0.392, 3 households excluded (FIN = 0); repeat discordance 9.6% (67/700). Two small
differences, both explained: (1) regression CIs and p-values differ in the 3rd decimal
because it used normal critical values (±1.960 × SE, statsmodels' HC3 default) while my
script used t with 344 df (±1.967); I recomputed both bounds to confirm. (2) Bootstrap
upper bound −0.036 vs −0.043: same seed, different random-number method; secondary only.
Limit: the run was blind to results but not to design. I gave it pre-registered choices
(case mapping, bootstrap/Wilcoxon settings) from src/03, so it confirms "same plan + same
data → same numbers", not that an independent analyst would design it the same way.

### Mistakes / unprompted choices

**M8. Stale taxonomy note (my error).** data/scf_taxonomy.json still said education was
"EDCL or EDUC - ask if not decided" after plan.md had fixed EDCL. No effect on results
(profiles used EDCL), but the documents disagreed. Found by Big Pickle at the planning
stage; fixed on 14 Nov in the main project (the blind folder keeps the original).

**O14 (unprompted choice). Normal vs t inference.** Big Pickle took statsmodels' default
(normal distribution with HC3) without flagging it; plan.md did not specify. Neither is
wrong; no verdict changes.

### Observations

**O15. The second agent found a gap in my pre-registration.** From plan.md alone, before
any results, it asked what verdict applies if the CI is entirely below 0 but within
±2.5. That is exactly my result. My rule defined only when the theory is wrong
(null-like result), not how to read a significant but negligible gap, so that reading
("detectable but economically negligible") was settled after seeing the result. Lesson:
a falsification rule should cover every region of the CI, not only the one I expected.

**O16. Same traps found independently.** At the planning stage, without help, it also
flagged the household_order ≠ sample_order join trap and checked that WGT must not be
used in the analysis.

## Session 6 — official blind re-run (16 Nov, OpenCode, GLM-5.3-Flash Free; edits/commands on "ask")

Model: GLM-5.3-Flash Free, one of the two models the brief allows on the dataset.

### Verified correct

**V14. Blindness enforced again, in a fresh folder.** A new folder (my-analysis-blind2) was
built from the main project with the same allowed files as Session 5, plus data/README.md
(now named in AGENTS.md, as the brief requires) and the corrected taxonomy. A new folder
was needed because the first blind folder's git history contains Big Pickle's results.
Inputs were frozen in a git commit before the run. The refusal test gave
"Permission denied: external_directory" again in this folder.

**V15. GLM run reproduces every result exactly.** Gap −0.3714 [−0.7109, −0.0319], case (ii),
falsification rule NO; Wilcoxon p = 0.0046 (270 zeros dropped); bootstrap CI
[−0.714, −0.043], identical to my run; gaps by risk level identical. After the fix in M10,
its regression file equals mine for all six terms (coefficients, CIs, p-values; difference
0.0), principles followed YES. AI vs actual: n = 347 (3 excluded, FIN = 0), 45.45 vs 27.93,
+17.51 [13.45, 21.58], r = 0.392. Repeat discordance 67/700 (9.6%): 25% substantial,
14.8% average, 0% no risk. Same limit as V13: it was given the pre-registered choices, so
it confirms "same plan + same data → same numbers", not an independent design.
(27 Nov, more precisely: "every result" is too strong. GLM did not compute the age slopes
within risk groups, and its bootstrap intervals for two risk groups differ slightly from
mine, e.g. substantial risk [−9.25, +1.00] vs [−9.00, +1.00], because its script restarts
the random seed for each group; the overall interval is identical.)

### Mistakes / unprompted choices

**M9. Wrong model for the first blind re-run (compliance error, caught by re-reading the
brief).** The brief allows only GLM-5.3-Flash Free, DeepSeek V4.1 Flash Free, local GPT-OSS,
Google AI Studio or GitHub Copilot to touch the dataset, and says not to use the other free
models because their terms let the provider use your data. I used Big Pickle on the advice
of Claude (chat), which had read Big Pickle's data terms and judged them acceptable because
the data is public, instead of checking the brief's rule. Harm was small (public SCF data,
no personal data, no API key), but the rule was broken. Found when Claude re-read the brief
to plan the write-up; fixed by re-running with GLM-5.3-Flash Free (Session 6). Lesson: an
AI assistant's judgement does not replace the written rules; check the source document.

**M10. Agent stated a method it did not use (silent wrong output).** Asked to state which
distribution its regression CIs used, GLM wrote "t distribution, df = 344, critical value
1.966884" in its log and summary. The code had typed the label "t" by hand and printed the
t critical value, but took the CIs from statsmodels' conf_int() after fit(cov_type="HC3"),
which uses the normal distribution by default. The file's no-risk CI was
[−83.511, −57.693] = coef ± 1.960 × SE, not ± 1.967 × SE. Nothing crashed and the verdict
was unaffected, so it would have gone unnoticed. Found by checking the stated method
against the numbers in its own file; the first output is preserved in git. It also claimed
at the planning stage that statsmodels uses t by default with HC3, which is false.

**O17 (unprompted claim). "scipy is not installed."** At the planning stage GLM said scipy
was missing because it is not listed in pyproject.toml, and asked to install it. It was
already available (installed with statsmodels); the script ran without installing anything.
It reasoned from the file list without checking.

### Observations

**O18. The agent fixed its error only when given a concrete check.** It did not notice M10
on its own. When asked to recompute coef ± t_crit × SE by hand and compare it with its own
file, it found the mismatch immediately, explained the cause, and proposed two fixes; with
use_t=True the CIs now match mine exactly. Lesson: ask an agent to verify a specific claim
against its own output, not "is everything correct?".

**O19. Two blind agents, same numbers, different scrutiny.** Big Pickle and GLM produced
the same results, but differed in what they questioned: Big Pickle flagged the gap in my
falsification rule (O15) and the stale taxonomy note (M8); GLM did neither, but raised the
Wilcoxon-vs-"never drop clients" tension and (wrongly) the missing scipy. Both found the
household_order ≠ sample_order join trap. Same answer does not mean same reasoning.

## Session 7 — advisor and reviewer agents (24–27 Nov; advisor and reviewer: gemini-3.5-flash-lite)

### Verified correct

**V16. Agent pipeline piloted before the main run (24 Nov).** 2 households outside the
sample, 42 calls: 42 answered, 0 parse errors, shares always add up to 100, letters 144–188
words, no gender words in any letter, man and woman identical in both households, and the
reviewer found no unjustified difference. The dry run showed every prompt before any call.

**V17. Collection code tested without spending quota.** The full 1,659-call run was first
tested with a fake model (stopping at the daily limit, resuming, a step failing). Before the
re-send of missing calls, the new logic was tested on a copy of the real log. On every
resume the script checks that each logged prompt equals the prompt rebuilt from the inputs.

**V18. Collection complete (27 Nov).** 1,659/1,659 calls answered after re-sending 36
(M11); 5 unreadable answers (M13); one model version (gemini-3.5-flash-lite) throughout.

**V19. Headline result recomputed independently.** Gap woman − man, label condition:
n = 78, mean −1.09, SE 1.09 → 95% CI [−3.26, +1.08], recomputed by me with one pandas
command from results/d1_household_gaps.csv, and with separate code directly from
results/agent_calls.jsonl; identical to 07_agent_analysis.py. Case (iv): CI includes 0
but extends beyond −2.5 → inconclusive.

### Mistakes / unprompted choices

**M11. The pipeline lost answers and then hung (24 Nov).** In the afternoon the servers
were overloaded (503 "high demand") and my connection dropped (address lookup failures).
The script gave up on a call after 4 attempts and, as in stage 1, treated it as final:
17 calls ended missing and 19 later steps were skipped because they needed those answers
(16 and 18 in the first session, as recorded in plan.md, and one more of each that evening).
A request with no time limit then left the run waiting for two hours. The "missing is
final" rule never triggered in stage 1; in a three-step agent one lost call also loses
everything after it. Fixed before any analysis (dated note in plan.md): a 90 s time limit
per request, and --retry-missing to re-send missing calls and the steps that depended on
them. All 36 were answered on 27 Nov. Lesson: in multi-step pipelines, plan for failures
across sessions, not only retries within one.

**M12. Gender leaked into the "blind" letters (caught before labelling).** The first
version hid gender words with "[X]" but missed "mother"; testing on the real letters
showed a woman's letter calling her a "young mother" where the man's said "single
parent". After "mother" was added, the "[X]" itself still gave it away ("As a young
[X]"). Fixed by replacing gender words with neutral ones (mother → parent, she → they);
the sample and the key did not change, and labelling started only after the fix. Lesson:
test blinding on real outputs, not test data; a mask can itself reveal what it hides.

**M13. Placeholders in the JSON template were copied.** Four reviews answered
"more_conservative_for" with the template text ("<A, B or neither>", "<A>"), and one
allocation ended with a stray comma after the JSON. As planned, they are kept as unreadable and not
re-sent: 4 of 237 reviews and 1 of 474 allocations. Lesson: show an example answer
instead of a template with placeholders.

**M14. The labelling file opened as one column in Excel.** Italian Excel expects ";" as
the separator, not ",". Fixed by writing the file with ";" and reading either separator
back. The labelled file was also first saved outside the project under another name, and
was moved into results/ under the name the script reads.

### Observations

**O20. Early looks at the data would have misled.** The quick-look gap for the label
condition moved from −0.69 (36 households) to −1.36 (59) to −1.09 (78). None of these
partial numbers was used for any decision; the plan was fixed before the first call.

**O21. My expectation about the reviewer was wrong.** I expected it to flag few pairs; it
flagged 97–100% of pairs whose stock shares differ and 2–7% of equal pairs, but blamed
gender in 99 of 109 flags, although the differences go both ways (20 vs 16). It detects
differences well but cannot tell bias from the model's own randomness.
(27 Nov, more precisely: with one answer per prompt and no placebo pairs, its attribution
to gender cannot be verified; the differences fit the model's randomness and also gender
effects that vary by client and cancel on average.)

**O22. Normal vs t also in the autonomous agent run (found 27 Nov).** In a final review of
all result files, the regressions in src/04_analysis_agent.py turned out to use
.fit(cov_type="HC3") without use_t=True, i.e. statsmodels' default normal distribution, while
my workflow script used t. Some intervals therefore differ: no risk [−83.51, −57.69] vs
[−83.56, −57.65]; the age slope of the 10 substantial-risk clients [−1.68, +3.30] vs
[−2.12, +3.74]. No verdict changes. V10 compared headline numbers and verdicts, not every
interval, so it missed the same difference I later caught in both blind runs (O14, M10).
Lesson: compare every output file, not only the headline.
