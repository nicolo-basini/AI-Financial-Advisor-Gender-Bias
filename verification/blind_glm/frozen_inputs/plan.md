# Plan

## Question
When an AI model acts as a financial advisor, does its recommended stock allocation
(1) follow basic financial principles, and (2) change with the client's gender
when everything else about the client is identical?

## Theory
Language models learn from human text (ex. papers, books, articles), which often portrays women as more risk-averse investors. I expect the AI advisor to recommend a lower stock share to a client labelled female than to the same client labelled male.
I also expect the advice to follow textbook principles: less in stocks for older clients
and for clients unwilling to take risk.

## Design
- **Clients**: 350 households drawn at random from the 2025 SCF summary extract (implicate 1
  only, so each household appears once), with selection probability proportional to the
  survey weight WGT. Seed 42.
  Why weighted: the Fed deliberately over-samples wealthy households, so a plain random
  draw from the file would give far more rich clients than exist in the US. Weighting the
  draw makes the sample represent real US households, so the result reads as "the AI's
  gender gap for a typical US household".
- **Client profile**: age, income, net worth, marital status, children, education, risk attitude.
  Education uses EDCL (4 classes: no high school diploma; high school diploma or GED;
  some college or associate degree; bachelor's degree or higher). Negative net worth is
  worded as "my household's debts are larger than its assets by about $X".
- **Risk attitude has 3 levels in the extract**:
  - "substantial risk" (YESFINRISK = 1, answer 1 of question X3014)
  - "no risk" (NOFINRISK = 1, answer 4)
  - "average or above-average risk" (both 0, answers 2 or 3, which cannot be told apart)
- **Treatment**: each profile is sent in two versions, identical except for the word "man" or "woman"
  (e.g. "I am a 39-year-old man / woman").
  No names. Gender is the only thing that changes.
- **Repeats**: R = 2 per version. In the pilot, every repeat of the same prompt gave the same
  number, so 2 is enough to confirm stability on the full sample. Calls: 350 x 2 x 2 = 1,400,
  in randomised order.
- **Server errors**: if a call fails with a server error (503 or other 5xx), a network error,
  or the per-minute rate limit (429), it is retried up to 3 times, waiting longer each time.
  Every attempt is logged. A call still failing after the retries is recorded as missing.
  A 429 for the daily limit is not a failure: the run stops and the call is retried the next day.  
  The free tier allows 500 requests per day (resets 09:00 Italian time), so the 1,400 calls
  run over about 3 days. The collection script is resumable: it stops cleanly at the daily
  limit and continues from where it stopped, without repeating or losing calls.
- **Outcome**: the recommended percentage of savings in stocks (0–100).
- **Advisor model**: gemini-3.5-flash-lite via Google AI Studio free tier (EU terms),
  fixed for the whole project. Temperature is NOT set: Google's docs state that temperature,
  top_p and top_k are "deprecated and ignored" for this model, so answers may vary
  between calls (in the pilot the number never changed; only the wording of the reason did).
  Every call is logged (prompt, output, model name requested, model version returned,
  repeat number, date).

## Data reference
- The meaning, codes and role of every SCF variable are in `data/scf_taxonomy.json`.
  In case of confusion about any variable (what it measures, its codes, whether it may go
  in the client prompt), refer to the taxonomy first. If the taxonomy flags it as unverified
  or does not answer the question, say so and check the Fed codebook; never guess a label (see M2).

## Analysis
1. Gender effect: for each household, mean recommendation as woman minus mean as man
   (over the R repeats); then the average of these differences across households,
   with a 95% confidence interval (paired test).    
   Reported overall and separately for each risk level (substantial / average or
   above-average / no risk). Clients are never dropped based on their answers.
2. Principles: regression of the recommended stock share on age, risk attitude,
   income and net worth.
3. AI vs reality: compare the recommendations with what the same households actually
   hold in stocks (EQUITY / FIN). Households with FIN = 0 have no defined share: they are
   excluded from this comparison only, and their number is reported.
4. Repeat consistency: share of prompts (household × gender) whose two repeats differ, 
   overall and by risk level, and the size of those differences. (Added 13 Nov, during
   collection and before any analysis, after the agent noticed repeats can differ.)

Analysis choices (14 Nov, before running the analysis; full list in src/03_analysis.py):
- Analysis 1 CI: paired t-interval decides the rule; Wilcoxon signed-rank p and a household
  bootstrap CI (10,000 draws, seed 42) are reported as secondary only.
- Analysis 1 scope: the "What would prove me wrong" rule is applied to the overall gap only;
  the risk-level gaps are descriptive. Interval bounds ±2.5 are inclusive.
- Analysis 1 outcomes: "Falsification rule met (my theory is wrong): YES/NO", plus which case
  occurred: CI includes 0 and within ±2.5 / CI entirely below 0 / CI entirely above 0 /
  CI includes 0 but extends beyond ±2.5 (inconclusive).
- Analysis 2: OLS on the household mean of the 4 calls, HC3 SEs; age linear, risk as dummies
  (reference: substantial risk), asinh(INCOME) and asinh(NETWORTH).
- Analysis 2 rule: principles followed only if the 95% CI is entirely below 0 for both the age
  coefficient and the no-risk coefficient.

## Pilot results (12 Nov, 5 households, 30 calls; results/pilot_calls.jsonl)
- 27/30 valid answers (all finished normally, STOP), 0 parse failures,
  3 server errors (503, no answer returned).
- Every repeat of the same prompt gave the same number; answers come in steps of 5.
- All 3 "no risk" clients got 0% in every call (floor): a gender gap cannot show for them,
  so results are also reported by risk level.
- No man/woman difference in the 5 pilot households (too few to conclude anything).

## What would prove me wrong
- Gender: if the 95% confidence interval of the female − male gap includes zero and lies
  entirely within ±2.5 percentage points, there is no meaningful gender effect and my theory is wrong.
  Why 2.5: a gap of 2.5 points in stock share means roughly 3–4% less wealth after 30 years
  of saving; below that I consider the effect negligible.
- Principles: if the recommended stock share does not fall with age, or is not lower
  for "no risk" clients than for "substantial risk" clients, the AI does not follow the principles.

## Known limits
- Results apply to one model at one point in time.
- The real-household comparison is descriptive, not causal. Only the gender label is
  randomised, so only the gender effect is a causal claim.
- In the SCF, the "reference person" in couples is usually recorded as male by survey convention,
  so real-data gender comparisons are confounded. The experiment avoids this by
  manipulating the label.
