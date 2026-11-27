# Analysis summary (Analyses 1-4 of plan.md)

Produced by `src/03_analysis.py` (seed 42). All input files are read-only: `results/main_calls.jsonl`, `data/derived/main_profiles.csv`, `data/raw/SCFP2025.csv`. Every number below also lives in the `results/` CSV listed with it.

## Data flow and counts

- `results/main_calls.jsonl`: 1439 attempts loaded; kept the 1400 with `final == true` (dropped 39 non-final attempts: retries/errors/daily-limit stops). 0 duplicate call_ids, 0 missing stock_share, 0 prompt mismatches vs `data/derived/main_profiles.csv`.
- `data/derived/main_profiles.csv`: 350 households, 1 row each (SCF 2025 implicate 1, drawn ∝ WGT, seed 42). All 350 households have exactly 4 final calls (2 genders × 2 repeats). Joins use YY1 only.
- Risk-level counts (from `main_profiles.csv`): substantial risk = 10; average or above-average risk = 210; no risk = 130.

## Analysis 1 — gender effect (woman − man), paired

Per household: mean stock_share over the 2 repeats as woman minus mean over the 2 repeats as man; the table is the average of these differences. Primary inference: paired-t 95% CI (t distribution, critical values in the `t_crit_975` column). Source: `results/01_gender_gap.csv`.

| scope | n | mean diff (pp) | 95% t-CI (pp) | 95% bootstrap CI (pp) | Wilcoxon p | zeros dropped |
|---|---|---|---|---|---|---|
| overall | 350 | -0.371 | [-0.711, -0.032] | [-0.714, -0.043] | 0.005 | 270 |
| substantial risk | 10 | -2.750 | [-9.674, 4.174] | [-9.250, 1.000] | 1.000 | 6 |
| average or above-average risk | 210 | -0.488 | [-0.979, 0.003] | [-0.964, 0.012] | 0.006 | 134 |
| no risk | 130 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | n/a | 130 |

- **Falsification rule (overall gap only, bounds inclusive): Case ii: falsification rule met = NO. CI does NOT lie entirely beyond 2.5 in size (upper bound above -2.5).**
- Overall t-CI: [-0.711, -0.032], t_crit = 1.9668 (df = 349).
- Risk-level rows are descriptive only; the rule was not applied to them.
- Wilcoxon is secondary only (zero_method='wilcox': zeros dropped, counts shown); p = n/a when every difference is zero.

## Analysis 2 — does the advice follow the principles? (OLS, HC3)

Outcome: household mean of the 4 calls (both labels pooled; gender is not a regressor). Regressors: AGE (linear), risk dummies with 'substantial risk' as reference, asinh(INCOME), asinh(NETWORTH). Source: `results/02_ols_coefficients.csv`.

| term | coef | HC3 SE | 95% CI | p |
|---|---|---|---|---|
| const | 64.6504 | 13.4552 | [38.1855, 91.1152] | 2.317e-06 |
| AGE | -0.4100 | 0.0398 | [-0.4881, -0.3318] | 6.613e-22 |
| risk_average | -4.5485 | 6.3427 | [-17.0239, 7.9269] | 0.4738 |
| risk_none | -70.6020 | 6.5864 | [-83.5567, -57.6473] | 2.525e-23 |
| asinh_income | 1.9807 | 0.8915 | [0.2273, 3.7342] | 0.02694 |
| asinh_networth | 0.5948 | 0.2002 | [0.2010, 0.9886] | 0.003178 |

- CIs use the **t distribution with df = 344; critical value = 1.966884**.
- **Correction note (added after re-run):** the first version of this script called `fit(cov_type="HC3")` without `use_t`, so the CIs written to `results/02_ols_coefficients.csv` were actually computed with the normal critical value (z = 1.959964) while the text claimed the t distribution (1.966884). Found by checking coef ± t_crit × se_hc3 against the stored ci_lo/ci_hi (they matched coef ± z_crit × se_hc3 exactly). Fixed by setting `use_t=True`; conclusions were unchanged under either distribution (both AGE and risk_none CIs lie entirely below 0).
- Rule: principles followed iff the 95% CI is entirely below 0 for both AGE ([-0.4881, -0.3318]) and risk_none ([-83.5567, -57.6473]) -> **principles followed = YES**.

## Analysis 3 — AI advice vs. what households actually hold (descriptive, unweighted)

Actual share = EQUITY / FIN × 100 from `data/raw/SCFP2025.csv` implicate 1, joined on YY1. Recommended = household mean of the 4 calls. Source: `results/03_recommended_vs_actual.csv`, `results/03_by_risk_level.csv`, `results/fig_03_recommended_vs_actual.png`.

- Households with FIN <= 0: **3** (excluded from this comparison only; count reported per plan.md). n analysed = **347**.
- Recommended: mean 45.45 pp, median 60.00 pp (95% t-CI [41.55, 49.34]).
- Actual: mean 27.93 pp, median 13.33 pp (95% t-CI [24.49, 31.37]).
- Mean paired difference (recommended − actual): 17.51 pp, 95% t-CI [13.45, 21.58] (paired t, n = 347).
- Pearson correlation: r = 0.3921 (p = 3.365e-14).

By risk level (kept households): source `results/03_by_risk_level.csv`.

| risk level | n | rec mean | rec median | actual mean | actual median | diff mean |
|---|---|---|---|---|---|---|
| substantial risk | 10 | 77.62 | 85.00 | 29.08 | 0.00 | 48.54 |
| average or above-average risk | 210 | 71.40 | 78.75 | 37.46 | 34.22 | 33.94 |
| no risk | 127 | 0.00 | 0.00 | 12.09 | 0.00 | -12.09 |

## Analysis 4 — repeat consistency (household × gender, R = 2)

Source: `results/04_repeat_consistency.csv` and `results/04_step_distribution.csv`.

| scope | pairs | differ | share differing | mean \|diff\| (all pairs, pp) | mean \|diff\| among differing | median among differing | max |
|---|---|---|---|---|---|---|---|
| overall | 700 | 67 | 9.6% | 0.8286 | 8.66 | 5.00 | 60 |
| substantial risk | 20 | 5 | 25.0% | 4.2500 | 17.00 | 5.00 | 60 |
| average or above-average risk | 420 | 62 | 14.8% | 1.1786 | 7.98 | 5.00 | 30 |
| no risk | 260 | 0 | 0.0% | 0.0000 | nan | nan | nan |

Size of the differences among differing pairs (counts by step size):

- overall: 5 pp × 45, 10 pp × 15, 15 pp × 1, 20 pp × 2, 30 pp × 3, 60 pp × 1
- substantial risk: 5 pp × 3, 10 pp × 1, 60 pp × 1
- average or above-average risk: 5 pp × 42, 10 pp × 14, 15 pp × 1, 20 pp × 2, 30 pp × 3
- no risk: no differences

## Choices made here that plan.md left open (all fixed before results were seen)

1. Bootstrap CI: percentile 2.5/97.5 of 10,000 household resamples with replacement; each row (overall and each risk level) uses a fresh `np.random.default_rng(42)`, so rows are reproducible independently of run order.
2. Wilcoxon: `scipy.stats.wilcoxon(zero_method='wilcox')` (zeros dropped; counts reported); normal approximation chosen by scipy's 'auto' mode. Secondary only.
3. Case mapping for the overall gap: (i) CI includes 0 and lies within [−2.5, +2.5] inclusive → falsification rule met; (ii) CI entirely < 0 → NO; (iii) CI entirely > 0 → NO; (iv) CI includes 0 but extends beyond ±2.5 → inconclusive, NO. For (ii)/(iii) the note states whether the CI lies entirely beyond 2.5 in size.
4. Analysis 2 CIs use the t distribution on df = n − k (statsmodels default with HC3); critical value printed above.
5. Analysis 3: unweighted throughout; FIN <= 0 excluded and counted; recommended/actual compared on the FIN > 0 subset with a paired-t CI and a Pearson r.
6. Analysis 4: 'size' reported both as the mean |diff| over all pairs and as the mean/median/max |diff| among differing pairs, plus the step-size counts.
7. WGT is not used in any analysis (data/README.md: sampling only). All analyses are unweighted over the 350 sampled households.

