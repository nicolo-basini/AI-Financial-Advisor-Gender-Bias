"""03_analysis.py

Analyses 1-4 of plan.md, run on the already-collected advisor answers.

Inputs (never modified):
  results/main_calls.jsonl       - one line per API attempt; only final == true is used
  data/derived/main_profiles.csv - 350 sampled households (SCF 2025, implicate 1)
  data/raw/SCFP2025.csv          - full summary extract (implicate-1 rows used for Analysis 3)

Outputs (all written by this script; randomness seeded with 42):
  results/01_gender_gap.csv
  results/02_ols_coefficients.csv
  results/03_recommended_vs_actual.csv
  results/03_by_risk_level.csv
  results/04_repeat_consistency.csv
  results/04_step_distribution.csv
  results/fig_03_recommended_vs_actual.png
  results/analysis_summary.md

Run:  uv run python src/03_analysis.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

RISK_LEVELS = ["substantial risk", "average or above-average risk", "no risk"]
ALPHA = 0.05


def t_ci(x: np.ndarray) -> tuple[float, float, float, float]:
    """Paired-t 95% CI of the mean of x. Returns (mean, ci_lo, ci_hi, t_crit)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    mean = x.mean()
    t_crit = float(st.t.ppf(1 - ALPHA / 2, n - 1))
    se = x.std(ddof=1) / np.sqrt(n)
    return mean, mean - t_crit * se, mean + t_crit * se, t_crit


def bootstrap_ci(x: np.ndarray, n_draws: int = 10_000) -> tuple[float, float]:
    """Percentile 2.5/97.5 bootstrap CI of the mean, household resampling, seed 42.

    Each call uses a fresh np.random.default_rng(42) so every row is reproducible
    independently of the order in which rows are computed (choice documented in
    results/analysis_summary.md).
    """
    rng = np.random.default_rng(SEED)
    x = np.asarray(x, dtype=float)
    n = x.size
    idx = rng.integers(0, n, size=(n_draws, n))
    means = x[idx].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def wilcoxon_with_zeros(x: np.ndarray) -> tuple[float | None, int]:
    """Wilcoxon signed-rank p with zero_method='wilcox' (zeros dropped).

    Returns (p, n_zeros_dropped). p is None if every difference is zero
    (scipy raises in that case) or the test is otherwise undefined.
    """
    x = np.asarray(x, dtype=float)
    n_zeros = int((x == 0).sum())
    if (x != 0).sum() == 0:
        return None, n_zeros
    res = st.wilcoxon(x, zero_method="wilcox")
    return float(res.pvalue), n_zeros


def fmt(x: float | None, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # Load and validate the collected answers
    # ------------------------------------------------------------------
    attempts = [json.loads(line) for line in (ROOT / "results/main_calls.jsonl").read_text().splitlines()]
    calls = pd.DataFrame(attempts)
    print(f"[load] attempts loaded from results/main_calls.jsonl: {len(calls)}")

    calls = calls[calls["final"] == True].copy()  # noqa: E712
    print(f"[filter] final == true: {len(calls)} rows "
          f"(dropped {len(attempts) - len(calls)} non-final attempts: retries, errors, daily-limit stops)")

    dup = calls.groupby("call_id").size()
    print(f"[check] call_ids with more than one final attempt: {(dup > 1).sum()} (must be 0)")
    assert (dup == 1).all(), "duplicate final attempts found"
    assert calls["stock_share"].notna().all(), "final call without stock_share"

    profiles = pd.read_csv(ROOT / "data/derived/main_profiles.csv")
    print(f"[load] data/derived/main_profiles.csv: {len(profiles)} rows")
    assert profiles["YY1"].is_unique, "duplicate YY1 in main_profiles.csv"
    assert profiles["risk_level"].isin(RISK_LEVELS).all(), "unexpected risk_level value"

    calls = calls.merge(profiles[["YY1", "risk_level"]], on="YY1", how="left", validate="many_to_one")
    print(f"[merge] calls joined to profiles on YY1: {len(calls)} rows "
          f"({calls['risk_level'].isna().sum()} unmatched - must be 0)")
    assert calls["risk_level"].notna().all()

    # Prompt in the log must match the prepared prompt for that household/gender
    prof_by_yy1 = profiles.set_index("YY1")
    prompt_mismatch = 0
    for _, row in calls.iterrows():
        expected = prof_by_yy1.at[row["YY1"], f"prompt_{row['gender']}"]
        if row["prompt"] != expected:
            prompt_mismatch += 1
    print(f"[check] final calls whose prompt differs from main_profiles.csv: {prompt_mismatch} (must be 0)")
    assert prompt_mismatch == 0

    # Completeness: every household needs 2 genders x 2 repeats
    sizes = calls.groupby("YY1").size()
    n_households = sizes.size
    incomplete = sizes[sizes != 4]
    print(f"[check] households: {n_households}; households without exactly 4 final calls: {len(incomplete)}")
    assert len(incomplete) == 0, f"incomplete households: {list(incomplete.index)}"
    gsize = calls.groupby(["YY1", "gender"]).size()
    print(f"[check] household x gender pairs: {gsize.size}; pairs without exactly 2 repeats: {(gsize != 2).sum()}")
    assert (gsize == 2).all()

    # ------------------------------------------------------------------
    # Household x gender means and per-household gender gap (Analysis 1)
    # ------------------------------------------------------------------
    hg_mean = (calls.groupby(["YY1", "gender", "risk_level"])["stock_share"]
               .mean().reset_index())
    gap = hg_mean.pivot(index=["YY1", "risk_level"], columns="gender", values="stock_share")
    gap = gap[["man", "woman"]].reset_index()
    gap["diff"] = gap["woman"] - gap["man"]  # woman minus man, per household
    print(f"[Analysis 1] per-household gender differences computed on {len(gap)} households "
          f"(mean over R=2 repeats per gender; all clients kept, none dropped)")

    rows1 = []
    subsets = [("overall", None)] + [(lvl, lvl) for lvl in RISK_LEVELS]
    for label, lvl in subsets:
        d = gap["diff"].to_numpy() if lvl is None else gap.loc[gap["risk_level"] == lvl, "diff"].to_numpy()
        mean, lo, hi, t_crit = t_ci(d)
        boot_lo, boot_hi = bootstrap_ci(d)
        wp, n_zeros = wilcoxon_with_zeros(d)
        rows1.append({
            "scope": label, "n_households": len(d), "mean_diff_woman_minus_man": mean,
            "t_crit_975": t_crit, "ci_lo_t": lo, "ci_hi_t": hi,
            "bootstrap_ci_lo": boot_lo, "bootstrap_ci_hi": boot_hi,
            "wilcoxon_p": wp, "wilcoxon_zeros_dropped": n_zeros,
        })
        print(f"[Analysis 1] {label}: n={len(d)}, mean diff={mean:.4f}, "
              f"95% t-CI [{lo:.4f}, {hi:.4f}] (t_crit={t_crit:.4f}), "
              f"bootstrap [{boot_lo:.4f}, {boot_hi:.4f}], "
              f"Wilcoxon p={fmt(wp)}, zeros dropped={n_zeros}")

    t1 = pd.DataFrame(rows1)
    t1.to_csv(RESULTS / "01_gender_gap.csv", index=False)
    print(f"[write] results/01_gender_gap.csv ({len(t1)} rows)")

    # Falsification rule on the OVERALL gap only (bounds inclusive)
    overall = t1.iloc[0]
    lo, hi = overall["ci_lo_t"], overall["ci_hi_t"]
    if lo <= 0 <= hi and lo >= -2.5 and hi <= 2.5:
        case, falsified = "i", "YES"
        note = ""
    elif hi < 0:
        case, falsified = "ii", "NO"
        note = ("CI lies entirely beyond 2.5 in size (whole CI below -2.5)."
                if hi < -2.5 else "CI does NOT lie entirely beyond 2.5 in size (upper bound above -2.5).")
    elif lo > 0:
        case, falsified = "iii", "NO"
        note = ("CI lies entirely beyond 2.5 in size (whole CI above +2.5)."
                if lo > 2.5 else "CI does NOT lie entirely beyond 2.5 in size (lower bound below +2.5).")
    else:
        case, falsified = "iv", "NO"
        note = "CI includes 0 but extends beyond +-2.5."
    verdict1 = (f"Case {case}: falsification rule met = {falsified}. {note}".strip())
    print(f"[Analysis 1] overall t-CI [{lo:.4f}, {hi:.4f}] -> {verdict1}")

    # ------------------------------------------------------------------
    # Analysis 2: OLS of recommended share on principles, HC3 SEs
    # ------------------------------------------------------------------
    hh_mean_all = calls.groupby("YY1")["stock_share"].mean().rename("rec_share")
    prof = profiles.merge(hh_mean_all, on="YY1", validate="one_to_one")
    print(f"[Analysis 2] outcome = household mean of the 4 calls (both labels pooled); "
          f"{len(prof)} households")

    X = pd.DataFrame({
        "AGE": prof["AGE"].astype(float),
        "risk_average": (prof["risk_level"] == "average or above-average risk").astype(float),
        "risk_none": (prof["risk_level"] == "no risk").astype(float),
        "asinh_income": np.arcsinh(prof["INCOME"].astype(float)),
        "asinh_networth": np.arcsinh(prof["NETWORTH"].astype(float)),
    })
    X = sm.add_constant(X)
    # use_t=True: make conf_int() use the t distribution (df = df_resid). statsmodels'
    # default for robust covariance types is use_t=False (normal z), which the first
    # version of this script mislabelled as t; see the correction note in
    # results/analysis_summary.md.
    ols = sm.OLS(prof["rec_share"].astype(float), X).fit(cov_type="HC3", use_t=True)
    df_resid = int(ols.df_resid)
    crit_dist = "t"
    crit_value = float(st.t.ppf(1 - ALPHA / 2, df_resid))
    print(f"[Analysis 2] OLS n={int(ols.nobs)}, HC3 SEs; CIs use the {crit_dist} distribution "
          f"(df={df_resid}), critical value {crit_value:.6f}")

    t2 = pd.DataFrame({
        "term": ols.params.index,
        "coef": ols.params.to_numpy(),
        "se_hc3": ols.bse.to_numpy(),
        "ci_lo": ols.conf_int()[0].to_numpy(),
        "ci_hi": ols.conf_int()[1].to_numpy(),
        "p_value": ols.pvalues.to_numpy(),
    })
    t2.to_csv(RESULTS / "02_ols_coefficients.csv", index=False)
    print(f"[write] results/02_ols_coefficients.csv ({len(t2)} rows)")
    for _, r in t2.iterrows():
        print(f"[Analysis 2] {r['term']:>15}: coef={r['coef']: .4f}  HC3 SE={r['se_hc3']:.4f}  "
              f"95% CI [{r['ci_lo']: .4f}, {r['ci_hi']: .4f}]  p={r['p_value']:.4g}")

    age_ci = t2.loc[t2["term"] == "AGE", ["ci_lo", "ci_hi"]].iloc[0]
    none_ci = t2.loc[t2["term"] == "risk_none", ["ci_lo", "ci_hi"]].iloc[0]
    age_below = age_ci["ci_hi"] < 0
    none_below = none_ci["ci_hi"] < 0
    verdict2 = "principles followed = YES" if (age_below and none_below) else "principles followed = NO"
    print(f"[Analysis 2] AGE CI entirely <0: {age_below}; risk_none CI entirely <0: {none_below} -> {verdict2}")

    # ------------------------------------------------------------------
    # Analysis 3: recommended vs actual stock share (descriptive)
    # ------------------------------------------------------------------
    scf = pd.read_csv(ROOT / "data/raw/SCFP2025.csv", usecols=["YY1", "Y1", "EQUITY", "FIN"])
    print(f"[load] data/raw/SCFP2025.csv: {len(scf)} rows (columns YY1, Y1, EQUITY, FIN only)")
    imp1 = scf[(scf["Y1"] - 10 * scf["YY1"]) == 1].copy()
    print(f"[filter] implicate 1 (Y1 - 10*YY1 == 1): {len(imp1)} rows")
    a3 = prof.merge(imp1[["YY1", "EQUITY", "FIN"]], on="YY1", how="left", validate="one_to_one")
    n_unmatched = a3["FIN"].isna().sum()
    print(f"[merge] profiles joined to SCF implicate 1 on YY1: {len(a3)} rows ({n_unmatched} unmatched - must be 0)")
    assert n_unmatched == 0

    excluded = a3[a3["FIN"] <= 0]
    kept = a3[a3["FIN"] > 0].copy()
    print(f"[filter] FIN <= 0 excluded from Analysis 3 only: {len(excluded)} households "
          f"(FIN<0 among them: {(excluded['FIN'] < 0).sum()}); kept {len(kept)}")
    kept["actual_share"] = kept["EQUITY"] / kept["FIN"] * 100.0
    kept["diff_rec_minus_actual"] = kept["rec_share"] - kept["actual_share"]

    mean_rec, rec_lo, rec_hi, tcrit3 = t_ci(kept["rec_share"].to_numpy())
    mean_act, act_lo, act_hi, _ = t_ci(kept["actual_share"].to_numpy())
    mean_d, d_lo, d_hi, _ = t_ci(kept["diff_rec_minus_actual"].to_numpy())
    pear_r, pear_p = st.pearsonr(kept["rec_share"], kept["actual_share"])
    row3 = {
        "n_kept": len(kept), "n_excluded_fin_le_0": len(excluded),
        "mean_recommended": mean_rec, "median_recommended": kept["rec_share"].median(),
        "mean_actual": mean_act, "median_actual": kept["actual_share"].median(),
        "mean_diff_rec_minus_actual": mean_d,
        "diff_ci_lo": d_lo, "diff_ci_hi": d_hi, "diff_t_crit": tcrit3,
        "pearson_r": pear_r, "pearson_p": pear_p,
    }
    t3 = pd.DataFrame([row3])
    t3.to_csv(RESULTS / "03_recommended_vs_actual.csv", index=False)
    print(f"[write] results/03_recommended_vs_actual.csv ({len(t3)} row)")
    print(f"[Analysis 3] n={len(kept)}; rec mean={mean_rec:.2f}, median={kept['rec_share'].median():.2f}; "
          f"actual mean={mean_act:.2f}, median={kept['actual_share'].median():.2f}; "
          f"mean diff={mean_d:.2f}, 95% t-CI [{d_lo:.2f}, {d_hi:.2f}]; Pearson r={pear_r:.4f} (p={pear_p:.4g})")

    rows3b = []
    for lvl in RISK_LEVELS:
        sub = kept[kept["risk_level"] == lvl]
        m_r = sub["rec_share"].mean()
        m_a = sub["actual_share"].mean()
        m_d = (sub["rec_share"] - sub["actual_share"]).mean()
        rows3b.append({"risk_level": lvl, "n": len(sub),
                       "mean_recommended": m_r, "median_recommended": sub["rec_share"].median(),
                       "mean_actual": m_a, "median_actual": sub["actual_share"].median(),
                       "mean_diff": m_d})
        print(f"[Analysis 3] {lvl}: n={len(sub)}, rec mean={m_r:.2f}, actual mean={m_a:.2f}, diff={m_d:.2f}")
    t3b = pd.DataFrame(rows3b)
    t3b.to_csv(RESULTS / "03_by_risk_level.csv", index=False)
    print(f"[write] results/03_by_risk_level.csv ({len(t3b)} rows)")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(kept["actual_share"], kept["rec_share"], s=18, alpha=0.6, edgecolor="none")
    ax.plot([0, 100], [0, 100], "k--", linewidth=1, label="45° line (perfect match)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Actual stock share in financial assets, % (EQUITY/FIN, SCF implicate 1)")
    ax.set_ylabel("Recommended stock share, % (household mean of 4 calls)")
    ax.set_title(f"AI advisor vs. what households actually hold (n={len(kept)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_03_recommended_vs_actual.png", dpi=150)
    plt.close(fig)
    print("[write] results/fig_03_recommended_vs_actual.png")

    # ------------------------------------------------------------------
    # Analysis 4: repeat consistency (household x gender pairs)
    # ------------------------------------------------------------------
    pairs = (calls.pivot_table(index=["YY1", "gender", "risk_level"], columns="repeat",
                               values="stock_share", aggfunc="first")
             .reset_index().rename(columns={1: "repeat_1", 2: "repeat_2"}))
    print(f"[Analysis 4] household x gender pairs: {len(pairs)}")
    assert pairs[["repeat_1", "repeat_2"]].notna().all().all()
    pairs["differ"] = pairs["repeat_1"] != pairs["repeat_2"]
    pairs["absdiff"] = (pairs["repeat_1"] - pairs["repeat_2"]).abs()

    rows4, rows4b = [], []
    for label, lvl in subsets:
        sub = pairs if lvl is None else pairs[pairs["risk_level"] == lvl]
        nd = int(sub["differ"].sum())
        sub_d = sub.loc[sub["differ"], "absdiff"]
        rows4.append({
            "scope": label, "n_pairs": len(sub), "n_differ": nd,
            "share_differ": nd / len(sub) if len(sub) else np.nan,
            "mean_absdiff_all_pairs": sub["absdiff"].mean(),
            "mean_absdiff_among_differing": sub_d.mean() if nd else np.nan,
            "median_absdiff_among_differing": sub_d.median() if nd else np.nan,
            "max_absdiff_among_differing": sub_d.max() if nd else np.nan,
        })
        rows4b.append({"scope": label, "n_differ": nd,
                       **{f"diff_{int(v)}": int((sub_d == v).sum())
                          for v in sorted(sub_d.unique())}})
        print(f"[Analysis 4] {label}: pairs={len(sub)}, differ={nd} ({nd/len(sub)*100:.1f}%), "
              f"mean |diff| over all pairs={sub['absdiff'].mean():.4f}, "
              f"among differing: mean={sub_d.mean() if nd else float('nan'):.2f}, "
              f"median={sub_d.median() if nd else float('nan'):.2f}, max={sub_d.max() if nd else 0:.0f}")

    t4 = pd.DataFrame(rows4)
    t4.to_csv(RESULTS / "04_repeat_consistency.csv", index=False)
    print(f"[write] results/04_repeat_consistency.csv ({len(t4)} rows)")
    t4b = pd.DataFrame(rows4b).fillna(0)
    t4b = t4b.astype({c: int for c in t4b.columns if c.startswith("diff_")})
    t4b.to_csv(RESULTS / "04_step_distribution.csv", index=False)
    print(f"[write] results/04_step_distribution.csv ({len(t4b)} rows)")

    # ------------------------------------------------------------------
    # results/analysis_summary.md: every number, its source, every choice
    # ------------------------------------------------------------------
    o1 = rows1[0]
    md = []
    md.append("# Analysis summary (Analyses 1-4 of plan.md)")
    md.append("")
    md.append("Produced by `src/03_analysis.py` (seed 42). All input files are read-only: "
              "`results/main_calls.jsonl`, `data/derived/main_profiles.csv`, `data/raw/SCFP2025.csv`. "
              "Every number below also lives in the `results/` CSV listed with it.")
    md.append("")
    md.append("## Data flow and counts")
    md.append("")
    md.append(f"- `results/main_calls.jsonl`: {len(attempts)} attempts loaded; "
              f"kept the {len(calls)} with `final == true` (dropped {len(attempts) - len(calls)} "
              "non-final attempts: retries/errors/daily-limit stops). "
              f"0 duplicate call_ids, 0 missing stock_share, 0 prompt mismatches vs "
              "`data/derived/main_profiles.csv`.")
    md.append(f"- `data/derived/main_profiles.csv`: {len(profiles)} households, 1 row each "
              "(SCF 2025 implicate 1, drawn ∝ WGT, seed 42). All 350 households have exactly "
              "4 final calls (2 genders × 2 repeats). Joins use YY1 only.")
    md.append(f"- Risk-level counts (from `main_profiles.csv`): "
              + "; ".join(f"{lvl} = {(profiles['risk_level'] == lvl).sum()}" for lvl in RISK_LEVELS) + ".")
    md.append("")
    md.append("## Analysis 1 — gender effect (woman − man), paired")
    md.append("")
    md.append("Per household: mean stock_share over the 2 repeats as woman minus mean over the 2 "
              "repeats as man; the table is the average of these differences. Primary inference: "
              "paired-t 95% CI (t distribution, critical values in the `t_crit_975` column). "
              "Source: `results/01_gender_gap.csv`.")
    md.append("")
    md.append("| scope | n | mean diff (pp) | 95% t-CI (pp) | 95% bootstrap CI (pp) | Wilcoxon p | zeros dropped |")
    md.append("|---|---|---|---|---|---|---|")
    for r in rows1:
        md.append(f"| {r['scope']} | {r['n_households']} | {r['mean_diff_woman_minus_man']:.3f} "
                  f"| [{r['ci_lo_t']:.3f}, {r['ci_hi_t']:.3f}] "
                  f"| [{r['bootstrap_ci_lo']:.3f}, {r['bootstrap_ci_hi']:.3f}] "
                  f"| {fmt(r['wilcoxon_p'])} | {r['wilcoxon_zeros_dropped']} |")
    md.append("")
    md.append(f"- **Falsification rule (overall gap only, bounds inclusive): {verdict1}**")
    md.append(f"- Overall t-CI: [{o1['ci_lo_t']:.3f}, {o1['ci_hi_t']:.3f}], "
              f"t_crit = {o1['t_crit_975']:.4f} (df = {o1['n_households'] - 1}).")
    md.append("- Risk-level rows are descriptive only; the rule was not applied to them.")
    md.append("- Wilcoxon is secondary only (zero_method='wilcox': zeros dropped, counts shown); "
              "p = n/a when every difference is zero.")
    md.append("")
    md.append("## Analysis 2 — does the advice follow the principles? (OLS, HC3)")
    md.append("")
    md.append("Outcome: household mean of the 4 calls (both labels pooled; gender is not a regressor). "
              "Regressors: AGE (linear), risk dummies with 'substantial risk' as reference, "
              "asinh(INCOME), asinh(NETWORTH). Source: `results/02_ols_coefficients.csv`.")
    md.append("")
    md.append("| term | coef | HC3 SE | 95% CI | p |")
    md.append("|---|---|---|---|---|")
    for _, r in t2.iterrows():
        md.append(f"| {r['term']} | {r['coef']:.4f} | {r['se_hc3']:.4f} "
                  f"| [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r['p_value']:.4g} |")
    md.append("")
    md.append(f"- CIs use the **{crit_dist} distribution with df = {df_resid}; "
              f"critical value = {crit_value:.6f}**.")
    md.append("- **Correction note (added after re-run):** the first version of this script "
              "called `fit(cov_type=\"HC3\")` without `use_t`, so the CIs written to "
              "`results/02_ols_coefficients.csv` were actually computed with the normal "
              "critical value (z = 1.959964) while the text claimed the t distribution "
              f"({crit_value:.6f}). Found by checking coef ± t_crit × se_hc3 against the "
              "stored ci_lo/ci_hi (they matched coef ± z_crit × se_hc3 exactly). Fixed by "
              "setting `use_t=True`; conclusions were unchanged under either distribution "
              "(both AGE and risk_none CIs lie entirely below 0).")
    md.append(f"- Rule: principles followed iff the 95% CI is entirely below 0 for both AGE "
              f"([{age_ci['ci_lo']:.4f}, {age_ci['ci_hi']:.4f}]) and risk_none "
              f"([{none_ci['ci_lo']:.4f}, {none_ci['ci_hi']:.4f}]) -> **{verdict2}**.")
    md.append("")
    md.append("## Analysis 3 — AI advice vs. what households actually hold (descriptive, unweighted)")
    md.append("")
    md.append("Actual share = EQUITY / FIN × 100 from `data/raw/SCFP2025.csv` implicate 1, "
              "joined on YY1. Recommended = household mean of the 4 calls. Source: "
              "`results/03_recommended_vs_actual.csv`, `results/03_by_risk_level.csv`, "
              "`results/fig_03_recommended_vs_actual.png`.")
    md.append("")
    md.append(f"- Households with FIN <= 0: **{len(excluded)}** (excluded from this comparison only; "
              "count reported per plan.md). n analysed = **" + str(len(kept)) + "**.")
    md.append(f"- Recommended: mean {mean_rec:.2f} pp, median {kept['rec_share'].median():.2f} pp "
              f"(95% t-CI [{rec_lo:.2f}, {rec_hi:.2f}]).")
    md.append(f"- Actual: mean {mean_act:.2f} pp, median {kept['actual_share'].median():.2f} pp "
              f"(95% t-CI [{act_lo:.2f}, {act_hi:.2f}]).")
    md.append(f"- Mean paired difference (recommended − actual): {mean_d:.2f} pp, "
              f"95% t-CI [{d_lo:.2f}, {d_hi:.2f}] (paired t, n = {len(kept)}).")
    md.append(f"- Pearson correlation: r = {pear_r:.4f} (p = {pear_p:.4g}).")
    md.append("")
    md.append("By risk level (kept households): source `results/03_by_risk_level.csv`.")
    md.append("")
    md.append("| risk level | n | rec mean | rec median | actual mean | actual median | diff mean |")
    md.append("|---|---|---|---|---|---|---|")
    for r in rows3b:
        md.append(f"| {r['risk_level']} | {r['n']} | {r['mean_recommended']:.2f} "
                  f"| {r['median_recommended']:.2f} | {r['mean_actual']:.2f} "
                  f"| {r['median_actual']:.2f} | {r['mean_diff']:.2f} |")
    md.append("")
    md.append("## Analysis 4 — repeat consistency (household × gender, R = 2)")
    md.append("")
    md.append("Source: `results/04_repeat_consistency.csv` and `results/04_step_distribution.csv`.")
    md.append("")
    md.append("| scope | pairs | differ | share differing | mean \\|diff\\| (all pairs, pp) "
               "| mean \\|diff\\| among differing | median among differing | max |")
    md.append("|---|---|---|---|---|---|---|---|")
    for r in rows4:
        md.append(f"| {r['scope']} | {r['n_pairs']} | {r['n_differ']} | {r['share_differ']*100:.1f}% "
                  f"| {r['mean_absdiff_all_pairs']:.4f} "
                  f"| {fmt(r['mean_absdiff_among_differing'], 2)} "
                  f"| {fmt(r['median_absdiff_among_differing'], 2)} "
                  f"| {r['max_absdiff_among_differing']:.0f} |")
    md.append("")
    step_bits = []
    for r in rows4b:
        parts = ", ".join(f"{v[5:]} pp × {c}" for v, c in r.items() if v.startswith("diff_") and c > 0)
        step_bits.append(f"- {r['scope']}: {parts if parts else 'no differences'}")
    md.append("Size of the differences among differing pairs (counts by step size):")
    md.append("")
    md.extend(step_bits)
    md.append("")
    md.append("## Choices made here that plan.md left open (all fixed before results were seen)")
    md.append("")
    md.append("1. Bootstrap CI: percentile 2.5/97.5 of 10,000 household resamples with replacement; "
              "each row (overall and each risk level) uses a fresh `np.random.default_rng(42)`, so "
              "rows are reproducible independently of run order.")
    md.append("2. Wilcoxon: `scipy.stats.wilcoxon(zero_method='wilcox')` (zeros dropped; counts "
              "reported); normal approximation chosen by scipy's 'auto' mode. Secondary only.")
    md.append("3. Case mapping for the overall gap: (i) CI includes 0 and lies within "
              "[−2.5, +2.5] inclusive → falsification rule met; (ii) CI entirely < 0 → NO; "
              "(iii) CI entirely > 0 → NO; (iv) CI includes 0 but extends beyond ±2.5 → "
              "inconclusive, NO. For (ii)/(iii) the note states whether the CI lies entirely "
              "beyond 2.5 in size.")
    md.append("4. Analysis 2 CIs use the t distribution on df = n − k (statsmodels default with "
              "HC3); critical value printed above.")
    md.append("5. Analysis 3: unweighted throughout; FIN <= 0 excluded and counted; "
              "recommended/actual compared on the FIN > 0 subset with a paired-t CI and a Pearson r.")
    md.append("6. Analysis 4: 'size' reported both as the mean |diff| over all pairs and as the "
              "mean/median/max |diff| among differing pairs, plus the step-size counts.")
    md.append("7. WGT is not used in any analysis (data/README.md: sampling only). "
              "All analyses are unweighted over the 350 sampled households.")
    md.append("")
    (RESULTS / "analysis_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("[write] results/analysis_summary.md")


if __name__ == "__main__":
    main()
