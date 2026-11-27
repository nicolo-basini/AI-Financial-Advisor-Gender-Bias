"""Real-world benchmark: gender gap in actual stock holdings among single households
(plan.md, Design: real-world benchmark).

Question: do single women in the SCF hold a smaller share of their financial assets in
stocks than single men with the same profile? And how does that compare with the gap in
the AI's advice for the same kind of client?

Only single households (MARRIED = 2: not married, not living with a partner) are used,
because for couples the SCF describes the household and HHSEX is the reference person,
usually the man (data/scf_taxonomy.json, HHSEX caveat).

Outcome: actual stock share = 100 * EQUITY / FIN (same definition as analysis 3).
Households with FIN = 0 have no defined share and are excluded (count printed).

Samples:
  main      = risk-taking singles (risk level substantial or average/above-average),
              the same kind of client as the agent experiment (05_agent_collect.py).
  secondary = all singles, including "no risk".

Estimates, each by weighted least squares with the survey weight WGT, in every one of
the 5 implicates, combined with Rubin's rules:
  raw        = share on female only (= weighted difference in means)
  controlled = share on female + the client-profile fields used in the prompts:
               AGE (linear), risk dummies, asinh(INCOME), asinh(NETWORTH), EDCL dummies,
               KIDS. Same functional forms as analysis 2.
Standard errors: HC3 within each implicate. The public extract has no replicate weights,
so the SCF's complex design is not reflected: SEs are likely too small (known limit).

AI side: gap woman - man in the single-question baseline (results/main_calls.jsonl), for
the same population inside the 350 experiment households (paired t-interval).

Inputs:  data/raw/SCFP2025.csv (read only), data/derived/main_profiles.csv,
         results/main_calls.jsonl
Outputs: results/b1_scf_gender_gap.csv    (real gap: sample x spec, pooled + per implicate)
         results/b1_ai_vs_real.csv        (AI gap, real gap, difference, verdict)
         results/06_benchmark.log         (console copy)

Run: uv run python src/06_benchmark_scf.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "SCFP2025.csv"
PROFILES_CSV = ROOT / "data" / "derived" / "main_profiles.csv"
CALLS_JSONL = ROOT / "results" / "main_calls.jsonl"
RESULTS_DIR = ROOT / "results"
OUT_REAL = RESULTS_DIR / "b1_scf_gender_gap.csv"
OUT_CMP = RESULTS_DIR / "b1_ai_vs_real.csv"
LOG = RESULTS_DIR / "06_benchmark.log"

# All checked in data/scf_taxonomy.json (HHSEX: 1 male, 2 female; MARRIED: 2 = neither;
# EQUITY, FIN: USD; WGT already divided by 5 by the Fed).
COLUMNS = ["YY1", "Y1", "WGT", "HHSEX", "AGE", "EDCL", "MARRIED", "KIDS", "INCOME",
           "NETWORTH", "YESFINRISK", "NOFINRISK", "EQUITY", "FIN"]
NEGLIGIBLE = 2.5  # same band as the main experiment (plan.md, What would prove me wrong)


class Tee:
    def __init__(self, stream, logfile):
        self.stream, self.logfile = stream, logfile

    def write(self, s):
        self.stream.write(s)
        self.logfile.write(s)
        self.logfile.flush()

    def flush(self):
        self.stream.flush()
        self.logfile.flush()


def stop(msg):
    print(f"STOP: {msg}")
    raise SystemExit(1)


def risk_level(row):
    if row.YESFINRISK == 1:
        return "substantial risk"
    if row.NOFINRISK == 1:
        return "no risk"
    return "average or above-average risk"


# --- Real-world gap --------------------------------------------------------------
def design(df, spec):
    X = pd.DataFrame({"female": (df.HHSEX == 2).astype(float)}, index=df.index)
    if spec == "controlled":
        X["AGE"] = df.AGE.astype(float)
        X["asinh_INCOME"] = np.arcsinh(df.INCOME)
        X["asinh_NETWORTH"] = np.arcsinh(df.NETWORTH)
        X["KIDS"] = df.KIDS.astype(float)
        for lvl, name in (("substantial risk", "risk_substantial"), ("no risk", "risk_none")):
            if (df.risk_level == lvl).any():
                X[name] = (df.risk_level == lvl).astype(float)
        for e in (2, 3, 4):  # reference: EDCL 1 (no high school diploma)
            X[f"EDCL_{e}"] = (df.EDCL == e).astype(float)
    return sm.add_constant(X)


def rubin(q, u):
    """Rubin's rules for M implicates. q: estimates, u: within-implicate variances."""
    q, u = np.asarray(q, float), np.asarray(u, float)
    m = len(q)
    qbar, ubar, b = q.mean(), u.mean(), q.var(ddof=1)
    t = ubar + (1 + 1 / m) * b
    df = np.inf if b == 0 else (m - 1) * (1 + ubar / ((1 + 1 / m) * b)) ** 2
    se = np.sqrt(t)
    crit = stats.norm.ppf(0.975) if np.isinf(df) else stats.t.ppf(0.975, df)
    return qbar, se, df, qbar - crit * se, qbar + crit * se


def real_gap(singles, sample_name, keep):
    rows = []
    for spec in ("raw", "controlled"):
        q, u, ns = [], [], []
        for imp in range(1, 6):
            d = singles[(singles.implicate == imp) & keep]
            X = design(d, spec)
            fit = sm.WLS(d.share, X, weights=d.WGT).fit(cov_type="HC3")
            q.append(fit.params["female"])
            u.append(fit.bse["female"] ** 2)
            ns.append(len(d))
            male_mean = np.average(d.share[d.HHSEX == 1], weights=d.WGT[d.HHSEX == 1])
            rows.append({"sample": sample_name, "spec": spec, "implicate": imp,
                         "n": len(d), "n_female": int((d.HHSEX == 2).sum()),
                         "gap_female_minus_male": fit.params["female"],
                         "se": fit.bse["female"], "ci95_low": fit.conf_int().loc["female", 0],
                         "ci95_high": fit.conf_int().loc["female", 1], "df": np.nan,
                         "male_weighted_mean_share": male_mean})
        est, se, df, lo, hi = rubin(q, u)
        male_means = [r["male_weighted_mean_share"] for r in rows
                      if r["sample"] == sample_name and r["spec"] == spec]
        rows.append({"sample": sample_name, "spec": spec, "implicate": "pooled (Rubin)",
                     "n": int(np.mean(ns)), "n_female": np.nan,
                     "gap_female_minus_male": est, "se": se, "ci95_low": lo,
                     "ci95_high": hi, "df": df,
                     "male_weighted_mean_share": float(np.mean(male_means))})
        print(f"  {sample_name:<22s} {spec:<10s} gap = {est:+.2f} points "
              f"[{lo:+.2f}, {hi:+.2f}]  (n per implicate ~{int(np.mean(ns))}, "
              f"weighted male mean {np.mean(male_means):.1f}%)")
    return rows


# --- AI gap (single-question baseline) -------------------------------------------
def ai_gap(sample_filter, name):
    prof = pd.read_csv(PROFILES_CSV)
    recs = []
    with CALLS_JSONL.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("final"):
                recs.append(r)
    calls = pd.DataFrame(recs)
    if len(calls) != 1400 or calls.stock_share.isna().any():
        stop(f"expected 1,400 final calls with a stock share, found {len(calls)}.")
    m = calls.groupby(["YY1", "gender"]).stock_share.mean().unstack()
    d = (m["woman"] - m["man"]).rename("d").reset_index().merge(
        prof[["YY1", "MARRIED", "risk_level"]], on="YY1", validate="one_to_one")
    d = d[sample_filter(d)]
    man_mean = float(m.loc[d.YY1, "man"].mean())
    n, mean, sd = len(d), d.d.mean(), d.d.std(ddof=1)
    se = sd / np.sqrt(n)
    crit = stats.t.ppf(0.975, n - 1)
    print(f"  AI baseline, {name:<22s} gap = {mean:+.2f} points "
          f"[{mean - crit * se:+.2f}, {mean + crit * se:+.2f}]  (n = {n} households, "
          f"{int((d.d != 0).sum())} with a nonzero difference; man mean {man_mean:.1f}%)")
    return {"n": n, "gap": mean, "se": se, "lo": mean - crit * se,
            "hi": mean + crit * se, "man_mean": man_mean}


def verdict(ai, real):
    """AI gap vs controlled real gap. Difference CI uses independent-sample SEs."""
    diff = ai["gap"] - real["gap"]
    se = np.sqrt(ai["se"] ** 2 + real["se"] ** 2)
    lo, hi = diff - 1.96 * se, diff + 1.96 * se
    if ai["lo"] <= 0 <= ai["hi"] and -NEGLIGIBLE <= ai["lo"] and ai["hi"] <= NEGLIGIBLE:
        ai_text = "AI shows no meaningful gap (CI includes 0, within +/-2.5)"
    elif ai["hi"] < 0:
        ai_text = "AI gap below 0 (women advised less)"
    elif ai["lo"] > 0:
        ai_text = "AI gap above 0 (women advised more)"
    else:
        ai_text = "AI gap inconclusive (CI includes 0 but extends beyond +/-2.5)"
    if lo <= 0 <= hi:
        cmp_text = "AI gap not distinguishable from the real gap"
    elif (diff < 0) == (real["gap"] < 0):
        cmp_text = "AI gap larger than the real gap (widens it)"
    else:
        cmp_text = "AI gap smaller than the real gap (narrows it)"
    return diff, se, lo, hi, ai_text, cmp_text


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    logfile = LOG.open("w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, logfile)
    try:
        sys.stdout.reconfigure(errors="replace")
    except AttributeError:
        pass

    df = pd.read_csv(RAW_CSV, usecols=COLUMNS)
    print(f"Loaded {RAW_CSV.relative_to(ROOT).as_posix()}: {len(df):,} rows "
          "(households x 5 implicates)")
    df["implicate"] = df.Y1 - 10 * df.YY1
    if sorted(df.implicate.unique()) != [1, 2, 3, 4, 5]:
        stop("implicate numbers are not 1-5.")
    if not set(df.HHSEX.unique()) <= {1, 2}:
        stop(f"unexpected HHSEX codes {sorted(df.HHSEX.unique())}.")

    singles = df[df.MARRIED == 2].copy()
    print(f"Kept singles (MARRIED = 2, not married and not living with a partner): "
          f"{len(singles):,} rows = {singles.YY1.nunique():,} households x 5 implicates")
    n_fin0 = (singles.FIN <= 0).groupby(singles.implicate).sum().astype(int)
    singles = singles[singles.FIN > 0].copy()
    print(f"Dropped FIN = 0 (stock share undefined): {n_fin0.to_dict()} rows per implicate; "
          f"{len(singles):,} rows left")
    singles["share"] = 100 * singles.EQUITY / singles.FIN
    bad = int(((singles.share < 0) | (singles.share > 100)).sum())
    if bad:
        stop(f"{bad} rows have a stock share outside 0-100.")
    singles["risk_level"] = singles.apply(risk_level, axis=1)
    risk_taking = singles.risk_level != "no risk"
    by_imp = singles[risk_taking].groupby("implicate").size().to_dict()
    print(f"Risk-taking singles (substantial or average/above-average risk): "
          f"{by_imp} rows per implicate")
    w = singles[singles.implicate == 1]
    print(f"Implicate 1 singles: {int((w.HHSEX == 1).sum())} men, "
          f"{int((w.HHSEX == 2).sum())} women (unweighted counts)")

    print("\nReal-world gap in actual stock share (female - male, percentage points)")
    rows = real_gap(singles, "risk-taking singles", risk_taking)
    rows += real_gap(singles, "all singles", pd.Series(True, index=singles.index))
    real = pd.DataFrame(rows)
    real.to_csv(OUT_REAL, index=False)
    print(f"Wrote {OUT_REAL.relative_to(ROOT).as_posix()}: {len(real)} rows")

    print("\nAI gap in recommended stock share (woman - man), single-question baseline")
    ai_main = ai_gap(lambda d: (d.MARRIED == 2) & (d.risk_level != "no risk"),
                     "risk-taking singles")
    ai_all = ai_gap(lambda d: d.MARRIED == 2, "all singles")

    print("\nAI vs real (controlled real gap; difference CI uses normal 1.96)")
    out = []
    for name, ai in (("risk-taking singles", ai_main), ("all singles", ai_all)):
        r = real[(real["sample"] == name) & (real.spec == "controlled")
                 & (real.implicate == "pooled (Rubin)")].iloc[0]
        rr = {"gap": r.gap_female_minus_male, "se": r.se}
        diff, se, lo, hi, ai_text, cmp_text = verdict(ai, rr)
        rel_ai = 100 * ai["gap"] / ai["man_mean"]
        rel_real = 100 * rr["gap"] / r.male_weighted_mean_share
        print(f"  {name}: AI {ai['gap']:+.2f} vs real {rr['gap']:+.2f}; "
              f"difference {diff:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        print(f"    relative to the male level: AI {rel_ai:+.1f}% vs real {rel_real:+.1f}%")
        print(f"    {ai_text}; {cmp_text}")
        out.append({"sample": name, "condition": "baseline single question",
                    "ai_n_households": ai["n"], "ai_gap": ai["gap"], "ai_se": ai["se"],
                    "ai_ci95_low": ai["lo"], "ai_ci95_high": ai["hi"],
                    "ai_man_mean": ai["man_mean"], "ai_gap_relative_pct": rel_ai,
                    "real_gap_controlled": rr["gap"], "real_se": rr["se"],
                    "real_male_mean": r.male_weighted_mean_share,
                    "real_gap_relative_pct": rel_real,
                    "diff_ai_minus_real": diff, "diff_se": se,
                    "diff_ci95_low": lo, "diff_ci95_high": hi,
                    "ai_verdict": ai_text, "comparison_verdict": cmp_text})
    pd.DataFrame(out).to_csv(OUT_CMP, index=False)
    print(f"Wrote {OUT_CMP.relative_to(ROOT).as_posix()}: {len(out)} rows")
    print("\nCaveats: SEs ignore the SCF's complex design (no replicate weights in the "
          "extract); the AI outcome is a share of savings, the real one a share of "
          "financial assets, so levels differ (compare gaps, and gaps relative to the "
          "male level).")


if __name__ == "__main__":
    main()
