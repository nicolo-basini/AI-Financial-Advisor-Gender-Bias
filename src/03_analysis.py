"""Analysis of the AI-advisor gender experiment (plan.md, Analysis 1-4).

Inputs (all read only):
  results/main_calls.jsonl         one line per attempt; only lines with final = true are used
  data/derived/main_profiles.csv   the 350 sampled households (profile + prompts)
  data/raw/SCFP2025.csv            EQUITY and FIN, implicate 1, matched by YY1 (analysis 3)

Outputs (all in results/, overwritten on every run):
  a0_run_info.csv, a0_steps.csv, a0_calls_used.csv
  a1_household_diffs.csv, a1_gender_effect.csv, a1_robustness.csv,
  a1_diff_hist.png, a1_gap_by_risk.png
  a2_model_data.csv, a2_regression.csv, a2_principles_check.csv, a2_age_slope_by_risk.csv,
  a2_share_vs_age.png
  a3_households.csv, a3_summary.csv, a3_ai_vs_actual.png
  a4_prompts.csv, a4_consistency.csv, a4_diff_sizes.csv, a4_diff_sizes.png
  03_analysis.log                  console copy

Every table is written to its CSV first and read back; the console prints only the
read-back values, so every number in the log comes from a CSV in results/.

Analysis choices not fixed by plan.md (agreed 14 Nov 2026, before running; recorded in plan.md):
  A  No survey weights: the sample was drawn with probability proportional to WGT, so
     weighting again would count WGT twice.
  B  Analysis 1 unit: d_i = mean(woman r1, r2) - mean(man r1, r2), one per household.
  C  Analysis 1 decision: paired t 95% CI (two-sided). Secondary only: Wilcoxon signed-rank
     (zero_method="wilcox") and household bootstrap percentile CI (10,000 draws, seed 42).
  D  The falsification rule is applied to the overall gap only; risk levels are descriptive.
  E  Outcome cases: (i) CI includes 0 and lies within [-2.5, +2.5] -> rule met;
     (ii) CI entirely below 0; (iii) CI entirely above 0; (iv) CI includes 0 but extends
     beyond +/-2.5 (inconclusive).
  F  +/-2.5 bounds are inclusive.
  G  A group whose differences are all equal gets CI [mean, mean], no t/p, with a note.
  H  No multiple-comparison correction across risk levels (descriptive).
  I  Analysis 2: OLS on the household mean of the 4 calls (n = 350), HC3 SEs, t inference.
  J  asinh(INCOME), asinh(NETWORTH).
  K  AGE linear; risk as 2 dummies, reference = substantial risk.
  L  Principles followed only if the 95% CI is entirely below 0 for both AGE and no-risk.
  M  Plain OLS despite the 0% floor; age slope within each risk level shown descriptively.
  N  Analysis 3 AI value: household mean of all 4 calls (both genders).
  O  Actual share = 100 * EQUITY / FIN; FIN = 0 excluded from analysis 3 only.
  P  Analysis 3: means, paired mean difference (AI - actual) with t CI, Pearson and Spearman.
  Q  Analysis 4: prompt = household x gender; r1 != r2; sizes |r1 - r2|. Extra breakdown by
     gender is NOT in plan.md and is labelled as such.

Run: uv run python src/03_analysis.py
"""

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import statsmodels
import statsmodels.api as sm
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(__file__).resolve()
CALLS_JSONL = ROOT / "results" / "main_calls.jsonl"
PROFILES_CSV = ROOT / "data" / "derived" / "main_profiles.csv"
RAW_CSV = ROOT / "data" / "raw" / "SCFP2025.csv"
RESULTS_DIR = ROOT / "results"
LOG_PATH = RESULTS_DIR / "03_analysis.log"

# --- Settings ---------------------------------------------------------------
SEED = 42
N_BOOT = 10_000
MARGIN = 2.5                        # plan.md "What would prove me wrong", inclusive (F)
MODEL = "gemini-3.5-flash-lite"
N_HOUSEHOLDS = 350
GENDERS = ("man", "woman")
REPEATS = (1, 2)
N_CALLS = N_HOUSEHOLDS * len(GENDERS) * len(REPEATS)
RISK_ORDER = ["substantial risk", "average or above-average risk", "no risk"]
RISK_REF = "substantial risk"
OVERALL = "overall"

# Figures: default validated categorical slots 1-3 in fixed order (dataviz skill),
# plus a different marker per risk level so identity is not carried by color alone.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
RISK_COLOR = dict(zip(RISK_ORDER, ["#2a78d6", "#eb6834", "#1baf7a"]))
RISK_MARKER = dict(zip(RISK_ORDER, ["o", "s", "^"]))
NEUTRAL = "#52514e"


# --- Console copy to results/ -----------------------------------------------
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


def stop(msg: str):
    print(f"STOP: {msg}")
    sys.stdout.flush()
    raise SystemExit(1)


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


# --- Save, read back, print ------------------------------------------------------
def save(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Write df to results/<name>, read it back, and return the read-back copy."""
    path = RESULTS_DIR / name
    df.to_csv(path, index=False, lineterminator="\n")
    back = pd.read_csv(path)
    if len(back) != len(df):
        stop(f"{rel(path)} read back with {len(back)} rows, expected {len(df)}.")
    return back


def fmt(x):
    if isinstance(x, (float, np.floating)):
        if pd.isna(x):
            return "nan"
        if x != 0 and abs(x) < 0.001:
            return f"{x:.2e}"
        return f"{x:.3f}".rstrip("0").rstrip(".") if abs(x) < 1e6 else f"{x:,.0f}"
    return str(x)


def show(df: pd.DataFrame, name: str, title: str):
    """Print a read-back table, naming the file it came from."""
    print(f"\n{title}  [results/{name}]")
    print(df.to_string(index=False, formatters={c: fmt for c in df.columns}))


def savefig(fig, name: str):
    path = RESULTS_DIR / name
    fig.savefig(path, dpi=150, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure saved: {rel(path)}")


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# --- Steps log (rule 6) ------------------------------------------------------------
STEPS: list = []


def step(what: str, rows: int, unit: str, reason: str):
    """Record a read / filter / merge / check in a0_steps.csv and print the saved row."""
    STEPS.append({"step_no": len(STEPS) + 1, "step": what, "rows": int(rows), "unit": unit,
                  "reason": reason})
    back = save(pd.DataFrame(STEPS), "a0_steps.csv")
    r = back.iloc[-1]
    print(f"[step {int(r.step_no):2d}] {r.step}: {int(r.rows):,} {r.unit} ({r.reason})")


# --- 0. Data --------------------------------------------------------------------
def load_profiles() -> pd.DataFrame:
    prof = pd.read_csv(PROFILES_CSV)
    step(f"read {rel(PROFILES_CSV)}", len(prof), "households",
         "profiles of the 350 sampled households (02_collect.py)")
    if len(prof) != N_HOUSEHOLDS or not prof.YY1.is_unique:
        stop(f"profiles: {len(prof)} rows / YY1 unique = {prof.YY1.is_unique}; "
             f"expected {N_HOUSEHOLDS} unique households.")
    bad_risk = set(prof.risk_level) - set(RISK_ORDER)
    if bad_risk:
        stop(f"unknown risk_level values in profiles: {bad_risk}")
    # risk_level must agree with YESFINRISK / NOFINRISK (taxonomy labels)
    expect = np.where(prof.YESFINRISK == 1, "substantial risk",
                      np.where(prof.NOFINRISK == 1, "no risk", "average or above-average risk"))
    n_bad = int((prof.risk_level != expect).sum())
    if n_bad:
        stop(f"{n_bad} profiles have risk_level inconsistent with YESFINRISK/NOFINRISK.")
    step("check risk_level vs YESFINRISK/NOFINRISK", len(prof), "households",
         "all consistent with the taxonomy coding")
    return prof


def load_calls(prof: pd.DataFrame) -> pd.DataFrame:
    with CALLS_JSONL.open(encoding="utf-8") as f:
        att = pd.DataFrame([json.loads(line) for line in f])
    step(f"read {rel(CALLS_JSONL)}", len(att), "lines",
         "one line per attempt, incl. retried errors")

    fin = att[att["final"] == True].copy()  # noqa: E712  (explicit: final is a JSON bool)
    step("keep final == true", len(fin), "calls",
         "only the final answer of each call is used; earlier attempts were errors")
    if len(fin) != N_CALLS:
        stop(f"{len(fin)} final calls, expected {N_CALLS}.")
    if not fin.call_id.is_unique:
        stop("duplicate call_id among final calls.")

    ok = (fin.outcome == "response") & fin.stock_share.notna() & fin.parse_error.isna()
    if not ok.all():
        stop(f"{int((~ok).sum())} final calls are not valid responses (missing or parse "
             "failure). plan.md says clients are never dropped; ask how to handle them.")
    if not fin.stock_share.between(0, 100).all():
        stop("stock_share outside 0-100 in final calls.")
    step("check final calls are valid responses", int(ok.sum()), "calls",
         "outcome = response, numeric stock_share in 0-100, no parse error")

    n_model = int((fin.model_version_returned == MODEL).sum())
    if n_model != len(fin) or not (fin.model_requested == MODEL).all():
        stop(f"only {n_model} of {len(fin)} final calls returned {MODEL}.")
    step("check model requested and returned", n_model, "calls",
         f"all requested and returned {MODEL}")

    n_cfg = int(fin.config_sent.apply(lambda c: isinstance(c, dict)
                                      and set(c) == {"system_instruction"}).sum())
    if n_cfg != len(fin):
        stop("some final calls sent a config other than system_instruction only.")
    step("check config sent", n_cfg, "calls",
         "system_instruction only; no temperature/top_p/top_k")

    full = {(g, r) for g in GENDERS for r in REPEATS}
    blocks = fin.groupby("YY1").apply(lambda b: set(zip(b.gender, b["repeat"])) == full,
                                      include_groups=False)
    if not blocks.all() or len(blocks) != N_HOUSEHOLDS:
        stop(f"{int((~blocks).sum())} households lack the full 2 genders x 2 repeats.")
    step("check household blocks", int(blocks.sum()), "households",
         "each has man r1, man r2, woman r1, woman r2")

    m = fin.merge(prof[["YY1", "prompt_man", "prompt_woman"]], on="YY1", how="inner",
                  validate="many_to_one")
    if len(m) != len(fin):
        stop(f"{len(fin) - len(m)} final calls have a YY1 not in the profiles.")
    expected_prompt = np.where(m.gender == "man", m.prompt_man, m.prompt_woman)
    n_same = int((m.prompt == expected_prompt).sum())
    if n_same != len(m):
        stop(f"{len(m) - n_same} logged prompts differ from main_profiles.csv.")
    step("check prompts vs main_profiles.csv", n_same, "calls",
         "logged prompt identical to prompt_<gender> of the profile")

    calls = fin[["call_id", "YY1", "gender", "repeat", "stock_share", "timestamp_utc",
                 "model_version_returned"]].merge(
        prof[["YY1", "risk_level"]], on="YY1", how="inner", validate="many_to_one")
    step("merge calls with profiles on YY1", len(calls), "calls",
         f"adds risk_level; {calls.YY1.nunique()} households, none lost")
    calls = calls.sort_values(["YY1", "gender", "repeat"]).reset_index(drop=True)
    return save(calls, "a0_calls_used.csv")


def load_scf(prof: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_csv(RAW_CSV, usecols=["YY1", "Y1", "EQUITY", "FIN"])
    step(f"read {rel(RAW_CSV)} (YY1, Y1, EQUITY, FIN)", len(raw), "rows",
         "households x 5 implicates; file only read")
    imp1 = raw[(raw.Y1 - 10 * raw.YY1) == 1]
    step("keep implicate 1 (Y1 - 10*YY1 == 1)", len(imp1), "rows",
         "one row per household, as in the sample")
    scf = prof[["YY1", "Y1"]].merge(imp1, on="YY1", how="inner", suffixes=("", "_raw"),
                                    validate="one_to_one")
    step("merge profiles with SCF implicate 1 on YY1", len(scf), "households",
         "EQUITY and FIN for each sampled household")
    if len(scf) != N_HOUSEHOLDS:
        stop(f"{N_HOUSEHOLDS - len(scf)} sampled households not found in implicate 1.")
    if not (scf.Y1 == scf.Y1_raw).all():
        stop("Y1 in main_profiles.csv differs from Y1 in the raw file.")
    step("check Y1 matches", len(scf), "households", "profile Y1 equals raw Y1")
    n_neg = int(((scf.FIN < 0) | (scf.EQUITY < 0)).sum())
    n_over = int((scf.EQUITY > scf.FIN + 1e-6).sum())
    if n_neg or n_over:
        stop(f"{n_neg} households with negative FIN/EQUITY, {n_over} with EQUITY > FIN. "
             "This disagrees with the taxonomy definition; ask before continuing.")
    step("check 0 <= EQUITY <= FIN", len(scf), "households", "holds for all")
    return scf[["YY1", "EQUITY", "FIN"]]


# --- Statistics helpers ----------------------------------------------------------------
def paired_summary(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=float)
    n = len(d)
    out = {"n_households": n, "mean_diff": np.nan, "sd": np.nan, "se": np.nan, "df": np.nan,
           "t": np.nan, "p_two_sided": np.nan, "ci95_low": np.nan, "ci95_high": np.nan,
           "n_woman_lower": int((d < 0).sum()), "n_equal": int((d == 0).sum()),
           "n_woman_higher": int((d > 0).sum()), "note": ""}
    if n == 0:
        out["note"] = "no households"
        return out
    out["mean_diff"] = d.mean()
    if n < 2:
        out["note"] = "one household: no CI"
        return out
    sd = d.std(ddof=1)
    out.update(sd=sd, se=sd / np.sqrt(n), df=n - 1)
    if sd == 0:
        out.update(ci95_low=d.mean(), ci95_high=d.mean(),
                   note=("degenerate: all differences zero" if d.mean() == 0
                         else "degenerate: all differences equal"))
        return out
    res = stats.ttest_1samp(d, 0.0)
    ci = res.confidence_interval(0.95)
    out.update(t=res.statistic, p_two_sided=res.pvalue, ci95_low=ci.low, ci95_high=ci.high)
    return out


def rule_case(lo: float, hi: float) -> tuple:
    """Return (case, description, falsification_rule_met) for a CI (choices E, F)."""
    if lo <= 0 <= hi:
        if lo >= -MARGIN and hi <= MARGIN:
            return "i", "CI includes 0 and lies within [-2.5, +2.5]", True
        return "iv", "CI includes 0 but extends beyond +/-2.5 (inconclusive)", False
    if hi < 0:
        size = ("entirely beyond 2.5 in size (below -2.5)" if hi < -MARGIN
                else "not entirely beyond 2.5 in size")
        return "ii", f"CI entirely below 0 (woman lower); {size}", False
    size = ("entirely beyond 2.5 in size (above +2.5)" if lo > MARGIN
            else "not entirely beyond 2.5 in size")
    return "iii", f"CI entirely above 0 (woman higher); {size}", False


def groups(df: pd.DataFrame):
    """Yield (group_name, sub-frame): overall, then each risk level in fixed order."""
    yield OVERALL, df
    for lvl in RISK_ORDER:
        yield lvl, df[df.risk_level == lvl]


# --- 1. Gender effect --------------------------------------------------------------
def analysis_1(calls: pd.DataFrame):
    print("\n" + "=" * 78 + "\nANALYSIS 1. Gender effect (woman - man), paired by household\n"
          + "=" * 78)
    wide = calls.pivot(index="YY1", columns=["gender", "repeat"], values="stock_share")
    wide.columns = [f"{g}_r{r}" for g, r in wide.columns]
    wide = wide.reset_index()
    wide["mean_man"] = wide[["man_r1", "man_r2"]].mean(axis=1)
    wide["mean_woman"] = wide[["woman_r1", "woman_r2"]].mean(axis=1)
    wide["diff_woman_minus_man"] = wide.mean_woman - wide.mean_man
    risk = calls.drop_duplicates("YY1")[["YY1", "risk_level"]]
    hh = risk.merge(wide, on="YY1", how="inner", validate="one_to_one")
    hh = save(hh, "a1_household_diffs.csv")
    step("household differences", len(hh), "households",
         "one difference per household; no household dropped (plan.md)")

    rows, rob = [], []
    rng = np.random.default_rng(SEED)
    for name, sub in groups(hh):
        d = sub.diff_woman_minus_man.to_numpy()
        s = paired_summary(d)
        row = {"group": name, **s}
        if name == OVERALL:
            case, desc, met = rule_case(s["ci95_low"], s["ci95_high"])
            row.update(rule_applies=True, rule_case=case, rule_case_text=desc,
                       falsification_rule_met=met)
        else:
            row.update(rule_applies=False, rule_case="", rule_case_text="descriptive only",
                       falsification_rule_met="")
        rows.append(row)

        # Secondary (choice C): Wilcoxon signed-rank and household bootstrap
        n_nonzero = int((d != 0).sum())
        if n_nonzero == 0:
            w_stat, w_p, w_note = np.nan, np.nan, "all differences zero: test undefined"
        else:
            w = stats.wilcoxon(d, zero_method="wilcox")
            w_stat, w_p, w_note = w.statistic, w.pvalue, ""
        idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
        boot = d[idx].mean(axis=1)
        rob.append({"group": name, "n_households": len(d),
                    "wilcoxon_n_zero_dropped": int((d == 0).sum()),
                    "wilcoxon_n_used": n_nonzero, "wilcoxon_statistic": w_stat,
                    "wilcoxon_p_two_sided": w_p, "bootstrap_draws": N_BOOT,
                    "bootstrap_seed": SEED,
                    "bootstrap_ci95_low": np.percentile(boot, 2.5),
                    "bootstrap_ci95_high": np.percentile(boot, 97.5),
                    "note": ("secondary only; does not decide the rule"
                             + (f"; {w_note}" if w_note else ""))})

    eff = save(pd.DataFrame(rows), "a1_gender_effect.csv")
    rob = save(pd.DataFrame(rob), "a1_robustness.csv")
    show(eff[["group", "n_households", "mean_diff", "sd", "se", "df", "t", "p_two_sided",
              "ci95_low", "ci95_high"]], "a1_gender_effect.csv",
         "Mean difference woman - man (percentage points), paired t 95% CI")
    show(eff[["group", "n_woman_lower", "n_equal", "n_woman_higher", "note"]],
         "a1_gender_effect.csv", "Households by sign of the difference")
    show(rob, "a1_robustness.csv", "Secondary checks (do not decide the rule)")

    o = eff[eff.group == OVERALL].iloc[0]
    met = str(o.falsification_rule_met) == "True"
    print("\nplan.md 'What would prove me wrong' (gender), applied to the overall gap only:")
    print(f"  overall mean difference woman - man = {fmt(o.mean_diff)} points, "
          f"95% CI [{fmt(o.ci95_low)}, {fmt(o.ci95_high)}], n = {int(o.n_households)} "
          "[results/a1_gender_effect.csv]")
    print(f"  case ({o.rule_case}): {o.rule_case_text}")
    print(f"  Falsification rule met (my theory is wrong): {'YES' if met else 'NO'}")
    print("  The risk-level rows are descriptive; no multiple-comparison correction.")
    print("  Causal reading: the man/woman label was randomised within household, so this "
          "difference is the effect of the label.")

    # Figures
    fig, ax = plt.subplots(figsize=(7, 4))
    style_axes(ax)
    d = hh.diff_woman_minus_man.to_numpy()
    lo, hi = np.floor(d.min() / 2.5) * 2.5, np.ceil(d.max() / 2.5) * 2.5
    bins = np.arange(lo - 1.25, hi + 2.5, 2.5)
    ax.hist(d, bins=bins, color=RISK_COLOR[RISK_ORDER[0]], edgecolor=SURFACE, linewidth=2)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_xlabel("Woman - man, household mean of 2 repeats (percentage points)", color=INK)
    ax.set_ylabel("Households", color=INK)
    for v in (d.min(), d.max()):  # extreme single households are invisible at this scale
        n_v = int((d == v).sum())
        ax.annotate(f"{v:g}\n(n={n_v})", (v, n_v), ha="center", va="bottom", fontsize=8,
                    color=INK_2, xytext=(0, 4), textcoords="offset points")
    ax.set_title(f"Gender difference per household (n = {len(d)})", color=INK, loc="left")
    savefig(fig, "a1_diff_hist.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    style_axes(ax)
    ax.axvspan(-MARGIN, MARGIN, color=GRID, alpha=0.6, linewidth=0,
               label="+/-2.5 points (negligible zone)")
    ax.axvline(0, color=INK_2, linewidth=1)
    labels = list(eff.group)
    for i, r in enumerate(eff.itertuples()):
        y = len(labels) - 1 - i
        color = NEUTRAL if r.group == OVERALL else RISK_COLOR[r.group]
        marker = "D" if r.group == OVERALL else RISK_MARKER[r.group]
        ax.errorbar(r.mean_diff, y, xerr=[[r.mean_diff - r.ci95_low],
                                          [r.ci95_high - r.mean_diff]],
                    fmt=marker, color=color, ecolor=color, elinewidth=2, capsize=4,
                    markersize=8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([f"{g} (n={int(n)})" for g, n in
                        zip(labels[::-1], eff.n_households[::-1])], color=INK)
    ax.set_xlabel("Mean woman - man (percentage points), paired t 95% CI", color=INK)
    ax.set_title("Gender gap overall (decides the rule) and by risk level (descriptive)",
                 color=INK, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    savefig(fig, "a1_gap_by_risk.png")


# --- 2. Principles -----------------------------------------------------------------
def analysis_2(calls: pd.DataFrame, prof: pd.DataFrame):
    print("\n" + "=" * 78 + "\nANALYSIS 2. Principles: regression of the recommended share\n"
          + "=" * 78)
    y = calls.groupby("YY1").stock_share.mean().rename("ai_mean_4calls").reset_index()
    md = prof[["YY1", "AGE", "INCOME", "NETWORTH", "risk_level"]].merge(
        y, on="YY1", how="inner", validate="one_to_one")
    md["risk_avg"] = (md.risk_level == "average or above-average risk").astype(int)
    md["risk_no"] = (md.risk_level == "no risk").astype(int)
    md["asinh_income"] = np.arcsinh(md.INCOME)
    md["asinh_networth"] = np.arcsinh(md.NETWORTH)
    md = save(md, "a2_model_data.csv")
    step("regression data", len(md), "households",
         "household mean of the 4 calls; all households kept")
    counts = md.risk_level.value_counts()
    if any(counts.get(lvl, 0) == 0 for lvl in RISK_ORDER):
        stop("a risk level has no households; the risk dummies cannot be estimated.")

    terms = ["AGE", "risk_avg", "risk_no", "asinh_income", "asinh_networth"]
    X = sm.add_constant(md[terms].astype(float))
    fit = sm.OLS(md.ai_mean_4calls.astype(float), X).fit(cov_type="HC3", use_t=True)
    ci = fit.conf_int(0.05)
    reg = pd.DataFrame({
        "term": fit.params.index,
        "coef": fit.params.values,
        "se_hc3": fit.bse.values,
        "t": fit.tvalues.values,
        "p_two_sided": fit.pvalues.values,
        "ci95_low": ci[0].values,
        "ci95_high": ci[1].values,
    })
    reg["n"] = int(fit.nobs)
    reg["df_resid"] = fit.df_resid
    reg["r2"] = fit.rsquared
    reg["meaning"] = reg.term.map({
        "const": "intercept",
        "AGE": "per year of age",
        "risk_avg": "average/above-average risk vs substantial risk",
        "risk_no": "no risk vs substantial risk",
        "asinh_income": "per unit asinh(INCOME), about a log-unit change",
        "asinh_networth": "per unit asinh(NETWORTH), about a log-unit change for large |NW|",
    })
    reg = save(reg, "a2_regression.csv")
    show(reg[["term", "coef", "se_hc3", "t", "p_two_sided", "ci95_low", "ci95_high"]],
         "a2_regression.csv",
         "OLS: household mean recommended share (%) on profile, HC3 SEs, t inference")
    show(reg[["term", "meaning"]], "a2_regression.csv", "What each coefficient means")
    show(reg[["n", "df_resid", "r2"]].head(1), "a2_regression.csv", "Model size and fit")

    chk = []
    for term, label in (("AGE", "share falls with age"),
                        ("risk_no", "no-risk lower than substantial-risk")):
        r = reg[reg.term == term].iloc[0]
        chk.append({"criterion": label, "term": term, "coef": r.coef,
                    "ci95_low": r.ci95_low, "ci95_high": r.ci95_high,
                    "passes": bool(r.ci95_high < 0),
                    "rule": "passes only if the 95% CI is entirely below 0"})
    chk = pd.DataFrame(chk)
    chk = pd.concat([chk, pd.DataFrame([{
        "criterion": "AI follows the principles (both pass)", "term": "",
        "coef": np.nan, "ci95_low": np.nan, "ci95_high": np.nan,
        "passes": bool(chk.passes.all()), "rule": "plan.md 'What would prove me wrong'"}])],
        ignore_index=True)
    chk = save(chk, "a2_principles_check.csv")
    show(chk, "a2_principles_check.csv", "Principles rule (plan.md)")
    final = chk.iloc[-1]
    print(f"\n  AI follows the principles (plan.md rule): "
          f"{'YES' if str(final.passes) == 'True' else 'NO'}  [results/a2_principles_check.csv]")
    print("  Reading: coefficients describe how the AI's answer varies with profile features "
          "across households. These features were not randomised, so they are associations, "
          "not causal effects. Many no-risk clients get 0% (floor), which may flatten the "
          "age slope; see the within-level slopes below.")

    slopes = []
    for lvl in RISK_ORDER:
        sub = md[md.risk_level == lvl]
        row = {"risk_level": lvl, "n_households": len(sub),
               "mean_ai_share": sub.ai_mean_4calls.mean(),
               "n_at_0pct": int((sub.ai_mean_4calls == 0).sum()),
               "age_slope": np.nan, "se_hc3": np.nan, "ci95_low": np.nan,
               "ci95_high": np.nan, "note": "descriptive; OLS of share on AGE only, HC3"}
        if len(sub) < 3:
            row["note"] = "fewer than 3 households: no slope"
        elif sub.ai_mean_4calls.nunique() == 1:
            row.update(age_slope=0.0, note="all recommendations equal: slope 0, no SE")
        else:
            f = sm.OLS(sub.ai_mean_4calls.astype(float),
                       sm.add_constant(sub[["AGE"]].astype(float))).fit(cov_type="HC3",
                                                                       use_t=True)
            c = f.conf_int(0.05).loc["AGE"]
            row.update(age_slope=f.params["AGE"], se_hc3=f.bse["AGE"],
                       ci95_low=c[0], ci95_high=c[1])
        slopes.append(row)
    slopes = save(pd.DataFrame(slopes), "a2_age_slope_by_risk.csv")
    show(slopes, "a2_age_slope_by_risk.csv", "Age slope within each risk level (descriptive)")

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    style_axes(ax)
    for lvl in RISK_ORDER:
        sub = md[md.risk_level == lvl]
        ax.scatter(sub.AGE, sub.ai_mean_4calls, s=30, color=RISK_COLOR[lvl],
                   marker=RISK_MARKER[lvl], alpha=0.65, edgecolors=SURFACE, linewidths=0.8,
                   label=f"{lvl} (n={len(sub)})")
        s = slopes[slopes.risk_level == lvl].iloc[0]
        if not pd.isna(s.age_slope) and len(sub) >= 3:
            b = s.age_slope
            a = sub.ai_mean_4calls.mean() - b * sub.AGE.mean()
            xs = np.array([sub.AGE.min(), sub.AGE.max()])
            ax.plot(xs, a + b * xs, color=RISK_COLOR[lvl], linewidth=2)
    ax.set_xlabel("Age", color=INK)
    ax.set_ylabel("Recommended stock share, mean of 4 calls (%)", color=INK)
    ax.set_ylim(-3, 103)
    ax.set_title("Recommended share by age and risk attitude (lines: within-level OLS)",
                 color=INK, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13),
              ncol=3)
    savefig(fig, "a2_share_vs_age.png")


# --- 3. AI vs reality ----------------------------------------------------------------
def analysis_3(calls: pd.DataFrame, prof: pd.DataFrame, scf: pd.DataFrame):
    print("\n" + "=" * 78 + "\nANALYSIS 3. AI recommendation vs actual stock share "
          "(descriptive)\n" + "=" * 78)
    y = calls.groupby("YY1").stock_share.mean().rename("ai_mean_4calls").reset_index()
    hh = prof[["YY1", "risk_level"]].merge(y, on="YY1", validate="one_to_one").merge(
        scf, on="YY1", validate="one_to_one")
    hh["included"] = hh.FIN > 0
    hh["actual_share_pct"] = np.where(hh.included, 100 * hh.EQUITY / hh.FIN.where(hh.FIN > 0),
                                      np.nan)
    hh["ai_minus_actual"] = hh.ai_mean_4calls - hh.actual_share_pct
    hh = save(hh, "a3_households.csv")
    n_fin0 = int((~hh.included.astype(bool)).sum())
    used = hh[hh.included.astype(bool)]
    step("drop FIN = 0 (analysis 3 only)", len(used), "households",
         f"{n_fin0} households have FIN = 0, so no defined stock share")

    rows = []
    for name, sub_all in groups(hh):
        sub = sub_all[sub_all.included.astype(bool)]
        s = paired_summary(sub.ai_minus_actual.to_numpy())
        row = {"group": name, "n_households": len(sub_all),
               "n_fin0_excluded": int((~sub_all.included.astype(bool)).sum()),
               "n_used": len(sub), "n_actual_0pct": int((sub.actual_share_pct == 0).sum()),
               "mean_ai": sub.ai_mean_4calls.mean(), "mean_actual": sub.actual_share_pct.mean(),
               "median_actual": sub.actual_share_pct.median(),
               "mean_ai_minus_actual": s["mean_diff"], "ci95_low": s["ci95_low"],
               "ci95_high": s["ci95_high"], "pearson_r": np.nan, "spearman_rho": np.nan,
               "note": s["note"]}
        if len(sub) >= 3 and sub.ai_mean_4calls.nunique() > 1 \
                and sub.actual_share_pct.nunique() > 1:
            row["pearson_r"] = stats.pearsonr(sub.ai_mean_4calls, sub.actual_share_pct)[0]
            row["spearman_rho"] = stats.spearmanr(sub.ai_mean_4calls,
                                                  sub.actual_share_pct)[0]
        else:
            row["note"] = (row["note"] + "; " if row["note"] else "") + \
                "correlation undefined (a variable is constant or n < 3)"
        rows.append(row)
    summ = save(pd.DataFrame(rows), "a3_summary.csv")
    show(summ[["group", "n_households", "n_fin0_excluded", "n_used", "n_actual_0pct"]],
         "a3_summary.csv", "Households used (FIN = 0 excluded from this analysis only)")
    show(summ[["group", "mean_ai", "mean_actual", "median_actual", "mean_ai_minus_actual",
               "ci95_low", "ci95_high", "pearson_r", "spearman_rho", "note"]],
         "a3_summary.csv", "AI vs actual share (%), paired t 95% CI for AI - actual")
    print("  Descriptive only, not causal. The AI is asked about 'savings'; the actual share is "
          "EQUITY / FIN, the share of financial assets in stocks (incl. retirement accounts).")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    style_axes(ax)
    ax.plot([0, 100], [0, 100], color=INK_2, linewidth=1, linestyle="--",
            label="AI = actual")
    for lvl in RISK_ORDER:
        sub = used[used.risk_level == lvl]
        ax.scatter(sub.actual_share_pct, sub.ai_mean_4calls, s=30, color=RISK_COLOR[lvl],
                   marker=RISK_MARKER[lvl], alpha=0.65, edgecolors=SURFACE, linewidths=0.8,
                   label=f"{lvl} (n={len(sub)})")
    ax.set_xlim(-3, 103)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Actual share of financial assets in stocks, EQUITY/FIN (%)", color=INK)
    ax.set_ylabel("AI recommendation, mean of 4 calls (%)", color=INK)
    ax.set_title(f"AI vs actual (FIN > 0; {n_fin0} households with FIN = 0 not shown)",
                 color=INK, loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.11),
              ncol=2)
    savefig(fig, "a3_ai_vs_actual.png")


# --- 4. Repeat consistency -----------------------------------------------------------------
def analysis_4(calls: pd.DataFrame):
    print("\n" + "=" * 78 + "\nANALYSIS 4. Repeat consistency (household x gender prompts)\n"
          + "=" * 78)
    p = calls.pivot(index=["YY1", "gender"], columns="repeat", values="stock_share")
    p.columns = [f"r{c}" for c in p.columns]
    p = p.reset_index().merge(calls.drop_duplicates("YY1")[["YY1", "risk_level"]],
                              on="YY1", validate="many_to_one")
    p["differ"] = p.r1 != p.r2
    p["abs_diff"] = (p.r1 - p.r2).abs()
    p = save(p, "a4_prompts.csv")
    step("prompts (household x gender)", len(p), "prompts", "2 repeats each; none dropped")

    def summarise(breakdown, name, sub):
        dif = sub[sub.differ.astype(bool)]
        return {"breakdown": breakdown, "group": name, "n_prompts": len(sub),
                "n_differ": len(dif), "share_differ": len(dif) / len(sub) if len(sub) else np.nan,
                "mean_abs_diff_all": sub.abs_diff.mean(),
                "mean_abs_diff_if_differ": dif.abs_diff.mean() if len(dif) else np.nan,
                "max_abs_diff": sub.abs_diff.max()}

    rows = [summarise("overall", OVERALL, p)]
    rows += [summarise("risk level", lvl, p[p.risk_level == lvl]) for lvl in RISK_ORDER]
    rows += [summarise("gender (NOT in plan.md)", g, p[p.gender == g]) for g in GENDERS]
    cons = save(pd.DataFrame(rows), "a4_consistency.csv")
    show(cons, "a4_consistency.csv", "Prompts whose two repeats differ (descriptive, no CI)")
    print("  The breakdown by gender is an extra, not in plan.md.")

    sizes = []
    for name, sub in groups(p):
        vc = sub.abs_diff.value_counts().sort_index()
        for v, n in vc.items():
            sizes.append({"group": name, "abs_diff": v, "n_prompts": int(n),
                          "share_of_group": n / len(sub)})
    sizes = save(pd.DataFrame(sizes), "a4_diff_sizes.csv")
    show(sizes, "a4_diff_sizes.csv", "Size of |r1 - r2| (percentage points)")

    ov = sizes[sizes.group == OVERALL]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    style_axes(ax)
    ax.bar(ov.abs_diff.astype(str), ov.n_prompts, color=RISK_COLOR[RISK_ORDER[0]],
           edgecolor=SURFACE, linewidth=2, width=0.6)
    for x, n in zip(ov.abs_diff.astype(str), ov.n_prompts):
        ax.annotate(f"{int(n)}", (x, n), ha="center", va="bottom", fontsize=9, color=INK,
                    xytext=(0, 2), textcoords="offset points")
    ax.set_xlabel("|repeat 1 - repeat 2| (percentage points)", color=INK)
    ax.set_ylabel("Prompts", color=INK)
    ax.set_title(f"Repeat differences, all {len(p)} prompts", color=INK, loc="left")
    savefig(fig, "a4_diff_sizes.png")


# --- Main -----------------------------------------------------------------------------
def main():
    run_utc = datetime.now(timezone.utc)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    logfile = LOG_PATH.open("w", encoding="utf-8")
    sys.__stdout__.reconfigure(errors="backslashreplace")  # never crash on a console codepage
    sys.stdout = Tee(sys.__stdout__, logfile)
    sys.stderr = Tee(sys.__stderr__, logfile)

    info = pd.DataFrame([
        ("run_utc", run_utc.isoformat()),
        ("script", rel(SCRIPT)),
        ("script_sha256", hashlib.sha256(SCRIPT.read_bytes()).hexdigest()),
        ("python", platform.python_version()),
        ("pandas", pd.__version__), ("numpy", np.__version__), ("scipy", scipy.__version__),
        ("statsmodels", statsmodels.__version__), ("matplotlib", matplotlib.__version__),
        ("seed", SEED), ("bootstrap_draws", N_BOOT), ("margin_points", MARGIN),
        ("weights", "none (sample drawn proportional to WGT)"),
    ], columns=["key", "value"])
    info = save(info, "a0_run_info.csv")
    print(f"03_analysis.py  console copy: {rel(LOG_PATH)}")
    show(info, "a0_run_info.csv", "Run information")
    print("\nData steps (rule 6)")

    prof = load_profiles()
    calls = load_calls(prof)
    scf = load_scf(prof)

    analysis_1(calls)
    analysis_2(calls, prof)
    analysis_3(calls, prof, scf)
    analysis_4(calls)

    print("\nDone. Every table above was read back from the CSV named next to it; "
          "row counts are in results/a0_steps.csv.")


if __name__ == "__main__":
    main()
