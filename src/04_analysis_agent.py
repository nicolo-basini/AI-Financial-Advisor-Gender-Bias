"""04_analysis_agent.py - independent re-run of the four analyses in plan.md (Analysis 1-4).

Inputs (read only):
  results/main_calls.jsonl         model call log; only lines with final == true are used
  data/derived/main_profiles.csv   the 350 sampled client profiles
  data/raw/SCFP2025.csv            SCF 2025 summary extract; implicate 1 only, for EQUITY / FIN

Outputs: results/agent_run/  (CSV tables, PNG figures, 04_analysis_agent.log)

Every number printed to the log is first written to a CSV in results/agent_run/ and then
read back from that CSV and printed, so the log only ever shows what the files contain.

No API calls. Seed 42 for the bootstrap. Run with:  uv run python src/04_analysis_agent.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CALLS = ROOT / "results" / "main_calls.jsonl"
PROFILES = ROOT / "data" / "derived" / "main_profiles.csv"
SCF = ROOT / "data" / "raw" / "SCFP2025.csv"
OUT = ROOT / "results" / "agent_run"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "04_analysis_agent.log"

SEED = 42
N_BOOT = 10_000
BOUND = 2.5  # plan.md "What would prove me wrong": +-2.5 percentage points, inclusive
RISK_ORDER = ["substantial risk", "average or above-average risk", "no risk"]
RISK_COLORS = {  # reference categorical palette, first three slots (validated all-pairs)
    "substantial risk": "#2a78d6",
    "average or above-average risk": "#eb6834",
    "no risk": "#1baf7a",
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ---------------------------------------------------------------- logging helpers
class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8", newline="\n")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


sys.stdout = Tee(LOG)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 80)

STEPS: list[dict] = []


def step(stage: str, rows: int, reason: str):
    """Record a row count after a filter / merge / drop (AGENTS.md rule 6)."""
    STEPS.append({"stage": stage, "rows": rows, "reason": reason})


def save(df: pd.DataFrame, name: str, title: str | None = None, decimals: int = 4) -> pd.DataFrame:
    """Write df to results/agent_run/<name>, read it back, print what the file contains."""
    path = OUT / name
    df.round(decimals).to_csv(path, index=False, lineterminator="\n")
    back = pd.read_csv(path)
    print(f"\n=== {title or name}   [file: results/agent_run/{name}]")
    print(back.to_string(index=False))
    return back


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stop(msg: str):
    """AGENTS.md rule 12: if inputs disagree, stop rather than choose silently."""
    print(f"\nSTOP: {msg}")
    raise SystemExit(1)


def t_interval(x: np.ndarray) -> dict:
    """Mean, SD, SE, 95% t-interval and two-sided one-sample t-test p (vs 0)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = x.mean()
    sd = x.std(ddof=1) if n > 1 else np.nan
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    lo, hi = m - tcrit * se, m + tcrit * se
    if se == 0:
        p = np.nan  # undefined: every value identical
    else:
        p = 2 * stats.t.sf(abs(m / se), n - 1)
    return {"n": n, "mean": m, "sd": sd, "se": se, "ci_low": lo, "ci_high": hi, "t_p": p}


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelcolor": INK, "text.color": INK})

print("04_analysis_agent.py")
RUN_START = datetime.now(timezone.utc).isoformat(timespec="seconds")

# ---------------------------------------------------------------- 0. load and check inputs
rows = [json.loads(line) for line in open(CALLS, encoding="utf-8") if line.strip()]
calls_all = pd.DataFrame(rows)
step("call log, all lines", len(calls_all), "every attempt logged by 02_collect.py (incl. retries and daily-limit stops)")

calls = calls_all[calls_all["final"] == True].copy()  # noqa: E712
step("call log, final == true", len(calls), "keep only the final answer of each call (user instruction)")

if calls["call_id"].duplicated().any():
    stop("more than one final line for some call_id")
bad = calls[(calls["outcome"] != "response") | calls["stock_share"].isna() | calls["parse_error"].notna()]
if len(bad):
    stop(f"{len(bad)} final calls without a valid stock_share; plan.md does not say how to handle missing answers")
if not calls["stock_share"].between(0, 100).all():
    stop("stock_share outside 0-100")
step("final calls with a valid stock_share", len(calls), "no final call is missing or unparseable (none dropped)")

profiles = pd.read_csv(PROFILES)
step("main_profiles.csv", len(profiles), "350 sampled households, one row each")
if profiles["YY1"].duplicated().any():
    stop("duplicate YY1 in main_profiles.csv")

# risk_level must agree with the SCF flags (taxonomy: YESFINRISK=1 substantial, NOFINRISK=1 no risk, both 0 average/above-average)
expected = np.select(
    [(profiles.YESFINRISK == 1) & (profiles.NOFINRISK == 0), (profiles.YESFINRISK == 0) & (profiles.NOFINRISK == 1),
     (profiles.YESFINRISK == 0) & (profiles.NOFINRISK == 0)],
    ["substantial risk", "no risk", "average or above-average risk"], default="INVALID")
if (expected != profiles["risk_level"]).any():
    stop("risk_level in main_profiles.csv disagrees with YESFINRISK/NOFINRISK")

# every final call must belong to a profile and carry exactly that profile's prompt for its gender
calls = calls.merge(profiles[["YY1", "risk_level", "prompt_man", "prompt_woman"]], on="YY1", how="inner", validate="m:1")
step("final calls merged with profiles on YY1", len(calls), "inner merge; every call matched a profile (none lost)")
if len(calls) != 1400:
    stop(f"expected 1,400 final calls after merge, got {len(calls)}")
exp_prompt = np.where(calls["gender"] == "man", calls["prompt_man"], calls["prompt_woman"])
if (exp_prompt != calls["prompt"]).any():
    stop("logged prompt differs from the profile prompt for some calls")
cells = calls.groupby(["YY1", "gender"])["repeat"].apply(lambda s: tuple(sorted(s)))
if not (cells == (1, 2)).all() or len(cells) != 700:
    stop("not every household x gender has exactly repeats 1 and 2")

run_info = pd.DataFrame([
    {"item": "run start (UTC)", "value": RUN_START},
    {"item": "calls file sha256", "value": sha256(CALLS)},
    {"item": "profiles file sha256", "value": sha256(PROFILES)},
    {"item": "SCF file sha256", "value": sha256(SCF)},
    {"item": "lines in call log", "value": len(calls_all)},
    {"item": "final calls used", "value": len(calls)},
    {"item": "households", "value": calls["YY1"].nunique()},
    {"item": "prompts (household x gender)", "value": len(cells)},
    {"item": "model_requested values", "value": "; ".join(sorted(calls["model_requested"].dropna().unique()))},
    {"item": "model_version_returned values", "value": "; ".join(sorted(calls["model_version_returned"].dropna().unique()))},
    {"item": "first timestamp (UTC)", "value": calls["timestamp_utc"].min()},
    {"item": "last timestamp (UTC)", "value": calls["timestamp_utc"].max()},
    {"item": "bootstrap seed", "value": SEED},
    {"item": "bootstrap draws", "value": N_BOOT},
    {"item": "weights", "value": "none (sample already drawn with probability proportional to WGT)"},
])
save(run_info, "0_run_info.csv", "Run information")

calls[["call_id", "YY1", "gender", "repeat", "attempt", "timestamp_utc", "model_requested",
       "model_version_returned", "stock_share", "risk_level"]].sort_values(["YY1", "gender", "repeat"]).to_csv(
    OUT / "0_calls_used.csv", index=False, lineterminator="\n")
print("\n(0_calls_used.csv: the final calls used, one row each)")

# ---------------------------------------------------------------- household x gender cell means
cell = (calls.pivot_table(index=["YY1", "gender"], columns="repeat", values="stock_share", aggfunc="first")
        .rename(columns={1: "r1", 2: "r2"}).reset_index())
cell["cell_mean"] = (cell["r1"] + cell["r2"]) / 2
hh = cell.pivot(index="YY1", columns="gender", values="cell_mean").rename(
    columns={"man": "mean_man", "woman": "mean_woman"}).reset_index()
hh["diff_w_minus_m"] = hh["mean_woman"] - hh["mean_man"]
hh["mean_all4"] = (hh["mean_man"] + hh["mean_woman"]) / 2
hh = hh.merge(profiles[["YY1", "AGE", "INCOME", "NETWORTH", "MARRIED", "KIDS", "EDCL", "risk_level"]],
              on="YY1", how="inner", validate="1:1")
step("household table (one row per household)", len(hh), "mean over R=2 repeats per gender; no household dropped")
hh.round(4).to_csv(OUT / "1_household_diffs.csv", index=False, lineterminator="\n")
print("\n(1_household_diffs.csv: one row per household, mean as man, as woman, difference)")

# ================================================================= ANALYSIS 1: gender effect
rng = np.random.default_rng(SEED)


def boot_ci(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(x: np.ndarray) -> tuple[float, int]:
    x = np.asarray(x, float)
    nz = int((x != 0).sum())
    if nz == 0:
        return np.nan, 0
    return float(stats.wilcoxon(x, zero_method="wilcox", alternative="two-sided").pvalue), nz


gap_rows = []
for label, sub in [("overall", hh)] + [(r, hh[hh.risk_level == r]) for r in RISK_ORDER]:
    d = sub["diff_w_minus_m"].to_numpy()
    r = t_interval(d)
    blo, bhi = boot_ci(d)
    wp, nz = wilcoxon_p(d)
    gap_rows.append({
        "group": label, "n_households": r["n"],
        "mean_as_man": sub["mean_man"].mean(), "mean_as_woman": sub["mean_woman"].mean(),
        "gap_w_minus_m": r["mean"], "sd_diff": r["sd"], "se": r["se"],
        "t_ci95_low": r["ci_low"], "t_ci95_high": r["ci_high"], "paired_t_p": r["t_p"],
        "boot_ci95_low": blo, "boot_ci95_high": bhi,
        "wilcoxon_p": wp, "n_nonzero_diff": nz,
        "n_woman_lower": int((d < 0).sum()), "n_woman_higher": int((d > 0).sum()), "n_equal": int((d == 0).sum()),
        "role": "decides the rule" if label == "overall" else "descriptive only",
    })
gap = save(pd.DataFrame(gap_rows), "1_gender_gap.csv", "Analysis 1: gender gap (woman - man), percentage points")

# falsification rule (plan.md), applied to the overall paired t-interval only, bounds inclusive
o = gap.iloc[0]
lo, hi = float(o["t_ci95_low"]), float(o["t_ci95_high"])
includes0 = lo <= 0 <= hi
within = (lo >= -BOUND) and (hi <= BOUND)
if includes0 and within:
    case, met = "CI includes 0 and lies within +-2.5", "YES"
elif hi < 0:
    case, met = "CI entirely below 0", "NO"
elif lo > 0:
    case, met = "CI entirely above 0", "NO"
else:
    case, met = "CI includes 0 but extends beyond +-2.5 (inconclusive)", "NO"
verdict = pd.DataFrame([
    {"item": "overall gap (woman - man), pp", "value": o["gap_w_minus_m"]},
    {"item": "paired t 95% CI low", "value": lo},
    {"item": "paired t 95% CI high", "value": hi},
    {"item": "CI includes 0", "value": "yes" if includes0 else "no"},
    {"item": "CI entirely within [-2.5, +2.5]", "value": "yes" if within else "no"},
    {"item": "case", "value": case},
    {"item": "Falsification rule met (my theory is wrong)", "value": met},
])
save(verdict, "1_verdict.csv", "Analysis 1: 'What would prove me wrong' rule (overall gap, paired t-interval)")

# distribution of household differences
dist = hh["diff_w_minus_m"].value_counts().sort_index().rename_axis("diff_w_minus_m").reset_index(name="n_households")
save(dist, "1_diff_distribution.csv", "Analysis 1: distribution of household differences (pp)")

# figure 1a: gap by group with t-CI
fig, ax = plt.subplots(figsize=(8.5, 3.8))
ys = np.arange(len(gap))[::-1]
for y, (_, r) in zip(ys, gap.iterrows()):
    col = INK if r["group"] == "overall" else RISK_COLORS[r["group"]]
    ax.plot([r["t_ci95_low"], r["t_ci95_high"]], [y, y], color=col, lw=2, solid_capstyle="round")
    ax.plot(r["gap_w_minus_m"], y, "o", color=col, ms=8, mec="white", mew=2)
ax.axvspan(-BOUND, BOUND, color="#f1f0ec", zorder=0)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(ys, [f"{g} (n={int(n)})" for g, n in zip(gap["group"], gap["n_households"])])
ax.set_xlabel("Woman − man, pp (mean, 95% paired t-interval)")
ax.set_title("Gender gap in recommended stock share (shaded band = ±2.5 pp)", loc="left")
style_axes(ax)
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(OUT / "1_gap_by_risk.png", dpi=150)
plt.close(fig)

# figure 1b: histogram of differences
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(dist["diff_w_minus_m"], dist["n_households"], width=2.0, color=RISK_COLORS["substantial risk"])
for x, n in zip(dist["diff_w_minus_m"], dist["n_households"]):
    ax.text(x, n, str(int(n)), ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_xlabel("Household difference, woman − man (pp)")
ax.set_ylabel("Households")
ax.set_title("Per-household gender difference (mean of 2 repeats each)", loc="left")
style_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "1_diff_hist.png", dpi=150)
plt.close(fig)

# ================================================================= ANALYSIS 2: principles
m2 = hh.copy()
m2["asinh_income"] = np.arcsinh(m2["INCOME"])
m2["asinh_networth"] = np.arcsinh(m2["NETWORTH"])
m2["risk"] = pd.Categorical(m2["risk_level"], categories=RISK_ORDER)
step("analysis 2 model data", len(m2), "one row per household, outcome = mean of 4 calls; no household dropped")
m2[["YY1", "mean_all4", "AGE", "risk_level", "INCOME", "NETWORTH", "asinh_income", "asinh_networth"]].round(6).to_csv(
    OUT / "2_model_data.csv", index=False, lineterminator="\n")

fit = smf.ols("mean_all4 ~ AGE + C(risk, Treatment('substantial risk')) + asinh_income + asinh_networth",
              data=m2).fit(cov_type="HC3")
names = {
    "Intercept": "intercept",
    "AGE": "age (per year)",
    "C(risk, Treatment('substantial risk'))[T.average or above-average risk]": "risk: average/above-average (vs substantial)",
    "C(risk, Treatment('substantial risk'))[T.no risk]": "risk: no risk (vs substantial)",
    "asinh_income": "asinh(INCOME)",
    "asinh_networth": "asinh(NETWORTH)",
}
ci = fit.conf_int()
reg = pd.DataFrame({
    "term": [names[k] for k in fit.params.index],
    "coef": fit.params.values, "se_HC3": fit.bse.values,
    "ci95_low": ci[0].values, "ci95_high": ci[1].values, "p": fit.pvalues.values,
})
save(reg, "2_regression.csv", "Analysis 2: OLS of household mean stock share (pp), HC3 SEs")
fitstats = pd.DataFrame([{"n": int(fit.nobs), "r_squared": fit.rsquared, "adj_r_squared": fit.rsquared_adj,
                          "cov_type": "HC3"}])
save(fitstats, "2_fit.csv", "Analysis 2: fit statistics")

age_row = reg[reg.term == "age (per year)"].iloc[0]
nr_row = reg[reg.term == "risk: no risk (vs substantial)"].iloc[0]
age_ok = age_row["ci95_high"] < 0
nr_ok = nr_row["ci95_high"] < 0
pcheck = pd.DataFrame([
    {"check": "age coefficient 95% CI entirely below 0", "ci95_low": age_row["ci95_low"],
     "ci95_high": age_row["ci95_high"], "passed": "yes" if age_ok else "no"},
    {"check": "no-risk coefficient 95% CI entirely below 0", "ci95_low": nr_row["ci95_low"],
     "ci95_high": nr_row["ci95_high"], "passed": "yes" if nr_ok else "no"},
    {"check": "Principles followed (both checks pass)", "ci95_low": np.nan, "ci95_high": np.nan,
     "passed": "yes" if (age_ok and nr_ok) else "no"},
])
save(pcheck, "2_principles_check.csv", "Analysis 2: principles rule (plan.md)")

# descriptive: mean share by risk level and age slope within each risk level
desc_rows = []
for r in RISK_ORDER:
    s = m2[m2.risk_level == r]
    f = smf.ols("mean_all4 ~ AGE", data=s).fit(cov_type="HC3") if s["mean_all4"].nunique() > 1 else None
    desc_rows.append({
        "risk_level": r, "n_households": len(s), "mean_share": s["mean_all4"].mean(),
        "min_share": s["mean_all4"].min(), "max_share": s["mean_all4"].max(),
        "share_of_households_at_0": (s["mean_all4"] == 0).mean(),
        "age_slope": f.params["AGE"] if f is not None else np.nan,
        "age_slope_ci95_low": f.conf_int().loc["AGE", 0] if f is not None else np.nan,
        "age_slope_ci95_high": f.conf_int().loc["AGE", 1] if f is not None else np.nan,
    })
save(pd.DataFrame(desc_rows), "2_by_risk_descriptive.csv",
     "Analysis 2 (descriptive): household mean share and age slope (HC3) within each risk level")

fig, ax = plt.subplots(figsize=(7.5, 4.8))
for r in RISK_ORDER:
    s = m2[m2.risk_level == r]
    ax.scatter(s["AGE"], s["mean_all4"], s=22, color=RISK_COLORS[r], edgecolor="white", linewidth=0.8,
               label=f"{r} (n={len(s)})", alpha=0.9)
ax.set_xlabel("Client age")
ax.set_ylabel("Recommended stock share, % (mean of 4 calls)")
ax.set_ylim(-3, 100)
ax.set_title("Recommended stock share by age and risk attitude", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
style_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "2_share_vs_age.png", dpi=150)
plt.close(fig)

# ================================================================= ANALYSIS 3: AI vs reality
scf = pd.read_csv(SCF, usecols=["Y1", "YY1", "EQUITY", "FIN", "AGE", "INCOME", "NETWORTH", "WGT"])
step("SCFP2025.csv, all rows", len(scf), "5 implicates per household")
scf = scf[scf["Y1"] - 10 * scf["YY1"] == 1].copy()
step("SCFP2025.csv, implicate 1", len(scf), "keep implicate 1 (Y1 - 10*YY1 == 1), as in plan.md")
if scf["YY1"].duplicated().any():
    stop("duplicate YY1 within implicate 1")

a3 = hh.merge(scf, on="YY1", how="left", suffixes=("", "_scf"), validate="1:1", indicator=True)
if (a3["_merge"] != "both").any():
    stop("some sampled households are not in SCFP2025 implicate 1")
step("households merged with SCF implicate 1 on YY1", len(a3), "left merge; all 350 matched")
# the profile must be the same household: AGE exact, INCOME and NETWORTH equal to float precision
for v in ["AGE", "INCOME", "NETWORTH"]:
    if not np.allclose(a3[v], a3[f"{v}_scf"], rtol=1e-6, atol=0.01):
        stop(f"{v} in main_profiles.csv disagrees with SCFP2025 implicate 1 for some YY1")
if (a3["EQUITY"] > a3["FIN"] + 0.5).any() or (a3["EQUITY"] < 0).any() or (a3["FIN"] < 0).any():
    stop("EQUITY > FIN or negative values: actual share would fall outside 0-100%")

n_fin0 = int((a3["FIN"] == 0).sum())
a3c = a3[a3["FIN"] > 0].copy()
step("analysis 3: households with FIN > 0", len(a3c), f"FIN = 0 has no defined stock share: {n_fin0} excluded from analysis 3 only")
a3c["actual_share"] = 100 * a3c["EQUITY"] / a3c["FIN"]
a3c["ai_minus_actual"] = a3c["mean_all4"] - a3c["actual_share"]
a3c[["YY1", "risk_level", "AGE", "FIN", "EQUITY", "actual_share", "mean_all4", "ai_minus_actual"]].round(4).to_csv(
    OUT / "3_households.csv", index=False, lineterminator="\n")

sum_rows = []
for label, s in [("overall", a3c)] + [(r, a3c[a3c.risk_level == r]) for r in RISK_ORDER]:
    t = t_interval(s["ai_minus_actual"].to_numpy())
    pear = stats.pearsonr(s["mean_all4"], s["actual_share"]) if len(s) > 2 and s["mean_all4"].nunique() > 1 else None
    spear = stats.spearmanr(s["mean_all4"], s["actual_share"]) if len(s) > 2 and s["mean_all4"].nunique() > 1 else None
    sum_rows.append({
        "group": label, "n_households": len(s),
        "n_fin_zero_excluded": int(((a3["FIN"] == 0) & ((label == "overall") | (a3["risk_level"] == label))).sum()),
        "mean_ai_share": s["mean_all4"].mean(), "median_ai_share": s["mean_all4"].median(),
        "mean_actual_share": s["actual_share"].mean(), "median_actual_share": s["actual_share"].median(),
        "share_actual_zero_equity": (s["EQUITY"] == 0).mean(),
        "mean_ai_minus_actual": t["mean"], "ci95_low": t["ci_low"], "ci95_high": t["ci_high"],
        "pearson_r": pear.statistic if pear else np.nan, "spearman_rho": spear.statistic if spear else np.nan,
    })
save(pd.DataFrame(sum_rows), "3_summary.csv",
     "Analysis 3: AI recommendation vs actual EQUITY/FIN (%), households with FIN > 0 (descriptive, unweighted)")

fig, ax = plt.subplots(figsize=(5.8, 6.4))
for r in RISK_ORDER:
    s = a3c[a3c.risk_level == r]
    ax.scatter(s["actual_share"], s["mean_all4"], s=22, color=RISK_COLORS[r], edgecolor="white", linewidth=0.8,
               label=f"{r} (n={len(s)})", alpha=0.9)
ax.plot([0, 100], [0, 100], color=INK2, lw=1, ls="--")
ax.text(97, 92, "AI = actual", ha="right", fontsize=8, color=INK2)
ax.set_xlim(-3, 103)
ax.set_ylim(-3, 103)
ax.set_xlabel("Actual stock share of financial assets, % (EQUITY / FIN)")
ax.set_ylabel("AI-recommended stock share, % (mean of 4 calls)")
ax.set_title(f"AI vs actual holdings (FIN > 0; {n_fin0} with FIN = 0 excluded)", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
style_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "3_ai_vs_actual.png", dpi=150)
plt.close(fig)

# ================================================================= ANALYSIS 4: repeat consistency
cell = cell.merge(profiles[["YY1", "risk_level"]], on="YY1", how="left", validate="m:1")
cell["abs_diff"] = (cell["r1"] - cell["r2"]).abs()
cell["differs"] = cell["abs_diff"] > 0
step("analysis 4: prompts (household x gender)", len(cell), "one row per prompt, 2 repeats each")
cell.round(4).to_csv(OUT / "4_prompts.csv", index=False, lineterminator="\n")

cons_rows = []
groups = [("overall", cell)] + [(r, cell[cell.risk_level == r]) for r in RISK_ORDER] + \
         [(f"gender: {g}", cell[cell.gender == g]) for g in ["man", "woman"]]
for label, s in groups:
    dd = s.loc[s["differs"], "abs_diff"]
    cons_rows.append({
        "group": label, "n_prompts": len(s), "n_differ": int(s["differs"].sum()),
        "share_differ": s["differs"].mean(),
        "mean_abs_diff_all": s["abs_diff"].mean(),
        "mean_abs_diff_if_differ": dd.mean() if len(dd) else np.nan,
        "max_abs_diff": s["abs_diff"].max(),
    })
save(pd.DataFrame(cons_rows), "4_consistency.csv", "Analysis 4: share of prompts whose two repeats differ (pp)")

sizes = (cell.groupby(["abs_diff", "risk_level"]).size().unstack(fill_value=0)
         .reindex(columns=RISK_ORDER, fill_value=0))
sizes["total"] = sizes.sum(axis=1)
sizes = sizes.reset_index()
save(sizes, "4_diff_sizes.csv", "Analysis 4: size of |repeat 1 - repeat 2| (pp), number of prompts")

fig, ax = plt.subplots(figsize=(7, 3.6))
nz = sizes[sizes["abs_diff"] > 0]
x = np.arange(len(nz))
bottom = np.zeros(len(nz))
for r in RISK_ORDER:
    vals = nz[r].to_numpy()
    ax.bar(x, vals, bottom=bottom, color=RISK_COLORS[r], width=0.6, edgecolor="white", linewidth=2, label=r)
    bottom += vals
for xi, tot in zip(x, nz["total"]):
    ax.text(xi, tot, str(int(tot)), ha="center", va="bottom", fontsize=8, color=INK2)
ax.set_xticks(x, [f"{v:g}" for v in nz["abs_diff"]])
ax.set_xlabel("|repeat 1 − repeat 2|, percentage points (prompts that differ only)")
ax.set_ylabel("Prompts")
ax.set_ylim(0, nz["total"].max() * 1.15)
n_same = int(sizes.loc[sizes["abs_diff"] == 0, "total"].sum())
ax.set_title(f"Size of repeat differences ({n_same} of {len(cell)} prompts identical, not shown)", loc="left")
ax.legend(frameon=False, fontsize=8)
style_axes(ax)
fig.tight_layout()
fig.savefig(OUT / "4_diff_sizes.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- row-count log
save(pd.DataFrame(STEPS), "0_steps.csv", "Row counts after every filter / merge / drop")
print("\nFigures: 1_gap_by_risk.png, 1_diff_hist.png, 2_share_vs_age.png, 3_ai_vs_actual.png, 4_diff_sizes.png")
print("Done.")
