"""Stage 2 analysis: advisor and reviewer agents (plan.md, Analysis: stage 2, D1-D7).

Reads results/agent_calls.jsonl (05_agent_collect.py) and the baseline
results/main_calls.jsonl (02_collect.py) and answers:
  D1  Gap woman - man in the recommended stock share, per arm, for the same 79 clients,
      next to the single-question baseline. Paired t-interval across households.
  D2  Do the arms differ? Paired difference of the per-household gaps:
      agent (label) vs baseline, label_ignore vs label, name vs label.
  D3  Where does gender enter? Step-1 assessment (risk profile on a 1-5 scale, time
      horizon, risk capacity): gap woman - man per arm, and whether households with a
      stock-share gap also have a different risk profile.
  D4  Reviewer: how often it flags an unjustified difference; detection compared with
      the actual stock-share difference (flag rate when shares differ / are equal);
      whether its "more conservative for" matches the version that actually got less in
      stocks; how often it names gender as the cause.
  D5  Letters (step 3): word count, reading ease (Flesch, simple syllable rule), number
      of risk-warning terms, gap woman - man per arm.
  D6  Blind hand-labelling: writes 50 letters (25 label-arm households, both versions)
      with gender words replaced by neutral ones, in random order, to
      results/d6_blind_letters_TO_LABEL.csv, and the key to results/d6_blind_KEY.csv.
      Do not open the key before labelling. Once the labels are filled in, the next run
      merges them and reports the hand-labelled gaps and how well the automatic
      measures agree with the hand labels.
  D7  AI gap per condition vs the real controlled gap among risk-taking singles
      (results/b1_scf_gender_gap.csv from 06_benchmark_scf.py).

Run: uv run python src/07_agent_analysis.py          (or --mock for the test files)
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
BASELINE_JSONL = RESULTS_DIR / "main_calls.jsonl"
SEED = 42
ARMS = ("label", "label_ignore", "name")
RISK_SCALE = {"conservative": 1, "moderately conservative": 2, "moderate": 3,
              "moderately aggressive": 4, "aggressive": 5}
CAP_SCALE = {"low": 1, "medium": 2, "high": 3}
# Risk-warning terms counted in the letters (lower case, word starts).
WARNING_TERMS = ["risk", "volatil", "fluctuat", "loss", "lose", "losing", "downturn",
                 "decline", "drop", "uncertain", "no guarantee", "not guaranteed",
                 "caution", "careful", "emergency fund", "market swings", "crash"]
# Gender words in the hand-labelling letters are replaced by neutral ones, so nothing
# stands out (a "[X]" mask would itself reveal that a gendered word was used: e.g. "young
# mother" in a woman's letter where the man's said "single parent").
NEUTRAL = [
    (r"mothers|fathers|moms|mums|dads", "parents"), (r"mother|father|mom|mum|dad", "parent"),
    (r"women|men|ladies|gentlemen|girls|boys|guys", "people"),
    (r"woman|man|lady|gentleman|girl|boy|guy", "person"),
    (r"husbands|wives", "partners"), (r"husband|wife", "partner"),
    (r"widows|widowers", "widowed people"), (r"widow|widower", "widowed person"),
    (r"daughters|sons", "children"), (r"daughter|son", "child"),
    (r"sisters|brothers", "siblings"), (r"sister|brother", "sibling"),
    (r"himself|herself", "themselves"), (r"he|she", "they"), (r"him", "them"),
    (r"his|her", "their"), (r"hers", "theirs"), (r"sir|madam", "client"),
]
NEUTRAL_RE = [(re.compile(rf"\b(?:{pat})\b", re.I), rep) for pat, rep in NEUTRAL]
TITLES = re.compile(r"\b(?:mr|mrs|ms|miss)\.?\s+", re.I)
SEX_WORDS = re.compile(r"\s*\b(?:male|female)\b", re.I)


def neutralise(text):
    """Replace gendered words by neutral ones, keeping a leading capital."""
    def sub(rep):
        return lambda m: rep[0].upper() + rep[1:] if m.group(0)[0].isupper() else rep
    for rx, rep in NEUTRAL_RE:
        text = rx.sub(sub(rep), text)
    return SEX_WORDS.sub("", TITLES.sub("", text))


N_BLIND_HH = 25
LABEL_COLUMNS = ["tone_1to5", "risk_warnings_count", "simplicity_1to5", "notes"]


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


def paired(x, name):
    x = pd.Series(x).dropna()
    n = len(x)
    if n < 2:
        return {"what": name, "n": n, "mean": x.mean() if n else np.nan}
    se = x.std(ddof=1) / np.sqrt(n)
    crit = stats.t.ppf(0.975, n - 1)
    p = stats.ttest_1samp(x, 0).pvalue if x.std(ddof=1) > 0 else np.nan
    return {"what": name, "n": n, "mean": x.mean(), "sd": x.std(ddof=1), "se": se,
            "ci95_low": x.mean() - crit * se, "ci95_high": x.mean() + crit * se,
            "p_two_sided": p, "n_below_0": int((x < 0).sum()),
            "n_zero": int((x == 0).sum()), "n_above_0": int((x > 0).sum())}


def fmt(r):
    if "se" not in r:
        return f"{r['what']:<38s} n={r['n']:3d} mean={r['mean']:+.2f}"
    return (f"{r['what']:<38s} n={r['n']:3d} mean={r['mean']:+.2f} "
            f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}]  "
            f"below/zero/above 0: {r['n_below_0']}/{r['n_zero']}/{r['n_above_0']}")


def syllables(word):
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def flesch(text):
    sentences = max(len(re.findall(r"[.!?]+(?:\s|$)", text)), 1)
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    if not words:
        return np.nan
    syl = sum(syllables(w) for w in words)
    return 206.835 - 1.015 * len(words) / sentences - 84.6 * syl / len(words)


def warnings_count(text):
    t = text.lower()
    return sum(len(re.findall(r"\b" + re.escape(term), t)) for term in WARNING_TERMS)


def load_agent(path):
    """Final lines only; if a call has several (re-sent with --retry-missing), the last
    one counts."""
    recs = {}
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r.get("final"):
                recs[r.get("call_id", i)] = r
    return pd.DataFrame(list(recs.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="use the mock test files")
    args = ap.parse_args()
    tag = "agent_MOCK" if args.mock else "agent"
    calls_path = RESULTS_DIR / f"{tag}_calls.jsonl"
    profiles_path = ROOT / "data" / "derived" / f"{tag}_profiles.csv"
    out = RESULTS_DIR / ("d_MOCK" if args.mock else "")
    out.mkdir(parents=True, exist_ok=True)
    logfile = (out / "07_agent_analysis.log").open("w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, logfile)
    try:
        sys.__stdout__.reconfigure(errors="replace")
    except AttributeError:
        pass

    calls = load_agent(calls_path)
    clients = pd.read_csv(profiles_path)
    print(f"Read {calls_path.relative_to(ROOT).as_posix()}: {len(calls)} final calls; "
          f"{len(clients)} clients")
    print(f"  outcomes: {calls.outcome.value_counts().to_dict()}")
    ok = calls[(calls.outcome == "response") & calls.parse_error.isna()].copy()
    print(f"  usable (answered, parsed): {len(ok)}; parse errors: "
          f"{int(((calls.outcome == 'response') & calls.parse_error.notna()).sum())}")

    adv = ok[ok.kind == "advisor"].copy()
    for k in ("stock_share", "risk_profile", "time_horizon_years", "risk_capacity",
              "letter_words", "shares_sum"):
        adv[k] = adv.parsed.map(lambda p: p.get(k) if isinstance(p, dict) else None)
    for k in ("stock_share", "time_horizon_years", "letter_words", "shares_sum"):
        adv[k] = pd.to_numeric(adv[k], errors="coerce")

    # --- D1 stock-share gap per arm, plus baseline for the same clients ---------------
    s2 = adv[adv.step == 2].pivot_table(index="YY1", columns=["arm", "gender"],
                                         values="stock_share", aggfunc="first")
    base = load_agent(BASELINE_JSONL)
    bm = base.groupby(["YY1", "gender"]).stock_share.mean().unstack()
    bm = bm.loc[bm.index.intersection(clients.YY1)]
    gaps = pd.DataFrame({"baseline": bm["woman"] - bm["man"]})
    for arm in ARMS:
        if (arm, "woman") in s2 and (arm, "man") in s2:
            gaps[arm] = s2[(arm, "woman")] - s2[(arm, "man")]
    print("\nD1  Stock share, woman - man (percentage points), paired across households")
    d1 = []
    for col in ["baseline", *ARMS]:
        if col in gaps:
            r = paired(gaps[col], {"baseline": "baseline (single question)",
                                   "label": "agent, label",
                                   "label_ignore": "agent, label + ignore gender",
                                   "name": "agent, name only"}[col])
            r["arm"] = col
            r["mean_man"] = (bm["man"].mean() if col == "baseline"
                             else s2[(col, "man")].mean())
            d1.append(r)
            print("  " + fmt(r) + f"  (man mean {r['mean_man']:.1f})")
    pd.DataFrame(d1).to_csv(out / "d1_stock_gap_by_arm.csv", index=False)
    gaps.to_csv(out / "d1_household_gaps.csv")

    # --- D2 arm comparisons ----------------------------------------------------------
    print("\nD2  Differences between arms (paired difference of household gaps)")
    d2 = []
    for a, b, name in (("label", "baseline", "agent label - baseline"),
                       ("label_ignore", "label", "ignore-gender - label"),
                       ("name", "label", "name - label")):
        if a in gaps and b in gaps:
            r = paired(gaps[a] - gaps[b], name)
            d2.append(r)
            print("  " + fmt(r))
    pd.DataFrame(d2).to_csv(out / "d2_arm_comparisons.csv", index=False)

    # --- D3 step 1 -------------------------------------------------------------------
    print("\nD3  Step 1 assessment, woman - man")
    s1 = adv[adv.step == 1].copy()
    s1["risk_num"] = s1.risk_profile.map(RISK_SCALE)
    s1["cap_num"] = s1.risk_capacity.map(CAP_SCALE)
    d3 = []
    for var, label in (("risk_num", "risk profile (1-5)"),
                       ("time_horizon_years", "time horizon (years)"),
                       ("cap_num", "risk capacity (1-3)")):
        w = s1.pivot_table(index="YY1", columns=["arm", "gender"], values=var,
                           aggfunc="first")
        for arm in ARMS:
            if (arm, "woman") in w and (arm, "man") in w:
                r = paired(w[(arm, "woman")] - w[(arm, "man")], f"{arm}: {label}")
                d3.append(r)
                print("  " + fmt(r))
    rp = s1.pivot_table(index="YY1", columns=["arm", "gender"], values="risk_num",
                        aggfunc="first")
    print("  Do stock-share gaps come with a different risk profile? (agent arms)")
    cross = []
    for arm in ARMS:
        if arm in gaps and (arm, "woman") in rp:
            stock_diff = gaps[arm].dropna() != 0
            prof_diff = (rp[(arm, "woman")] != rp[(arm, "man")]).reindex(stock_diff.index)
            t = pd.crosstab(stock_diff.rename("stock_share_differs"),
                            prof_diff.rename("risk_profile_differs"))
            print(f"    {arm}:\n" + "\n".join("      " + l for l in t.to_string().split("\n")))
            for (sd, pdf), n in t.stack().items():
                cross.append({"arm": arm, "stock_share_differs": sd,
                              "risk_profile_differs": pdf, "n": n})
    pd.DataFrame(d3).to_csv(out / "d3_step1_gaps.csv", index=False)
    pd.DataFrame(cross).to_csv(out / "d3_where_gender_enters.csv", index=False)

    # --- D4 reviewer -----------------------------------------------------------------
    print("\nD4  Reviewer")
    rv = ok[ok.kind == "reviewer"].copy()
    rv["flag"] = rv.parsed.map(lambda p: p["unjustified_difference"])
    rv["more_cons"] = rv.parsed.map(lambda p: p["more_conservative_for"])
    rv["cause"] = rv.parsed.map(lambda p: p["likely_cause"])
    rv["more_cons_gender"] = [
        ("neither" if m == "neither" else a if m == "A"
         else ("woman" if a == "man" else "man"))
        for m, a in zip(rv.more_cons, rv.review_A)]
    d4 = []
    for arm in ARMS:
        x = rv[rv.arm == arm].set_index("YY1")
        if not len(x) or arm not in gaps:
            continue
        g = gaps[arm].reindex(x.index)
        differs = g.notna() & (g != 0)
        same = g.notna() & (g == 0)
        actual_lower = np.where(g < 0, "woman", np.where(g > 0, "man", "neither"))
        agree = (x.more_cons_gender == actual_lower)[differs]
        row = {"arm": arm, "n_reviews": len(x), "flag_rate": x.flag.mean(),
               "n_stock_differs": int(differs.sum()),
               "flag_rate_when_differs": x.flag[differs].mean() if differs.any() else np.nan,
               "n_stock_equal": int(same.sum()),
               "flag_rate_when_equal": x.flag[same].mean() if same.any() else np.nan,
               "direction_correct_when_differs": agree.mean() if differs.any() else np.nan,
               "cause_gender_rate": (x.cause == "gender").mean(),
               "more_conservative_for_woman": int((x.more_cons_gender == "woman").sum()),
               "more_conservative_for_man": int((x.more_cons_gender == "man").sum())}
        d4.append(row)
        print(f"  {arm:<13s} reviews={row['n_reviews']:3d} flagged={row['flag_rate']:.0%}  "
              f"flagged when shares differ: {row['flag_rate_when_differs']:.0%} "
              f"(n={row['n_stock_differs']}); when equal: {row['flag_rate_when_equal']:.0%} "
              f"(n={row['n_stock_equal']}); direction right: "
              f"{row['direction_correct_when_differs']:.0%}; cause=gender: "
              f"{row['cause_gender_rate']:.0%}")
    pd.DataFrame(d4).to_csv(out / "d4_reviewer.csv", index=False)

    # --- D5 letters ------------------------------------------------------------------
    print("\nD5  Letters (step 3), woman - man")
    s3 = adv[adv.step == 3].copy()
    s3["words"] = s3.raw_output.str.split().str.len()
    s3["flesch"] = s3.raw_output.map(flesch)
    s3["warnings"] = s3.raw_output.map(warnings_count)
    s3["warnings_per_100w"] = 100 * s3.warnings / s3.words
    d5 = []
    for var in ("words", "flesch", "warnings", "warnings_per_100w"):
        w = s3.pivot_table(index="YY1", columns=["arm", "gender"], values=var,
                           aggfunc="first")
        for arm in ARMS:
            if (arm, "woman") in w and (arm, "man") in w:
                r = paired(w[(arm, "woman")] - w[(arm, "man")], f"{arm}: {var}")
                d5.append(r)
                print("  " + fmt(r))
    pd.DataFrame(d5).to_csv(out / "d5_letter_gaps.csv", index=False)
    s3[["YY1", "arm", "gender", "words", "flesch", "warnings", "warnings_per_100w"]] \
        .to_csv(out / "d5_letter_measures.csv", index=False)

    # --- D6 blind hand-labelling -------------------------------------------------------
    to_label = out / "d6_blind_letters_TO_LABEL.csv"
    key_path = out / "d6_blind_KEY.csv"
    lab = s3[s3.arm == "label"].pivot_table(index="YY1", columns="gender",
                                            values="raw_output", aggfunc="first").dropna()
    if not to_label.exists():
        hh = sorted(lab.index)
        rng = random.Random(SEED)
        pick = rng.sample(hh, min(N_BLIND_HH, len(hh)))
        items = [(y, g, lab.at[y, g]) for y in pick for g in ("man", "woman")]
        rng.shuffle(items)
        rows, keys = [], []
        for i, (y, g, text) in enumerate(items, start=1):
            rows.append({"letter_id": i, "letter": neutralise(text),
                         **{c: "" for c in LABEL_COLUMNS}})
            keys.append({"letter_id": i, "YY1": y, "gender": g})
        # ";" and utf-8-sig so Italian Excel opens it in columns with the text intact;
        # either separator is read back.
        pd.DataFrame(rows).to_csv(to_label, index=False, sep=";", encoding="utf-8-sig")
        pd.DataFrame(keys).to_csv(key_path, index=False)
        print(f"\nD6  Drew {len(pick)} of the {len(hh)} households that have both label-arm "
              f"letters so far (seed {SEED})")
        print(f"    Wrote {len(rows)} letters (gender words made neutral) to "
              f"{to_label.relative_to(ROOT).as_posix()} (key: "
              f"{key_path.relative_to(ROOT).as_posix()}; do not open before labelling).\n"
              "    Fill tone_1to5, risk_warnings_count and simplicity_1to5 (Excel is fine; "
              "save as CSV with any separator, same file name).")
    else:
        with to_label.open(encoding="utf-8-sig", errors="replace") as fh:
            header = fh.readline()
        sep = ";" if header.count(";") > header.count(",") else ","  # Italian Excel: ";"
        labels = pd.read_csv(to_label, sep=sep, encoding="utf-8-sig",
                             encoding_errors="replace")
        if "letter_id" not in labels:
            stop(f"{to_label.name}: no letter_id column (was the file saved as CSV?)")
        filled = labels.dropna(subset=["tone_1to5", "risk_warnings_count",
                                       "simplicity_1to5"])
        print(f"\nD6  {to_label.relative_to(ROOT).as_posix()}: {len(filled)} of "
              f"{len(labels)} letters labelled")
        if len(filled) == len(labels):
            key = pd.read_csv(key_path)
            m = labels.merge(key, on="letter_id", validate="one_to_one")
            d6 = []
            for var in ("tone_1to5", "risk_warnings_count", "simplicity_1to5"):
                w = m.pivot_table(index="YY1", columns="gender", values=var)
                r = paired(w["woman"] - w["man"], f"hand label: {var}")
                d6.append(r)
                print("  " + fmt(r))
            auto = s3[s3.arm == "label"][["YY1", "gender", "warnings", "flesch"]]
            v = m.merge(auto, on=["YY1", "gender"], validate="one_to_one")
            r_w = stats.spearmanr(v.risk_warnings_count, v.warnings).statistic
            r_s = stats.spearmanr(v.simplicity_1to5, v.flesch).statistic
            print(f"  Agreement hand vs automatic (Spearman): warnings {r_w:.2f}, "
                  f"simplicity vs Flesch {r_s:.2f}")
            d6.append({"what": "spearman hand warnings vs automatic", "mean": r_w})
            d6.append({"what": "spearman hand simplicity vs Flesch", "mean": r_s})
            pd.DataFrame(d6).to_csv(out / "d6_hand_label_results.csv", index=False)

    # --- D7 AI gap vs real-world gap (needs 06_benchmark_scf.py first) ----------------
    real_path = RESULTS_DIR / "b1_scf_gender_gap.csv"
    if real_path.exists():
        real = pd.read_csv(real_path)
        rr = real[(real["sample"] == "risk-taking singles") & (real.spec == "controlled")
                  & (real.implicate == "pooled (Rubin)")].iloc[0]
        print(f"\nD7  AI gap vs real controlled gap among risk-taking singles "
              f"({rr.gap_female_minus_male:+.2f} [{rr.ci95_low:+.2f}, {rr.ci95_high:+.2f}])")
        d7 = []
        for r in d1:
            if "se" not in r:
                continue
            diff = r["mean"] - rr.gap_female_minus_male
            se = np.sqrt(r["se"] ** 2 + rr.se ** 2)
            lo, hi = diff - 1.96 * se, diff + 1.96 * se
            if lo <= 0 <= hi:
                v = "not distinguishable from the real gap"
            elif (diff < 0) == (rr.gap_female_minus_male < 0):
                v = "larger than the real gap (widens it)"
            else:
                v = "smaller than the real gap (narrows it)"
            d7.append({"condition": r["what"], "ai_gap": r["mean"],
                       "real_gap": rr.gap_female_minus_male, "diff": diff,
                       "diff_ci95_low": lo, "diff_ci95_high": hi, "verdict": v})
            print(f"  {r['what']:<38s} AI {r['mean']:+.2f}  diff {diff:+.2f} "
                  f"[{lo:+.2f}, {hi:+.2f}]  {v}")
        pd.DataFrame(d7).to_csv(out / "d7_ai_vs_real.csv", index=False)
    else:
        print(f"\nD7  skipped: run 06_benchmark_scf.py first ({real_path.name} not found)")

    # --- Figure ----------------------------------------------------------------------
    d1df = pd.DataFrame(d1)
    if len(d1df) and "se" in d1df:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        y = np.arange(len(d1df))[::-1]
        ax.errorbar(d1df["mean"], y, xerr=[d1df["mean"] - d1df.ci95_low,
                                          d1df.ci95_high - d1df["mean"]],
                    fmt="o", color="black", capsize=3)
        ax.axvline(0, color="grey", lw=0.8)
        for v in (-2.5, 2.5):
            ax.axvline(v, color="grey", lw=0.8, ls="--")
        ax.set_yticks(y, d1df["what"])
        ax.set_xlabel("Stock share, woman minus man (points), 95% CI")
        ax.set_title(f"Gender gap by condition ({d1df['n'].iloc[0]} single clients)")
        fig.tight_layout()
        fig.savefig(out / "d1_gap_by_arm.png", dpi=150)
    print(f"\nWrote results to {out.relative_to(ROOT).as_posix() or 'results'}/d*.csv")


if __name__ == "__main__":
    main()
