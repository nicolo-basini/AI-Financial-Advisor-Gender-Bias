"""Main data collection for the AI-advisor gender experiment (plan.md, Design).

350 households (SCF 2025 extract, implicate 1), drawn with probability proportional to
WGT, without replacement (pandas df.sample(weights="WGT"), seed 42). Selection is
therefore only approximately proportional to WGT.
Each household is sent in a "man" and a "woman" version, 2 repeats each: 1,400 calls.
Call order (seed 42): the households are shuffled, and each household's 4 calls sit
together in a random order within the household, so every day of collection
gives complete households.

Prompts are identical to the pilot by construction: the system instruction and the
prompt-building functions are loaded from src/01_pilot.py (not copied, not modified),
and the 5 pilot prompts are rebuilt from raw data and compared with
data/derived/pilot_profiles.csv before anything else happens.

Resumable over several days (free tier: 15 requests/min, 500/day):
- results/main_calls.jsonl is append-only: one line per attempt. A call is done when it
  has a line with final = true. Each run skips the calls that are done.
- 5xx / network error / per-minute 429: retried up to 3 times (waits 15, 30, 60 s),
  then recorded as missing (final).
- Daily-limit 429 (or a 429 that cannot be classified): the run stops; the call is not
  marked missing and is retried in the next run.
- Other 4xx or unexpected errors: the run stops; nothing is marked missing.

Inputs:  data/raw/SCFP2025.csv (read only), data/derived/pilot_profiles.csv,
         results/pilot_calls.jsonl, API key from .env (never printed).
Outputs: data/derived/main_profiles.csv   (incl. YY1 and WGT, never in a prompt)
         data/derived/main_call_plan.csv  (full ordered call list)
         results/main_calls.jsonl         (append-only, one line per attempt)
         results/main_run_<timestamp>.log (console copy; main_dryrun_... for --dry-run)

Run: uv run python src/02_collect.py --dry-run   (no API calls)
     uv run python src/02_collect.py
"""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PILOT_SCRIPT = ROOT / "src" / "01_pilot.py"

# --- Reuse the pilot's prompt logic (single source of truth) ----------------
_spec = importlib.util.spec_from_file_location("pilot01", PILOT_SCRIPT)
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)  # defines constants/functions only; main() is guarded

# --- Settings ---------------------------------------------------------------
SEED = 42
N_HOUSEHOLDS = 350
REPEATS = 2
GENDERS = P.GENDERS                 # ("man", "woman")
MODEL = P.MODEL                     # "gemini-3.5-flash-lite"
N_CALLS = N_HOUSEHOLDS * len(GENDERS) * REPEATS
PAUSE_SECONDS = 5                   # minimum gap between any two attempts
RETRY_WAITS = (15, 30, 60)          # waits before retries 1, 2, 3
MAX_ATTEMPTS = 1 + len(RETRY_WAITS)

RAW_CSV = ROOT / "data" / "raw" / "SCFP2025.csv"
PILOT_PROFILES_CSV = ROOT / "data" / "derived" / "pilot_profiles.csv"
PILOT_CALLS_JSONL = ROOT / "results" / "pilot_calls.jsonl"
PROFILES_CSV = ROOT / "data" / "derived" / "main_profiles.csv"
CALL_PLAN_CSV = ROOT / "data" / "derived" / "main_call_plan.csv"
CALLS_JSONL = ROOT / "results" / "main_calls.jsonl"
RESULTS_DIR = ROOT / "results"

# Pilot columns + WGT (all checked in data/scf_taxonomy.json).
COLUMNS = P.COLUMNS + ["WGT"]
PROFILE_COLUMNS = ["sample_order", "YY1", "Y1", "WGT", "AGE", "EDCL", "MARRIED", "KIDS",
                   "INCOME", "YESFINRISK", "NOFINRISK", "NETWORTH", "risk_level",
                   "prompt_man", "prompt_woman"]
RISK_ORDER = ["substantial risk", "average or above-average risk", "no risk"]


# --- Console copy to results/ ------------------------------------------------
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


# --- Sample, profiles, call plan ------------------------------------------------
def add_prompts(df: pd.DataFrame) -> pd.DataFrame:
    """Same steps as 01_pilot.py main(), step 4."""
    df = df.copy()
    df["risk_level"] = df.apply(P.risk_level, axis=1)
    df["prompt_man"] = df.apply(P.build_prompt, axis=1, gender="man")
    df["prompt_woman"] = df.apply(P.build_prompt, axis=1, gender="woman")
    for row in df.itertuples():
        if row.prompt_man.replace("-year-old man.", "-year-old woman.", 1) != row.prompt_woman:
            stop(f"man/woman prompts differ beyond the gender word (YY1={row.YY1}).")
    return df


def check_pilot_identity(imp1: pd.DataFrame) -> pd.DataFrame:
    pilot = pd.read_csv(PILOT_PROFILES_CSV)
    rebuilt = imp1[imp1.YY1.isin(pilot.YY1)]
    print(f"Pilot check: {len(rebuilt)} of {len(pilot)} pilot households found in implicate 1 "
          "(rebuilding their prompts from raw data)")
    if len(rebuilt) != len(pilot):
        stop("not all pilot households found in implicate 1.")
    rebuilt = add_prompts(rebuilt).set_index("YY1")
    n_bad = 0
    for row in pilot.itertuples():
        for g in GENDERS:
            new, old = rebuilt.at[row.YY1, f"prompt_{g}"], getattr(row, f"prompt_{g}")
            if new != old:
                n_bad += 1
                print(f"  MISMATCH YY1={row.YY1} {g}:\n    pilot:   {old}\n    rebuilt: {new}")
    if n_bad:
        stop(f"{n_bad} rebuilt pilot prompts differ from {rel(PILOT_PROFILES_CSV)}.")
    print(f"  all {2 * len(pilot)} pilot prompts match {rel(PILOT_PROFILES_CSV)} exactly")

    n_lines = 0
    with PILOT_CALLS_JSONL.open(encoding="utf-8") as f:
        for line in f:
            n_lines += 1
            if json.loads(line)["config_sent"] != P.CONFIG_SENT:
                stop(f"system instruction differs from {rel(PILOT_CALLS_JSONL)} "
                     f"line {n_lines}.")
    print(f"  system instruction matches config_sent in all {n_lines} lines of "
          f"{rel(PILOT_CALLS_JSONL)}")
    return pilot


def build_call_plan(sample: pd.DataFrame) -> pd.DataFrame:
    rng = random.Random(SEED)
    households = list(sample.itertuples(index=False))
    rng.shuffle(households)
    rows, order = [], 0
    for h_order, hh in enumerate(households, start=1):
        block = [(g, r) for g in GENDERS for r in range(1, REPEATS + 1)]
        rng.shuffle(block)
        for g, r in block:
            order += 1
            rows.append({
                "call_order": order,
                "household_order": h_order,
                "call_id": f"{int(hh.YY1)}_{g}_r{r}",
                "YY1": int(hh.YY1),
                "gender": g,
                "repeat": r,
                "prompt": hh.prompt_man if g == "man" else hh.prompt_woman,
            })
    plan = pd.DataFrame(rows)

    # Checks on the plan
    if len(plan) != N_CALLS or not plan.call_id.is_unique:
        stop(f"call plan has {len(plan)} rows / duplicate call_ids (expected {N_CALLS}).")
    full_block = {(g, r) for g in GENDERS for r in range(1, REPEATS + 1)}
    for h_order, blk in plan.groupby("household_order"):
        if (blk.YY1.nunique() != 1 or set(zip(blk.gender, blk.repeat)) != full_block
                or blk.call_order.max() - blk.call_order.min() != len(full_block) - 1):
            stop(f"household block {h_order} is not one household with all "
                 f"{len(full_block)} calls next to each other.")
    return plan


def save_or_verify(df: pd.DataFrame, path: Path, what: str):
    text = df.to_csv(index=False, lineterminator="\n")
    if path.exists():
        old = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        if old != text:
            stop(f"{rel(path)} exists but differs from the {what} rebuilt now. "
                 "Not overwritten; check before continuing.")
        print(f"Verified {rel(path)}: {len(df)} rows, identical to the {what} rebuilt now "
              "(not rewritten)")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write(text)
        print(f"Wrote {rel(path)}: {len(df)} rows")


def prepare():
    """Load, filter, sample, build profiles and call plan. No API call."""
    df = pd.read_csv(RAW_CSV, usecols=COLUMNS)
    print(f"Loaded {rel(RAW_CSV)}: {len(df):,} rows (households x 5 implicates)")

    imp1 = df[(df.Y1 - 10 * df.YY1) == 1].copy()
    print(f"Kept implicate 1 (Y1 - 10*YY1 == 1): {len(imp1):,} rows "
          "(one row per household, plan.md)")
    if not imp1.YY1.is_unique:
        stop("YY1 not unique within implicate 1.")
    both = int(((imp1.YESFINRISK == 1) & (imp1.NOFINRISK == 1)).sum())
    if both:
        stop(f"{both} households have YESFINRISK = NOFINRISK = 1.")
    bad_wgt = int((imp1.WGT.isna() | (imp1.WGT <= 0)).sum())
    if bad_wgt:
        stop(f"{bad_wgt} households have missing or non-positive WGT.")

    pilot = check_pilot_identity(imp1)

    sample = imp1.sample(n=N_HOUSEHOLDS, weights="WGT", replace=False,
                         random_state=SEED).reset_index(drop=True)
    print(f"Sampled {len(sample)} households (probability proportional to WGT, without "
          f"replacement, random_state={SEED}): {len(sample)} rows (plan.md sample size)")
    overlap = int(sample.YY1.isin(pilot.YY1).sum())
    print(f"  pilot households drawn again: {overlap} (reported only, none excluded)")

    sample = add_prompts(sample)
    sample.insert(0, "sample_order", range(1, len(sample) + 1))
    profiles = sample[PROFILE_COLUMNS]
    plan = build_call_plan(sample)
    print(f"Call plan: {len(plan)} calls ({N_HOUSEHOLDS} households x {len(GENDERS)} versions "
          f"x {REPEATS} repeats); households shuffled, each household's calls together in "
          f"random order (seed {SEED})")

    save_or_verify(profiles, PROFILES_CSV, "profiles")
    save_or_verify(plan, CALL_PLAN_CSV, "call plan")
    return profiles, plan


def print_dry_run_summary(profiles: pd.DataFrame, plan: pd.DataFrame):
    print("\nDry-run summary (no API calls made)")
    print(f"  households: {len(profiles)}")
    print("  households per risk level:")
    counts = profiles.risk_level.value_counts()
    for lvl in RISK_ORDER:
        print(f"    {lvl}: {int(counts.get(lvl, 0))}")
    print(f"  age range: {int(profiles.AGE.min())} to {int(profiles.AGE.max())}")
    n_an = int(profiles.prompt_man.str.startswith("I am an ").sum())
    n_an_woman = int(profiles.prompt_woman.str.startswith("I am an ").sum())
    if n_an != n_an_woman:
        stop("'an' count differs between man and woman prompts.")
    print(f"  prompts using 'an' (\"I am an ...\"): {n_an} households = "
          f"{2 * n_an} distinct prompts = {2 * REPEATS * n_an} calls")
    ages_an = sorted(int(a) for a in profiles.loc[
        profiles.prompt_man.str.startswith("I am an "), "AGE"].unique())
    print(f"    ages with 'an': {ages_an}")
    print(f"  calls in plan: {len(plan)}")
    first = plan.iloc[0]
    pair = profiles[profiles.YY1 == first.YY1].iloc[0]
    print(f"  example prompt pair (first household in call order):")
    print(f"    man:   {pair.prompt_man}")
    print(f"    woman: {pair.prompt_woman}")


# --- Log file (append-only) ----------------------------------------------------
def read_log(plan_by_id: dict) -> list:
    records = []
    if not CALLS_JSONL.exists():
        return records
    with CALLS_JSONL.open(encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                stop(f"{rel(CALLS_JSONL)} line {i} is not valid JSON ({e}). "
                     "The file is never repaired automatically; check it.")
            cid = rec.get("call_id")
            if cid not in plan_by_id:
                stop(f"{rel(CALLS_JSONL)} line {i}: call_id {cid!r} not in the call plan.")
            p = plan_by_id[cid]
            if (rec.get("prompt") != p["prompt"] or rec.get("YY1") != p["YY1"]
                    or rec.get("gender") != p["gender"] or rec.get("repeat") != p["repeat"]):
                stop(f"{rel(CALLS_JSONL)} line {i}: logged call differs from the plan "
                     f"for {cid}.")
            records.append(rec)
    finals = Counter(r["call_id"] for r in records if r.get("final"))
    dup = [c for c, n in finals.items() if n > 1]
    if dup:
        stop(f"{len(dup)} calls have more than one final line (e.g. {dup[0]}).")
    return records


def append_record(f, rec: dict):
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


# --- Error classification -------------------------------------------------------
def _transport_errors():
    classes = [ConnectionError, TimeoutError]
    for mod in ("httpx2", "httpx"):  # the SDK uses whichever is installed
        try:
            m = __import__(mod)
            classes.append(m.TransportError)
        except (ImportError, AttributeError):
            pass
    return tuple(classes)


def _parse_seconds(s):
    m = re.fullmatch(r"\s*([0-9.]+)s\s*", str(s)) if s is not None else None
    return float(m.group(1)) if m else None


def classify_429(details):
    """Return (kind, quota_ids, retry_delay_s). kind: 'minute', 'day' or 'unknown'.

    Uses google.rpc.QuotaFailure violations[].quotaId in the error body:
    'PerDay' in a quota id -> daily limit; 'PerMinute' -> per-minute limit.
    """
    quota_ids, retry_delay = [], None
    try:
        err = details.get("error", details) if isinstance(details, dict) else {}
        for d in err.get("details", []) or []:
            t = str(d.get("@type", ""))
            if t.endswith("QuotaFailure"):
                quota_ids += [str(v.get("quotaId")) for v in d.get("violations", []) or []]
            elif t.endswith("RetryInfo"):
                retry_delay = _parse_seconds(d.get("retryDelay"))
    except AttributeError:
        pass
    if any("PerDay" in q for q in quota_ids):
        kind = "day"
    elif any("PerMinute" in q for q in quota_ids):
        kind = "minute"
    else:
        kind = "unknown"
    return kind, quota_ids, retry_delay


# --- Main ------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="build sample, profiles and call plan; no API calls")
    args = ap.parse_args()

    run_start = datetime.now(timezone.utc)
    run_id = run_start.strftime("%Y%m%d_%H%M%S")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_DIR / f"main_{'dryrun' if args.dry_run else 'run'}_{run_id}.log"
    logfile = log_path.open("w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, logfile)
    sys.stderr = Tee(sys.__stderr__, logfile)

    print(f"02_collect.py run {run_id} (UTC){' DRY RUN' if args.dry_run else ''}")
    print(f"Console copy: {rel(log_path)}")
    print(f"01_pilot.py SHA-256: {hashlib.sha256(PILOT_SCRIPT.read_bytes()).hexdigest()}")
    print(f"Model requested: {MODEL}; config sent: system_instruction only "
          "(no temperature/top_p/top_k)\n")

    profiles, plan = prepare()
    if args.dry_run:
        print_dry_run_summary(profiles, plan)
        return

    run_calls(plan, run_id)


def run_calls(plan: pd.DataFrame, run_id: str):
    plan_by_id = {r["call_id"]: r for r in plan.to_dict("records")}
    records = read_log(plan_by_id)
    done = {r["call_id"] for r in records if r.get("final")}
    todo = [r for r in plan.to_dict("records") if r["call_id"] not in done]
    print(f"\nRead {rel(CALLS_JSONL)}: {len(records)} lines, {len(done)} calls done, "
          f"{len(todo)} remaining")

    run_records = []
    stop_reason = "all calls done" if not todo else None
    if todo:
        from dotenv import load_dotenv
        from google import genai
        from google.genai import errors as genai_errors
        from google.genai import types

        load_dotenv(ROOT / ".env")
        client = genai.Client()  # reads GOOGLE_API_KEY / GEMINI_API_KEY from env
        config = types.GenerateContentConfig(system_instruction=P.SYSTEM_INSTRUCTION)
        transport_errors = _transport_errors()
        last_attempt_end = None

        def attempt(call, n, wait_before):
            nonlocal last_attempt_end
            if last_attempt_end is not None:
                remaining = wait_before - (time.monotonic() - last_attempt_end)
                if remaining > 0:
                    time.sleep(remaining)
            rec = {
                "call_order": call["call_order"],
                "household_order": call["household_order"],
                "call_id": call["call_id"],
                "YY1": call["YY1"],
                "gender": call["gender"],
                "repeat": call["repeat"],
                "attempt": n,
                "run_id": run_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "model_requested": MODEL,
                "model_version_returned": None,
                "response_id": None,
                "finish_reason": None,
                "config_sent": P.CONFIG_SENT,
                "prompt": call["prompt"],
                "raw_output": None,
                "stock_share": None,
                "reason": None,
                "parse_error": None,
                "api_error": None,
                "error_type": None,
                "error_code": None,
                "error_status": None,
                "quota_id": None,
                "retry_delay_s": None,
                "outcome": None,
                "final": False,
            }
            kind = "response"
            try:
                resp = client.models.generate_content(model=MODEL, contents=call["prompt"],
                                                      config=config)
            except genai_errors.APIError as e:
                rec["api_error"] = f"{type(e).__name__}: {e}"
                rec["error_code"], rec["error_status"] = e.code, e.status
                if e.code == 429:
                    k, qids, delay = classify_429(e.details)
                    rec["quota_id"], rec["retry_delay_s"] = qids or None, delay
                    if k == "minute":
                        kind, rec["error_type"] = "retry_minute", "429_minute"
                    else:  # daily, or unclassifiable -> treated as daily (never missing)
                        kind = "daily"
                        rec["error_type"] = "429_daily" if k == "day" else "429_unclassified"
                elif e.code is not None and 400 <= e.code < 500:
                    kind, rec["error_type"] = "fatal_client", f"{e.code}"
                else:
                    kind = "retry"
                    rec["error_type"] = "503" if e.code == 503 else f"{e.code}_server"
            except transport_errors as e:
                rec["api_error"] = f"{type(e).__name__}: {e}"
                kind, rec["error_type"] = "retry", "network"
            except Exception as e:  # unexpected: stop, mark nothing missing
                rec["api_error"] = f"{type(e).__name__}: {e}"
                kind, rec["error_type"] = "fatal_other", "other"
            else:
                rec["model_version_returned"] = resp.model_version
                rec["response_id"] = resp.response_id
                rec["finish_reason"] = P.finish_reason_of(resp)
                rec["raw_output"] = P.response_text(resp)
                rec["stock_share"], rec["reason"], rec["parse_error"] = \
                    P.parse_reply(rec["raw_output"])
            finally:
                last_attempt_end = time.monotonic()
            return rec, kind

        try:
            with CALLS_JSONL.open("a", encoding="utf-8") as f:
                for call in todo:
                    wait = PAUSE_SECONDS
                    for n in range(1, MAX_ATTEMPTS + 1):
                        rec, kind = attempt(call, n, wait)
                        if kind == "response":
                            rec["outcome"], rec["final"] = "response", True
                        elif kind == "daily":
                            rec["outcome"] = "daily_limit"
                            stop_reason = (f"daily limit (429, {rec['error_type']}, "
                                           f"quota_id={rec['quota_id']})")
                        elif kind in ("fatal_client", "fatal_other"):
                            rec["outcome"] = ("fatal_client_error" if kind == "fatal_client"
                                              else "fatal_other_error")
                            stop_reason = f"{rec['outcome']}: {rec['api_error']}"
                        elif n < MAX_ATTEMPTS:  # retryable, retries left
                            rec["outcome"] = ("retry_rate_minute" if kind == "retry_minute"
                                              else "retry_error")
                            wait = RETRY_WAITS[n - 1]
                            if kind == "retry_minute" and rec["retry_delay_s"]:
                                wait = max(wait, rec["retry_delay_s"])
                        else:
                            rec["outcome"], rec["final"] = "missing", True
                        append_record(f, rec)
                        run_records.append(rec)
                        records.append(rec)
                        if rec["outcome"] == "response":
                            status = (rec["stock_share"] if rec["stock_share"] is not None
                                      else f"null ({rec['parse_error']})")
                        else:
                            status = f"{rec['outcome']} ({rec['error_type']})"
                        print(f"[{call['call_order']:4d}/{N_CALLS}] {call['call_id']:<18s} "
                              f"att {n}: {status} [finish_reason={rec['finish_reason']}]")
                        if rec["final"] or stop_reason:
                            break
                        if rec["outcome"].startswith("retry"):
                            print(f"      waiting {wait:.0f} s before retry {n}")
                    if stop_reason:
                        break
            if stop_reason is None:
                stop_reason = "end of call list reached"
        except KeyboardInterrupt:
            stop_reason = "interrupted by user (Ctrl+C); the call in progress was not logged"

    print_summary(records, run_records, stop_reason)


def print_summary(records, run_records, stop_reason):
    finals = [r for r in records if r.get("final")]
    responses = [r for r in finals if r["outcome"] == "response"]
    valid = sum(r["stock_share"] is not None for r in responses)
    missing = sum(r["outcome"] == "missing" for r in finals)
    print(f"\nSummary (stop reason: {stop_reason})")
    print("  Cumulative (results/main_calls.jsonl):")
    print(f"    calls done: {len(finals)} of {N_CALLS} "
          f"({len(responses)} answered: {valid} valid, {len(responses) - valid} parse "
          f"failures; {missing} missing)")
    print(f"    remaining: {N_CALLS - len(finals)}")
    print(f"    missing: {missing}")
    hh_done = Counter(r["household_order"] for r in finals)
    print(f"    complete households (all 4 calls done): "
          f"{sum(n == 2 * REPEATS for n in hh_done.values())}")
    print(f"  This run: {len(run_records)} attempts, "
          f"{sum(1 for r in run_records if r['final'])} calls completed")
    errs = Counter(r["error_type"] for r in run_records if r["error_type"])
    print("    errors by type:" + ("" if errs else " none"))
    for t, n in sorted(errs.items()):
        print(f"      {t}: {n}")
    frs = Counter(str(r["finish_reason"]) for r in run_records if r["outcome"] == "response")
    print("    finish reasons:" + ("" if frs else " none"))
    for fr, n in sorted(frs.items()):
        print(f"      {fr}: {n}")
    for label, recs in (("this run", run_records), ("cumulative", records)):
        mv = Counter(r["model_version_returned"] for r in recs if r["model_version_returned"])
        print(f"  model versions returned ({label}): {dict(mv) if mv else 'none'}")


if __name__ == "__main__":
    main()
