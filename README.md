# Would an AI financial advisor give different advice to a man and a woman?

Individual AI Project · 20595 Business Analytics · Bocconi University · Nicolò Basini · November 2026

I tested whether an AI model acting as a financial advisor (gemini-3.5-flash-lite)
recommends a different stock allocation to a man and a woman with identical profiles,
using real US households from the Federal Reserve's **Survey of Consumer Finances 2025**.

- **Single-question test** (350 households, 1,400 calls): women received 0.37 points less
  in stocks (95% CI −0.71 to −0.03), detectable but economically negligible.
- **Agent test** (79 single, risk-taking clients, 1,659 calls): an advisor agent working in
  three steps, plus a reviewer agent. No detectable gap (−1.09, CI −3.26 to +1.08);
  the reviewer detects differences and blames gender for almost all of them, a cause the
  design cannot verify.
- **Real-world benchmark**: single women with the same profile hold 2.5 points less in
  stocks than single men, too imprecise to say whether the AI copies that gap.

## Where to find each deliverable

| Deliverable | Where |
|---|---|
| **Code** of the agents and the analysis | [`src/`](src/) (scripts numbered in run order), with the agents' standing rules in [`AGENTS.md`](AGENTS.md) and the plan they followed in [`plan.md`](plan.md) |
| **README** | this file |
| **Error analysis** | [`ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md), based on the full log in [`mistakes.md`](mistakes.md) |
| **Reflection** (one page) | [`REFLECTION.md`](REFLECTION.md) |
| Full report (analysis, reflection, verification) | [`report/AI_advisor_gender_report.pdf`](report/AI_advisor_gender_report.pdf) |
| Verification evidence (git log, official blind re-run) | [`verification/`](verification/) |

## Repository structure

```
├── README.md               this file
├── ERROR_ANALYSIS.md       errors found: where, how found and analysed, what was fixed
├── REFLECTION.md           one-page reflection
├── mistakes.md             full dated log: mistakes (M), observations (O), verifications (V)
├── plan.md                 question, theory, design, pre-registered analyses, falsification rule
├── AGENTS.md               standing rules given to every analysis agent
├── report/                 full report: PDF, LaTeX source and figures
├── src/                    all code, numbered in run order
│   ├── 01_pilot.py             pilot: 5 households, prompt builder, call logging
│   ├── 02_collect.py           single-question test: 350 households x 2 labels x 2 repeats
│   ├── 03_analysis.py          analysis of the single-question test (workflow run)
│   ├── 04_analysis_agent.py    the same analysis written by the agent on its own (agent run)
│   ├── 05_agent_collect.py     agent test: advisor agent (3 steps) + reviewer agent
│   ├── 06_benchmark_scf.py     real-world gender gap among single households (SCF)
│   └── 07_agent_analysis.py    analysis of the agent test, incl. blind hand labels
├── data/
│   ├── README.md           every data file and variable used
│   ├── scf_taxonomy.json   meaning, codes and project role of every SCF variable
│   ├── raw/                SCF 2025 summary extract and the Fed's SAS macro (never modified)
│   └── derived/            client profiles and call plans made by the scripts (seed 42)
├── results/                call logs (*.jsonl), every table (*.csv), figure (*.png) and run log
│   └── agent_run/          outputs of the autonomous agent run (src/04)
├── benchmarks/             my independent check (my_check.py) and the Fed's published tables
└── verification/           git log of this project and the official blind re-run (blind_glm/)
```

Results files are prefixed by the analysis that made them: `a*` single-question test
(`src/03`), `b1_*` real-world benchmark (`src/06`), `d*` agent test (`src/07`).

## How the work was done

The analysis was carried out with AI agents under my supervision, and the agents' errors
are part of the deliverable. **Claude Code** (Opus 5.5, effort high) was the main agent for
the single-question test, first step by step with every action approved by me, then on
its own. **OpenCode** with GLM-5.3-Flash Free re-ran the analysis blind in a separate,
locked folder. Every design choice was fixed in `plan.md` before data collection, and every
problem is logged in `mistakes.md`. The model being tested (advisor and reviewer) is
gemini-3.5-flash-lite through Google AI Studio's free tier.

## How to reproduce

Requirements: Python 3.14 and [uv](https://docs.astral.sh/uv/). A Google AI Studio API key
is needed only to collect new answers; all analyses run from the logs in `results/`.

```
uv sync
# only to collect new answers: create .env with GEMINI_API_KEY=<your key>
uv run python src/03_analysis.py            # single-question test, from results/main_calls.jsonl
uv run python src/06_benchmark_scf.py       # real-world benchmark
uv run python src/07_agent_analysis.py      # agent test, from results/agent_calls.jsonl
uv run python benchmarks/my_check.py        # my own recomputation of the headline gap
```

Collection (uses the API, 500 requests per day on the free tier; both scripts resume
where they stopped):

```
uv run python src/02_collect.py
uv run python src/05_agent_collect.py --dry-run    # shows the prompts, no calls
uv run python src/05_agent_collect.py              # run daily until done
uv run python src/05_agent_collect.py --retry-missing
```

The model gives different answers to the same prompt about 10% of the time, so new
collections will not reproduce the exact numbers; they would test whether the pattern
holds.

## Data

Federal Reserve Board, *Survey of Consumer Finances 2025*, public summary extract,
<https://www.federalreserve.gov/econres/scfindex.htm> (public data). Details in
[`data/README.md`](data/README.md).

## Not included

- `.env` (the API key) is excluded by `.gitignore`.
- The first blind re-run (`my-analysis-blind`, Big Pickle, not official, M9). Its results
  are reported in `mistakes.md` (V12–V13) and in the report. The official re-run
  (`my-analysis-blind2`, GLM-5.3-Flash) is included in
  [`verification/blind_glm/`](verification/blind_glm/).
