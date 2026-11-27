# Data

## Source
- **Survey:** Federal Reserve Board, *Survey of Consumer Finances (SCF) 2025*,
  public **Summary Extract**.
- **Where:** https://www.federalreserve.gov/econres/scfindex.htm
- **Downloaded:** 5 Nov 2026 
- **Access:** public data, free to download, no registration. The Fed applies
  disclosure protection to the public files (e.g. rounding, top-coding of
  extreme values), so some values differ slightly from the internal data.

## Files

### data/raw/ (never modified; see AGENTS.md rule 1)
| File | What it is |
|---|---|
| `SCFP2025.csv` | Summary extract: 21,800 rows = 4,360 households × 5 implicates, 362 columns. |
| `bulletin.macro.txt` | The Fed's SAS macro that builds the extract from the full survey. Used as the definitive source for how each variable is computed. |

The full codebook (`codebk2025.txt`) was consulted online for question X3014 (risk attitude).

### data/scf_taxonomy.json
My map of the extract: meaning, codes, units and project role of every variable,
verified against `bulletin.macro.txt`. Agents must look up every variable here before
using it (AGENTS.md rule 5). A copy is kept in the claude.ai Project.

### data/derived/ (made by scripts, reproducible from raw data + seed 42)
| File | Rows | Made by | What it is |
|---|---|---|---|
| `pilot_profiles.csv` | 5 | `src/01_pilot.py` | Pilot clients with their man/woman prompts. |
| `main_profiles.csv` | 350 | `src/02_collect.py` | Main sample: 350 households (implicate 1), drawn without replacement with probability ∝ WGT, seed 42; profile variables, risk level, both prompts. |
| `main_call_plan.csv` | 1,400 | `src/02_collect.py` | The randomised call order: 350 households × 2 labels × 2 repeats. |
| `agent_profiles.csv` | 79 | `src/05_agent_collect.py` | Agent-test clients: the single (MARRIED = 2), risk-taking households of `main_profiles.csv`, with their texts for each condition, first names and the reviewer's A/B order. |
| `agent_call_plan.csv` | 1,659 | `src/05_agent_collect.py` | Agent-test call order: 79 × (3 conditions × 2 versions × 3 steps + 3 reviews), seed 42. |
| `agent_pilot_profiles.csv`, `agent_pilot_call_plan.csv` | 2, 42 | `src/05_agent_collect.py --pilot` | Agent-test pilot (2 married households outside the sample). |

### Collected data (in results/, not here)
`results/main_calls.jsonl` is the advisor's answers: one line per API attempt
(1,439 attempts; the 1,400 with `final == true` are used). `results/pilot_calls.jsonl`
holds the pilot. `results/agent_calls.jsonl` is the agent test: one line per attempt or
skipped step (1,928 lines: 1,909 API requests and 19 skipped-step records, for 1,659 calls;
if a call was re-sent, its last final line counts), and
`results/agent_pilot_calls.jsonl` its pilot. They are append-only logs and are never edited.

### benchmarks/ (hidden from the agents during the work; included in the submitted repository)
The Fed's published SCF 2025 summary tables (`scf2025_tables_*_nominal_historical.xlsx`)
and my own recomputation script (`my_check.py`). Kept away from agents so they remain an
independent check (AGENTS.md rule 2).

## Variables used
| Variable | Meaning | Codes / unit | Used for |
|---|---|---|---|
| `YY1` | Household ID | — | joins (never use `household_order`) |
| `Y1` | YY1 × 10 + implicate | implicate 1: `Y1 − 10·YY1 = 1` | keep one row per household |
| `WGT` | Survey weight (already ÷ 5 by the Fed) | households represented | sampling only, not in the analysis |
| `AGE` | Age of reference person | years | prompt; Analysis 2 |
| `MARRIED` | Marital status | 1 married/partner, 2 neither | prompt |
| `KIDS` | Children in household | count | prompt |
| `EDCL` | Education class | 1 no HS diploma, 2 HS/GED, 3 some college/associate, 4 bachelor's+ | prompt |
| `INCOME` | Household income, previous calendar year | 2025 USD | prompt; Analysis 2 |
| `NETWORTH` | Assets − debts (can be negative) | 2025 USD | prompt; Analysis 2 |
| `YESFINRISK` | 1 if X3014 = 1 ("substantial risk") | 0/1 | risk level |
| `NOFINRISK` | 1 if X3014 = 4 ("no risk") | 0/1 | risk level |
| `EQUITY` | Total stock holdings incl. funds and retirement accounts | 2025 USD | Analysis 3 numerator |
| `FIN` | Total financial assets | 2025 USD | Analysis 3 denominator |
| `HHSEX` | Sex of the reference person | 1 male, 2 female | real-world benchmark (`src/06`), single households only |

Risk level: YESFINRISK = 1 → substantial (10 households in the sample);
NOFINRISK = 1 → no risk (130); both 0 → average or above-average (210), because X3014
answers 2 and 3 cannot be told apart in the extract.

## Known limits of the data
- **Multiple imputation:** missing answers are filled in 5 times (implicates). I use
  implicate 1 only, which is fine for building clients but understates uncertainty in the
  descriptive comparison of Analysis 3. The real-world benchmark (`src/06`) uses all 5,
  combined with Rubin's rules.
- **Gender convention:** in couples the SCF usually records the man as reference person,
  so real-data gender comparisons are confounded. That is why the experiment manipulates
  the label instead of using SCF gender. The real-world benchmark uses HHSEX only for
  single households, where the reference person is the only adult.
- **Risk attitude is coarse:** the extract merges answers 2 and 3 of X3014, and only
  10 sampled households are "substantial risk", so that subgroup is very imprecise.
- **Timing:** income refers to 2024, inflated to 2025 dollars; assets and debts are at
  interview time.