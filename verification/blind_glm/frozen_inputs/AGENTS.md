# AGENTS.md

Project: does an AI financial advisor (gemini-3.5-flash-lite) give different stock
allocations to a man and a woman with identical profiles? Data: Fed SCF 2025 extract.
The advisor's answers are already collected in results/main_calls.jsonl.
Read plan.md before any task. Follow it, and ask before changing it.
Data description (every file and column, units): data/README.md.

## Rules
1. Work only inside this folder. Do not read, list or search anything outside it.
2. Never modify, move or delete anything in data/raw/ or results/main_calls.jsonl.
3. Make no API or model calls: all data is already collected.
4. Run Python only with `uv run python`. Ask before installing any package.
5. Before using any SCF variable, look it up in data/scf_taxonomy.json. If it is missing
   or unverified there, say so and check data/raw/bulletin.macro.txt. Never invent a label.
6. After every filter, merge or drop, print the row count and the reason.
7. Every number you report must trace to a file in results/ and the script that made it.
8. Scripts go in src/, numbered in run order (01_..., 02_...). src/my_analysis/ is uv
   boilerplate: do not use or change it.
9. Fix random seeds (42).
10. Make no causal claims except about the randomised man/woman label.
11. plan.md mentions src/03_analysis.py: that file is not available here. plan.md is the
    full specification.
12. If plan.md, the taxonomy, the data or the codebook disagree, stop and ask.
    Do not choose silently.