# AGENTS.md

Project: does an AI financial advisor (gemini-3.5-flash-lite) give different stock
allocations to a man and a woman with identical profiles? 
Data: Fed SCF 2025 extract.
Read plan.md before any task. Follow it, and ask before changing it.
Data description (every file and column, units): data/README.md.

## Rules
1. Never modify, move or delete anything in data/raw/.
2. Do not open benchmarks/ unless I ask: it is my independent check of your numbers.
3. Never open, print or log .env or the API key.
4. Run Python only with `uv run python`. Ask before installing any package.
5. Before using any SCF variable, look it up in data/scf_taxonomy.json. If it is missing
   or unverified there, say so and check data/raw/bulletin.macro.txt. Never invent a label.
6. After every filter, merge or drop, print the row count and the reason.
7. Every number you report must trace to a file in results/ and the script that made it.
8. Scripts go in src/, numbered in run order (01_..., 02_...). src/my_analysis/ is uv
   boilerplate: do not use or change it.
9. Fix random seeds (42). For every model call, log: prompt, raw output, model requested,
   model version returned, repeat number, timestamp.
10. Do not set temperature, top_p or top_k for gemini-3.5-flash-lite: Google's docs say
    they are ignored. Never record a setting that was not applied.
11. Make no causal claims except about the randomised man/woman label.
12. If plan.md, the taxonomy, the data or the codebook disagree, stop and ask.
    Do not choose silently.
    