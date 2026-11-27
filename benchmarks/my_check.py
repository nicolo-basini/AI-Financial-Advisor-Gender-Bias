import json
import pandas as pd
from scipy import stats
from pathlib import Path

path = Path('results/main_calls.jsonl')

with path.open(encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

calls_all = pd.DataFrame(rows)

# For analysis, keep only completed final attempts
calls = calls_all[calls_all["final"] == True].copy()

print(calls_all.shape)
print(calls.shape)
print(calls.columns.tolist())

# Sanity checks
print("Missing stock_share:", calls["stock_share"].isna().sum())
print("Duplicated call_id:", calls["call_id"].duplicated().sum())

group_sizes = calls.groupby(["YY1", "gender"]).size()
print("Household-gender groups with exactly 2 answers:",
      (group_sizes == 2).all())
print("Groups:", len(group_sizes)) 

# Mean stock share by household and gender
means = (
    calls.groupby(["YY1", "gender"])["stock_share"]
    .mean()
    .unstack()
)

# Woman minus man
d = means["woman"] - means["man"]
print("Number of d values:", len(d))
print("NaN in d:", d.isna().sum()) 

# Mean difference and 95% CI
test = stats.ttest_1samp(d, 0)
ci = test.confidence_interval()

print("Mean difference:", d.mean())
print("95% CI:", ci.low, ci.high)