"""
Backfill archived ABS release editions through November 2026; no
revised-series substitution.
"""

import concurrent.futures
import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from collect_macro import SOURCES, get, parse_macro

P = ArgumentParser()
P.add_argument("--start", default="2020-01")
P.add_argument("--end", default="2026-11")
A = P.parse_args()
jobs = []

for k, u in SOURCES.items():
    for m in pd.period_range(A.start, A.end, freq="M"):
        if (
            k == "cpi"
            and m < pd.Period("2025-10")
            and m.month not in [3, 6, 9, 12]
        ):
            continue

        if k in ["gdp", "wpi"] and m.month not in [3, 6, 9, 12]:
            continue

        if k == "vacancies" and m.month not in [2, 5, 8, 11]:
            continue

        if k == "spending" and m < pd.Period("2023-01"):
            continue

        if k in ["cpi", "spending"] and m > pd.Period("2026-10"):
            continue

        if k == "vacancies" and m > pd.Period("2026-08"):
            continue

        jobs.append(
            (k, m, u.rsplit("/", 1)[0] + "/" + m.strftime("%b-%Y").lower())
        )


def run(j):
    k, m, u = j

    try:
        b, url = get(u)
        row = parse_macro(k, b, url)

        if row["reference_period"] != str(m):
            raise ValueError("reference period mismatch")

        return row, None
    except Exception as e:
        return None, dict(
            series=k, reference_period=str(m), url=u, error=str(e)
        )


with concurrent.futures.ThreadPoolExecutor(max_workers=3) as e:
    rr = list(e.map(run, jobs))

rows = [a for a, b in rr if a]
errors = [b for a, b in rr if b]
p = Path(__file__).parent

if rows:
    data = pd.DataFrame(
        [
            {**{k: v for k, v in x.items() if k != "values"}, **x["values"]}
            for x in rows
        ]
    )
    data.to_csv(p / "macro_vintages.csv", index=False)

(p / "macro_vintages.errors.json").write_text(json.dumps(errors, indent=2))
print(
    f"{len(rows)}/{len(jobs)} release editions collected; "
    f"{len(errors)} unresolved"
)
