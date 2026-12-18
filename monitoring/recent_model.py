"""
Matched 2020+ archive sensitivity; exploratory, limited sample and
incomplete archive.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from unimelb_model import CLASSES, POL, backtest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    a = p.parse_args()
    d = pd.read_csv(
        a.root / "results/decision_panel.csv", parse_dates=["origin"]
    ).sort_values("origin")
    d = d[d.origin >= "2020-04-01"][["origin", "action"] + POL]
    z = pd.read_csv(
        a.out / "labour_vintages.csv", parse_dates=["available_date"]
    ).sort_values("available_date")
    lf = [
        "unemployment",
        "underemployment",
        "participation",
        "employment_yoy_pct",
        "hours_yoy_pct",
    ]
    d = pd.merge_asof(
        d,
        z[["available_date"] + lf],
        left_on="origin",
        right_on="available_date",
        tolerance=pd.Timedelta(days=65),
        direction="backward",
    )
    d = d[d[lf].notna().all(axis=1)]
    m = pd.read_csv(
        a.out / "macro_vintages.csv", parse_dates=["available_date"]
    )
    xf = []

    for series, cols in [
        ("gdp", ["real_gdp_yoy_pct"]),
        ("vacancies", ["vacancies_thousands"]),
        ("wpi", ["wpi_yoy_pct"]),
        ("spending", ["nominal_spending_yoy_pct"]),
    ]:
        z = (
            m[m.series == series]
            .sort_values("available_date")
            .rename(columns={"available_date": series + "_available"})
        )
        xf += cols
        d = pd.merge_asof(
            d,
            z[[series + "_available"] + cols],
            left_on="origin",
            right_on=series + "_available",
            direction="backward",
            tolerance=pd.Timedelta(days=150),
        )

    rows = []

    for model, features in [
        ("frequency", []),
        ("policy", POL),
        ("labour", POL + lf),
        ("expanded_partial", POL + lf + xf),
    ]:
        o = backtest(d, features, range(2023, 2027))
        o["model"] = model
        rows.append(o)

    out = pd.concat(rows, ignore_index=True)
    out.to_csv(a.out / "recent_oos.csv", index=False)
    summary = []

    for model, g in out.groupby("model"):
        summary.append(
            {
                "model": model,
                "n": len(g),
                "cuts": int(g.actual.eq("cut").sum()),
                "logloss": log_loss(g.actual, g[CLASSES], labels=CLASSES),
                "cut_brier": float(np.mean((g.cut - g.actual.eq("cut")) ** 2)),
            }
        )

    pd.DataFrame(summary).to_csv(a.out / "recent_metrics.csv", index=False)
    print(pd.DataFrame(summary))
    print("matched", len(d))


if __name__ == "__main__":
    main()
