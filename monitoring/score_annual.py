"""
Score pre-registered 2027 forecasts once year is complete (no changes to
baseline).
"""

import datetime as dt
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from monitor import RBA, append, get, rates

HERE = Path(__file__).parent


def main():
    now = dt.datetime.now(ZoneInfo("Australia/Sydney"))

    if now.year < 2028:
        print("2027 target not yet mature")
        return

    d = rates(get(RBA)[0])
    y = d[d.effective_date.dt.year == 2027]

    if y.empty:
        raise ValueError("No 2027 policy history; incomplete source")

    cuts = y[y.action == "cut"]
    count = len(cuts)
    first = cuts.effective_date.min().month if count else None
    end = float(y.rate.iloc[-1])
    net = round(100 * (float(y.iloc[0].rate - y.iloc[0].change) - end))
    baseline = json.loads((HERE / "annual_baseline.json").read_text())
    p = baseline["probability_two_to_four"]
    out = {
        "year": 2027,
        "actual_cut_count": count,
        "actual_first_cut_month": first,
        "actual_end_rate": end,
        "actual_net_easing_bp": net,
        "event_brier": (p - int(2 <= count <= 4)) ** 2,
        "bank_scores": [],
    }

    for r in pd.read_csv(HERE / "bank_forecasts.csv").itertuples():
        s = {"institution": r.institution, "publication": r.source_publication}

        for k, actual in [
            ("cuts_count", count),
            ("net_easing_bp", net),
            ("end_cash_rate_pct", end),
        ]:
            val = getattr(r, k)

            if pd.notna(val):
                s[k + "_absolute_error"] = abs(float(val) - actual)

        if pd.notna(r.first_cut_month) and first:
            s["first_cut_month_abs_error"] = abs(
                int(r.first_cut_month[-2:]) - first
            )

        out["bank_scores"].append(s)

    append(HERE / "annual_scores.jsonl", out, ["year"])


if __name__ == "__main__":
    main()
