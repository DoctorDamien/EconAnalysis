"""Prospective RBA monitor: append-only forecasting and outcome ledgers.
Policy-only estimator is the benchmark champion. Macro releases are recorded
for review, not silently substituted into its training feature set.
"""

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from collect_abs import get, parse
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RBA = "https://www.rba.gov.au/statistics/cash-rate/"
HERE = Path(__file__).parent
POL = ["rate", "rate_change_6m", "cuts_6m", "hikes_6m"]
CLASSES = ["cut", "hike", "hold"]
VERSION = "policy-v1-live-20261218"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def append(path, row, keys):
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        with path.open() as f:
            for line in f:
                old = json.loads(line)

                if all(old.get(k) == row.get(k) for k in keys):
                    return False

    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

    return True


def policy(d, t):
    prior = d[d.effective_date <= t]
    old = prior[prior.effective_date <= t - pd.DateOffset(months=6)]
    six = prior[prior.effective_date > t - pd.DateOffset(months=6)]

    if prior.empty or old.empty:
        raise ValueError("Insufficient historical rates")

    rate = float(prior.rate.iloc[-1])
    return dict(
        rate=rate,
        rate_change_6m=rate - float(old.rate.iloc[-1]),
        cuts_6m=int((six.change < 0).sum()),
        hikes_6m=int((six.change > 0).sum()),
    )


def rates(b):
    r = pd.read_html(io.StringIO(b.decode()))[0].iloc[:, :3]
    r.columns = ["effective_date", "change", "rate"]
    r["effective_date"] = pd.to_datetime(
        r.effective_date, format="%d %b %Y", errors="coerce"
    )
    r["change"] = pd.to_numeric(r.change, errors="coerce")
    r["rate"] = pd.to_numeric(r.rate, errors="coerce")
    d = r.dropna().sort_values("effective_date").reset_index(drop=True)

    if d.effective_date.duplicated().any() or not np.allclose(
        d.rate.iloc[:-1], (d.rate - d.change).iloc[1:]
    ):
        raise ValueError("Rate schema or continuity failed")

    d["action"] = np.select(
        [d.change < 0, d.change > 0], ["cut", "hike"], default="hold"
    )
    return d


def fit_forecast(d, frozen, oos, t):
    # Reconstruct exact policy history for new meetings; keep original
    # model's training rows.
    base = frozen[["effective_date", "action"] + POL].copy()

    if len(d[d.effective_date <= frozen.effective_date.max()]) < len(frozen):
        raise ValueError("Incomplete official history")

    check = frozen.merge(d, on="effective_date", suffixes=("_old", "_new"))

    if (
        len(check) != len(frozen)
        or not np.allclose(check.rate_after, check.rate_new)
        or not np.allclose(check.change_old, check.change_new)
    ):
        raise ValueError("Official history changed; require manual review")

    extra = []

    for x in d[d.effective_date > frozen.effective_date.max()].itertuples():
        extra.append(
            {
                "effective_date": x.effective_date,
                "action": x.action,
                **policy(d, x.effective_date - pd.Timedelta(days=1)),
            }
        )

    train = (
        pd.concat([base, pd.DataFrame(extra)], ignore_index=True)
        if extra
        else base
    )
    x = pd.DataFrame([policy(d, t)])
    mod = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.25, max_iter=2000)
    ).fit(train[POL], train.action)
    raw = dict(zip(mod.classes_, mod.predict_proba(x[POL])[0]))
    z = oos[oos.model == "policy_only_expanding"]
    cal = LogisticRegression(C=1, max_iter=2000).fit(
        logit(z.p_cut.values).reshape(-1, 1), z.action.eq("cut")
    )
    cut = float(cal.predict_proba([[logit(raw["cut"])]])[0, 1])
    p = {
        k: float(cut if k == "cut" else raw[k] * (1 - cut) / (1 - raw["cut"]))
        for k in CLASSES
    }
    sm = train.action.value_counts().reindex(CLASSES, fill_value=0) + 1
    return {
        "features": x.iloc[0].to_dict(),
        "training_n": len(train),
        "raw": {k: float(v) for k, v in raw.items()},
        "calibrated": p,
        "frequency": {k: float(v) for k, v in (sm / sm.sum()).items()},
    }


def settle(directory, d, now):
    f = directory / "forecasts.jsonl"

    if not f.exists():
        return

    for line in f.read_text().splitlines():
        row = json.loads(line)

        # Conservatively score only forecasts made before the day
        # preceding effective date.
        future = d[
            d.effective_date > pd.Timestamp(row["last_known_effective"])
        ]

        if future.empty:
            continue

        event = future.iloc[0]
        eff = event.effective_date
        issue = (
            pd.Timestamp(row["issued_at"])
            .tz_convert("Australia/Sydney")
            .tz_localize(None)
            .normalize()
        )

        if issue >= eff - pd.Timedelta(days=1):
            continue

        p = row["prediction"]["calibrated"]
        y = event.action
        rec = {
            "forecast_id": row["forecast_id"],
            "issued_at": row["issued_at"],
            "effective_date": str(eff.date()),
            "actual": y,
            "rate_after": float(event.rate),
            "logloss": float(-np.log(p[y])),
            "cut_brier": float((p["cut"] - (y == "cut")) ** 2),
            "multiclass_brier": float(
                sum((p[k] - (y == k)) ** 2 for k in CLASSES)
            ),
            "frequency_logloss": float(
                -np.log(row["prediction"]["frequency"][y])
            ),
            "scored_at": now,
        }
        append(directory / "scores.jsonl", rec, ["forecast_id"])

    # Score one latest eligible forecast per realised decision (avoid
    # daily duplicate weighting).
    path = directory / "scores.jsonl"

    if path.exists():
        s = (
            pd.read_json(path, lines=True)
            .sort_values("issued_at")
            .drop_duplicates("effective_date", keep="last")
        )
        output = {
            "n_decisions": len(s),
            "mean_logloss": float(s.logloss.mean()),
            "mean_cut_brier": float(s.cut_brier.mean()),
            "mean_multiclass_brier": float(s.multiclass_brier.mean()),
            "frequency_logloss": float(s.frequency_logloss.mean()),
            "rule": (
                "latest issued pre-announcement eligible forecast; "
                "each realised decision weighted once"
            ),
        }
        (directory / "score_summary.json").write_text(
            json.dumps(output, indent=2) + "\n"
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE.parent)
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--local-rate-html", type=Path)
    p.add_argument("--no-labour", action="store_true")
    a = p.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    local = now.astimezone(ZoneInfo("Australia/Sydney"))
    day = pd.Timestamp(local.date())
    b = a.local_rate_html.read_bytes() if a.local_rate_html else get(RBA)[0]
    d = rates(b)
    d = d[d.effective_date <= day + pd.Timedelta(days=1)].copy()
    last = d.effective_date.max()
    frozen = pd.read_csv(
        a.root / "results/decision_panel.csv", parse_dates=["effective_date"]
    )
    oos = pd.read_csv(a.root / "results/meeting_oos.csv")
    pred = fit_forecast(d, frozen, oos, max(day, last))
    source = sha(b)
    row = {
        "forecast_id": f"{VERSION}-{local.date()}-{source[:12]}",
        "issued_at": now.isoformat(),
        "sydney_date": str(local.date()),
        "version": VERSION,
        "last_known_effective": str(last.date()),
        "source_url": RBA,
        "source_sha256": source,
        "prediction": pred,
    }
    added = append(a.out / "forecasts.jsonl", row, ["forecast_id"])
    settle(a.out, d, now.isoformat())

    if not a.no_labour:
        try:
            b, u = get(
                "https://www.abs.gov.au/statistics/labour/"
                "employment-and-unemployment/"
                "labour-force-australia/latest-release"
            )
            rec = parse(b, u)

            if pd.Timestamp(rec["release_date"]) > day:
                raise ValueError("future release date")

            rec["retrieved_at"] = now.isoformat()
            append(
                a.out / "labour_releases.jsonl",
                rec,
                ["reference_period", "source_sha256"],
            )
        except Exception as e:
            append(
                a.out / "collection_errors.jsonl",
                {
                    "date": str(local.date()),
                    "source": "ABS Labour Force",
                    "error": str(e),
                },
                ["date", "source", "error"],
            )
            print("Labour collection failed:", e)

    print(json.dumps({"added": added, "forecast": row}, indent=2))


if __name__ == "__main__":
    main()
