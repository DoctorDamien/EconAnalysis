"""
Conservative period-end as-of vintage backtest. Raw workbooks supplied
separately.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SERIES = {
    "cpi": ["CPI-raw.xls"],
    "gdp": ["RGDP-raw.xls"],
    "consumption": ["RHFCE-raw.xls"],
    "investment": ["RGFCF-raw.xls"],
    "public_consumption": ["RGFCE-raw.xls"],
    "exports": ["REX-raw.xls"],
    "imports": ["RIM-raw.xls"],
    "industrial_production": ["IPI-raw.xls"],
    "manufacturing_production": ["MPI-raw.xls"],
    "deflator": ["RGDPDEF-raw.xls"],
    "unemployment": ["URsa-raw-M.xls"],
    "employment": ["EMPsa-raw-M.xls"],
    "broad_money": ["BMsa-raw1.xls", "BMsa-raw2.xls"],
    "m3": ["M3sa-raw1.xls", "M3sa-raw2.xls", "M3sa-raw3.xls"],
}
POL = ["rate", "rate_change_6m", "cuts_6m", "hikes_6m"]
CORE = ["cpi_yoy", "gdp_yoy", "unemployment_level", "unemployment_change_yoy"]
EXTRA = [
    "employment_yoy",
    "consumption_yoy",
    "investment_yoy",
    "public_consumption_yoy",
    "exports_yoy",
    "imports_yoy",
    "industrial_production_yoy",
    "manufacturing_production_yoy",
    "broad_money_yoy",
    "m3_yoy",
]
CLASSES = ["cut", "hike", "hold"]


def parse_ref(x):
    s = str(x).strip()

    if re.fullmatch(r"\d{4}:Q[1-4]", s):
        return pd.Period(s.replace(":", ""), freq="Q")

    if re.fullmatch(r"\d{4}:\d{1,2}", s):
        return pd.Period(s.replace(":", "-"), freq="M")

    return None


def get_vintages(directory):
    records = []
    inventory = []

    for series, files in SERIES.items():
        for fn in files:
            f = directory / fn
            x = pd.ExcelFile(f)
            digest = hashlib.sha256(f.read_bytes()).hexdigest()

            for sheet in x.sheet_names[1:]:
                a = pd.read_excel(x, sheet_name=sheet, header=None)
                dates = [parse_ref(v) for v in a.iloc[1:, 0]]
                seen = []

                for j in range(1, a.shape[1]):
                    m = re.search(
                        r"(\d{2})([QM])(\d{1,2})$", str(a.iloc[0, j])
                    )

                    if not m:
                        continue

                    yr, typ, period = m.groups()
                    yr = int(yr) + (1900 if int(yr) >= 50 else 2000)

                    if not 1 <= int(period) <= (4 if typ == "Q" else 12):
                        continue

                    v = pd.Period(
                        f"{yr}Q{period}" if typ == "Q" else f"{yr}-{period}",
                        freq=typ,
                    )
                    vals = pd.to_numeric(
                        a.iloc[1:, j], errors="coerce"
                    ).to_numpy()
                    valid = {
                        p: float(n)
                        for p, n in zip(dates, vals)
                        if p is not None
                        and p.freqstr == v.freqstr
                        and p <= v
                        and np.isfinite(n)
                    }

                    if not valid:
                        continue

                    last = max(valid)
                    y = valid[last]
                    prev = valid.get(last - (4 if typ == "Q" else 12), np.nan)

                    if series == "unemployment":
                        metric = {"level": y, "change_yoy": y - prev}
                    else:
                        metric = {
                            "yoy": 100 * (y / prev - 1) if prev > 0 else np.nan
                        }

                    for k, z in metric.items():
                        records.append(
                            {
                                "series": series + "_" + k,
                                "vintage": str(v),
                                "reference": str(last),
                                "available": v.end_time.normalize()
                                + pd.Timedelta(days=1),
                                "value": z,
                                "file": fn,
                                "sheet": sheet,
                                "sha256": digest,
                            }
                        )

                    seen.append(v)

                if seen:
                    inventory.append(
                        {
                            "series": series,
                            "file": fn,
                            "sheet": sheet,
                            "sha256": digest,
                            "first_vintage": str(min(seen)),
                            "last_vintage": str(max(seen)),
                            "n_vintages": len(seen),
                        }
                    )

    return pd.DataFrame(records), pd.DataFrame(inventory)


def backtest(d, features, years):
    rows = []

    for year in years:
        train = d[d.origin.dt.year < year]
        test = d[d.origin.dt.year == year]

        if test.empty or train.action.nunique() != 3:
            continue

        if not features:
            p = np.tile(
                (
                    train.action.value_counts().reindex(CLASSES, fill_value=0)
                    + 1
                )
                / (len(train) + 3),
                (len(test), 1),
            )
        else:
            pipe = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.25, max_iter=2000),
            )
            pipe.fit(train[features], train.action)
            p = pipe.predict_proba(test[features])
            assert list(pipe.classes_) == CLASSES

        for (_, r), prob in zip(test.iterrows(), p):
            rows.append(
                dict(
                    origin=str(r.origin.date()),
                    actual=r.action,
                    **dict(zip(CLASSES, prob)),
                )
            )

    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workbooks", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).parent)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    vint, inv = get_vintages(a.workbooks)
    inv.to_csv(a.out / "unimelb_inventory.csv", index=False)
    d = pd.read_csv(
        a.root / "results/decision_panel.csv",
        parse_dates=["origin", "effective_date"],
    ).sort_values("origin")

    # Origin is decision calendar day; avoid using same-day data and
    # stale series (>4 months).
    for name, z in vint.groupby("series"):
        z = (
            z.sort_values("available")
            .drop_duplicates("available", keep="last")
            .rename(columns={"available": name + "_available", "value": name})
        )
        d = pd.merge_asof(
            d,
            z[[name + "_available", name]],
            left_on="origin",
            right_on=name + "_available",
            direction="backward",
            allow_exact_matches=True,
            tolerance=pd.Timedelta(days=125),
        )
        assert (
            d[name + "_available"].dropna()
            <= d.loc[d[name + "_available"].notna(), "origin"]
        ).all()

    # Quarter-end CPI archive ends June 2016. Fixed common matched
    # sample.
    d = d[(d.origin < "2016-10-01") & d[CORE].notna().all(axis=1)].copy()
    specs = {
        "frequency": [],
        "policy_only": POL,
        "real_time_core": POL + CORE,
        "real_time_expanded": POL + CORE + EXTRA,
    }
    results = []

    for model, features in specs.items():
        o = backtest(d, features, range(2003, 2017))
        o["model"] = model
        results.append(o)

    out = pd.concat(results, ignore_index=True)
    out.to_csv(a.out / "unimelb_oos.csv", index=False)
    metrics = []

    for window, lo, hi in [
        ("all", 2003, 2016),
        ("development", 2003, 2009),
        ("later", 2010, 2016),
    ]:
        for model, g in out.groupby("model"):
            g = g[pd.to_datetime(g.origin).dt.year.between(lo, hi)]

            if g.empty:
                continue

            metrics.append(
                dict(
                    window=window,
                    model=model,
                    n=len(g),
                    cuts=int(g.actual.eq("cut").sum()),
                    logloss=log_loss(g.actual, g[CLASSES], labels=CLASSES),
                    cut_brier=float(
                        np.mean((g.cut - g.actual.eq("cut")) ** 2)
                    ),
                    accuracy=float(
                        (g[CLASSES].idxmax(axis=1) == g.actual).mean()
                    ),
                )
            )

    pd.DataFrame(metrics).to_csv(a.out / "unimelb_metrics.csv", index=False)
    summary = {
        "matched_n": len(d),
        "first_origin": str(d.origin.min().date()),
        "last_origin": str(d.origin.max().date()),
        "workbooks_used": len({f for fs in SERIES.values() for f in fs}),
        "availability_rule": (
            "first day after declared publication vintage period; "
            "actual release day not assumed"
        ),
        "notes": (
            "Frozen model settings; earlier publication vintages, not "
            "necessarily first-release observations; core complete "
            "matched sample; extra missing values train-only median; "
            "later period retrospective sensitivity, not untouched "
            "prospective validation."
        ),
    }
    (a.out / "unimelb_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(summary)
    print(pd.DataFrame(metrics).to_string(index=False))


if __name__ == "__main__":
    main()
