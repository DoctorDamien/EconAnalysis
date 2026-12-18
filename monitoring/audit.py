"""
Separate audit of immutable v1 inputs and predictions. Does not import
v1 model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

P = argparse.ArgumentParser()
P.add_argument(
    "--root", type=Path, default=Path(__file__).resolve().parents[1]
)
P.add_argument(
    "--out", type=Path, default=Path(__file__).parent / "audit_results.json"
)
A = P.parse_args()
R = A.root / "results"
d = pd.read_csv(
    R / "decision_panel.csv",
    parse_dates=["effective_date", "available", "origin"],
)
m = pd.read_csv(
    R / "monthly_panel.csv", parse_dates=["origin", "label_end", "available"]
)
v = pd.read_csv(R / "forecast_vintages.csv", parse_dates=["available"])
o = pd.read_csv(
    R / "meeting_oos.csv", parse_dates=["effective_date", "train_cutoff"]
)
a = pd.read_csv(R / "annual_oos.csv", parse_dates=["origin", "train_cutoff"])
s = pd.read_csv(R / "schedule_oos.csv", parse_dates=["origin"])
cls = ["cut", "hike", "hold"]
pol = ["rate", "rate_change_6m", "cuts_6m", "hikes_6m"]
checks = {}


def check(n, b):
    checks[n] = bool(b)
    assert b, n


check(
    "369 unique dated decision rows",
    len(d) == 369 and d.effective_date.is_unique,
)
check(
    "prior rate continuity",
    np.allclose(d.rate_after.iloc[:-1], d.rate.iloc[1:]),
)
check(
    "action signs agree",
    np.array_equal(
        np.sign(d.change), d.action.map({"cut": -1, "hold": 0, "hike": 1})
    ),
)
check(
    "features have no future vintage",
    (d.available <= d.origin).all() and (m.available <= m.origin).all(),
)
check(
    "monthly count labels independently reconstructed",
    all(
        int(row.cut_count)
        == (
            (d.effective_date > row.origin)
            & (d.effective_date <= row.label_end)
            & (d.action == "cut")
        ).sum()
        for row in m.dropna(subset=["cut_count"]).itertuples()
    ),
)
check(
    "meeting training cutoffs before all evaluated decisions",
    (o.train_cutoff <= o.effective_date).all(),
)
check(
    "annual labels known by cutoff",
    all(
        len(
            m[
                (m.origin < r.train_cutoff)
                & (m.label_end < r.train_cutoff)
                & m["class"].notna()
            ]
        )
        == r.train_n
        for r in a[a.model == "frequency_expanding"].itertuples()
    ),
)

for name, df, cols in [
    ("meeting", o, ["p_" + k for k in cls]),
    ("annual", a, ["p_" + str(k) for k in range(6)]),
]:
    p = df[cols].values
    check(
        name + " probabilities normalised",
        np.allclose(p.sum(1), 1) and (p >= 0).all(),
    )

for n, g in s.groupby("meetings"):
    check(
        f"schedule {n} probabilities normalised",
        np.allclose(g[[f"p{k}" for k in range(min(n, 5) + 1)]].sum(1), 1),
    )
    expected = []

    for row in g.drop_duplicates("origin").itertuples():
        z = d[d.effective_date > row.origin].head(n)
        expected.append(
            len(z) == n and min((z.action == "cut").sum(), 5) == row.count
        )

    check(f"schedule {n} targets reconstructed", all(expected))

check(
    "each model covers 256 decisions",
    o.groupby("model").effective_date.nunique().eq(256).all(),
)


# Fixed chronological holdout and paired comparison against frequency
# with same dates.
def scores(y, p):
    return {
        "n": len(y),
        "logloss": float(log_loss(y, p, labels=cls)),
        "cut_brier": float(brier_score_loss(y.eq("cut"), p[:, 0])),
        "cut_auc": float(roc_auc_score(y.eq("cut"), p[:, 0])),
    }


def model(tr, x):
    return make_pipeline(
        StandardScaler(), LogisticRegression(C=0.25, max_iter=2000)
    ).fit(tr[pol], tr.action)


d["prev_action"] = d.action.shift()
hold = d[d.effective_date >= "2019"].copy()
train = d[d.effective_date < "2019"]
fixed = model(train, hold)
pfix = pd.DataFrame(fixed.predict_proba(hold[pol]), columns=fixed.classes_)[
    cls
].values
results = {"fixed_2019_policy": scores(hold.action, pfix)}

# Frozen categorical frequencies: a true constant probability has AUC
# 0.5.
p = (train.action.value_counts().reindex(cls, fill_value=0) + 1).values
results["fixed_2019_frequency"] = scores(
    hold.action, np.tile(p / p.sum(), (len(hold), 1))
)

# Adaptive walk-forward per decision vs annual refit, plus a
# transition-frequency benchmark.
rows = []

for idx, r in d[d.effective_date >= "2003"].iterrows():
    tr = d.iloc[:idx]
    x = d.iloc[[idx]]
    p1 = pd.DataFrame(
        model(tr, x).predict_proba(x[pol]), columns=fixed.classes_
    )[cls].values[0]
    tr2 = tr[tr.prev_action.eq(r.prev_action)]
    p2 = (tr2.action.value_counts().reindex(cls, fill_value=0) + 1).values
    p2 = p2 / p2.sum()
    rows.append(
        {
            "effective_date": r.effective_date,
            "action": r.action,
            **{f"policy_{c}": p1[i] for i, c in enumerate(cls)},
            **{f"transition_{c}": p2[i] for i, c in enumerate(cls)},
        }
    )

rr = pd.DataFrame(rows)

for k in ["policy", "transition"]:
    for n, g in [("all", rr), ("holdout", rr[rr.effective_date >= "2019"])]:
        results[k + "_" + n] = scores(
            g.action, g[[f"{k}_{c}" for c in cls]].values
        )

# Paired historical error differences, bootstrap three-year time blocks.
z = o[o.model == "policy_only_expanding"].merge(
    o[o.model == "frequency_expanding"],
    on=["effective_date", "action"],
    suffixes=("_p", "_b"),
)
loss = []

for row in z.itertuples():
    loss.append(
        -np.log(getattr(row, "p_" + row.action + "_p"))
        + np.log(getattr(row, "p_" + row.action + "_b"))
    )

z["diff"] = loss
years = np.arange(2003, 2027)
rng = np.random.default_rng(20261218)
res = []

for i in range(2000):
    yy = np.concatenate(
        [
            years[(j + np.arange(3)) % len(years)]
            for j in rng.integers(0, len(years), size=8)
        ]
    )
    res.append(
        pd.concat(
            [
                (
                    z[z.effective_date.dt.year == y].diff
                    if False
                    else z[z.effective_date.dt.year == y]["diff"]
                )
                for y in yy
            ]
        ).mean()
    )

results["paired_policy_minus_frequency_logloss"] = {
    "mean": float(z["diff"].mean()),
    "percentile_95": np.quantile(res, [0.025, 0.975]).tolist(),
    "block_years": 3,
    "resamples": 2000,
}

# Recompute raw forecast from frozen panel, independent estimator
# invocation.
x = pd.read_csv(R / "current_features.csv")
p = model(d, x).predict_proba(x[pol])[0]
raw = dict(zip(fixed.classes_, p))
p0 = o[o.model == "policy_only_expanding"]
cal = LogisticRegression(C=1, max_iter=2000).fit(
    logit(p0.p_cut.values).reshape(-1, 1), p0.action.eq("cut")
)
cp = float(cal.predict_proba([[logit(raw["cut"])]])[0, 1])
coherent = {
    k: (cp if k == "cut" else float(raw[k]) * (1 - cp) / (1 - raw["cut"]))
    for k in cls
}
check(
    "calibrated probabilities normalise",
    abs(sum(coherent.values()) - 1) < 1e-10,
)
A.out.write_text(
    json.dumps(
        {
            "checks": checks,
            "scores": results,
            "raw_forecast": {k: float(x) for k, x in raw.items()},
            "coherent_binary_calibration": coherent,
            "limitations": [
                "Same underlying datasets as v1; independent implementation "
                "review, not a third-party audit.",
                "Historical forecasts proxy internal knowledge; full "
                "first-release vintage dataset missing.",
                "Annual targets overlap and effective sample is smaller than "
                "number of monthly windows.",
                "Fixed holdout model and rolling refit answer distinct "
                "questions.",
                "Binary calibration redistributes non-cut mass "
                "proportionally; hike/hold calibration not separately "
                "validated.",
            ],
        },
        indent=2,
    )
)
print(A.out.read_text())
