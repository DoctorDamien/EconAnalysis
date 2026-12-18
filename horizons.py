"""
Additional schedule-normalised forecasts and uncertainty checks. Run
after model.py.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).parent / "results"
d = pd.read_csv(
    R / "decision_panel.csv",
    parse_dates=["effective_date", "origin", "vintage", "available"],
)
m = pd.read_csv(R / "monthly_panel.csv", parse_dates=["origin", "label_end"])
asof = pd.Timestamp("2026-12-18")
current = pd.read_csv(R / "current_features.csv")
classes = list("012345")
POL = ["rate", "rate_change_6m", "cuts_6m", "hikes_6m"]
CORE = POL + ["inflation", "gdp", "unemployment", "ur_change_12m"]
OBS = POL + [
    "observed_inflation",
    "observed_gdp",
    "observed_unemployment",
    "observed_ur_change",
]

# Features measured at the month end (or 18 December forecast origin),
# eight future decisions.
# Includes monthly origins, matches the schedule rather than assuming 11
# historic meetings/year.


def make_target(n):
    df = m.copy()
    end = []
    ct = []

    for t in df.origin:
        z = d[d.effective_date > t].head(n)
        end.append(z.effective_date.iloc[-1] if len(z) == n else pd.NaT)
        ct.append(
            min(int((z.action == "cut").sum()), 5) if len(z) == n else np.nan
        )

    df["end"] = end
    df["count"] = ct
    return df


def probability(train, test, cols, mode, n):
    cls = list(range(min(n, 5) + 1))

    if mode == "frequency":
        p = (
            train["count"].value_counts().reindex(cls, fill_value=0).to_numpy()
            + 1
        )
        return np.tile(p / p.sum(), (len(test), 1))

    if mode == "ordinal":
        ps = []

        for k in cls[1:]:
            y = train["count"] >= k

            if y.nunique() < 2:
                ps.append(np.full(len(test), (y.sum() + 1) / (len(y) + 2)))
                continue

            a = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=1500),
            )
            a.fit(train[cols], y)
            ps.append(a.predict_proba(test[cols])[:, 1])

        q = np.minimum.accumulate(np.array(ps).T, axis=1)
        p = np.column_stack([1 - q[:, 0], q[:, :-1] - q[:, 1:], q[:, -1]])
    else:
        a = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.25, max_iter=1500),
        )
        a.fit(train[cols], train["count"].astype(int))
        p = (
            pd.DataFrame(a.predict_proba(test[cols]), columns=a.classes_)
            .reindex(columns=cls, fill_value=0)
            .to_numpy()
        )

    p = np.maximum(p, 1e-6)
    return p / p.sum(axis=1, keepdims=True)


models = {
    "frequency": ([], "frequency"),
    "policy": (POL, "multinomial"),
    "core": (CORE, "multinomial"),
    "observed": (OBS, "multinomial"),
    "ordinal_policy": (POL, "ordinal"),
    "ordinal_core": (CORE, "ordinal"),
    "ordinal_observed": (OBS, "ordinal"),
}
forecast = []
metrics = []
allpred = []

for n in [2, 4, 6, 8]:
    df = make_target(n)
    cls = list(range(min(n, 5) + 1))

    for name, (cols, mode) in models.items():
        out = []

        for year in range(2003, 2027):
            start = pd.Timestamp(f"{year}-01-01")
            tr = df[df.end < start].dropna(subset=["count"])
            te = df[
                (df.origin >= start)
                & (df.origin < pd.Timestamp(f"{year+1}-01-01"))
            ].dropna(subset=["count"])

            if len(te) == 0:
                continue

            p = probability(tr, te, cols, mode, n)
            z = te[["origin", "count"]].copy()
            z["model"] = name
            z["meetings"] = n
            z["training_n"] = len(tr)

            for j, c in enumerate(cls):
                z[f"p{c}"] = p[:, j]

            out.append(z)

        oo = pd.concat(out)
        allpred.append(oo)

        for period, a, b in [
            ("all", "2003", "2027"),
            ("development", "2003", "2019"),
            ("final", "2019", "2027"),
        ]:
            z = oo[(oo.origin >= a) & (oo.origin < b)]
            y = z["count"].astype(int)
            p = z[[f"p{c}" for c in cls]].to_numpy()
            event = y > 0
            pe = 1 - p[:, 0]
            metrics.append(
                dict(
                    meetings=n,
                    model=name,
                    period=period,
                    n=len(z),
                    logloss=log_loss(y, p, labels=cls),
                    accuracy=accuracy_score(
                        y, np.array(cls)[p.argmax(axis=1)]
                    ),
                    cut_brier=np.mean((event - pe) ** 2),
                    cut_auc=(
                        roc_auc_score(event, pe)
                        if event.nunique() > 1
                        else None
                    ),
                )
            )

        tr = df[df.end <= asof].dropna(subset=["count"])
        p = probability(tr, current, cols, mode, n)[0]
        forecast.append(
            dict(
                meetings=n,
                model=name,
                training_n=len(tr),
                any_cut=1 - p[0],
                **{f"p{c}": a for c, a in zip(cls, p)},
            )
        )

metrics = pd.DataFrame(metrics)
forecasts = pd.DataFrame(forecast)
metrics.to_csv(R / "schedule_metrics.csv", index=False)
forecasts.to_csv(R / "schedule_forecast.csv", index=False)
pd.concat(allpred, ignore_index=True).to_csv(
    R / "schedule_oos.csv", index=False
)

# Non-overlapping calendar-year frequency with Wilson 95% interval for
# each event.
years = (
    d.groupby(d.effective_date.dt.year)
    .action.agg(cuts=lambda x: (x == "cut").sum(), decisions="size")
    .reset_index(names="year")
)
years.to_csv(R / "calendar_year_counts.csv", index=False)


def wilson(k, n):
    z = norm.ppf(0.975)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


base = []

for name, event in [
    ("none", years.cuts == 0),
    ("any", years.cuts >= 1),
    ("two_or_more", years.cuts >= 2),
    ("two_to_four", years.cuts.between(2, 4)),
    ("four_or_more", years.cuts >= 4),
]:
    k = int(event.sum())
    n = len(years)
    lo, hi = wilson(k, n)
    base.append(
        dict(
            event=name,
            k=k,
            n=n,
            frequency=k / n,
            wilson_low=lo,
            wilson_high=hi,
        )
    )

pd.DataFrame(base).to_csv(R / "calendar_frequency_intervals.csv", index=False)
print(
    metrics[(metrics.meetings == 8) & (metrics.period == "all")].to_string(
        index=False
    )
)
print(forecasts[forecasts.meetings == 8].to_string(index=False))
print(pd.DataFrame(base).to_string(index=False))
