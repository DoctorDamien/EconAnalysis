"""
Out-of-sample probability calibration and block-resampling sensitivity.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

R = Path(__file__).parent / "results"
o = pd.read_csv(R / "meeting_oos.csv", parse_dates=["effective_date"])
o = o[o.model == "policy_only_expanding"].copy()
o["event"] = (o.action == "cut").astype(int)


def calibrator(z):
    return LogisticRegression(C=1, max_iter=2000).fit(
        logit(z.p_cut.to_numpy()).reshape(-1, 1), z.event
    )


tr = o[o.effective_date < "2019"]
te = o[o.effective_date >= "2019"].copy()
a = calibrator(tr)
te["calibrated"] = a.predict_proba(logit(te.p_cut.to_numpy()).reshape(-1, 1))[
    :, 1
]
raw = (
    pd.read_csv(R / "forecast.csv")
    .query('model=="policy_only_expanding" and horizon=="next decision"')
    .cut.iloc[0]
)
cur = calibrator(o).predict_proba([[logit(raw)]])[0, 1]
pd.DataFrame(
    [
        dict(
            training="2003–2018 OOS",
            testing="2019–2026 OOS",
            n=len(te),
            raw_brier=np.mean((te.event - te.p_cut) ** 2),
            calibrated_brier=np.mean((te.event - te.calibrated) ** 2),
            raw_current=raw,
            calibrated_current=cur,
        )
    ]
).to_csv(R / "calibration_diagnostic.csv", index=False)
te.to_csv(R / "calibration_holdout.csv", index=False)
d = pd.read_csv(R / "decision_panel.csv", parse_dates=["effective_date"])
x = pd.read_csv(R / "current_features.csv")
pol = ["rate", "rate_change_6m", "cuts_6m", "hikes_6m"]
rng = np.random.default_rng(219)
years = np.arange(1993, 2027)
out = []

for i in range(500):
    # Circular 3-year moving blocks, preserve within-cycle dependency
    # approximately.
    starts = rng.integers(0, len(years), size=12)
    yy = np.concatenate(
        [years[(a + np.arange(3)) % len(years)] for a in starts]
    )[: len(years)]
    z = pd.concat([d[d.effective_date.dt.year == y] for y in yy])
    mod = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.25, max_iter=2000)
    ).fit(z[pol], z.action)
    p = mod.predict_proba(x[pol])[0]
    out.append(dict(replicate=i, **dict(zip(mod.classes_, p))))

b = pd.DataFrame(out)
b.to_csv(R / "block_bootstrap.csv", index=False)
b[["cut", "hike", "hold"]].quantile([0.025, 0.5, 0.975]).to_csv(
    R / "block_bootstrap_quantiles.csv"
)
print(pd.read_csv(R / "calibration_diagnostic.csv").to_string(index=False))
print(b[["cut", "hike", "hold"]].quantile([0.025, 0.5, 0.975]))

# Score the user-specific event (two to four cuts) separately from the
# full distribution.
rows = []


for f, date, y, prefix in [
    ("annual_oos.csv", "origin", "class", "p_"),
    ("schedule_oos.csv", "origin", "count", "p"),
]:
    q = pd.read_csv(R / f)

    if "meetings" in q:
        q = q[q.meetings == 8]

    q["event"] = q[y].between(2, 4)
    q["p"] = q[[prefix + str(i) for i in range(2, 5)]].sum(axis=1)

    for model, z in q.groupby("model"):
        for phase, v in [
            ("all", z),
            ("development", z[z[date] < "2019"]),
            ("final", z[z[date] >= "2019"]),
        ]:
            rows.append(
                dict(
                    horizon=(
                        "next 8 meetings" if "meetings" in q else "12 months"
                    ),
                    model=model,
                    period=phase,
                    n=len(v),
                    brier=float(np.mean((v.event - v.p) ** 2)),
                    auc=roc_auc_score(v.event, v.p),
                    actual_frequency=v.event.mean(),
                    mean_probability=v.p.mean(),
                )
            )

pd.DataFrame(rows).to_csv(R / "two_to_four_metrics.csv", index=False)
