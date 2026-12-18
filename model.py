"""RBA real-time forecast-vintage reaction function. Run: python model.py
Dependencies: pandas, numpy, scikit-learn, scipy, xlrd, openpyxl, lxml.
Run with --replay to reproduce from the included frozen, derived panels.
"""

import hashlib
import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
ASOF = pd.Timestamp("2026-12-18")
START = pd.Timestamp("1993-01-01")


def raw(name):
    return ROOT / name


def read_horizon(file):
    d = pd.read_excel(raw(file), sheet_name="Forecasts", header=None)
    a = d.iloc[3:].copy()
    a.columns = d.iloc[2].tolist()
    a = a.rename(columns={"Forecast date": "date"})
    a["date"] = pd.to_datetime(a.date, errors="coerce")
    a = a.dropna(subset=["date"]).set_index("date")
    cols = [
        c
        for c in a.columns
        if isinstance(c, str)
        and (c == "t" or c.startswith("t+") or c.startswith("t-"))
    ]
    return a[cols].apply(pd.to_numeric, errors="coerce")


def hz(h):
    return "t" if h == 0 else f"t{h:+d}"


def half_target(q):
    # first June or December quarter strictly following the vintage
    # quarter
    return q + (1 if q.quarter in (1, 3) else 2)


def historical():
    inf = read_horizon("underlying.xls")
    gdp = read_horizon("gdp.xls")
    ur = read_horizon("unemployment.xls")
    result = []

    for q in sorted(
        set(inf.index.to_period("Q"))
        & set(gdp.index.to_period("Q"))
        & set(ur.index.to_period("Q"))
    ):
        di = inf[inf.index.to_period("Q") == q].index[-1]
        dg = gdp[gdp.index.to_period("Q") == q].index[-1]
        du = ur[ur.index.to_period("Q") == q].index[-1]
        dt = max(di, dg, du)
        target = half_target(q)
        h = target.ordinal - q.ordinal

        # choose common target horizon; earlier archives do not always
        # extend to the desired half-year
        for j in dict.fromkeys([h, 1, 0, 2, 3]):
            xs = [inf.loc[di].get(hz(j)), ur.loc[du].get(hz(j))]
            g = [gdp.loc[dg].get(hz(k), np.nan) for k in range(j - 3, j + 1)]

            if all(pd.notna(a) for a in xs + g):
                # GDP annual growth reconstructed from the same vintage
                # quarterly profile
                result.append(
                    dict(
                        vintage=dt,
                        available=dt + pd.offsets.MonthEnd(0),
                        target=str(q + j),
                        horizon=j,
                        inflation=xs[0],
                        gdp=100 * (np.prod(1 + np.array(g) / 100) - 1),
                        unemployment=xs[1],
                        source="RBA Historical Forecasts / Forecasts sheets",
                        fallback=int(j != h),
                        inflation_vintage=di,
                        gdp_vintage=dg,
                        unemployment_vintage=du,
                        observed_inflation=inf.loc[di].get("t-2", np.nan),
                        observed_unemployment=ur.loc[du].get("t-2", np.nan),
                        observed_gdp=100
                        * (
                            np.prod(
                                1
                                + np.array(
                                    [
                                        gdp.loc[dg].get(hz(k), np.nan)
                                        for k in range(-5, -1)
                                    ]
                                )
                                / 100
                            )
                            - 1
                        ),
                    )
                )
                break

    return pd.DataFrame(result)


def recent():
    sheets = {
        s: pd.read_excel(raw("archive.xlsx"), sheet_name=s, header=None)
        for s in ["TMI", "RGDP", "UR"]
    }

    def parse(d):
        cols = pd.to_datetime(d.iloc[3, 1:], format="%b-%Y", errors="coerce")
        rows = pd.to_datetime(
            d.iloc[5:, 0], format="%b-%Y", errors="coerce"
        ).dt.to_period("Q")
        t = d.iloc[5:, 1:].copy()
        t.index = rows
        t.columns = cols
        return t.apply(pd.to_numeric, errors="coerce")

    i, g, u = [parse(sheets[x]) for x in ["TMI", "RGDP", "UR"]]
    rows = []

    # Conservatively lagged t-2 observations from contemporaneous
    # SMP/ABS releases.
    observed = {
        "2025-05": (3.3, 1.3, 4.0),
        "2025-08": (2.9, 1.3, 4.1),
        "2025-11": (2.7, 1.8, 4.2),
        "2026-02": (3.0, 2.1, 4.3),
        "2026-05": (3.4, 2.6, 4.3),
        "2026-08": (3.5, 2.5, 4.2),
        "2026-11": (3.6, 2.1, 4.4),
    }

    for dt in i.columns:
        if pd.isna(dt) or dt <= pd.Timestamp("2025-02-01"):
            continue

        q = dt.to_period("Q")
        target = half_target(q)
        vals = [a.loc[target, dt] for a in [i, g, u]]

        if any(pd.isna(vals)):
            continue

        rows.append(
            dict(
                vintage=dt,
                available=dt + pd.offsets.MonthEnd(0),
                target=str(target),
                horizon=target.ordinal - q.ordinal,
                inflation=vals[0],
                gdp=vals[1],
                unemployment=vals[2],
                source="RBA SMP Forecast Archive",
                fallback=0,
                inflation_vintage=dt,
                gdp_vintage=dt,
                unemployment_vintage=dt,
                observed_inflation=observed[dt.strftime("%Y-%m")][0],
                observed_gdp=observed[dt.strftime("%Y-%m")][1],
                observed_unemployment=observed[dt.strftime("%Y-%m")][2],
            )
        )

    return pd.DataFrame(rows)


def decisions():
    r = pd.read_html(raw("decision.html"))[0].iloc[:, :3]
    r.columns = ["effective_date", "change", "rate"]
    r["effective_date"] = pd.to_datetime(
        r.effective_date, format="%d %b %Y", errors="coerce"
    )
    r["rate"] = pd.to_numeric(r.rate, errors="coerce")
    r["change"] = pd.to_numeric(r.change, errors="coerce")
    r = r.dropna().sort_values("effective_date").reset_index(drop=True)
    r = r[r.effective_date <= ASOF].copy()
    r["prior_rate"] = r.rate - r.change

    # verify continuity after 1992 (rate decisions include holds and
    # intra-month moves)
    chk = r[r.effective_date >= START]
    assert np.allclose(chk.prior_rate.iloc[1:], chk.rate.iloc[:-1], atol=1e-6)
    r["action"] = np.select(
        [r.change < 0, r.change > 0], ["cut", "hike"], default="hold"
    )
    return r


REPLAY = "--replay" in sys.argv

if REPLAY:
    v = pd.read_csv(
        OUT / "forecast_vintages.csv", parse_dates=["vintage", "available"]
    )
    m = pd.read_csv(
        OUT / "decision_panel.csv",
        parse_dates=["origin", "effective_date", "vintage", "available"],
    )
    mth = pd.read_csv(
        OUT / "monthly_panel.csv",
        parse_dates=["origin", "label_end", "vintage", "available"],
        dtype={"class": str},
    )
    current_snapshot = pd.read_csv(
        OUT / "current_features.csv",
        parse_dates=["origin", "vintage", "available"],
    )
else:
    v = pd.concat([historical(), recent()], ignore_index=True).sort_values(
        "available"
    )
    v = v[v.available <= ASOF].reset_index(drop=True)
    v["inflation_delta"] = v.inflation - v.inflation.shift(1)
    v["gdp_delta"] = v.gdp - v.gdp.shift(1)
    v["unemployment_delta"] = v.unemployment - v.unemployment.shift(1)
    v.to_csv(OUT / "forecast_vintages.csv", index=False)
    assert (
        v.available.diff().dt.days.max() <= 200
    ), v.available.diff().dt.days.max()
    r = decisions()

    def features(t):
        known = r[r.effective_date <= t]
        z = v[v.available <= t].iloc[-1]
        prev = known[known.effective_date <= t - pd.DateOffset(months=6)].iloc[
            -1
        ]
        past = known[known.effective_date > t - pd.DateOffset(months=6)]
        prev12 = v[v.available <= t - pd.DateOffset(months=12)]
        return dict(
            origin=t,
            rate=float(known.rate.iloc[-1]),
            rate_change_6m=float(known.rate.iloc[-1] - prev.rate),
            cuts_6m=int((past.change < 0).sum()),
            hikes_6m=int((past.change > 0).sum()),
            vintage=z.vintage,
            available=z.available,
            target=z.target,
            horizon=z.horizon,
            vintage_age=(t - z.available).days,
            inflation=z.inflation,
            gdp=z.gdp,
            unemployment=z.unemployment,
            inflation_delta=z.inflation_delta,
            gdp_delta=z.gdp_delta,
            unemployment_delta=z.unemployment_delta,
            ur_change_12m=(
                z.unemployment - prev12.unemployment.iloc[-1]
                if len(prev12)
                else np.nan
            ),
            observed_inflation=z.observed_inflation,
            observed_gdp=z.observed_gdp,
            observed_unemployment=z.observed_unemployment,
            observed_ur_change=(
                z.observed_unemployment - prev12.observed_unemployment.iloc[-1]
                if len(prev12)
                else np.nan
            ),
        )

    meeting = []

    for _, d in r[r.effective_date >= START].iterrows():
        t = d.effective_date - pd.Timedelta(days=1)
        x = features(t)
        assert abs(x["rate"] - d.prior_rate) < 1e-6
        meeting.append(
            {
                **x,
                "effective_date": d.effective_date,
                "change": d.change,
                "rate_after": d.rate,
                "action": d.action,
            }
        )

    m = pd.DataFrame(meeting)
    assert m.vintage_age.max() <= 200, m.vintage_age.max()
    m.to_csv(OUT / "decision_panel.csv", index=False)
    monthly = []

    for t in pd.date_range("1993-01-31", "2026-11-30", freq="ME").append(
        pd.DatetimeIndex([ASOF])
    ):
        x = features(t)
        end = t + pd.DateOffset(years=1)
        future = r[(r.effective_date > t) & (r.effective_date <= end)]

        # censor forward labels that have not matured
        count = int((future.change < 0).sum()) if end <= ASOF else None

        # Separate monthly outcomes for coverage
        cur = r[(r.effective_date.dt.to_period("M") == t.to_period("M"))]
        monthly.append(
            {
                **x,
                "label_end": end,
                "cut_count": count,
                "class": str(min(count, 5)) if count is not None else None,
                "monthly_meetings": len(cur),
                "monthly_net_change": cur.change.sum(),
            }
        )

    mth = pd.DataFrame(monthly)
    mth.to_csv(OUT / "monthly_panel.csv", index=False)

POL = ["rate", "rate_change_6m", "cuts_6m", "hikes_6m"]
MAC = POL + [
    "inflation",
    "gdp",
    "unemployment",
    "ur_change_12m",
    "inflation_delta",
    "gdp_delta",
    "unemployment_delta",
]
CORE = POL + ["inflation", "gdp", "unemployment", "ur_change_12m"]
OBS = POL + [
    "observed_inflation",
    "observed_gdp",
    "observed_unemployment",
    "observed_ur_change",
]


def estimator(name):
    if name == "forest":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300,
                max_depth=4,
                min_samples_leaf=12,
                random_state=173,
                n_jobs=2,
            ),
        )

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=0.25, max_iter=2000),
    )


def predict(train, test, label, classes, name, cols):
    if name == "frequency":
        # Laplace smoothing to prevent zero-probability categories
        p = (
            train[label].value_counts().reindex(classes, fill_value=0) + 1
        ).to_numpy(float)
        return np.tile(p / p.sum(), (len(test), 1))

    if name.startswith("ordinal"):
        probs = []

        for k in range(1, 6):
            y = train[label].astype(int) >= k

            if y.nunique() == 1:
                probs.append(np.full(len(test), (y.sum() + 1) / (len(y) + 2)))
                continue

            mod = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=0.1, max_iter=2000),
            )
            mod.fit(train[cols], y)
            probs.append(mod.predict_proba(test[cols])[:, 1])

        q = np.minimum.accumulate(np.vstack(probs).T, axis=1)
        p = np.column_stack([1 - q[:, 0], q[:, :-1] - q[:, 1:], q[:, -1]])
        p = np.maximum(p, 1e-6)
        return p / p.sum(axis=1, keepdims=True)

    mod = estimator(name)
    mod.fit(train[cols], train[label])
    p = mod.predict_proba(test[cols])
    p = (
        pd.DataFrame(p, columns=mod.classes_)
        .reindex(columns=classes, fill_value=0)
        .to_numpy()
    )
    p = np.maximum(p, 1e-6)
    return p / p.sum(axis=1, keepdims=True)


MODELS = {
    "frequency": [],
    "policy_only": POL,
    "core": CORE,
    "macro": MAC,
    "forest": MAC,
    "observed": OBS,
}

ANNUAL_MODELS = {
    **MODELS,
    "ordinal_policy": POL,
    "ordinal_core": CORE,
    "ordinal_observed": OBS,
}


def brier(y, p, cls):
    one = np.eye(len(cls))[[cls.index(c) for c in y]]
    return np.mean(np.sum((one - p) ** 2, axis=1))


def metric(data, classes, label):
    p = data[["p_" + c for c in classes]].to_numpy()
    y = data[label].astype(str).to_list()
    pred = np.array(classes)[p.argmax(axis=1)]

    if label == "action":
        event = np.array(y) == "cut"
        pe = p[:, classes.index("cut")]
    else:
        event = np.array(y) != "0"
        pe = 1 - p[:, 0]

    return dict(
        n=len(y),
        accuracy=accuracy_score(y, pred),
        balanced_accuracy=balanced_accuracy_score(y, pred),
        log_loss=log_loss(y, p, labels=classes),
        multiclass_brier=brier(y, p, classes),
        cut_brier=np.mean((event - pe) ** 2),
        cut_auc=roc_auc_score(event, pe) if len(set(event)) == 2 else None,
        actual_any_cut=float(event.mean()),
        mean_pred_any_cut=float(pe.mean()),
    )


def walk(df, label, classes, date_col, annual=False):
    results = []

    for year in range(2003, 2027):
        cutoff = pd.Timestamp(f"{year}-01-01")
        train = df[(df[date_col] < cutoff) & df[label].notna()]

        if annual:
            train = train[train.label_end < cutoff]

        test = df[
            (df[date_col] >= cutoff)
            & (df[date_col] < pd.Timestamp(f"{year+1}-01-01"))
            & df[label].notna()
        ]

        if not len(test):
            continue

        for name, cols in (ANNUAL_MODELS if annual else MODELS).items():
            for window in (
                ("expanding", "rolling10")
                if name in ("core", "macro")
                else ("expanding",)
            ):
                tr = (
                    train
                    if window == "expanding"
                    else train[
                        train[date_col] >= cutoff - pd.DateOffset(years=10)
                    ]
                )

                if tr[label].nunique() < 2:
                    continue

                p = predict(tr, test, label, classes, name, cols)
                z = test[[date_col, label]].copy()
                z["model"] = name + "_" + window
                z["train_n"] = len(tr)
                z["train_cutoff"] = cutoff

                for j, c in enumerate(classes):
                    z["p_" + c] = p[:, j]

                results.append(z)

    res = pd.concat(results, ignore_index=True)
    res.to_csv(
        OUT / ("annual_oos.csv" if annual else "meeting_oos.csv"), index=False
    )
    report = []

    for name, df2 in res.groupby("model"):
        for period, a, b in [
            ("all", "2003", "2027"),
            ("pre_covid", "2003", "2020"),
            ("recent", "2020", "2027"),
            ("development", "2003", "2019"),
            ("final", "2019", "2027"),
        ]:
            sel = df2[
                df2[date_col].between(
                    pd.Timestamp(a), pd.Timestamp(b), inclusive="left"
                )
            ]

            if len(sel):
                report.append(
                    dict(
                        model=name,
                        period=period,
                        **metric(sel, classes, label),
                    )
                )

    return res, pd.DataFrame(report)


mc = ["cut", "hike", "hold"]
ac = ["0", "1", "2", "3", "4", "5"]
mo, mm = walk(m, "action", mc, "effective_date")
ao, am = walk(mth, "class", ac, "origin", True)
mm.to_csv(OUT / "meeting_metrics.csv", index=False)
am.to_csv(OUT / "annual_metrics.csv", index=False)

# Model ranking using only pre-2019 out-of-sample log loss; later years
# are diagnostic holdout.
selection = {}

for label, metrics in [("next decision", mm), ("12 months", am)]:
    best = (
        metrics[metrics.period == "development"]
        .sort_values("log_loss")
        .iloc[0]
    )
    hold = metrics[
        (metrics.period == "final") & (metrics.model == best.model)
    ].iloc[0]
    selection[label] = {
        "selected": best.model,
        "development_logloss": best.log_loss,
        "holdout_logloss": hold.log_loss,
        "holdout_cut_brier": hold.cut_brier,
        "holdout_cut_auc": hold.cut_auc,
    }

(OUT / "selection.json").write_text(json.dumps(selection, indent=2))

# Next decision/current 12-month horizon using only matured outcomes
current = current_snapshot if REPLAY else pd.DataFrame([features(ASOF)])
forecast = []

for annual, df, label, classes in [
    (False, m, "action", mc),
    (True, mth, "class", ac),
]:
    train = df[df[label].notna()].copy()

    if annual:
        train = train[train.label_end <= ASOF]

    for name, cols in (ANNUAL_MODELS if annual else MODELS).items():
        for window in (
            ("expanding", "rolling10")
            if name in ("core", "macro")
            else ("expanding",)
        ):
            tr = (
                train
                if window == "expanding"
                else train[train.origin >= ASOF - pd.DateOffset(years=10)]
            )
            p = predict(tr, current, label, classes, name, cols)[0]
            forecast.append(
                dict(
                    horizon="12 months" if annual else "next decision",
                    model=name + "_" + window,
                    train_n=len(tr),
                    **{c: float(a) for c, a in zip(classes, p)},
                )
            )

f = pd.DataFrame(forecast)
f.to_csv(OUT / "forecast.csv", index=False)
current.to_csv(OUT / "current_features.csv", index=False)

# Calibration bins for each out-of-sample model, deliberately separate
# from training


def cal(o, classes, label, dest):
    z = o.copy()
    z["p_any"] = z.p_cut if label == "action" else 1 - z.p_0
    z["event"] = (
        (z[label] == "cut").astype(int)
        if label == "action"
        else (z[label] != "0").astype(int)
    )
    z["bin"] = pd.cut(
        z.p_any,
        bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
        include_lowest=True,
    )
    z.groupby(["model", "bin"], observed=True).agg(
        n=("event", "size"),
        predicted=("p_any", "mean"),
        observed=("event", "mean"),
    ).reset_index().to_csv(OUT / dest, index=False)


cal(mo, mc, "action", "meeting_calibration.csv")
cal(ao, ac, "class", "annual_calibration.csv")

# Full final-model coefficients, standardized
coeff = []

for annual, df, label in [(False, m, "action"), (True, mth, "class")]:
    tr = df[df[label].notna()]

    for name, cols in [("core", CORE), ("macro", MAC), ("policy_only", POL)]:
        est = estimator(name).fit(tr[cols], tr[label])
        lr = est[-1]

        for c, coefs in zip(lr.classes_, lr.coef_):
            coeff.extend(
                dict(
                    horizon="12 months" if annual else "next decision",
                    model=name,
                    category=c,
                    variable=k,
                    coefficient=float(a),
                )
                for k, a in zip(cols, coefs)
            )

pd.DataFrame(coeff).to_csv(OUT / "coefficients.csv", index=False)
hashes = (
    json.loads((OUT / "metadata.json").read_text())["source_hashes"]
    if REPLAY
    else {
        n: hashlib.sha256(raw(n).read_bytes()).hexdigest()
        for n in [
            "underlying.xls",
            "gdp.xls",
            "unemployment.xls",
            "archive.xlsx",
            "decision.html",
        ]
    }
)
meta = dict(
    asof=str(ASOF.date()),
    decisions=len(m),
    actions=m.action.value_counts().to_dict(),
    monthly=len(mth),
    matured_annual=int(mth["class"].notna().sum()),
    vintages=len(v),
    start_vintage=str(v.vintage.min()),
    end_vintage=str(v.vintage.max()),
    fallbacks=int(v.fallback.sum()),
    max_age=int(m.vintage_age.max()),
    source_hashes=hashes,
    features=MAC,
)
(OUT / "metadata.json").write_text(json.dumps(meta, indent=2))

print(json.dumps(meta, indent=2))
print("\nMeeting metrics\n", mm[mm.period == "all"].to_string(index=False))
print("\nAnnual metrics\n", am[am.period == "all"].to_string(index=False))
print("\nForecast\n", f.to_string(index=False))
