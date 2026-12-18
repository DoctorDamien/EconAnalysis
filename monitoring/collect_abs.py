"""Collect release-dated ABS labour tables; fail closed on changed schemas.
Historical pages may be corrected by ABS; these are archived release editions,
not independently timestamped captures from the original publication moment.
"""

import argparse
import concurrent.futures
import hashlib
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from lxml import html

ROOT = Path(__file__).parent
BASE = (
    "https://www.abs.gov.au/statistics/labour/"
    "employment-and-unemployment/labour-force-australia/"
)
FIELDS = {
    "Employed people": "employment",
    "Employment to population ratio": "employment_population",
    "Unemployment rate": "unemployment",
    "Underemployment rate": "underemployment",
    "Participation rate": "participation",
    "Monthly hours worked in all jobs": "hours_million",
}


def get(url):
    with urllib.request.urlopen(url, timeout=25) as r:
        return r.read(), r.geturl()


def num(x):
    match = re.search(r"[-−]?\d[\d,]*(?:\.\d+)?", str(x))
    return (
        float(match.group().replace(",", "").replace("−", "-"))
        if match
        else None
    )


def parse(b, url):
    tree = html.fromstring(b)
    labs = tree.xpath(
        "//*[normalize-space(text())='Released']"
        "/following-sibling::*[1]/text()"
    )

    if not labs:
        raise ValueError("No release date")

    release = pd.to_datetime(labs[0].strip(), dayfirst=True)
    ref = tree.xpath(
        "//*[normalize-space(text())='Reference period']"
        "/following-sibling::*[1]/text()"
    )

    if not ref:
        raise ValueError("No reference period")

    period = pd.to_datetime(ref[0].strip(), format="%B %Y").to_period("M")
    tabs = pd.read_html(io.StringIO(b.decode()))

    for t in tabs:
        keys = (
            t.iloc[:, 0]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        # Early editions put trend plus seasonally adjusted rows inside
        # one table.
        if (
            keys.str.lower().eq("seasonally adjusted").any()
            and len(t.columns) >= 6
        ):
            idx = keys[keys.str.lower().eq("seasonally adjusted")].index[0]
            t = t.loc[idx + 1:].iloc[:, 1:].reset_index(drop=True)
            keys = (
                t.iloc[:, 0]
                .astype(str)
                .str.strip()
                .str.replace(r"\s+", " ", regex=True)
            )

        required = set(FIELDS) - {"Employment to population ratio"}

        if required.issubset(set(keys)) and len(t.columns) >= 3:
            if not any(
                period.strftime(fmt).lower() in str(t.columns[2]).lower()
                for fmt in ["%b-%y", "%b %y", "%b %Y", "%b-%Y", "%B %Y"]
            ):
                continue

            values = {
                FIELDS[k]: (
                    num(t.loc[keys.eq(k)].iloc[0, 2])
                    if keys.eq(k).any()
                    else None
                )
                for k in FIELDS
            }

            if any(values[FIELDS[k]] is None for k in required):
                continue

            # Growth rates supplied in modern table; in older editions
            # use same-release
            # previous month value for hours mom, and explicit yearly %
            # values if labelled.
            for k, field in [
                ("Employed people", "employment_yoy_pct"),
                ("Monthly hours worked in all jobs", "hours_yoy_pct"),
            ]:
                cell = t.loc[keys.eq(k)].iloc[0, -1]
                values[field] = num(cell) if "%" in str(cell) else None

            hrs = t.loc[keys.eq("Monthly hours worked in all jobs")].iloc[0]
            prev = num(hrs.iloc[1])
            cur = num(hrs.iloc[2])
            values["hours_mom_pct"] = (
                num(hrs.iloc[4])
                if len(t.columns) >= 7
                else (100 * (cur / prev - 1) if prev and cur else None)
            )
            return {
                "reference_period": str(period),
                "release_date": str(release.date()),
                "available_date": str((release + pd.Timedelta(days=1)).date()),
                "source_url": url,
                "source_sha256": hashlib.sha256(b).hexdigest(),
                **values,
            }

    raise ValueError("Unsupported table schema")


def collect(period):
    url = BASE + period.strftime("%b-%Y").lower()

    try:
        b, final = get(url)
        row = parse(b, final)

        if row["reference_period"] != str(period):
            raise ValueError("wrong reference period")

        return row, None
    except Exception as e:
        return None, {
            "reference_period": str(period),
            "url": url,
            "error": str(e),
        }


def run(start, end, out):
    periods = pd.period_range(start, end, freq="M")

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as e:
        results = list(e.map(collect, periods))

    rows = [r for r, err in results if r]
    errors = [err for r, err in results if err]

    if not rows:
        raise RuntimeError(f"No valid release data: {errors}")

    pd.DataFrame(rows).sort_values("reference_period").to_csv(out, index=False)
    out.with_suffix(".errors.json").write_text(json.dumps(errors, indent=2))
    print(
        f"{len(rows)}/{len(periods)} archived releases parsed; "
        f"{len(errors)} unresolved"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-01")
    p.add_argument("--end", default="2026-11")
    p.add_argument("--out", type=Path, default=ROOT / "labour_vintages.csv")
    a = p.parse_args()
    run(a.start, a.end, a.out)
