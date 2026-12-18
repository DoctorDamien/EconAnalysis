"""
Capture current dated ABS releases, selected values and data provenance.
"""

import datetime as dt
import hashlib
import io
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from collect_abs import get, num
from lxml import html
from monitor import append

BASE = "https://www.abs.gov.au/statistics/"
SOURCES = {
    "cpi": BASE
    + (
        "economy/price-indexes-and-inflation/"
        "consumer-price-index-australia/latest-release"
    ),
    "gdp": BASE
    + (
        "economy/national-accounts/"
        "australian-national-accounts-national-income-"
        "expenditure-and-product/latest-release"
    ),
    "wpi": BASE
    + (
        "economy/price-indexes-and-inflation/"
        "wage-price-index-australia/latest-release"
    ),
    "vacancies": BASE + "labour/jobs/job-vacancies-australia/latest-release",
    "spending": BASE
    + "economy/finance/monthly-household-spending-indicator/latest-release",
}
SPECS = {
    "cpi": (
        ["All groups CPI (%)", "Trimmed mean (%)"],
        ["headline_yoy_pct", "trimmed_mean_yoy_pct"],
    ),
    "gdp": (
        ["Quarterly growth (%)", "Through the year (%)"],
        ["real_gdp_qoq_pct", "real_gdp_yoy_pct"],
    ),
    "wpi": (["Quarterly (%)", "Annual (%)"], ["wpi_qoq_pct", "wpi_yoy_pct"]),
    "vacancies": (["Job vacancies ('000)"], ["vacancies_thousands"]),
    "spending": (
        ["Monthly (%)", "Through the year (%)"],
        ["nominal_spending_mom_pct", "nominal_spending_yoy_pct"],
    ),
}


def parse_macro(k, b, url):
    tree = html.fromstring(b)

    def fields(name):
        return tree.xpath(
            f"//*[normalize-space(text())='{name}']"
            "/following-sibling::*[1]/text()"
        )

    release = pd.to_datetime(fields("Released")[0].strip(), dayfirst=True)
    ref = pd.to_datetime(
        fields("Reference period")[0].strip().replace("Quarter", "").strip(),
        format="%B %Y",
    ).to_period("M")
    cols, names = SPECS[k]

    for t in pd.read_html(io.StringIO(b.decode())):
        if not set(cols).issubset(t.columns):
            continue

        # Select only current reference period, not simply the final
        # row.
        for i in range(len(t) - 1, -1, -1):
            label = str(t.iloc[i, 0])

            try:
                p = pd.to_datetime(
                    label, format="%b-%Y" if len(label) > 6 else "%b-%y"
                ).to_period("M")
            except ValueError:
                continue

            if p != ref:
                continue

            vals = {n: num(t.iloc[i][c]) for c, n in zip(cols, names)}

            if any(v is None for v in vals.values()):
                continue

            return {
                "series": k,
                "reference_period": str(ref),
                "release_date": str(release.date()),
                "available_date": str((release + pd.Timedelta(days=1)).date()),
                "source_url": url,
                "source_sha256": hashlib.sha256(b).hexdigest(),
                "values": vals,
            }

    raise ValueError("Expected date and table columns unavailable")


def main():
    now = dt.datetime.now(dt.timezone.utc)
    day = now.astimezone(ZoneInfo("Australia/Sydney")).date()
    directory = Path(__file__).parent

    for k, u in SOURCES.items():
        try:
            b, url = get(u)
            row = parse_macro(k, b, url)

            if pd.Timestamp(row["release_date"]).date() > day:
                raise ValueError("future release")

            row["retrieved_at"] = now.isoformat()
            row["value_hash"] = hashlib.sha256(
                json.dumps(row["values"], sort_keys=True).encode()
            ).hexdigest()
            append(
                directory / "macro_releases.jsonl",
                row,
                ["series", "reference_period", "release_date", "value_hash"],
            )
            print(k, row["values"])
        except Exception as e:
            print(k, e)
            append(
                directory / "collection_errors.jsonl",
                {"date": str(day), "source": k, "error": str(e)},
                ["date", "source", "error"],
            )


if __name__ == "__main__":
    main()
