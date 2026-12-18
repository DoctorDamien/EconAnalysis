"""
Download official public sources. Defaults to preserving local
snapshots.
"""

import argparse
import concurrent.futures
import hashlib
import pathlib
import time
import urllib.request

root = pathlib.Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--refresh", action="store_true")
args = p.parse_args()
base = "https://www.rba.gov.au/statistics/"
urls = {
    "underlying.xls": base + "xls/underlying-inflation-by-horizon.xls",
    "gdp.xls": base + "xls/gdp-by-horizon.xls",
    "unemployment.xls": base + "xls/unemployment-rate-by-horizon.xls",
    "archive.xlsx": base + "xls/smp-forecast-archive.xlsx",
    "decision.html": base + "cash-rate/",
}


def get(item):
    k, u = item
    dest = root / k

    if not dest.exists() or args.refresh:
        for i in range(3):
            try:
                with urllib.request.urlopen(u, timeout=40) as r:
                    data = r.read()

                assert (
                    (
                        k.endswith(".xls")
                        and data[:4] == bytes.fromhex("d0cf11e0")
                    )
                    or (k.endswith(".xlsx") and data[:2] == b"PK")
                    or (k.endswith(".html") and b"Cash Rate" in data)
                )
                dest.write_bytes(data)
                break
            except Exception:
                if i == 2:
                    raise

                time.sleep(1 + i)

    print(k, hashlib.sha256(dest.read_bytes()).hexdigest())


with concurrent.futures.ThreadPoolExecutor(max_workers=5) as e:
    list(e.map(get, urls.items()))
