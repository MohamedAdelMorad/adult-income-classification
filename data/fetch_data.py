#!/usr/bin/env python3
"""Fetch the UCI Adult training split and add the header used by this project.

Run from any directory with `python data/fetch_data.py`. The raw source rows
are kept byte-for-byte after the header line; the project expects the 32,561-row
training split (`adult.data`), not `adult.test` or the combined 48,842-row file.
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
from urllib.request import Request, urlopen

SOURCE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
EXPECTED_ROWS = 32_561
COLUMNS = (
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
)
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "raw" / "adult_raw.csv"


def download() -> bytes:
    request = Request(SOURCE_URL, headers={"User-Agent": "adult-income-classification dataset fetcher"})
    with urlopen(request, timeout=30) as response:
        raw = response.read(10 * 1024 * 1024 + 1)
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError("The UCI response is larger than expected; refusing to write it.")
    if not raw:
        raise ValueError("The UCI response was empty.")

    text = raw.decode("utf-8")
    rows = [line for line in text.splitlines() if line.strip()]
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} adult.data rows, got {len(rows)}. "
            "The upstream file may have changed; no output was written."
        )
    first = next(csv.reader(io.StringIO(rows[0])))
    if len(first) != len(COLUMNS) or not first[0].strip().isdigit():
        raise ValueError("The UCI response does not match the expected headerless Adult data format.")
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="output CSV path (default: data/raw/adult_raw.csv)")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing output file")
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if output.exists() and not args.force:
        print(f"Already present: {output} (use --force to replace it)")
        return 0

    raw = download()
    output.parent.mkdir(parents=True, exist_ok=True)
    header = (",".join(COLUMNS) + "\n").encode("utf-8")
    payload = header + raw.rstrip(b"\r\n") + b"\n"
    temp = output.with_name(output.name + ".tmp")
    try:
        temp.write_bytes(payload)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)

    print(f"Wrote {EXPECTED_ROWS} rows to {output}")
    print(f"Source: {SOURCE_URL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
