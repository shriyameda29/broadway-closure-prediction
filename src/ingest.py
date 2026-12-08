"""Download the TidyTuesday Broadway grosses data and load it into Postgres.

Run from anywhere:  python src/ingest.py
"""
from pathlib import Path

import pandas as pd
import requests
from sqlalchemy import text
from sqlalchemy.types import Date, Double, Integer

from db import get_engine  # works because running src/ingest.py puts src/ on sys.path

URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
       "main/data/2020/2020-04-28/grosses.csv")
# Build paths from this file's location so the script works from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "grosses.csv"
TABLE = "weekly_grosses"

# Explicit column types. Without these, pandas guesses per column, and some
# numeric columns (potential_gross, top_ticket_price) ended up stored as TEXT.
FLOAT_COLS = ["weekly_gross_overall", "weekly_gross", "potential_gross",
              "avg_ticket_price", "top_ticket_price", "pct_capacity"]   # money / percent
INT_COLS = ["week_number", "seats_sold", "seats_in_theatre",
            "performances", "previews"]                                   # counts
SQL_TYPES = {"week_ending": Date(),
             **{c: Double() for c in FLOAT_COLS},
             **{c: Integer() for c in INT_COLS}}


def download_raw(url: str, path: Path) -> None:
    """Download the CSV unless it is already on disk."""
    if path.exists():
        print(f"{path.relative_to(PROJECT_ROOT)} already downloaded, skipping")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()  # fail loudly instead of saving an error page as CSV
    # Write to a temp file and rename, so an interrupted download never leaves a
    # partial grosses.csv that later runs would mistakenly skip.
    tmp = path.with_suffix(".csv.part")
    tmp.write_bytes(resp.content)
    tmp.replace(path)
    print(f"Saved {path.relative_to(PROJECT_ROOT)}")


def read_grosses(path: Path) -> pd.DataFrame:
    """Read the raw CSV. No cleaning here; that happens in clean.py."""
    # The file was exported from R, which writes missing values as "NA".
    df = pd.read_csv(path, na_values=["NA"], parse_dates=["week_ending"])
    # errors="raise": any non-numeric text stops the load instead of becoming NaN.
    for col in FLOAT_COLS + INT_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise")
    # INTEGER columns can't hold NaN, so check before loading.
    missing = df[INT_COLS].isna().sum()
    if missing.any():
        raise ValueError(f"Missing values in integer columns:\n{missing[missing > 0]}")
    return df


def load_to_postgres(df: pd.DataFrame, engine, table: str) -> None:
    """Replace the table with the DataFrame (re-running never duplicates rows)."""
    # method="multi" + chunksize batch many rows per INSERT, which is much faster.
    df.to_sql(table, engine, if_exists="replace", index=False,
              chunksize=10_000, method="multi", dtype=SQL_TYPES)


def main() -> None:
    download_raw(URL, RAW_PATH)
    df = read_grosses(RAW_PATH)
    engine = get_engine()
    load_to_postgres(df, engine, TABLE)

    # Check against the database itself, not the DataFrame, to confirm the load worked.
    with engine.connect() as conn:
        n, first, last = conn.execute(text(
            f"SELECT COUNT(*), MIN(week_ending), MAX(week_ending) FROM {TABLE}"
        )).one()
    print(f"{TABLE}: {n:,} rows, week_ending {first:%Y-%m-%d} to {last:%Y-%m-%d}")


if __name__ == "__main__":
    main()
