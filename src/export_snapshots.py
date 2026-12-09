"""Export the cleaned `shows` table to data/processed/shows.csv.

The CSV is committed so the project runs without PostgreSQL (see the fallback in
src/features.py). Re-run this after src/clean.py whenever the shows table changes:
    python src/export_snapshots.py
"""
from pathlib import Path

import pandas as pd

from db import get_engine  # works because running src/export_snapshots.py puts src/ on sys.path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHOWS_CSV = PROJECT_ROOT / "data" / "processed" / "shows.csv"


def main() -> None:
    # Keep the table's own row order (clean.py writes it sorted by opening_week). Row order
    # flows through to build_features(), and SGD training in 03_models depends on it.
    shows = pd.read_sql("SELECT * FROM shows", get_engine())
    SHOWS_CSV.parent.mkdir(parents=True, exist_ok=True)
    # Dates are written as YYYY-MM-DD; features.load_shows() parses them back.
    shows.to_csv(SHOWS_CSV, index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(shows)} rows to {SHOWS_CSV.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
