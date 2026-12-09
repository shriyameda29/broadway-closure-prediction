import os
from pathlib import Path

import numpy as np
import pandas as pd

from db import get_engine
from ingest import RAW_PATH, URL, download_raw, read_grosses

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETAILS_PATH = PROJECT_ROOT / "data" / "manual" / "show_details.csv"
SHOWS_CSV = PROJECT_ROOT / "data" / "processed" / "shows.csv"   # from src/export_snapshots.py
SNAPSHOT_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"

SHOW_DATE_COLS = ["first_week", "opening_week", "closing_week"]
WEEKLY_FROM = "2009-12-01"   # earliest opening in scope is 2010, so older weeks are never needed

# All candidate features. Which ones the model actually uses is decided later,
# in the feature EDA notebook.
FEATURES = [
    # sales level
    "avg_gross", "avg_capacity", "pct_potential", "market_share",
    # sales trend
    "gross_slope", "capacity_slope", "gross_std",
    # pricing
    "avg_ticket", "avg_top_ticket", "discount_ratio",
    # show and theatre facts
    "theatre_seats", "preview_weeks", "is_musical", "revival", "opening_month", "n_perf_weeks",
]


def slope(x, y):
    """Trend: how much y changes per week (slope of a straight line through the points)."""
    ok = x.notna() & y.notna()
    if ok.sum() < 2:
        return np.nan
    return np.polyfit(x[ok], y[ok], 1)[0]


# ---- Data loading: Postgres, or CSV files when there is no database ----------
# Set USE_DB=0 to force the CSV files. Otherwise Postgres is used if it can be reached.
# Both paths return the same columns, types and values (checked when this was added).

def connect():
    """Return a database engine, or None to use the CSV files instead."""
    if os.getenv("USE_DB") == "0":
        print("data source: CSV files (USE_DB=0)")
        return None
    try:
        engine = get_engine()
        with engine.connect():
            pass
    except Exception as err:   # no server, no .env, missing driver, ... -> fall back
        print(f"data source: CSV files (database not reachable: {type(err).__name__})")
        return None
    print("data source: Postgres")
    return engine


def load_shows(engine):
    """The cleaned shows table (one row per run), in the order clean.py wrote it."""
    if engine is not None:
        shows = pd.read_sql("SELECT * FROM shows", engine)
    else:
        shows = pd.read_csv(SHOWS_CSV, parse_dates=SHOW_DATE_COLS)
    # Same date type on both paths (the CSV parser would otherwise pick its own).
    for col in SHOW_DATE_COLS:
        shows[col] = shows[col].astype("datetime64[us]")
    return shows


def load_weekly(engine):
    """Weekly grosses from Dec 2009 on (enough for every run in scope)."""
    if engine is not None:
        weekly = pd.read_sql(f"SELECT * FROM weekly_grosses WHERE week_ending >= '{WEEKLY_FROM}'",
                             engine, parse_dates=["week_ending"])
    else:
        download_raw(URL, RAW_PATH)    # skips if data/raw/grosses.csv is already there
        weekly = read_grosses(RAW_PATH)   # same type conversions as the database load
        weekly = weekly[weekly["week_ending"] >= WEEKLY_FROM].reset_index(drop=True)
    weekly["week_ending"] = weekly["week_ending"].astype("datetime64[us]")
    # Postgres doesn't guarantee row order, so sort to make both paths return identical frames.
    return weekly.sort_values(["week_ending", "show"]).reset_index(drop=True)


def window_weeks(runs, weekly):
    """Weekly rows in weeks 1-8 after opening (dark weeks dropped), with week_num 1-8."""
    # weekly_grosses has no run_id, so match on show name + the 8-week date window.
    weeks = runs[["run_id", "show", "opening_week"]].merge(weekly, on="show")
    week8_end = weeks["opening_week"] + pd.Timedelta(days=49)   # week 1 = opening week
    weeks = weeks[(weeks["week_ending"] >= weeks["opening_week"]) &
                  (weeks["week_ending"] <= week8_end)]
    weeks = weeks[weeks["performances"] > 0]                     # skip dark weeks
    assert not weeks.duplicated(["run_id", "week_ending"]).any(), "a week matched two runs"

    weeks = weeks.copy()
    weeks["week_num"] = (weeks["week_ending"] - weeks["opening_week"]).dt.days // 7 + 1
    return weeks.sort_values(["run_id", "week_num"])


def build_features():
    engine = connect()

    # ---- 1. Load the data -------------------------------------------------
    shows = load_shows(engine)
    details = pd.read_csv(DETAILS_PATH, usecols=["run_id", "type", "revival", "limited_run"])
    weekly = load_weekly(engine)

    # ---- 2. Choose which shows to model -----------------------------------
    df = shows.merge(details, on="run_id")
    assert len(df) == len(shows) == len(details), "run_ids don't match between shows and show_details.csv"

    print("All runs (opened 2010 to Mar 2019):", len(df))
    df = df[df["limited_run"] == 0]
    print("  after removing limited runs:     ", len(df))
    df = df[df["type"] != "special"]
    print("  after removing specials:         ", len(df))
    df = df[df["closed_before_week8"] == 0]
    print("  after removing week-8 closers:   ", len(df))

    # ---- 3. Get each show's weeks 1-8 -------------------------------------
    weeks = window_weeks(df, weekly)

    # Weekly ratios (their denominators change every week, so average them per week).
    weeks["pct_potential"] = weeks["weekly_gross"] / weeks["potential_gross"].replace(0, np.nan)
    weeks["market_share"] = weeks["weekly_gross"] / weeks["weekly_gross_overall"].replace(0, np.nan)

    # ---- 4. Summarize each show's weeks into one row ----------------------
    by_show = weeks.groupby("run_id")
    feats = by_show.agg(
        avg_gross=("weekly_gross", "mean"),
        avg_capacity=("pct_capacity", "mean"),
        avg_ticket=("avg_ticket_price", "mean"),
        avg_top_ticket=("top_ticket_price", "mean"),
        theatre_seats=("seats_in_theatre", "median"),
        pct_potential=("pct_potential", "mean"),
        market_share=("market_share", "mean"),
        gross_std=("weekly_gross", "std"),
        n_perf_weeks=("weekly_gross", "size"),
    )

    # Features built from the summaries above
    feats["discount_ratio"] = feats["avg_ticket"] / feats["avg_top_ticket"]

    # Trends: slope against the real week numbers (a dark week leaves a gap)
    feats["gross_slope"] = by_show.apply(
        lambda w: slope(w["week_num"], w["weekly_gross"]), include_groups=False)
    feats["capacity_slope"] = by_show.apply(
        lambda w: slope(w["week_num"], w["pct_capacity"]), include_groups=False)

    # ---- 5. Join features to the show list and add simple columns ---------
    df = df.merge(feats, left_on="run_id", right_index=True, how="left")
    df["opening_year"] = df["opening_week"].dt.year
    df["opening_month"] = df["opening_week"].dt.month
    df["is_musical"] = (df["type"] == "musical").astype(int)
    df["revival"] = df["revival"].astype(int)
    df["n_perf_weeks"] = df["n_perf_weeks"].fillna(0).astype(int)

    # Keep only identifiers, features and the label.
    # (closing_week, run_weeks, still_running, etc. are left out on purpose: they reveal the answer.)
    columns = (["run_id", "show", "opening_week", "opening_year"]
               + FEATURES + ["early_close"])
    return df[columns].reset_index(drop=True)


if __name__ == "__main__":
    df = build_features()
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SNAPSHOT_PATH, index=False)
    print(f"\nSaved {len(df)} rows to {SNAPSHOT_PATH.relative_to(PROJECT_ROOT)}")

    print("\nearly_close balance:")
    print(df["early_close"].value_counts())
    print("\nMissing values per column:")
    print(df.isna().sum()[df.isna().sum() > 0])
    print("\nCandidate features:")
    print(df[FEATURES].describe().T.round(3))