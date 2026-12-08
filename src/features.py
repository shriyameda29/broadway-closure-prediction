"""Build the modeling dataset: one row per run, using only weeks 1-8 after opening.

Features are computed on demand (not stored in Postgres):
    from features import build_features
    df = build_features()

Run as a script to save a snapshot and print checks:
    python src/features.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from db import get_engine  # works because running src/features.py puts src/ on sys.path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETAILS_PATH = PROJECT_ROOT / "data" / "manual" / "show_details.csv"
SNAPSHOT_PATH = PROJECT_ROOT / "data" / "processed" / "features.csv"

# Week 8 ends 49 days after the opening week (week 1 = opening week itself).
WINDOW_DAYS = 49

NUMERIC_COLS = ["week_number", "weekly_gross_overall", "weekly_gross", "potential_gross",
                "avg_ticket_price", "top_ticket_price", "seats_sold", "seats_in_theatre",
                "pct_capacity", "performances", "previews"]

ID_COLS = ["run_id", "show", "opening_week", "opening_year"]
LABEL = "early_close"
MODEL_FEATURES = ["avg_gross", "gross_slope", "avg_capacity", "discount_ratio",
                  "theatre_seats", "preview_weeks", "is_musical", "revival"]
EXTRA_FEATURES = ["pct_potential", "avg_ticket", "avg_top_ticket", "avg_seats_sold",
                  "capacity_slope", "gross_change_w1_w8", "gross_std", "market_share",
                  "opening_month", "n_perf_weeks"]


def load_inputs(engine):
    shows = pd.read_sql("SELECT * FROM shows", engine,
                        parse_dates=["first_week", "opening_week", "closing_week"])
    # Only the hand-coded label columns; metadata (source, confidence, notes) is never used.
    details = pd.read_csv(DETAILS_PATH,
                          usecols=["run_id", "type", "revival", "limited_run"])
    # Earliest opening in scope is 2010, so older weeks are never needed.
    weekly = pd.read_sql(
        "SELECT * FROM weekly_grosses WHERE week_ending >= '2009-12-01'",
        engine, parse_dates=["week_ending"],
    )
    # Types are fixed at ingest; fail here if that ever regresses.
    bad = [c for c in NUMERIC_COLS if not is_numeric_dtype(weekly[c])]
    if bad:
        raise TypeError(f"weekly_grosses columns not numeric: {bad} (re-run src/ingest.py)")
    return shows, details, weekly


def select_population(shows, details):
    missing = set(shows["run_id"]) ^ set(details["run_id"])
    if missing:
        raise ValueError(f"run_ids in only one of shows / show_details.csv: {sorted(missing)}")
    df = shows.merge(details, on="run_id", how="inner", validate="one_to_one")
    blank = df[["type", "revival", "limited_run"]].isna().any(axis=1)
    if blank.any():
        raise ValueError(f"Blank hand-coded fields for: {df.loc[blank, 'run_id'].tolist()}")

    print(f"Runs opened 2010-01 to 2019-03:   {len(df)}")
    df = df[df["limited_run"] == 0]
    print(f"  after excluding limited runs:   {len(df)}")
    df = df[df["type"] != "special"]
    print(f"  after excluding specials:       {len(df)}")
    df = df[df["closed_before_week8"] == 0]
    print(f"  after excluding week-8 closers: {len(df)}")
    return df.reset_index(drop=True)


def window_rows(pop, weekly):
    """Weekly rows in weeks 1-8 of each run, with week_idx 1..8."""
    # weekly_grosses has no run_id, so match on show + date window. Two runs of
    # one title can't both fall in the same 8-week window (a new run needs a gap > 4 weeks).
    win = pop[["run_id", "show", "opening_week"]].merge(weekly, on="show")
    win = win[(win["week_ending"] >= win["opening_week"]) &
              (win["week_ending"] <= win["opening_week"] + pd.Timedelta(days=WINDOW_DAYS))]
    if win.duplicated(["run_id", "week_ending"]).any():
        raise ValueError("Duplicate weekly rows within a run's window")
    win = win.copy()
    win["week_idx"] = (win["week_ending"] - win["opening_week"]).dt.days // 7 + 1
    return win


def slope(x, y):
    """Least-squares slope of y on x; NaN if fewer than 2 usable points."""
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 2:
        return np.nan
    return np.polyfit(x[ok], y[ok], 1)[0]


def run_features(g):
    """Features for one run's window rows (dark weeks already removed)."""
    g = g.sort_values("week_idx")
    wk = g["week_idx"].to_numpy(float)
    gross = g["weekly_gross"].to_numpy(float)
    # Per-week ratios; a zero denominator becomes NaN instead of inf.
    pct_pot = g["weekly_gross"] / g["potential_gross"].replace(0, np.nan)
    share = g["weekly_gross"] / g["weekly_gross_overall"].replace(0, np.nan)
    first, last = gross[0], gross[-1]
    return pd.Series({
        "avg_gross": gross.mean(),
        # Slope against real week numbers, so a dark week leaves a gap rather than shifting weeks.
        "gross_slope": slope(wk, gross),
        "avg_capacity": g["pct_capacity"].mean(),
        # Ratio of averages (each mean skips missing weeks).
        "discount_ratio": g["avg_ticket_price"].mean() / g["top_ticket_price"].mean(),
        "theatre_seats": g["seats_in_theatre"].median(),
        # Averages of weekly ratios (denominators change week to week).
        "pct_potential": pct_pot.mean(),
        "market_share": share.mean(),
        "avg_ticket": g["avg_ticket_price"].mean(),
        "avg_top_ticket": g["top_ticket_price"].mean(),
        "avg_seats_sold": g["seats_sold"].mean(),
        "capacity_slope": slope(wk, g["pct_capacity"].to_numpy(float)),
        "gross_change_w1_w8": last / first - 1 if first > 0 else np.nan,
        "gross_std": gross.std(ddof=1) if len(gross) > 1 else np.nan,
        "n_perf_weeks": len(g),
    })


def build_features() -> pd.DataFrame:
    shows, details, weekly = load_inputs(get_engine())
    pop = select_population(shows, details)
    win = window_rows(pop, weekly)
    played = win[win["performances"] > 0]  # average only over weeks with performances

    feats = played.groupby("run_id").apply(run_features, include_groups=False).reset_index()
    df = pop.merge(feats, on="run_id", how="left", validate="one_to_one")

    df["opening_year"] = df["opening_week"].dt.year
    df["opening_month"] = df["opening_week"].dt.month
    df["is_musical"] = (df["type"] == "musical").astype(int)
    df["revival"] = df["revival"].astype(int)
    # A run with no played weeks in the window has no feature row; count it as 0 weeks.
    df["n_perf_weeks"] = df["n_perf_weeks"].fillna(0).astype(int)

    # Explicit column list: drops closing_week, run_weeks, still_running, theatre, etc.
    return df[ID_COLS + MODEL_FEATURES + EXTRA_FEATURES + [LABEL]]


def main() -> None:
    df = build_features()
    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SNAPSHOT_PATH, index=False)
    print(f"\nSaved {SNAPSHOT_PATH.relative_to(PROJECT_ROOT)}: {len(df)} rows x {df.shape[1]} cols")

    print("\nearly_close balance:")
    bal = df[LABEL].value_counts().sort_index()
    print(pd.DataFrame({"n": bal, "pct": (bal / len(df) * 100).round(1)}).to_string())

    print("\nNaN counts per column:")
    print(df.isna().sum().to_string())

    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    print("\nModel features:")
    print(df[MODEL_FEATURES].describe().T.to_string())
    print("\nExtra candidate features:")
    print(df[EXTRA_FEATURES].describe().T.to_string())


if __name__ == "__main__":
    main()
