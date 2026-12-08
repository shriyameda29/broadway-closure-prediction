"""Build the `shows` table (one row per production run) from weekly_grosses.

Run from anywhere:  python src/clean.py
"""
from pathlib import Path

import pandas as pd

from db import get_engine  # works because running src/clean.py puts src/ on sys.path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETAILS_PATH = PROJECT_ROOT / "data" / "manual" / "show_details.csv"
TABLE = "shows"

# Run-splitting rule (see CLAUDE.md > Definitions).
LONG_GAP_WEEKS = 26   # a gap longer than this always starts a new run
SHORT_GAP_WEEKS = 4   # a gap longer than this starts a new run if the show returns in previews

OPEN_FROM = pd.Timestamp("2010-01-01")
OPEN_TO = pd.Timestamp("2019-03-01")  # latest opening with a full 52 weeks before 2020-03-01


def load_weekly(engine) -> pd.DataFrame:
    df = pd.read_sql(
        "SELECT show, theatre, week_ending, performances, previews FROM weekly_grosses",
        engine,
        parse_dates=["week_ending"],  # DATE column arrives as Python dates otherwise
    )
    return df.sort_values(["show", "week_ending"]).reset_index(drop=True)


def slugify(s: pd.Series) -> pd.Series:
    """'Dr. Seuss' How the Grinch...' -> 'dr-seuss-how-the-grinch...'"""
    return (s.str.lower()
             .str.replace(r"[^a-z0-9]+", "-", regex=True)
             .str.strip("-"))


def assign_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Add gap_weeks, new_run, run_number and run_id columns."""
    df = df.copy()
    df["gap_weeks"] = df.groupby("show")["week_ending"].diff().dt.days / 7
    returns_in_previews = (df["performances"] == 0) & (df["previews"] > 0)
    df["new_run"] = (
        df["gap_weeks"].isna()                      # first row of a title
        | (df["gap_weeks"] > LONG_GAP_WEEKS)
        | ((df["gap_weeks"] > SHORT_GAP_WEEKS) & returns_in_previews)
    )
    # Cumulative count of run starts within a title = 1, 2, 3...
    df["run_number"] = df.groupby("show")["new_run"].cumsum().astype(int)
    first_week = df.groupby(["show", "run_number"])["week_ending"].transform("min")
    # Readable, stable ID (unlike a row counter, it does not shift when filters change),
    # so hand-coded rows in show_details.csv stay attached to the right run.
    df["run_id"] = slugify(df["show"]) + "_" + first_week.dt.strftime("%Y%m%d")
    return df


def summarize_runs(df: pd.DataFrame, last_data_week: pd.Timestamp) -> pd.DataFrame:
    """One row per run with the dates, counts and label."""
    # Opening/closing only look at weeks with regular performances; NaT if there were none.
    perf_week = df["week_ending"].where(df["performances"] > 0)
    df = df.assign(perf_week=perf_week)

    runs = df.groupby("run_id").agg(
        show=("show", "first"),
        run_number=("run_number", "first"),
        n_theatres=("theatre", "nunique"),
        first_week=("week_ending", "min"),
        last_week=("week_ending", "max"),
        opening_week=("perf_week", "min"),
        closing_week=("perf_week", "max"),
    ).reset_index()
    # theatre = where the show played in its opening week (the 8-week feature window
    # starts there). Only Peter Pan 1998-99 changes theatre mid-run (outside our window).
    opening_rows = df[df["week_ending"] == df.groupby("run_id")["perf_week"].transform("min")]
    runs["theatre"] = runs["run_id"].map(opening_rows.set_index("run_id")["theatre"])
    multi = runs.loc[runs["n_theatres"] > 1, "run_id"].tolist()
    if multi:
        print(f"Note: runs that change theatre mid-run (theatre = opening theatre): {multi}")

    # preview_weeks: weeks strictly before opening with previews > 0. The opening week
    # itself is not counted, even if it also had some previews.
    df = df.merge(runs[["run_id", "opening_week"]], on="run_id")
    is_preview = (df["week_ending"] < df["opening_week"]) & (df["previews"] > 0)
    runs["preview_weeks"] = (runs["run_id"].map(is_preview.groupby(df["run_id"]).sum())
                             .astype(int))

    # Count both ends: opening and closing in the same week = 1 week.
    runs["run_weeks"] = (runs["closing_week"] - runs["opening_week"]).dt.days / 7 + 1
    runs["still_running"] = (runs["last_week"] == last_data_week).astype(int)
    runs["early_close"] = (runs["run_weeks"] < 52).astype(int)
    runs["closed_before_week8"] = (runs["run_weeks"] < 8).astype(int)
    return runs.drop(columns=["n_theatres", "last_week"])


def filter_runs(runs: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop runs that never opened, keep 2010-01-01 .. 2019-03-01 openings."""
    never_opened = runs["opening_week"].isna()
    in_window = runs["opening_week"].between(OPEN_FROM, OPEN_TO)
    kept = runs[in_window].copy()
    kept["run_weeks"] = kept["run_weeks"].astype(int)
    n_never_opened_in_window = int(
        (never_opened & runs["first_week"].between(OPEN_FROM, OPEN_TO)).sum())
    return kept.sort_values("opening_week").reset_index(drop=True), n_never_opened_in_window


def export_details(kept: pd.DataFrame, path: Path) -> None:
    """Write the hand-coding template, but never overwrite an existing file."""
    if path.exists():
        print(f"\n{path.relative_to(PROJECT_ROOT)} exists, not overwriting.")
        existing = pd.read_csv(path)
        missing = sorted(set(kept["run_id"]) - set(existing["run_id"]))
        extra = sorted(set(existing["run_id"]) - set(kept["run_id"]))
        if missing:
            print(f"  {len(missing)} run_ids in shows are missing from the CSV: {missing}")
        if extra:
            print(f"  {len(extra)} run_ids in the CSV are no longer in shows: {extra}")
        return
    out = kept[["run_id", "show", "opening_week"]].copy()
    out["opening_week"] = out["opening_week"].dt.strftime("%Y-%m-%d")
    for col in ["type", "revival", "limited_run"]:
        out[col] = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"\nWrote {path.relative_to(PROJECT_ROOT)} ({len(out)} rows to hand-code)")


def print_summary(weekly: pd.DataFrame, runs: pd.DataFrame, kept: pd.DataFrame,
                  n_dropped: int) -> None:
    print("\n=== Borderline gaps (5-52 weeks) and the split decision ===")
    gaps = weekly[(weekly["gap_weeks"] > SHORT_GAP_WEEKS) & (weekly["gap_weeks"] <= 52)]
    print(gaps.assign(decision=gaps["new_run"].map({True: "NEW RUN", False: "same run"}))
              [["show", "week_ending", "gap_weeks", "performances", "previews", "decision"]]
              .to_string(index=False))

    multi_all = (runs.groupby("show").size() > 1).sum()
    titles_kept = set(kept["show"])
    multi_kept = (runs[runs["show"].isin(titles_kept)].groupby("show").size() > 1).sum()
    print("\n=== Runs ===")
    print(f"All data: {len(runs)} runs from {runs['show'].nunique()} titles; "
          f"{multi_all} titles have multiple runs")
    print(f"Kept titles (opened 2010-01-01..2019-03-01) with multiple runs in the full data: "
          f"{multi_kept}")
    print(f"Runs in window that never had performances (closed in previews), dropped: "
          f"{n_dropped}")
    print(f"Runs kept: {len(kept)}")

    print("\n=== early_close balance ===")
    counts = kept["early_close"].value_counts().sort_index()
    for k, v in counts.items():
        print(f"  early_close={k}: {v} ({v / len(kept):.1%})")

    print(f"\nclosed_before_week8: {kept['closed_before_week8'].sum()}")
    print(f"still_running on 2020-03-01: {kept['still_running'].sum()}")

    print("\n=== Runs per opening year ===")
    by_year = (kept.assign(year=kept["opening_week"].dt.year)
                   .groupby("year")["early_close"].agg(runs="size", early_close="sum"))
    print(by_year.to_string())


def main() -> None:
    engine = get_engine()
    weekly = assign_runs(load_weekly(engine))
    last_data_week = weekly["week_ending"].max()
    runs = summarize_runs(weekly, last_data_week)
    assert runs["run_id"].is_unique
    kept, n_dropped = filter_runs(runs)

    kept.to_sql(TABLE, engine, if_exists="replace", index=False)
    print(f"Wrote {len(kept)} rows to table {TABLE}")
    export_details(kept, DETAILS_PATH)
    print_summary(weekly, runs, kept, n_dropped)


if __name__ == "__main__":
    main()
