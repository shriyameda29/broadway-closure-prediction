# Broadway Early-Closure Prediction (CS 439 Intro to Data Science, Fall 2026)

## Goal
Build an early-warning model: using only information available 8 weeks after a
Broadway show's opening night, predict whether it closes within 52 weeks of opening.
Compare ML models against a simple sales-only baseline.
Final report due Dec 9 — prioritize finished, working results over extra features.

## Research question & hypothesis
- Can early sales + show context predict early closure better than a "low sales → closes" rule?
- Hypothesis: sales alone separate obvious hits and flops, but context (show type,
  theatre size, discounting) helps most for shows with mid-range early sales.
  Evaluate results broken down by low / mid / high early sales.

## Data
- data/raw/grosses.csv — TidyTuesday Broadway weekly grosses (originally Playbill), ends March 2020.
  Key columns: week_ending, show, theatre, weekly_gross, avg_ticket_price, top_ticket_price,
  seats_sold, seats_in_theatre, pct_capacity, performances, previews.
- data/manual/show_details.csv — hand-coded from Wikipedia/IBDB:
  show, type (musical/play), revival (0/1), limited_run (0/1).
- Stored in PostgreSQL (Postgres.app, port 5433, database `broadway`).

## Definitions
- Opening week = first week with performances > 0 (earlier weeks are previews).
- Closing week = last week with performances > 0.
- early_close = 1 if the show ran < 52 weeks after opening, else 0.
- Prediction point = 8 weeks after opening.

## Scope / filters
- Include both musicals and plays (show type is a feature).
- Shows that opened 2010 through ~March 2019 (full first year observable).
- Exclude planned limited runs (limited_run = 1).
- Exclude shows whose first year was cut short by the March 2020 shutdown.
- Shows that close before week 8: handle explicitly and document the choice.
- Match show names between grosses and show_details carefully (check for unmatched names).

## Features (first 8 weeks after opening only)
- Avg weekly gross and gross trend (slope)
- Avg pct_capacity
- Discounting: avg_ticket_price / top_ticket_price
- Theatre size (seats_in_theatre)
- Number of preview weeks
- Show type (musical/play), revival (0/1)

## Models & evaluation
- Baseline: rank shows by early gross / capacity.
- Logistic regression and random forest (scikit-learn), tuned with cross-validation.
- Time-based split: train on 2010–2016 openings, validate/test on 2017–2019.
- Metrics: ROC-AUC, precision, recall; report variance across CV folds (small dataset).
- Check class balance; use class_weight='balanced' if needed.

## Out of scope (future work)
SEC Form D financing data, Wikipedia API scraping, Tony Awards, LLM features,
Streamlit dashboard, post-2020 data.

## Stack
- Python in .venv (`source .venv/bin/activate`)
- pandas, SQLAlchemy, psycopg2, scikit-learn, matplotlib/seaborn, python-dotenv
- Credentials in .env (DB_USER, DB_PASSWORD, DB_NAME, DB_HOST, DB_PORT)
- DB helper: src/db.py (`get_engine()`)

## Layout
- data/raw/ — downloaded files (gitignored)
- data/manual/ — hand-coded CSVs (committed)
- sql/ — table definitions
- src/ — ingest.py, clean.py, features.py, models.py
- notebooks/ — EDA and figures
- reports/figures/ — saved charts

## Rules
- Explain your plan before editing; keep changes small and focused on one task.
- No data leakage: features may only use information known 8 weeks after opening.
- Never commit data/raw/ or .env.
- When adding a package, update requirements.txt.
- Explain non-obvious code choices so the student can describe them in the report.
- Do not write prose for the final report — the student writes it.