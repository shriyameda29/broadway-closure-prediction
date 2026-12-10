# Broadway Early-Closure Prediction

CS 439 (Intro to Data Science), Fall 2026 — https://github.com/shriyameda29/broadway-closure-prediction

Using only information available 8 weeks after a Broadway production's opening night (weekly sales, ticket pricing and show type), the project predicts whether the production closes within 52 weeks of opening. A sales-only baseline (early average
% capacity) is compared with models that add context (market share, gross trend, discounting,
musical vs. play), using a time-based split: train on 2010–2016 openings, test on 2017–2018.

## Repository structure

| Path | Contents |
|---|---|
| `src/` | Python scripts: data loading, cleaning, feature building (see below) |
| `notebooks/` | `01_eda`, `02_feature_eda`, `03_models` — run in this order |
| `data/raw/` | `grosses.csv`, the raw weekly grosses (not in the GitHub repo; see Data files) |
| `data/manual/` | `show_details.csv`: hand-coded labels per run (type, revival, limited run). `review_needed.csv`: rows flagged for manual review during labeling |
| `data/processed/` | `shows.csv`: cleaned one-row-per-run table (committed). `features.csv`: optional snapshot from `src/features.py` (not committed) |
| `reports/figures/` | PNG figures saved by the notebooks |

## Quick start (Codebench, no database)

Tested with **Python 3.12.7**.

1. Install packages from the project root:
   ```bash
   pip install -r requirements.txt
   ```
   or from inside a notebook (working directory `notebooks/`):
   ```python
   %pip install -r ../requirements.txt
   ```
2. Open the notebooks from the `notebooks/` folder and run all cells, in order:
   `01_eda.ipynb` → `02_feature_eda.ipynb` → `03_models.ipynb`.
   They expect `notebooks/` to be the working directory, which is Jupyter's default.

**No database is needed.** If PostgreSQL can't be reached, the code switches to the CSV files
by itself and prints `data source: CSV files (...)`. To force CSV mode, set `USE_DB=0` before
starting Jupyter, e.g. `USE_DB=0 jupyter lab`.

**Data files.** CSV mode reads:
- `data/manual/show_details.csv` and `data/processed/shows.csv`, both in the repo.
- `data/raw/grosses.csv`, included in the submitted project folder but not in the GitHub repo
  (`data/raw/` is gitignored). If it is missing, it is downloaded automatically from the
  TidyTuesday GitHub repository on first use, which needs internet access. Without internet,
  copy `grosses.csv` into `data/raw/` by hand.

## Full pipeline (optional, with PostgreSQL)

1. Install PostgreSQL and create the database: `createdb broadway`
   (add `-p <port>` if your server doesn't use the default port).
2. Copy `.env.example` to `.env` and fill in `DB_USER`, `DB_PASSWORD`, `DB_NAME`, `DB_HOST`,
   `DB_PORT`.
3. Run from the project root:
   ```bash
   python src/ingest.py            # download grosses.csv (if missing) and load the weekly_grosses table
   python src/clean.py             # split titles into runs and write the shows table
   python src/export_snapshots.py  # write data/processed/shows.csv from the shows table
   ```
4. Run the notebooks as above. They print `data source: Postgres`.

## What each file does

| File | Purpose |
|---|---|
| `src/db.py` | `get_engine()`: SQLAlchemy connection built from `.env` |
| `src/ingest.py` | Downloads the raw CSV, converts column types, loads the `weekly_grosses` table |
| `src/clean.py` | Splits each title into production runs, computes opening/closing weeks and the `early_close` label, writes the `shows` table; creates `show_details.csv` only if it doesn't exist |
| `src/export_snapshots.py` | Exports the `shows` table to `data/processed/shows.csv` |
| `src/features.py` | `build_features()`: chooses Postgres or CSV, selects the modeled runs, computes week 1–8 features (one row per run). Run as a script to save `data/processed/features.csv` |
| `notebooks/01_eda.ipynb` | Run-length distribution, runs per year, early capacity by outcome |
| `notebooks/02_feature_eda.ipynb` | Feature correlations, single-feature AUC, box plots (training runs only) |
| `notebooks/03_models.ipynb` | Logistic regression and gradient boosting on three feature sets, expanding-window validation, final test, results by low/mid/high early sales |

## Expected outputs

- **Runs modeled:** 371 runs opened 2010 to March 2019. After removing limited engagements,
  special events and runs that closed before week 8, **110 runs** remain: 58 closed early and
  52 ran 52+ weeks.
- **Figures** written to `reports/figures/`:
  - `01`–`03` from notebook 01
  - `04`–`12` from notebook 02
  - `loss_curves.png`, `train_vs_val.png` and `roc_test.png` from notebook 03
- **Key results** (notebook 03):

  | Model | Validation AUC (2013–16 folds) | Test AUC (2017–18, 26 runs) |
  |---|---|---|
  | Baseline: avg_capacity, logistic regression | 0.917 | 0.952 |
  | Final: avg_capacity, market_share, gross_slope, discount_ratio, is_musical; logistic regression | 0.936 | 0.887 |

## Data sources and licenses

- **Weekly grosses:** [TidyTuesday Broadway Weekly Grosses (2020-04-28)](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-04-28),
  originally from Playbill / The Broadway League. Covers weeks through March 1, 2020. See the
  TidyTuesday repository for its terms of use.
- **Hand-coded labels** (`data/manual/show_details.csv`: type, revival, limited run): pre-filled
  with AI assistance from Wikipedia (text licensed CC BY-SA), then verified manually against
  Wikipedia, IBDB, Playbill and BroadwayWorld.
- **Code:** MIT License (see `LICENSE`).

## AI assistance

Claude Code (Anthropic) assisted with writing code and pre-filling the hand-coded labels. All analysis decisions and report text are my own.
