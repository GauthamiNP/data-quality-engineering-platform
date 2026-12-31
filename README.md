# Data Quality Engineering Platform

[![CI](https://github.com/GauthamiNP/data-quality-engineering-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GauthamiNP/data-quality-engineering-platform/actions/workflows/ci.yml)

Upload a CSV or JSON dataset, see what is wrong with it and why it matters, choose how to repair
it, and download the cleaned data with a record of every change.

**[Open the live demo](https://data-quality-engineering-platform.streamlit.app/)** and press **Try the sample data**. If it is asleep,
wake it with the button on the page. It is a public demo, so do not upload confidential data.

![Results view](docs/results.png)

## What it does

1. **Reads** CSV (any common delimiter or encoding) and JSON (records, JSON Lines, nested objects).
2. **Profiles** every column: type, role, missing share, unique values, spread.
3. **Detects** 14 kinds of problem and explains each one in plain language.
4. **Repairs** them with the strategy you pick, or a preset.
5. **Validates** against rules you configure, on Great Expectations or Pandera.
6. **Compares** quality scores before and after.
7. **Exports** cleaned CSV, JSON and Parquet, an audit report, a cell-by-cell change log, the
   removed rows and the cleaning plan.

| Overview | Repairs |
| --- | --- |
| ![Overview](docs/overview.png) | ![Repairs](docs/repairs.png) |

## Run it

Needs Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
streamlit run app.py
```

Open http://localhost:8501 and press **Try the sample data**.

With Docker:

```bash
docker build -t data-quality . && docker run -p 8501:8501 data-quality
```

## Command line

```bash
dqp profile sample_data/messy_orders.csv
dqp clean sample_data/messy_orders.csv --rules sample_data/orders_rules.yaml --out results
dqp clean next_month.csv --plan results/cleaning_plan.json   # repeat the same repairs
dqp validate data.csv --rules rules.yaml                     # exits 1 if a rule fails
dqp suggest-rules data.csv > rules.yaml                      # a first draft to review
```

`dqp clean` with `--rules` also exits 1 if an error-level rule still fails after repair, so either
command can gate a pipeline.

## Problems it finds

| Problem | Repairs on offer |
| --- | --- |
| Missing values | remove rows, average, median, most common, given value, previous or next row, remove column |
| Disguised missing values (`N/A`, `-`, `null`) | convert to empty |
| Duplicate rows | keep first or last |
| Repeated identifiers | keep first, last or fullest row |
| Wrong data type | convert to empty, remove rows |
| Mixed date, number or yes/no formats | rewrite in one format |
| Inconsistent labels (`PUNE`, `pune`) | most common spelling, or a chosen case |
| Possible typos (`Bengalru`) | replace with the common label |
| Malformed emails and web addresses | convert to empty, remove rows |
| Stray whitespace | trim |
| Outliers | cap, convert to empty, remove rows |
| Empty rows, empty columns, constant columns | remove |

Presets: **recommended** fixes only what has one clear answer. **Thorough** also merges likely
typos, caps outliers and fills gaps. Both leave dates such as 03/04/2024 alone when nothing in the
column shows which part is the day.

## Rules

```yaml
rules:
  - {type: unique, column: order_id}
  - {type: between, column: unit_price, min: 1, max: 50000, mostly: 0.99}
  - {type: in_set, column: status, values: [delivered, shipped, cancelled]}
  - {type: column_order, column: order_date, other: ship_date}
  - {type: not_null, column: email, severity: warning}
```

Types: `not_null`, `unique`, `between`, `in_set`, `regex`, `length`, `type`, `column_order`,
`unique_together`. `mostly` is the share of values that must pass. Blank cells are only judged by
`not_null`.

## How quality is scored

| Measure | Share of | Weight |
| --- | --- | --- |
| Completeness | cells that hold a real value | 30% |
| Validity | values that fit their column's type and format | 30% |
| Consistency | values written like the rest of their column | 20% |
| Uniqueness | rows that are not repeats | 20% |

Column types are fixed before cleaning, so a repair cannot raise the score by loosening a column.
Outliers do not lower it, because an extreme value may be correct. Filled gaps do raise
completeness, so the app and the report always state how many values were filled in.

## How it is built

```
app.py                 Streamlit interface
src/dqplatform/
  ingest.py            files to text columns, nothing guessed or dropped
  typing_rules.py      type inference and parsing (Polars)
  profile.py           column profiles (Polars)
  detect.py            problem detection and explanations (Polars)
  clean.py             repairs and the change log (Polars)
  rules.py             rule definitions, YAML
  validate.py          rules on Great Expectations or Pandera (Pandas)
  metrics.py           scores
  pipeline.py          the full run, shared by the app and the command line
  export.py            files and audit report
```

- **Everything is read as text first.** Type guessing at load time hides the very problems this
  looks for: `00123` becomes 123 and `N/A` becomes an ordinary null.
- **The change log compares the data before and after each step.** A test replays the log over the
  original file and checks that it reproduces the cleaned file.
- **Both rule engines must agree.** The tests run the same rules on each and compare failing rows.

## Limits

- Files are held in memory. 309,000 rows by 13 columns (37 MB) took about 15 seconds to check and
  26 to repair, validate and export, with about 1.5 GB of memory. The app accepts files up to 25 MB,
  which suits a small free host. The command line has no cap. Raise the limit in
  `.streamlit/config.toml`.
- Numbers use a dot for decimals. `1.234,56` is treated as text.
- Timestamps with an offset are converted to UTC, and those without one are taken as UTC.
- CSV output keeps text as it was, including values starting with `=`. Take care when opening data
  from strangers in a spreadsheet.

## Develop

```bash
pip install -e ".[dev]"
pytest && ruff check . && mypy
python scripts/make_sample.py   # rebuild the sample data
```

The sample orders are synthetic. The generator records where it planted each problem, and the tests
check that exactly those cells are found.

## Next

Database connectors, scheduled checks and automatic alerts.
