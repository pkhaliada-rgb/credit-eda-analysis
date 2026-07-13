# Credit EDA — Exploratory Data Analysis on Loan Applications

Explores real loan-application data to understand who tends to default on
loans and why — the classic "Credit EDA Case Study" exercise, done as a
proper standalone project instead of a single notebook.

## What this does

1. **Load** raw application data from Kaggle
2. **Clean** it — handle missing values, fix known sentinel/error values,
   drop unusably sparse columns, remove duplicates
3. **Univariate analysis** — distribution of the target (default vs.
   repaid) and key individual columns (income, credit amount, age, etc.)
4. **Bivariate analysis** — how each factor relates to loan default
   (e.g. income vs. default rate, education level vs. default rate) plus
   a correlation heatmap
5. **Report** — everything compiled into `outputs/report.md` with all
   charts embedded and captioned

## Project structure

```
credit_eda/
├── configs/config.yaml     # all settings: dataset slug, target column, thresholds
├── scripts/
│   └── download_dataset.py # pulls the dataset from Kaggle
├── src/
│   ├── load_data.py         # reads the raw CSV(s)
│   ├── clean_data.py        # missing values, sentinel values, duplicates
│   ├── univariate.py        # single-column distribution plots
│   ├── bivariate.py         # factor-vs-target plots + correlation heatmap
│   └── report.py            # compiles everything into outputs/report.md
├── run_eda.py                # single command that runs the whole pipeline
├── data/raw/                 # Kaggle download lands here
├── outputs/
│   ├── figures/              # every chart, saved as PNG
│   └── report.md             # the final write-up
├── requirements.txt
└── README.md
```

## Setup (VS Code)

1. **Open the folder in VS Code**, then open a terminal (`` Ctrl+` ``).

2. **Create and activate a virtual environment:**

   ```bash
   python -m venv .venv
   ```
   ```bash
   # Windows
   .venv\Scripts\activate
   ```
   ```bash
   # Mac/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Kaggle API credentials** (skip if already done for another project):
   - Create a free account at https://www.kaggle.com
   - Account settings → API → **Create New Token** → downloads `kaggle.json`
   - Place it at:
     - Windows: `C:\Users\<you>\.kaggle\kaggle.json`
     - Mac/Linux: `~/.kaggle/kaggle.json`

## Usage

### 1. Download the dataset

```bash
python scripts/download_dataset.py
```

Defaults to a well-known Kaggle loan-application dataset with an
`application_data.csv` (main file, one row per applicant) and a
`previous_application.csv` (each applicant's loan history). To use a
different credit dataset instead:

```bash
python scripts/download_dataset.py --slug "some-user/some-dataset"
```

If you swap datasets, also update `configs/config.yaml`:
- `dataset.primary_file` — the main CSV filename
- `dataset.target_column` — the column marking default (1) vs repaid (0)
- `analysis.key_numeric_columns` / `key_categorical_columns` — columns to
  prioritize (any listed column that doesn't exist in your dataset is
  skipped automatically, so you don't need to remove entries by hand)

### 2. Run the full EDA pipeline

```bash
python run_eda.py
```

This single command loads, cleans, analyzes, and writes the report.
Console output shows progress at each stage. When it finishes, open:

```
outputs/report.md
```

in VS Code (or any Markdown viewer) to see the full write-up with every
chart embedded — target imbalance, income/credit distributions, default
rate by education/employment/family status, and the correlation heatmap.

## Tuning tips

- **Too many/few columns dropped for missing data?** Adjust
  `cleaning.missing_drop_threshold` in `config.yaml` (0.4 = drop columns
  missing more than 40% of values).
- **Charts too cluttered?** Lower `analysis.max_categories_to_plot` to
  show fewer categories per chart.
- **Want different columns analyzed?** Edit
  `analysis.key_numeric_columns` / `key_categorical_columns` — no code
  changes needed.

## Notes

- This project deliberately stops at analysis — it does **not** build a
  predictive model. That's the natural next step once the data is
  understood, but EDA is a complete, valuable deliverable on its own.
- The "sentinel value" handling (e.g. `DAYS_EMPLOYED == 365243`) is a
  well-documented quirk of this specific dataset (a placeholder value
  meaning "not currently employed"). If you swap datasets, update or
  remove `cleaning.sentinel_values` in the config accordingly.
