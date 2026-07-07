# Titanic — Data Cleaning & Visualization

A data preprocessing and storytelling project: takes the raw, messy Titanic passenger dataset and turns it into a clean, analysis-ready dataset plus a visual dashboard of key insights.

## Assignment Specification Coverage

Built to satisfy the brief: *"Data Cleaning & Visualization Project — Work on a raw dataset to clean, process, and visualize insights."*

| Requirement | How it's met |
|---|---|
| **Handle missing values, outliers, and duplicates** | `Age` imputed with median, `Embarked` with mode, `Cabin` (77% missing) converted to a binary `HasCabin` flag rather than dropped or wrongly imputed. Duplicates checked and removed. Outliers in `Age`/`Fare` detected via IQR method and capped (winsorized) at the 99th/99.5th percentile rather than deleted, preserving real data (e.g. legitimate infants and elderly passengers). All logic in `src/clean_and_visualize.py`. |
| **Use Python libraries like Pandas, Matplotlib, or Seaborn** | All three used throughout — Pandas for cleaning/transforms, Matplotlib/Seaborn for every chart. |
| **Create dashboards or visual reports of key findings** | `results/dashboard.png` — an 8-panel dashboard (survival counts, survival by class/sex/family size, age & fare distributions, embarkation port, age-vs-fare scatter). Plus 5 standalone charts and a full text cleaning report. |
| **Learn data preprocessing, visualization, and storytelling with data** | Every cleaning decision is logged and justified (see `results/cleaning_report.txt` and the *Cleaning Decisions* section below) rather than applied silently — the "why," not just the "what." |

## Dashboard

![Dashboard](results/dashboard.png)

## Key Findings

- **Sex was the strongest survival predictor**: women survived at a dramatically higher rate than men.
- **Passenger class mattered**: 1st class passengers had a notably higher survival rate than 3rd class.
- **Family size shows a curve, not a line**: passengers traveling with a small family (2–4 total) survived more often than solo travelers *or* very large families — solo travelers had fewer people to help them, and large families had trouble evacuating together.
- **~77% of Cabin data was missing** — too much to impute meaningfully, so it was converted into a `HasCabin` flag, which itself is a useful proxy for passenger class/wealth.

## Cleaning Decisions (and why)

| Issue | Decision | Reasoning |
|---|---|---|
| `Age`: 177 missing (19.9%) | Filled with median | Age is roughly symmetric; median is robust to the existing outliers |
| `Embarked`: 2 missing | Filled with mode (`S`) | Only 2 rows affected; mode is safe for a categorical with a dominant class |
| `Cabin`: 687 missing (77.1%) | Dropped column, added binary `HasCabin` flag | Too sparse to impute reliably; presence/absence itself carries signal (cabin data tends to exist for higher-class tickets) |
| `Fare` outliers (116 by IQR) | Capped at 99th percentile | A few genuinely high-fare passengers exist (1st class suites); capping preserves the signal while limiting the extreme's influence on later analysis |
| `Age` outliers (11 by IQR) | Capped at 99.5th percentile | Titanic had real elderly passengers — deleting these rows would discard valid data, so capping is preferred over removal |
| Duplicates | Checked, none found | Verified via `df.duplicated().sum()` |

## Project Structure

```
titanic-data-cleaning-visualization/
├── data/
│   ├── titanic_raw.csv          # Original, unmodified dataset
│   └── titanic_cleaned.csv      # Output: cleaned, analysis-ready dataset
├── src/
│   └── clean_and_visualize.py   # Full pipeline: inspect → clean → visualize → report
├── results/
│   ├── dashboard.png            # 8-panel overview dashboard
│   ├── missing_values.png
│   ├── outlier_boxplots.png
│   ├── survival_by_class.png
│   ├── survival_by_sex.png
│   ├── age_distribution.png
│   ├── correlation_heatmap.png
│   └── cleaning_report.txt      # Full text log of every cleaning step
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python src/clean_and_visualize.py
```

Outputs land in `results/` and the cleaned dataset is written to `data/titanic_cleaned.csv`.

## Tech Stack

`Python` · `pandas` · `NumPy` · `matplotlib` · `seaborn`

## Related Project

See [`titanic-survival-prediction`](https://github.com/Devansh004-ops/titanic-survival-prediction) — the natural next step, using this cleaned data (re-engineered) to train and evaluate classification models.
