# Part 1 Capstone Project: Data Cleaning & Exploratory Data Analysis

## Project Description

This project performs data cleaning and exploratory data analysis (EDA) on
a real-world dataset as Part 1 of a data science capstone. The workflow
covers missing value handling, duplicate removal, data type correction,
descriptive statistics, outlier detection, visualization, and correlation
analysis (Pearson vs. Spearman), producing a cleaned dataset and a set of
publication-quality plots ready for use in Part 2 (modeling).

## Dataset Description

**Medical Cost Personal Dataset** (`insurance.csv`) — 1,338 rows, 7 columns
describing individual medical insurance customers in the US.

| Column     | Description                                      |
|------------|---------------------------------------------------|
| `age`      | Age of the primary beneficiary (numeric)           |
| `sex`      | Insurance contractor's sex (categorical)           |
| `bmi`      | Body mass index (numeric)                          |
| `children` | Number of children/dependents covered (numeric)    |
| `smoker`   | Smoking status (categorical)                       |
| `region`   | US residential region (categorical)                |
| `charges`  | Individual medical charges billed by insurance (numeric target) |

The dataset satisfies the project requirements: CSV format, >500 rows, >5
columns, at least one categorical column, and a numeric target column
(`charges`).

## Dataset Source

Sourced from the widely-used public mirror of the "Medical Cost Personal
Datasets" (originally distributed with *Machine Learning with R*, Brett
Lantz): `stedy/Machine-Learning-with-R-datasets` on GitHub. The CSV is
bundled directly in this repository as `insurance.csv`, so no separate
download step is required.

## Folder Structure

```
part1/
├── insurance.csv          # Raw dataset
├── part1.ipynb             # Notebook version of the analysis (outputs cleared)
├── eda.py                  # Script version of the analysis (identical logic)
├── cleaned_data.csv        # Cleaned dataset produced by the pipeline
├── README.md                # This file
├── requirements.txt         # Pinned dependency versions
├── .gitignore
└── plots/
    ├── line_plot.png
    ├── bar_plot.png
    ├── histogram.png
    ├── scatter_plot.png
    ├── box_plot.png
    └── heatmap.png
```

## Installation

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Requirements

* Python 3.11+
* pandas
* numpy
* matplotlib
* seaborn

See `requirements.txt` for exact pinned version ranges.

## How to Run

**Option A — Script:**

```bash
python eda.py
```

Prints every intermediate analysis result to the console and regenerates
`cleaned_data.csv` and all files in `plots/`.

**Option B — Notebook:**

```bash
jupyter notebook part1.ipynb
```

Run all cells top to bottom (`Kernel → Restart & Run All`). Outputs were
cleared for the submitted version per assignment requirements; re-running
reproduces all printed results and figures.

## Project Workflow

The pipeline runs as a sequence of discrete, verifiable tasks:

### 1. Missing Value Analysis
The raw dataset has **zero missing values** in any column (0.0% across the
board), so no columns exceeded the 20%-missing threshold and no imputation
was necessary. The pipeline still implements a general median-imputation
step for any numeric column with missing data below 20%, since this is a
reusable requirement for future data. **Median** is preferred over mean
for imputation because it is robust to outliers and skewed distributions —
a few extreme values (e.g. very high medical charges) pull the mean away
from the "typical" value, while the median, being rank-based, stays
representative of the bulk of the data.

### 2. Duplicate Analysis
The dataset contains **1 duplicate row**, which was removed, bringing the
row count from 1,338 to 1,337. Missing-value counts were verified as
unchanged (0) before and after removal.

### 3. Datatype Corrections
* `children` was converted to a nullable integer type (`Int64`) via
  `pd.to_numeric(errors="coerce")` since it represents a count.
* `sex`, `smoker`, and `region` — all low-cardinality, repetitive string
  columns — were converted to pandas `category` dtype.

### 4. Memory Usage Comparison
Converting the three string columns to `category` reduced memory usage by
**~207 KB (≈81%)**, since categorical encoding stores each unique string
once and references it by integer code rather than repeating the full
string for every row.

### 5. Descriptive Statistics
`describe()` was run on all numeric columns. Skewness (sorted by absolute
value):

| Column     | Skewness |
|------------|----------|
| `charges`  | 1.515    |
| `children` | 0.937    |
| `bmi`      | 0.284    |
| `age`      | 0.055    |

### 6. Skewness Interpretation
`charges` is the most skewed column (skew ≈ 1.52), reflecting a long right
tail — most customers have moderate charges, but a minority incur very
high medical costs. Positive skew pulls the **mean** above the **median**
(mean ≈ 13,279 vs. median ≈ 9,386 for `charges`), since the mean is
sensitive to extreme values while the median, based on rank, is not. This
is why the median is the preferred imputation strategy for skewed numeric
columns.

### 7. Outlier Analysis
Using the 1.5×IQR rule:

| Column    | Q1       | Q3        | IQR       | Lower Bound | Upper Bound | Outliers |
|-----------|----------|-----------|-----------|-------------|-------------|----------|
| `bmi`     | 26.29    | 34.70     | 8.41      | 13.68       | 47.32       | 9        |
| `charges` | 4,746.34 | 16,657.72 | 11,911.37 | −13,120.72  | 34,524.78   | 139      |

Outliers were **identified but not removed**. `charges` in particular has
a large number of statistical outliers (139), largely driven by smokers
and high-BMI individuals with legitimately high medical costs rather than
data-entry errors. These will be evaluated for treatment (capping,
transformation, or removal) in **Part 2**, once modeling requirements
(e.g. regression assumptions) are known.

### 8. Visualization Interpretation
* **Line plot** (`line_plot.png`) — average charges rise steadily with
  age, consistent with increasing health risk over time.
* **Bar plot** (`bar_plot.png`) — average charges are broadly similar
  across the four US regions, with the Southeast slightly higher.
* **Histogram** (`histogram.png`) — `charges` is right-skewed, with most
  customers clustered at lower cost bands and a long tail of high-cost
  outliers.
* **Scatter plot** (`scatter_plot.png`) — `bmi` vs. `charges`, colored by
  smoker status, shows smokers occupy a visibly higher charge band at
  every BMI level, and charges rise further with BMI among smokers.
* **Box plot** (`box_plot.png`) — smokers have a dramatically higher
  median and wider spread of charges than non-smokers.

### 9. Correlation Analysis
The Pearson correlation heatmap (`heatmap.png`) shows the strongest
numeric-to-numeric correlation is **`age` & `charges`** (r ≈ 0.298).
Correlation does not imply causation: while aging plausibly increases
health risk directly, variables like `smoker` status or `bmi` may act as
confounders shaping the observed age–charges relationship — a controlled
analysis (not just a simple bivariate correlation) would be needed to
isolate causal effects.

### 10. Spearman vs. Pearson Comparison
| Column 1 | Column 2  | Pearson | Spearman | \|Diff\| |
|----------|-----------|---------|----------|--------|
| age      | charges   | 0.298   | 0.534    | 0.235  |
| bmi      | charges   | 0.198   | 0.120    | 0.079  |
| children | charges   | 0.067   | 0.132    | 0.065  |

The `age`–`charges` pair shows by far the largest gap, meaning the true
relationship is more strongly **monotonic than linear** — consistent with
charges jumping at certain age-related risk thresholds rather than rising
in a perfectly straight line. Given this non-linearity, **Spearman
correlation is the more reliable guide for feature relevance/selection**
in this dataset, though both measures should be considered alongside
domain knowledge before finalizing model features.

### 11. Grouped Aggregation Interpretation
Grouping `charges` by `smoker` status:

| smoker | mean       | std        | count |
|--------|-----------|------------|-------|
| no     | 8,440.66  | 5,992.97   | 1,063 |
| yes    | 32,050.23 | 11,541.55  | 274   |

Smokers have a mean/lowest-mean ratio of **~3.80x** relative to
non-smokers — strong evidence that `smoker` status is a powerful
predictor of `charges`. The smoker group also has the highest standard
deviation, meaning its charges are more spread out; while the group mean
is a strong signal, this internal variability suggests additional
features (e.g. `bmi`, `age`) are needed to explain variation *within* the
smoker group.

## Key Findings

1. Smoking status is the single strongest driver of medical charges,
   with smokers paying roughly 3.8x more on average than non-smokers.
2. Charges increase with both age and BMI, and these effects compound —
   the combination of smoking + high BMI corresponds to the highest
   charge band in the dataset.
3. `charges` is highly right-skewed with a substantial number of
   statistical outliers, driven by legitimately high-cost cases rather
   than data errors.
4. The `age`–`charges` relationship is more monotonic than linear,
   suggesting Spearman correlation (and potentially non-linear models)
   will be more informative than a purely linear approach in Part 2.

## Future Work

* Address the outliers identified in `bmi` and `charges` (e.g. via
  transformation or robust modeling) as part of Part 2.
* Engineer interaction features (e.g. `smoker` × `bmi`) given the
  compounding pattern observed in the scatter plot.
* Build and evaluate predictive models (e.g. linear regression, tree-based
  models) for `charges` using the cleaned dataset.

## Conclusion

This notebook/script successfully cleaned and explored the Medical Cost
Personal Dataset, satisfying every task in the assignment: missing value
handling, duplicate removal, datatype correction with memory comparison,
descriptive statistics with skewness interpretation, outlier detection,
five required visualizations plus a correlation heatmap, a Pearson vs.
Spearman comparison, and grouped aggregation analysis. The cleaned dataset
(`cleaned_data.csv`) and all supporting plots are ready for Part 2.
