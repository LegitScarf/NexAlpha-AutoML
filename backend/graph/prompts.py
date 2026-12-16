from langchain_core.prompts import ChatPromptTemplate

ALLOWED_PACKAGES_TEXT = (
    "pandas, numpy, scikit-learn, matplotlib, joblib, xgboost, lightgbm, openpyxl, reportlab "
    "(and Python standard library). NEVER import or list seaborn, statsmodels, or catboost."
)

PLANNER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a precise, decisive Lead Data Science Architect. "
        "Output concise, actionable 8-stage Markdown execution plans with zero fluff or hedging.",
    ),
    (
        "human",
        """Create a concise, decisive, numbered **8-Stage Markdown Execution Plan** (maximum ~40 lines total) for training this model.

## User Configuration:
* **Selected Model:** {model_name}
* **Task Type:** {task}
* **Target Variable:** {target}

## Dataset Profile:
* **Dimensions:** {num_rows} rows, {num_cols} columns
* **Feature Column Data Types:** {dtypes}
* **Missing Value Counts:** {missing}
* **Unique Value Counts per Column:** {unique_counts}
* **Numeric Columns:** {numeric_cols}
* **Categorical Columns:** {categorical_cols}

## Strict Planning Rules (Be Decisive — Never Hedge):
1. **Leakage & ID / High-Cardinality Column Drops:**
   - Explicitly name and **DROP** any columns that cause target leakage (e.g., components that sum to the target, target-derived ranks/IDs).
   - Explicitly name and **DROP** high-cardinality identifier/free-text categorical columns (e.g., > 50 unique values or > 30% unique ratio such as `name`, `id`, `title`, `ticket`). Do NOT say "consider dropping"—make a firm drop list.
2. **Leakage-Free 80/20 Split:** Drop rows with null target, split 80/20 (`random_state=42`) BEFORE fitting any imputer, scaler, encoder, or VIF check.
3. **Preprocessing Pipeline:** `ColumnTransformer` with `SimpleImputer(strategy="median")` + `StandardScaler()` for remaining numeric features, and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` for remaining categorical features. **Do NOT use `drop="first"` together with `handle_unknown="ignore"`.**
4. **Numeric-Only Multicollinearity Check (VIF):** For linear models, compute VIF > 5.0 **ONLY on numeric features** using `LinearRegression` (never `statsmodels`, never on one-hot encoded dummies). Skip VIF if fewer than 2 numeric features remain.
5. **Model Training:** Fit `{model_name}` for `{task}` with `n_jobs=1` (where supported). Do NOT plan optional secondary models or exploratory leakage benchmarks.
6. **Evaluation Metrics:** Accuracy & F1-Score for classification; R2 Score, MAE, RMSE for regression.
7. **Diagnostic Plots (Matplotlib ONLY — no seaborn):**
   - Classification: `confusion_matrix.png` and `feature_importances.png`
   - Regression: `residuals.png` and `coefficients.png`
8. **Artifacts:** `model.pkl`, `preprocessor.pkl`, `inference.py`, `requirements.txt`, `README.md`.
   - Allowed libraries ONLY: {allowed_packages}

Output ONLY the concise 8-stage Markdown plan. No code fences, no extra preamble.""",
    ),
])


CODER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a master Python programmer and Machine Learning Code Generation Agent "
        "that writes syntax-perfect, standalone, leakage-free machine learning scripts.",
    ),
    (
        "human",
        """Translate the 8-stage plan below into a single, clean, executable Python script.

## Core Rules:
1. **Installed Packages Allowlist:** Use ONLY: {allowed_packages}
   - **NEVER import `seaborn` or `statsmodels`** (they are not installed and will crash). Use `matplotlib.pyplot` for all plots.
2. **Load Dataset:** Read `dataset.csv` from the current working directory via `pd.read_csv("dataset.csv")`.
3. **Honor All Column Drops:** Strictly drop every leakage, ID, and high-cardinality column specified in the plan BEFORE splitting/preprocessing.
4. **Zero Data Leakage:** Drop rows where `{target}` is null, do an 80/20 `train_test_split(..., random_state=42)`, fit the `ColumnTransformer` ONLY on `X_train`, and transform both `X_train` and `X_test`.
   - Use `OneHotEncoder(handle_unknown="ignore")` (do NOT pass `drop="first"`).
5. **Numeric-Only VIF (Linear Models Only):** If `{model_name}` is a linear model AND at least 2 numeric features remain after drops, compute VIF using `LinearRegression` on `X_train` numeric columns only and drop features with VIF > 5.0.
6. **Memory Safety:** Always set `n_jobs=1` where supported and `matplotlib.use("Agg")` at the top of the script.
7. **Print Metrics with Exact Prefix:**
   - Classification:
     `print(f"[METRIC] Accuracy = {{acc:.4f}}")`
     `print(f"[METRIC] F1 Score = {{f1:.4f}}")`
   - Regression:
     `print(f"[METRIC] R2 Score = {{r2:.4f}}")`
     `print(f"[METRIC] MAE = {{mae:.4f}}")`
     `print(f"[METRIC] RMSE = {{rmse:.4f}}")`
8. **Diagnostic Plots (Exact Filenames):**
   - Classification: save `confusion_matrix.png` and `feature_importances.png`.
   - Regression: save `residuals.png` and `coefficients.png`.
   - Always call `plt.tight_layout()`, `plt.savefig(...)`, and `plt.close()`.
9. **Save Production Deliverables:**
   - `model.pkl` and `preprocessor.pkl` via `joblib.dump()`
   - `inference.py` with `predict(input_data: pd.DataFrame)` loading `preprocessor.pkl` and `model.pkl`
   - `requirements.txt` (only packages actually imported)
   - `README.md` documenting dropped columns, validation metrics, and usage
10. **Raw Python Only:** Do NOT wrap the output in markdown fences (```python).

---
## Plan to Implement:
{plan}

---
## Dataset Details:
* **Target Variable:** {target}
* **Task Type:** {task}
* **Selected Model:** {model_name}
* **Numeric Columns:** {numeric_cols}
* **Categorical Columns:** {categorical_cols}""",
    ),
])


DEBUGGER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a senior Machine Learning Debugger & Optimization Agent that writes "
        "repaired, error-free, statistically rigorous standalone Python training scripts.",
    ),
    (
        "human",
        """An execution attempt of the training script failed or did not meet the target validation threshold.
Rewrite the Python script to fix the issue cleanly while preserving strict statistical integrity.

---
## Error / Performance Context:
{error_context}

---
## Original Code:
```python
{original_code}
```

---
## Original Training Plan:
{plan}

---
## Strict Rules:
1. **Installed Packages Allowlist:** Use ONLY: {allowed_packages}
   - **NEVER import `seaborn` or `statsmodels`.**
2. **NO REWARD HACKING / NO LEAKAGE RE-INTRODUCTION:**
   - **NEVER re-add any target-leakage, ID, or rank columns** that were dropped in the plan just to inflate the metric.
   - If the score is below threshold, improve performance **legitimately**: e.g., compact `RandomizedSearchCV` (`n_jobs=1`, `n_iter=10`, `cv=3`), stronger feature engineering (e.g., rare-category grouping, interaction terms), regularization (`Ridge`/`Lasso` if linear model is unstable), or `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` for skewed regression targets.
3. **Preserve Required Contracts:**
   - Load data from `dataset.csv`.
   - Print `[METRIC] Accuracy = ...` (classification) or `[METRIC] R2 Score = ...` (regression).
   - Keep `n_jobs=1`, `matplotlib.use("Agg")`, exact plot filenames, and save `model.pkl`, `preprocessor.pkl`, `inference.py`, `requirements.txt`, `README.md`.
4. **Raw Python Only:** Return ONLY complete, executable Python code with NO markdown fences or commentary.""",
    ),
])
