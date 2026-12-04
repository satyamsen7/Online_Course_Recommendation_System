# Notebooks

Interactive companions to the `src/` pipeline — same logic, explored cell by
cell with markdown commentary and inline charts. Already executed, so you
can read them top-to-bottom without running anything, or re-run them
yourself.

- **`01_eda.ipynb`** — exploratory analysis: schema, missing values, summary
  stats, rating distribution, correlation heatmap, the `course_id` →
  `course_name` cardinality check that motivates §7 of the main README.
- **`02_model_training.ipynb`** — trains and compares the same 5 regression
  models as `src/train_models.py` (Linear Regression, Random Forest,
  Gradient Boosting, XGBoost, LightGBM), with a bar chart of the RMSE
  comparison.
- **`03_recommenders.ipynb`** — loads the saved content-based, collaborative
  filtering, and hybrid recommenders and walks through example
  recommendations, free-text search, and the unknown-ID error handling.

## Running them

```powershell
.venv\Scripts\activate
pip install -r requirements.txt   # includes jupyter/ipykernel/nbconvert
jupyter notebook notebooks/
```

Run `python main.py --all` first if `outputs/models/` doesn't exist yet —
`03_recommenders.ipynb` loads the saved recommenders rather than rebuilding
them.
