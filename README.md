# SkillWorth — Developer Salary Estimator

Multiple Linear Regression project based on `salary_model_clean.csv`.

## Train locally

```bash
python -m pip install -r requirements.txt
python -m ml.train
uvicorn api.main:app --reload
```

Open hhttps://skillworth-mu.vercel.app API health: `/api/health`; options: `/api/options`.

Training uses an 80/20 random holdout split (`random_state=42`), fits scikit-learn `LinearRegression` on all 103 predictors, reports R²/MAE/RMSE, then refits on the full dataset and saves the model and feature metadata to `artifacts/`.


## Notes

Target: annual `Salary_USD`. Categorical predictors are already one-hot encoded in the supplied clean dataset; omitted dummy levels act as baselines. The reported metrics are a single random holdout result, not a guarantee of future performance. Estimates are clipped at zero for display because a salary cannot be negative.
