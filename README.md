# SkillWorth — Developer Salary Estimator

Multiple Linear Regression project based on `salary_model_clean.csv`, styled as a compact lab notebook inspired by ML Lab 06. It is isolated from the existing WheelRate car app.

## Train locally

```bash
python -m pip install -r requirements.txt
python -m ml.train
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000. API health: `/api/health`; options: `/api/options`.

Training uses an 80/20 random holdout split (`random_state=42`), fits scikit-learn `LinearRegression` on all 103 predictors, reports R²/MAE/RMSE, then refits on the full dataset and saves the model and feature metadata to `artifacts/`.

## Deploy to Vercel

Push this directory to GitHub. In Vercel, import the repository and use the repository root. Vercel detects FastAPI from `vercel.json`; the model artifact and static UI are included with the function. Redeploy after changing the training data or model.

## Notes

Target: annual `Salary_USD`. Categorical predictors are already one-hot encoded in the supplied clean dataset; omitted dummy levels act as baselines. The reported metrics are a single random holdout result, not a guarantee of future performance. Estimates are clipped at zero for display because a salary cannot be negative.
