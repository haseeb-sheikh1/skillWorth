from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"salary_model_clean.csv"
ART=ROOT/"artifacts"
GROUPS={"Age":"Age_", "Education":"Education_", "Employment":"Employment_", "DevType":"DevType_", "OrgSize":"OrgSize_", "Role":"Role_", "RemoteWork":"RemoteWork_", "Industry":"Industry_", "Country":"Country_"}

def main():
    df=pd.read_csv(DATA); target="Salary_USD"
    if df.isna().any().any(): raise ValueError("Input CSV contains missing values")
    if target not in df or (df[target]<=0).any(): raise ValueError("Invalid salary target")
    X=df.drop(columns=target); y=df[target]
    if not all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes): raise ValueError("All predictors must be numeric")
    train_x,test_x,train_y,test_y=train_test_split(X,y,test_size=.2,random_state=42)
    evaluation_model=LinearRegression().fit(train_x,train_y); pred=evaluation_model.predict(test_x)
    metrics={"r2":round(r2_score(test_y,pred),4),"mae_usd":round(mean_absolute_error(test_y,pred),2),"rmse_usd":round(mean_squared_error(test_y,pred)**.5,2)}
    categories={g:[c[len(prefix):] for c in X if c.startswith(prefix)] for g,prefix in GROUPS.items()}
    model=LinearRegression().fit(X,y)
    # The omitted category in each dummy group is the reference category.
    ART.mkdir(exist_ok=True)
    joblib.dump({"model":model,"features":list(X.columns),"categories":categories,"metrics":metrics,"rows":len(df),"name":"Multiple Linear Regression"},ART/"salary_model.joblib")
    (ART/"options.json").write_text(json.dumps({"categories":categories,"reference":{"Age":"Under 25 / other","Education":"Associate / other","Employment":"Employed / other","Role":"Individual contributor","RemoteWork":"Other / not reported","Industry":"Other / not reported","Country":"Other / not listed"}},indent=2),encoding="utf-8")
    print(f"Rows: {len(df)} | train: {len(train_x)} | test: {len(test_x)} | features: {X.shape[1]}")
    print("Holdout metrics:",metrics)
if __name__=="__main__": main()
