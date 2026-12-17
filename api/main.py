from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
app = FastAPI(title="SkillWorth", version="1.0.0")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

class Inputs(BaseModel):
    years_code: int = Field(ge=0, le=70)
    work_exp: int = Field(ge=0, le=70)
    age: str
    education: str
    employment: str
    dev_type: str
    org_size: str
    role: str
    remote_work: str
    industry: str
    country: str

def artifact():
    p = ART / "salary_model.joblib"
    if not p.exists(): raise HTTPException(503, "Model artifact missing. Run python -m ml.train first.")
    return joblib.load(p)

@app.get("/")
def home(): return FileResponse(ROOT / "static" / "index.html")

@app.get("/api/options")
def options(): return json.loads((ART / "options.json").read_text(encoding="utf-8"))

@app.get("/api/health")
def health():
    a=artifact(); return {"status":"ok", "model":a["name"], "metrics":a["metrics"], "rows":a["rows"]}

@app.post("/api/predict")
def predict(data: Inputs):
    a=artifact(); row={c:0 for c in a["features"]}
    row["YearsCode"]=data.years_code; row["WorkExp"]=data.work_exp
    vals={"Age":data.age,"Education":data.education,"Employment":data.employment,"DevType":data.dev_type,"OrgSize":data.org_size,"Role":data.role,"RemoteWork":data.remote_work,"Industry":data.industry,"Country":data.country}
    for group,value in vals.items():
        if value not in a["categories"][group]: raise HTTPException(422, f"Invalid {group} selection")
        col=f"{group}_{value}"
        if col in row: row[col]=1
    pred=float(a["model"].predict(pd.DataFrame([row],columns=a["features"]))[0])
    return {"salary_usd":round(max(0,pred)), "currency":"USD", "model":a["name"]}
