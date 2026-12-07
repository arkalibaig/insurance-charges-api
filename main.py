import joblib
import pandas as pd
from fastapi import FastAPI
from typing import Literal
from pydantic import BaseModel, Field, field_validator

class InsuranceInput(BaseModel):
    age: int = Field(ge=18, le=64)
    sex: Literal['male', 'female']
    bmi: float = Field(gt=15 , lt=60)
    children: int = Field(ge=0, le=5)
    smoker: Literal['yes','no']
    region: Literal['southwest', 'southeast', 'northwest', 'northeast']

    @field_validator('sex' ,'smoker', 'region', mode ='before')
    @classmethod
    def clean_text(cls, v):
        if isinstance(v, str):
            return v.strip().lower()
        else:
            return v

app = FastAPI(title = 'insurance charges api')
model = joblib.load('insurance_model.joblib')

@app.post("/predict")
def predict(data: InsuranceInput):
    row = pd.DataFrame([data.model_dump()])
    pred = model.predict(row)[0]
    return {"predicted_charges": round(float(pred), 2)}
    
