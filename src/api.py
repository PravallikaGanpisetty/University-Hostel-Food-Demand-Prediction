
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
import joblib, pandas as pd
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODEL=joblib.load(ROOT/'models'/'production_model.joblib')
app=FastAPI(title='Hostel Food Demand API')

class MealRequest(BaseModel):
    residents: int = Field(gt=0, le=1500)
    weekday: Literal['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
    meal_type: Literal['Breakfast','Lunch','Dinner']
    is_exam: int = Field(ge=0, le=1)
    exam_intensity: int = Field(ge=0, le=3)
    menu_popularity: float = Field(gt=0, le=1.5)
    weather: Literal['Clear','Rainy','Hot']
    previous_attendance_rate: float = Field(ge=0, le=1)
    attendance_rate: float = Field(ge=0, le=1)

def features(payload):
    x=pd.DataFrame([payload])
    x['expected_attendance']=x['residents']*x['attendance_rate']
    x['exam_attendance_adjustment']=x['expected_attendance']*(1-0.025*x['exam_intensity'])
    return x

@app.get('/health')
def health():
    return {'status':'ok','model':'production_model'}

@app.post('/predict')
def predict(req: MealRequest):
    x=features(req.model_dump())
    columns=['residents','exam_intensity','menu_popularity','previous_attendance_rate',
             'attendance_rate','expected_attendance','exam_attendance_adjustment',
             'weekday','meal_type','weather','is_exam']
    value=max(0,round(float(MODEL.predict(x[columns])[0])))
    return {'estimated_meals':value,'unit':'meals','non_negative':True}
