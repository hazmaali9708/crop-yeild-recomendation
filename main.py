from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Crop Yield Prediction API")

model = joblib.load("models/crop_yield_model.pkl")

class CropInput(BaseModel):
    Area: str
    Item: str
    Year: int
    average_rain_fall_mm_per_year: float
    pesticides_tonnes: float
    avg_temp: float

@app.get("/")
def root():
    return {"message": "Crop Yield Prediction API is running"}

@app.post("/predict")
def predict(data: CropInput):
    years_since_start = data.Year - 1990
    rain_temp_interaction = data.average_rain_fall_mm_per_year * data.avg_temp
    pesticide_per_mm_rain = data.pesticides_tonnes / (data.average_rain_fall_mm_per_year + 1)

    input_df = pd.DataFrame([{
        "Area": data.Area,
        "Item": data.Item,
        "Year": data.Year,
        "average_rain_fall_mm_per_year": data.average_rain_fall_mm_per_year,
        "pesticides_tonnes": data.pesticides_tonnes,
        "avg_temp": data.avg_temp,
        "years_since_start": years_since_start,
        "rain_temp_interaction": rain_temp_interaction,
        "pesticide_per_mm_rain": pesticide_per_mm_rain
    }])

    prediction = model.predict(input_df)[0]
    return {"predicted_yield_hg_per_ha": float(prediction)}
