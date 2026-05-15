from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os
from pathlib import Path

app = FastAPI()

# Get the absolute path to the model file
model_path = Path(__file__).parent.parent / 'models' / 'house_price_model.pkl'
model = joblib.load(str(model_path))

class HouseData(BaseModel):
    area: int
    bedrooms: int
    bathrooms: int
    age: int
    parking: int
    location: int
    furnishing: int
@app.get('/')
def home():
    return {'message': 'House Price Prediction API Running'}


@app.post('/predict')
def predict(data: HouseData):

    input_df = pd.DataFrame([data.dict()])

    prediction = model.predict(input_df)[0]

    return {
        'predicted_price': round(prediction, 2)
    }