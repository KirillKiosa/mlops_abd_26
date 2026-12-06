import pickle
from contextlib import asynccontextmanager
from pydantic import BaseModel
from fastapi import FastAPI
import pandas as pd

class Input(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: int
    bedrooms: int
    beds: int
    minimum_nights: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

class Output(BaseModel):
    rows: list[Input]

@asynccontextmanager
async def lifespan(app):
    app.state.model = pickle.load(open("/artifacts/model.pkl", 'rb'))
    yield
    
app = FastAPI(title="Airbnb price prediction", lifespan=lifespan)

Features = ['latitude', 'longitude', 'accommodates', 'bathrooms', 'bedrooms', 'beds', 'minimum_nights', 'neighbourhood_cleansed', 'property_type', 'room_type']

def frame(rows):
    return pd.DataFrame(rows, columns=Features)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}
    
@app.post("/predict")
def predict(data: Output):
    rows = frame([row.model_dump() for row in data.rows])
    predictions = app.state.model.predict(rows).tolist()
    return {"predictions": predictions}