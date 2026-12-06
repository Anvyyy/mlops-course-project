import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel

class Features(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get('MODEL_PATH', '/models/model.pkl'))
    with model_path.open('rb') as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(
    lifespan=lifespan
)

@app.post('/predict')
def predict(features: Features, request: Request) -> dict[str, float]:
    row = pd.DataFrame([features.model_dump()])

    price = request.app.state.pipeline.predict(row)[0]
    return {'prediction': float(price)}