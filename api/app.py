from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

print("Loading trained model...")

model = joblib.load("models/random_forest.pkl")

print("Model loaded successfully.")


class TrafficData(BaseModel):
    features: list


@app.get("/")
def home():

    return {
        "message": "NIDS API is running"
    }


@app.post("/predict")
def predict(data: TrafficData):

    prediction = model.predict([data.features])

    result = "Attack" if prediction[0] == 1 else "Normal"

    return {
        "prediction": result
    }