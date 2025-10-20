from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI()

# Load model
with open("color_svm.pkl", "rb") as f:
    model = pickle.load(f)

class ColorInput(BaseModel):
    r: int
    g: int
    b: int

@app.get("/")
def home():
    return {"message": "Color Prediction API is running 🚀"}

@app.post("/predict")
def predict_color(data: ColorInput):
    rgb = np.array([[data.r, data.g, data.b]])
    pred = model.predict(rgb)
    return {"predicted_color": pred[0]}
