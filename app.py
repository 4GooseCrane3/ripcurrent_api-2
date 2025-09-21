from fastapi import FastAPI, Request
import torch
import numpy as np

app = FastAPI()

# Load model
model = torch.load("ripcurrent_model.pt", map_location=torch.device("cpu"))
model.eval()

@app.post("/predict")
async def predict(request: Request):
    data = await request.json()
    features = np.array(data.get("features", []), dtype=np.float32).reshape(1, -1)
    features_tensor = torch.tensor(features)
    with torch.no_grad():
        pred = model(features_tensor).numpy()
    return {"alert_type": "rip_current", "severity": float(pred[0][0])}

# Health check endpoint
@app.get("/health")
async def health():
    return {"status": "ok"}

