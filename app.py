from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import shutil
import uuid
import os

app = FastAPI()

# Load YOLO model
model = YOLO("ripcurrent_model.pt")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Save uploaded file temporarily
    temp_filename = f"temp_{uuid.uuid4()}.jpg"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run YOLO prediction
    results = model.predict(source=temp_filename)

    # Cleanup temp file
    os.remove(temp_filename)

    # Extract results (example: bounding boxes + confidence)
    output = []
    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0].item())  # class index
            conf = float(box.conf[0].item())  # confidence
            output.append({"class": model.names[cls], "confidence": conf})

    return {"alert_type": "rip_current", "detections": output}

# Health check endpoint
@app.get("/health")
async def health():
    return {"status": "ok"}
