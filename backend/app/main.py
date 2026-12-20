from sqlalchemy import func
from io import BytesIO
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from torchvision import models, transforms

from app.database import Base, engine, get_db
from app.db_models import Prediction


# ==============================
# CONFIGURATION
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "resnet18_waste.pth"

CLASS_NAMES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Create database tables if they don't exist
Base.metadata.create_all(bind=engine)


# ==============================
# FASTAPI APPLICATION
# ==============================

app = FastAPI(
    title="Smart Waste Classification API",
    description="Classifies waste images and stores prediction history.",
    version="1.1.0",
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================
# IMAGE PREPROCESSING
# ==============================

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


# ==============================
# LOAD TRAINED MODEL
# ==============================

model = None
model_load_error = None


def load_model():
    global model, model_load_error

    if not MODEL_PATH.exists():
        model_load_error = (
            f"Model weights not found at {MODEL_PATH}. "
            "Add the real resnet18_waste.pth file."
        )
        return

    try:
        net = models.resnet18(weights=None)
        net.fc = torch.nn.Linear(
            net.fc.in_features,
            len(CLASS_NAMES)
        )

        state = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        net.load_state_dict(state)
        net.to(DEVICE)
        net.eval()

        model = net
        model_load_error = None

    except Exception as exc:
        model = None
        model_load_error = f"Could not load model weights: {exc}"


load_model()


# ==============================
# ROOT ENDPOINT
# ==============================

@app.get("/")
def root():
    return {
        "message": "Smart Waste Classification API is running",
        "docs": "/docs",
        "health": "/health",
        "history": "/history"
    }


# ==============================
# HEALTH ENDPOINT
# ==============================

@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "model_not_ready",
        "device": str(DEVICE),
        "model_loaded": model is not None,
        "detail": model_load_error,
        "classes": CLASS_NAMES
    }


# ==============================
# PREDICTION ENDPOINT
# ==============================

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail=model_load_error or "Model is not ready."
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image file."
        )

    raw = await file.read()

    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image must be 10 MB or smaller."
        )

    try:
        image = Image.open(BytesIO(raw)).convert("RGB")

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a valid image."
        )

    tensor = preprocess(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        confidence, index = torch.max(probabilities, dim=0)

    predicted_class = CLASS_NAMES[index.item()]
    confidence_score = round(confidence.item() * 100, 2)

    probability_results = {
        name: round(probabilities[i].item() * 100, 2)
        for i, name in enumerate(CLASS_NAMES)
    }

    # ==============================
    # SAVE PREDICTION TO DATABASE
    # ==============================

    prediction_record = Prediction(
        filename=(file.filename or "uploaded_image")[:255],
        predicted_class=predicted_class,
        confidence=confidence_score
    )

    try:
        db.add(prediction_record)
        db.commit()
        db.refresh(prediction_record)

    except Exception:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail="Prediction completed, but saving history failed."
        )

    return {
        "success": True,
        "id": prediction_record.id,
        "filename": prediction_record.filename,
        "prediction": predicted_class,
        "confidence": confidence_score,
        "probabilities": probability_results,
        "message": "Prediction saved successfully."
    }


# ==============================
# PREDICTION HISTORY ENDPOINT
# ==============================

@app.get("/history")
def get_history(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db)
):

    records = (
        db.query(Prediction)
        .order_by(Prediction.id.desc())
        .limit(limit)
        .all()
    )

    return {
        "success": True,
        "total_returned": len(records),
        "history": [
            {
                "id": record.id,
                "filename": record.filename,
                "prediction": record.predicted_class,
                "confidence": record.confidence,
                "created_at": record.created_at
            }
            for record in records
        ]
    }
@app.delete("/history/{prediction_id}")
def delete_prediction(
    prediction_id: int,
    db: Session = Depends(get_db)
):
    record = (
        db.query(Prediction)
        .filter(Prediction.id == prediction_id)
        .first()
    )

    if record is None:
        raise HTTPException(
            status_code=404,
            detail="Prediction record not found."
        )

    db.delete(record)
    db.commit()

    return {
        "success": True,
        "message": "Prediction deleted successfully.",
        "deleted_id": prediction_id
    }
@app.get("/stats")
def get_statistics(db: Session = Depends(get_db)):

    total_predictions = db.query(Prediction).count()

    category_stats = (
        db.query(
            Prediction.predicted_class,
            func.count(Prediction.id).label("count")
        )
        .group_by(Prediction.predicted_class)
        .all()
    )

    return {
        "success": True,
        "total_predictions": total_predictions,
        "categories": {
            category: count
            for category, count in category_stats
        }
    }