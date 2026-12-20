# Smart Waste Classification — Backend

FastAPI backend for the PyTorch waste-image classifier.

## 1. Important: add the real model weights

The `.pth` files in the uploaded GitHub ZIP are **Git LFS pointer files**, not actual PyTorch weights (they are only about 133 bytes). The API cannot make predictions until you download the real model file.

Recommended model file:
- `resnet18_waste.pth` → place it at `models/resnet18_waste.pth`

From the original Git repository, install Git LFS and pull the actual files:

```bash
git lfs install
git lfs pull
```

Or download the real `resnet18_waste.pth` from the repository's Git LFS-enabled download/source and put it in the `models` folder. Do not rename a pointer text file and use it as weights.

If the model weights are not available, run the original training pipeline with its dataset to generate `resnet18_waste.pth`.

## 2. Setup (Windows PowerShell)

```powershell
cd smart_waste_backend
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PyTorch installation fails, install the appropriate CPU/CUDA build from the official PyTorch installation selector, then install the remaining requirements.

## 3. Start the API

```powershell
uvicorn app.main:app --reload
```

API runs at `http://127.0.0.1:8000`

Interactive API documentation:
`http://127.0.0.1:8000/docs`

## 4. Endpoints

- `GET /` — API welcome response
- `GET /health` — checks whether model weights loaded
- `POST /predict` — upload one image using multipart form field named `file`

Example JavaScript frontend request:

```javascript
const formData = new FormData();
formData.append("file", selectedImage);

const response = await fetch("http://127.0.0.1:8000/predict", {
  method: "POST",
  body: formData,
});

const result = await response.json();
console.log(result);
```

Prediction response includes the predicted class, confidence percentage, and probabilities for all six classes:
`cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.

## 5. Frontend connection

The development CORS setting currently allows all origins. Before deployment, replace `allow_origins=["*"]` in `app/main.py` with your frontend's exact deployed URL.
