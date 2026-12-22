"""
Test the backend's ResNet18 on test.csv and save the results.

    python test_model.py [dataset folder]

Writes test_results.json, which the frontend shows on the Dashboard.
The dataset folder must contain one folder per class (default: dataset).
"""

import csv
import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
WEIGHTS = ROOT / "backend" / "models" / "resnet18_waste.pth"


def main():
    dataset = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dataset"

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.eval()

    # Must match the preprocessing used for training and in the backend.
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    with open(ROOT / "test.csv", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    # matrix[true class][predicted class]
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    unsure = {"below": 60, "count": 0, "correct": 0}

    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = rows[start:start + 32]
            images = []
            for row in batch:
                name = re.split(r"[\\/]", row["image_path"])[-1]
                image = Image.open(dataset / row["label"] / name).convert("RGB")
                images.append(preprocess(image))
            scores, predicted = torch.softmax(model(torch.stack(images)), 1).max(1)

            for row, score, index in zip(batch, scores.tolist(), predicted.tolist()):
                true = CLASSES.index(row["label"])
                matrix[true][index] += 1
                if score * 100 < unsure["below"]:
                    unsure["count"] += 1
                    unsure["correct"] += int(true == index)

    correct = sum(matrix[i][i] for i in range(len(CLASSES)))
    results = {
        "model": "ResNet18", "weights": WEIGHTS.name, "classes": CLASSES,
        "total": len(rows), "correct": correct,
        "accuracy": round(100 * correct / len(rows), 2),
        "matrix": matrix, "unsure": unsure,
    }
    (ROOT / "test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Test accuracy: {results['accuracy']}% ({correct} of {len(rows)})")
    print("Saved to test_results.json")


if __name__ == "__main__":
    main()
