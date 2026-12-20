
import torch
import torch.nn as nn
from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from model import WasteCNN
from data_loader import test_loader

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

class_names = [
    "cardboard", "glass", "metal",
    "paper", "plastic", "trash"
]


def evaluate_model(model, model_name):

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            all_predictions.extend(predicted.cpu().tolist())
            all_labels.extend(labels.tolist())

    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    print("\n" + "=" * 50)
    print(model_name)
    print("=" * 50)

    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(classification_report(
        all_labels,
        all_predictions,
        labels=list(range(6)),
        target_names=class_names,
        zero_division=0
    ))

    print("Confusion Matrix:")

    print(confusion_matrix(
        all_labels, all_predictions
    ))


# 1. Load Custom CNN
cnn = WasteCNN(num_classes=6).to(device)

cnn.load_state_dict(
    torch.load(
        "waste_cnn.pth",
        map_location=device,
        weights_only=True
    )
)

evaluate_model(cnn, "CUSTOM CNN")


# 2. Load ResNet18
resnet = models.resnet18(
    weights=None
)

resnet.fc = nn.Linear(512, 6)

resnet.load_state_dict(
    torch.load(
        "resnet18_waste.pth",
        map_location=device,
        weights_only=True
    )
)

resnet = resnet.to(device)

evaluate_model(resnet, "RESNET18")


print("\nBoth models evaluated successfully!")

# 3. Load Optuna-tuned ResNet18

optuna_resnet = models.resnet18(weights=None)

optuna_resnet.fc = nn.Linear(512, 6)

optuna_resnet.load_state_dict(
    torch.load(
        "resnet18_optuna.pth",
        map_location=device,
        weights_only=True
    )
)

optuna_resnet = optuna_resnet.to(device)

evaluate_model(
    optuna_resnet,
    "OPTUNA-TUNED RESNET18"
)
