
import torch
import torch.nn as nn
import optuna
import mlflow

from torchvision import models
from torch.optim import Adam
from data_loader import train_loader, val_loader

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# MLflow experiment
mlflow.set_experiment("Smart-Waste-Classification")


def objective(trial):

    # Hyperparameters selected by Optuna
    learning_rate = trial.suggest_float(
        "learning_rate", 1e-5, 1e-2, log=True
    )

    # Load pretrained ResNet18
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Freeze pretrained layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace final layer
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 6)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        model.fc.parameters(),
        lr=learning_rate
    )

    best_val_accuracy = 0

    # Train model
    for epoch in range(5):

        model.train()

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

        # Validation
        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_accuracy = correct / total

        best_val_accuracy = max(
            best_val_accuracy,
            val_accuracy
        )

    # Log this trial in MLflow
    with mlflow.start_run(nested=True):

        mlflow.log_param(
            "learning_rate", learning_rate
        )

        mlflow.log_metric(
            "best_validation_accuracy",
            best_val_accuracy
        )

        mlflow.log_param("epochs", 5)
        mlflow.log_param("model", "ResNet18")

    return best_val_accuracy


# Create Optuna study
study = optuna.create_study(
    direction="maximize"
)

# Run 5 trials
study.optimize(objective, n_trials=5)

print("\nBest Trial:")
print(study.best_trial)

print("\nBest Hyperparameters:")
print(study.best_params)

print("\nBest Validation Accuracy:")
print(study.best_value * 100, "%")
