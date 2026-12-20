
import torch
import torch.nn as nn
import mlflow

from torchvision import models
from torch.optim import Adam
from data_loader import train_loader, val_loader

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Best learning rate from Optuna
learning_rate = 0.00036142248522050524

# Load pretrained ResNet18
model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Replace final classification layer
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 6)

model = model.to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = Adam(
    model.fc.parameters(),
    lr=learning_rate
)

epochs = 10
best_val_accuracy = 0

# MLflow experiment
mlflow.set_experiment("Smart-Waste-Classification")

with mlflow.start_run(run_name="ResNet18-Optuna-Best-LR"):

    mlflow.log_param("model", "ResNet18")
    mlflow.log_param("learning_rate", learning_rate)
    mlflow.log_param("epochs", epochs)

    for epoch in range(epochs):

        # Training
        model.train()

        running_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_accuracy = correct / total

        # Validation
        model.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_accuracy = val_correct / val_total

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Accuracy: {train_accuracy*100:.2f}% "
            f"Validation Accuracy: {val_accuracy*100:.2f}%"
        )

        mlflow.log_metric(
            "train_accuracy", train_accuracy, step=epoch+1
        )

        mlflow.log_metric(
            "validation_accuracy", val_accuracy, step=epoch+1
        )

        # Save best model
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                "resnet18_optuna.pth"
            )

    mlflow.log_metric(
        "best_validation_accuracy",
        best_val_accuracy
    )

    mlflow.log_artifact("resnet18_optuna.pth")

print("\nTraining completed!")
print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy*100:.2f}%"
)
print("Model saved as resnet18_optuna.pth")
