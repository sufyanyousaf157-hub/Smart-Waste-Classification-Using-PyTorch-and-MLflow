
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow

from model import WasteCNN
from data_loader import train_loader, val_loader

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

model = WasteCNN(num_classes=6).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 10
best_val_accuracy = 0.0

# Start MLflow experiment
mlflow.set_experiment("Smart-Waste-Classification")

with mlflow.start_run(run_name="CNN-Baseline"):

    # Track parameters
    mlflow.log_param("model", "Custom CNN")
    mlflow.log_param("learning_rate", 0.001)
    mlflow.log_param("batch_size", 32)
    mlflow.log_param("epochs", epochs)
    mlflow.log_param("optimizer", "Adam")
    mlflow.log_param("loss_function", "CrossEntropyLoss")

    for epoch in range(epochs):

        model.train()
        running_loss = 0.0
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

        train_accuracy = 100 * correct / total
        average_loss = running_loss / len(train_loader)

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

        val_accuracy = 100 * val_correct / val_total

        # Log metrics in MLflow
        mlflow.log_metric(
            "train_loss", average_loss, step=epoch + 1
        )
        mlflow.log_metric(
            "train_accuracy", train_accuracy, step=epoch + 1
        )
        mlflow.log_metric(
            "validation_accuracy", val_accuracy, step=epoch + 1
        )

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {average_loss:.4f} "
            f"Train Accuracy: {train_accuracy:.2f}% "
            f"Validation Accuracy: {val_accuracy:.2f}%"
        )

        # Save best model using validation accuracy
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                "waste_cnn.pth"
            )

    # Log final best model artifact
    mlflow.log_artifact("waste_cnn.pth")

    mlflow.log_metric(
        "best_validation_accuracy",
        best_val_accuracy
    )

    print("Best validation accuracy:", best_val_accuracy)

print("Training and MLflow tracking completed!")
