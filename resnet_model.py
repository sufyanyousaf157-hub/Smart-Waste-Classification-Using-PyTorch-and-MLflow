
import torch.nn as nn
from torchvision import models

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

print(model)
print("ResNet18 model created successfully!")
