
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Dataset location
dataset_path = Path("dataset")

# Image extensions
extensions = [".jpg", ".jpeg", ".png"]

# Collect image paths and labels
data = []

for category_folder in dataset_path.iterdir():

    if category_folder.is_dir():

        for image in category_folder.iterdir():

            if image.suffix.lower() in extensions:
                data.append({
                    "image_path": str(image),
                    "label": category_folder.name
                })

# Convert to DataFrame
df = pd.DataFrame(data)

# First split: 70% training, 30% remaining
train_df, remaining_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["label"]
)

# Second split: 15% validation, 15% testing
val_df, test_df = train_test_split(
    remaining_df,
    test_size=0.50,
    random_state=42,
    stratify=remaining_df["label"]
)

# Save the splits
train_df.to_csv("train.csv", index=False)
val_df.to_csv("validation.csv", index=False)
test_df.to_csv("test.csv", index=False)

print("Dataset splitting completed!")
print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))
print("Total images:", len(df))
