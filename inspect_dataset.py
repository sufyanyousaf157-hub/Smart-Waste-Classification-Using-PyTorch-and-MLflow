
from pathlib import Path

dataset_path = Path("dataset")

categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

total_images = 0

for category in categories:
    folder = dataset_path / category

    images = [
        file for file in folder.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]

    count = len(images)
    total_images += count

    print(f"{category}: {count} images")

print("-" * 30)
print("Total images:", total_images)
