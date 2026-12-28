import os
import random
import shutil

random.seed(42)

base = "dataset"
classes = ["Cholesterol", "Control", "DM", "Heart_Disease", "Hypertension"]

for cls in classes:
    src = os.path.join(base, cls)

    if not os.path.exists(src):
        continue

    files = os.listdir(src)
    random.shuffle(files)

    split_index = int(len(files) * 0.8)

    train_files = files[:split_index]
    val_files = files[split_index:]

    train_dir = os.path.join(base, "train", cls)
    val_dir = os.path.join(base, "val", cls)

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    for file in train_files:
        shutil.copy(
            os.path.join(src, file),
            os.path.join(train_dir, file)
        )

    for file in val_files:
        shutil.copy(
            os.path.join(src, file),
            os.path.join(val_dir, file)
        )

print("Dataset split complete!")
