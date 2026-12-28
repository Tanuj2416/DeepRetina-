import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.regularizers import l2

from retina_pipeline import IMG_SIZE, preprocess_wrapper

# ======================
# CONFIGURATION
# ======================
SEED = 42
BATCH_SIZE = 16
EPOCHS_PHASE1 = 18
EPOCHS_PHASE2 = 45
DATASET_DIR = "dataset"
LABEL_SMOOTHING = 0.08
WEIGHT_DECAY = 1e-4


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_data_paths_and_labels(data_dir):
    filepaths, labels = [], []
    candidate_classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    classes = []
    for cls_name in candidate_classes:
        if cls_name.startswith("."):
            continue
        cls_path = os.path.join(data_dir, cls_name)
        class_has_image = False
        for file_name in os.listdir(cls_path):
            if file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                class_has_image = True
                filepaths.append(os.path.join(cls_path, file_name))
                labels.append(cls_name)
        if class_has_image:
            classes.append(cls_name)
    return filepaths, labels, classes


def create_model(num_classes):
    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    x = base_model.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu", kernel_regularizer=l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=l2(WEIGHT_DECAY))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    output = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs=base_model.input, outputs=output)
    return model, base_model


def main():
    seed_everything()
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    filepaths, labels, classes = get_data_paths_and_labels(DATASET_DIR)
    if len(classes) < 2:
        raise ValueError("Need at least 2 classes in dataset.")

    df = pd.DataFrame({"filepath": filepaths, "label": labels})
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)

    print(f"\nClass Distribution (All): {df['label'].value_counts().to_dict()}")
    print(f"Class Distribution (Train): {train_df['label'].value_counts().to_dict()}")
    print(f"Class Distribution (Val): {val_df['label'].value_counts().to_dict()}")

    train_counts = train_df["label"].value_counts().to_dict()
    total = float(len(train_df))
    class_weights_dict = {
        idx: total / (len(classes) * train_counts[cls_name])
        for idx, cls_name in enumerate(classes)
    }
    print(f"Class Weights (Train only): {class_weights_dict}")

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_wrapper,
        horizontal_flip=True,
        vertical_flip=True,
        fill_mode="reflect",
    )
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_wrapper)

    train_data = train_datagen.flow_from_dataframe(
        train_df,
        x_col="filepath",
        y_col="label",
        classes=classes,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
        seed=SEED,
    )
    val_data = val_datagen.flow_from_dataframe(
        val_df,
        x_col="filepath",
        y_col="label",
        classes=classes,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    model, base_model = create_model(num_classes=len(classes))

    print("\n[PHASE 1] Train custom head on frozen ResNet50...")
    base_model.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS_PHASE1,
        class_weight=class_weights_dict,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            ModelCheckpoint("models/best_model_p1.keras", monitor="val_accuracy", save_best_only=True),
        ],
        verbose=1,
    )

    print("\n[PHASE 2] Fine-tune deeper ResNet50 blocks...")
    base_model.trainable = True
    for layer in base_model.layers[:-60]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
        metrics=["accuracy"],
    )
    history = model.fit(
        train_data,
        validation_data=val_data,
        epochs=EPOCHS_PHASE2,
        class_weight=class_weights_dict,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.4, patience=4, min_lr=1e-7, verbose=1),
            ModelCheckpoint("models/best_model.keras", monitor="val_accuracy", save_best_only=True, verbose=1),
            CSVLogger("outputs/training_log.csv"),
        ],
        verbose=1,
    )

    model.save("models/deepretina_final.keras")
    with open("models/class_names.json", "w", encoding="utf-8") as fp:
        json.dump(classes, fp, indent=2)

    val_data.reset()
    y_pred_probs = model.predict(val_data, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_data.classes

    print("\n" + "=" * 52)
    print("FINAL CLASSIFICATION REPORT")
    print("=" * 52)
    print(classification_report(y_true, y_pred, target_names=classes))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title("Final Confusion Matrix")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=160)

    best_val_acc = max(history.history.get("val_accuracy", [0.0]))
    print(f"\nBest validation accuracy: {best_val_acc * 100:.2f}%")
    if best_val_acc < 0.85:
        print("Tip: train longer in phase 2 or increase input image quality.")
    print("Training complete. Model saved to models/best_model.keras")


if __name__ == "__main__":
    main()
