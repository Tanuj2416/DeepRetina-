import os
import cv2
import numpy as np
import json
from tensorflow.keras.models import load_model
from retina_pipeline import predict_with_flip_tta

MODEL_PATH = "models/best_model.keras"
if not os.path.exists(MODEL_PATH): MODEL_PATH = "models/deepretina_final.keras"
if not os.path.exists(MODEL_PATH):
    print("Error: Model not found. Run python train_model.py first."); exit()
print(f"Loading model from {MODEL_PATH}...")
model = load_model(MODEL_PATH)

if os.path.exists("models/class_names.json"):
    with open("models/class_names.json", "r", encoding="utf-8") as fp:
        class_names = json.load(fp)
else:
    class_names = ['Cholesterol', 'Control', 'DM', 'Heart_Disease', 'Hypertension']

img_path = "test.jpg"
if not os.path.exists(img_path):
    print(f"Warning: {img_path} not found. Searching dataset...")
    for root, dirs, files in os.walk("dataset"):
        for f in files:
            if f.endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(root, f); break
        if img_path != "test.jpg": break

img_bgr = cv2.imread(img_path)
if img_bgr is None: print(f"Error: Could not read {img_path}"); exit()
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

print("Applying TTA with FOV Standardization...")
final_pred = predict_with_flip_tta(model, img_rgb)
top_idx = np.argmax(final_pred)

print(f"\n{'='*35}")
print(f"  DEEP RETINA TTA PREDICTION")
print(f"{'='*35}")
print(f"Predicted : {class_names[top_idx]} ({final_pred[top_idx]*100:.2f}%)")
print(f"{'-'*35}")
for name, prob in zip(class_names, final_pred):
    print(f"  {name:15}: {prob*100:6.2f}%")
print(f"{'='*35}")
