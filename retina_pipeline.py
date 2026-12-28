import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input


IMG_SIZE = (224, 224)


def standardize_fov(img, target_size=IMG_SIZE):
    """Crop retinal area, normalize illumination, and resize."""
    if img is None:
        return None

    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)
        center_x, center_y = x + w // 2, y + h // 2
        side = max(w, h)
        start_x = max(0, center_x - side // 2)
        start_y = max(0, center_y - side // 2)
        end_x = min(img.shape[1], start_x + side)
        end_y = min(img.shape[0], start_y + side)
        crop = img[start_y:end_y, start_x:end_x]
    else:
        h_img, w_img = img.shape[:2]
        side = int(min(h_img, w_img) * 0.9)
        start_x = (w_img - side) // 2
        start_y = (h_img - side) // 2
        crop = img[start_y:start_y + side, start_x:start_x + side]

    resized = cv2.resize(crop, target_size)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_channel)
    merged = cv2.merge((l_eq, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_wrapper(img):
    """Training/inference preprocessing wrapper for Keras generators."""
    standardized = standardize_fov(img)
    return preprocess_input(standardized.astype(np.float32))


def predict_with_flip_tta(model, img_rgb):
    """Use original + horizontal + vertical flip TTA."""
    v1 = preprocess_wrapper(img_rgb)
    v2 = preprocess_wrapper(cv2.flip(img_rgb, 1))
    v3 = preprocess_wrapper(cv2.flip(img_rgb, 0))
    preds = model.predict(np.array([v1, v2, v3]), verbose=0)
    return np.mean(preds, axis=0)
