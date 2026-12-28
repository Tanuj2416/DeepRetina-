import streamlit as st
import cv2
import numpy as np
import json
from tensorflow.keras.models import load_model
import os
from retina_pipeline import predict_with_flip_tta, standardize_fov

st.set_page_config(page_title="DeepRetina Dashboard", page_icon="🩺", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stAlert { border-radius: 10px; }
    .stProgress > div > div > div > div { background-color: #007bff; }
    h1 { color: #2c3e50; font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; }
    .prediction-box {
        padding: 20px; border-radius: 15px; background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model_cached():
    for path in ["models/best_model.keras", "models/deepretina_final.keras"]:
        if os.path.exists(path):
            try: return load_model(path)
            except: continue
    return None

model = load_model_cached()
if os.path.exists("models/class_names.json"):
    with open("models/class_names.json", "r", encoding="utf-8") as fp:
        class_names = json.load(fp)
else:
    class_names = ['Cholesterol', 'Control', 'DM', 'Heart_Disease', 'Hypertension']

st.title("🩺 DeepRetina: High-Accuracy Diagnosis")
st.markdown("AI-Powered Retinal Disease Classification with FOV Standardization")

if model is None:
    st.warning("⚠️ **Model Not Found**: Run `python train_model.py` first.")
else:
    col1, col2 = st.columns([1, 1], gap="large")
    with col1:
        st.subheader("📤 Upload Retinal Image")
        uploaded_file = st.file_uploader("Choose image", type=['jpg', 'png', 'jpeg'])
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, 1)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            st.image(img_rgb, caption="Original", use_column_width=True)
            with st.expander("👁️ FOV Standardized"):
                st.image(standardize_fov(img_rgb), caption="Processed", use_column_width=True)

    with col2:
        st.subheader("📊 Diagnostic Analysis")
        if uploaded_file is not None:
            with st.spinner("Analyzing..."):
                preds = predict_with_flip_tta(model, img_rgb)
                top_idx = np.argmax(preds)
                confidence = preds[top_idx] * 100
                
                st.markdown(f"""
                <div class="prediction-box">
                    <h3 style='margin-top:0;'>Diagnosis: <span style='color:#007bff;'>{class_names[top_idx]}</span></h3>
                    <p style='font-size:1.2rem;'>Confidence: <b>{confidence:.2f}%</b></p>
                </div>
                """, unsafe_allow_html=True)
                
                for i, name in enumerate(class_names):
                    col_n, col_b, col_v = st.columns([2, 5, 1])
                    with col_n: st.write(f"**{name}**")
                    with col_b: st.progress(int(preds[i]*100))
                    with col_v: st.write(f"{preds[i]*100:.1f}%")
        else:
            st.info("Upload an image to begin diagnosis...")

st.markdown("---")
st.markdown("<div style='text-align: center; color: gray;'>DeepRetina v4.0 | MobileNetV2 + FOV Standardization</div>", unsafe_allow_html=True)
