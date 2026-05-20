import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.set_page_config(page_title="Face Detection Demo", page_icon="🧠", layout="centered")

st.title("🧠 Face Detection Demo")
st.write("Aplikasi ini memakai model hasil training dari guided lab untuk memprediksi apakah gambar input berisi wajah atau bukan wajah.")

st.sidebar.header("Pengaturan")
model_choice = st.sidebar.selectbox("Pilih model", ["Standard CNN", "DB-VAE Encoder"])
threshold = st.sidebar.slider("Threshold prediksi wajah", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

# Menggunakan absolute path agar aman saat dibaca oleh server Streamlit Cloud
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATHS = {
    "Standard CNN": os.path.join(BASE_DIR, "standard_classifier.keras"),
    "DB-VAE Encoder": os.path.join(BASE_DIR, "dbvae_encoder.keras")
}
IMG_SIZE = (64, 64)

# --- FUNGSI LOAD MODEL LANGSUNG (TANPA BIKIN DARI AWAL) ---
@st.cache_resource
def load_selected_model(path):
    # Langsung load file .keras secara utuh
    return tf.keras.models.load_model(path, compile=False)

# Memuat model langsung berdasarkan file .keras
model = load_selected_model(MODEL_PATHS[model_choice])

uploaded_file = st.file_uploader("Upload gambar untuk diprediksi", type=["jpg", "jpeg", "png"])

def preprocess_image(image):
    image = image.convert("RGB")
    image_resized = image.resize(IMG_SIZE)
    x = np.array(image_resized).astype("float32") / 255.0
    x = np.expand_dims(x, axis=0)
    return x, image_resized

# --- FUNGSI PREDIKSI YANG AMAN DARI ERROR LOGIKA/ARRAY ---
def predict_probability(model, x):
    raw_output = model.predict(x, verbose=0)
    
    # Tetap pertahankan bagian ini agar output matriks [[nilai]] aman dikonversi ke float biasa
    try:
        final_output = float(np.array(raw_output).flatten()[0])
    except (TypeError, IndexError):
        final_output = float(raw_output)
        
    # Memastikan nilai probabilitas berada di rentang 0-1 (menggunakan sigmoid jika berupa logits)
    if final_output < 0 or final_output > 1:
        return float(tf.sigmoid(final_output).numpy())
        
    return final_output

if uploaded_file is None:
    st.info("Silakan upload gambar terlebih dahulu.")
else:
    image = Image.open(uploaded_file)
    st.subheader("Input Gambar")
    st.image(image, caption="Gambar yang di-upload", use_container_width=True)

    x, image_resized = preprocess_image(image)
    prob_face = predict_probability(model, x)
    label = "Wajah" if prob_face >= threshold else "Bukan wajah"

    st.subheader("Hasil Prediksi")
    st.metric("Probabilitas wajah", f"{prob_face:.2%}")
    st.progress(min(max(prob_face, 0.0), 1.0))
    st.write(f"Keputusan model: **{label}**")

    if prob_face >= threshold:
        st.success("Model cukup yakin bahwa gambar ini berisi wajah.")
    else:
        st.warning("Model belum cukup yakin bahwa gambar ini berisi wajah.")

    with st.expander("Detail preprocessing"):
        st.write(f"Ukuran input setelah resize: `{IMG_SIZE}`")
        st.write("Normalisasi: pixel dibagi 255 sehingga berada pada rentang 0–1.")
        st.image(image_resized, caption="Gambar setelah resize", use_container_width=False)

    with st.expander("Catatan bias dan etika"):
        st.write("Model deteksi wajah dapat memiliki bias jika data latih tidak seimbang. Gunakan aplikasi ini sebagai demo pembelajaran, bukan sistem keputusan penting.")
