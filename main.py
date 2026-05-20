### Challenge 1B — Generate Template app.py Streamlit ###

# Cell ini membuat file app.py yang bisa langsung kamu jalankan dari terminal:
# streamlit run app.py

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(page_title="Face Detection Demo", page_icon="🧠", layout="centered")

st.title("🧠 Face Detection Demo")
st.write("Aplikasi ini memakai model hasil training dari guided lab untuk memprediksi apakah gambar input berisi wajah atau bukan wajah.")

st.sidebar.header("Pengaturan")
model_choice = st.sidebar.selectbox("Pilih model", ["Standard CNN", "DB-VAE Encoder"])
threshold = st.sidebar.slider("Threshold prediksi wajah", min_value=0.0, max_value=1.0, value=0.5, step=0.05)

MODEL_PATHS = {
    "Standard CNN": "standard_classifier.keras",
    "DB-VAE Encoder": "dbvae_encoder.keras"
}
IMG_SIZE = (64, 64)  # TODO: sesuaikan jika ukuran input modelmu berbeda

@st.cache_resource

# Tambahkan kelas tiruan ini tepat di atas fungsi load_selected_model
@tf.keras.utils.register_keras_serializable()
class CustomDense(tf.keras.layers.Dense):
    def __init__(self, *args, **kwargs):
        # Hapus paksa parameter yang bikin crash jika terdeteksi
        kwargs.pop('quantization_config', None)
        super().__init__(*args, **kwargs)

def load_selected_model(path):
    # Masukkan CustomDense ke dalam custom_objects agar Keras menggunakannya
    return tf.keras.models.load_model(
        path, 
        compile=False, 
        custom_objects={"Dense": CustomDense}
    )

model = load_selected_model(MODEL_PATHS[model_choice])
uploaded_file = st.file_uploader("Upload gambar untuk diprediksi", type=["jpg", "jpeg", "png"])

def preprocess_image(image):
    image = image.convert("RGB")
    image_resized = image.resize(IMG_SIZE)
    x = np.array(image_resized).astype("float32") / 255.0
    x = np.expand_dims(x, axis=0)
    return x, image_resized

def predict_probability(model, x):
    # 1. Ambil prediksi dari model
    raw_output = model.predict(x, verbose=0)
    
    # 2. Paksa ambil elemen pertama dan ubah langsung menjadi tipe float Python
    # Ini otomatis memecah struktur array/tensor [[0.75]] menjadi angka 0.75 biasa
    try:
        # Jika output berupa array/tensor (bisa single maupun batch)
        final_output = float(np.array(raw_output).flatten()[0])
    except (TypeError, IndexError):
        # Backup jika output sudah berupa list atau angka tunggal
        final_output = float(raw_output)
        
    # 3. Sekarang pengecekan logika ini dijamin aman karena final_output adalah float biasa
    if final_output < 0 or final_output > 1:
        # Jika nilai di luar 0 dan 1, gunakan sigmoid bawaan tf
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



