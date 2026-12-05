# -*- coding: utf-8 -*-
"""Demo klasifikasi kelelahan dari citra wajah (ResNet-50 + Grad-CAM).
Hanya untuk demonstrasi penelitian: estimasi awal untuk mitigasi dini, BUKAN alat klinis/skrining/diagnosis."""
import os, urllib.request
import numpy as np
import cv2
import streamlit as st
from PIL import Image

MODEL_PATH = "models/model_netral_finetuned_resnet50.keras"
IMG = 224
MARGIN = 0.20
THRESH = 0.5

st.set_page_config(page_title="Klasifikasi Kelelahan Wajah", page_icon="😴", layout="centered")


@st.cache_resource(show_spinner="Memuat model (sekali saja)...")
def load_model():
    import tensorflow as tf
    if not os.path.exists(MODEL_PATH):
        url = st.secrets.get("MODEL_URL", os.environ.get("MODEL_URL", "")) if hasattr(st, "secrets") else os.environ.get("MODEL_URL", "")
        if not url:
            raise FileNotFoundError(
                "File model tidak ditemukan di models/. Letakkan di repo (Git LFS) atau set MODEL_URL di Secrets.")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(url, MODEL_PATH)
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


@st.cache_resource
def load_detector():
    name = "haarcascade_frontalface_default.xml"
    base = getattr(getattr(cv2, "data", None), "haarcascades", None)
    cands = ([base + name] if base else []) + [os.path.join(os.path.dirname(cv2.__file__), "data", name)]
    for path in cands:
        if os.path.exists(path):
            det = cv2.CascadeClassifier(path)
            if not det.empty():
                return det
    raise FileNotFoundError("File Haar Cascade tidak ditemukan; pakai opencv-python-headless versi 4.x")


def crop_face(rgb):
    """Haar Cascade (scaleFactor 1,1; minNeighbors 5; min 60x60), wajah terbesar, margin 20%."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    faces = load_detector().detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None, None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    x0, y0 = max(int(x - MARGIN * w), 0), max(int(y - MARGIN * h), 0)
    x1 = min(int(x + w * (1 + MARGIN)), rgb.shape[1])
    y1 = min(int(y + h * (1 + MARGIN)), rgb.shape[0])
    face = cv2.resize(rgb[y0:y1, x0:x1], (IMG, IMG))
    boxed = rgb.copy()
    cv2.rectangle(boxed, (x0, y0), (x1, y1), (255, 200, 0), 3)
    return face, boxed


def preprocess(face_rgb):
    """Setara resnet50.preprocess_input: RGB->BGR lalu kurangi rata-rata ImageNet."""
    x = face_rgb.astype("float32")[..., ::-1]
    x -= np.array([103.939, 116.779, 123.68], dtype="float32")
    return x[None]


def gradcam(model, x):
    import tensorflow as tf
    backbone = model.layers[1]          # ResNet-50 tanpa top; keluarannya = conv5_block3_out
    gap, drop, dense = model.layers[2], model.layers[3], model.layers[4]
    xt = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        conv = backbone(xt, training=False)
        tape.watch(conv)
        score = dense(drop(gap(conv), training=False))[:, 0]
    grads = tape.gradient(score, conv)
    w = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * conv, axis=-1))[0].numpy()
    cam = cv2.resize(cam, (IMG, IMG))
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def overlay(face, cam):
    heat = cv2.applyColorMap((cam * 255).astype("uint8"), cv2.COLORMAP_JET)[..., ::-1]
    return (0.55 * face + 0.45 * heat).astype("uint8")


st.title("Klasifikasi Kelelahan dari Citra Wajah")
st.caption("ResNet-50 + Grad-CAM · Mini-project Integrasi Sains dan Matematika, Kelompok 1")
st.warning(
    "Demo penelitian. Hasil hanya **estimasi awal untuk mitigasi dini** (mis. pengingat istirahat), "
    "**bukan alat klinis, skrining, atau diagnosis**. Model dilatih pada 468 citra berekspresi netral dan "
    "kecerahan citra dapat memengaruhi hasil.")

src = st.radio("Sumber foto", ["Unggah file", "Kamera"], horizontal=True)
file = st.file_uploader("Foto wajah (ekspresi netral, menghadap depan)", type=["jpg", "jpeg", "png"]) \
    if src == "Unggah file" else st.camera_input("Ambil foto")
show_cam = st.checkbox("Tampilkan Grad-CAM", value=True)

if file is not None:
    rgb = np.array(Image.open(file).convert("RGB"))
    face, boxed = crop_face(rgb)
    if face is None:
        st.error("Wajah tidak terdeteksi. Coba foto menghadap depan dengan cahaya cukup.")
        st.stop()
    try:
        model = load_model()
    except Exception as e:
        st.error(f"Model gagal dimuat: {e}")
        st.stop()
    prob = float(model.predict(preprocess(face), verbose=0)[0, 0])
    label = "Fatigue (cenderung lelah)" if prob >= THRESH else "NonFatigue (cenderung tidak lelah)"
    c1, c2 = st.columns(2)
    c1.image(boxed, caption="Wajah terdeteksi", use_container_width=True)
    c2.image(face, caption="Masukan model 224×224", use_container_width=True)
    st.metric("Skor Fatigue (0–1)", f"{prob:.3f}")
    st.progress(min(max(prob, 0.0), 1.0))
    (st.error if prob >= THRESH else st.success)(f"Klasifikasi: **{label}** (ambang {THRESH})")
    if show_cam:
        st.image(overlay(face, gradcam(model, preprocess(face))),
                 caption="Grad-CAM: area yang menyumbang skor Fatigue. Bukan bukti sebab-akibat.",
                 use_container_width=True)
    st.caption("Foto diproses di memori dan tidak disimpan oleh aplikasi ini.")
