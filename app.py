import base64
import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="DermaVision AI", page_icon="🔬", layout="wide")

try:
    import tensorflow as tf
except ImportError as e:
    st.error("TensorFlow could not be loaded. Check requirements.txt and use Python 3.11.")
    st.code(str(e))
    st.stop()

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "skin_cancer_model.keras"
CLASS_PATH = BASE_DIR / "class_names.json"
IMG_SIZE = 180

# Keys are lowercase to match class_names.json
# code: (full name, group, description)
CLASS_INFO = {
    "mel": ("Melanoma", "cancer", "A serious skin cancer that starts in pigment cells."),
    "bcc": ("Basal cell carcinoma", "cancer", "A common skin cancer that usually grows slowly."),
    "akiec": ("Actinic keratosis / intraepithelial carcinoma", "cancer",
              "Sun-damaged or very early abnormal cells that can turn into cancer."),
    "nv": ("Melanocytic nevus (mole)", "benign", "A common mole made of pigment cells."),
    "bkl": ("Benign keratosis", "benign", "A non-cancerous rough or waxy growth."),
    "df": ("Dermatofibroma", "benign", "A small, firm, non-cancerous bump."),
    "vasc": ("Vascular lesion", "benign", "A spot made of blood vessels."),
}


def html(markup):
    """Render HTML. Indented or blank lines would be shown as a code block, so remove them."""
    clean = "".join(line.strip() + " " for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Source+Sans+3:wght@400;600&display=swap');
.stApp { background: #F2F5F7; color: #172535; }
.stApp p, .stApp li, .stApp label, .stApp small { font-family: 'Source Sans 3', sans-serif; }
.block-container { max-width: 1120px; padding-top: 3.5rem; }
.dv-head { border-bottom: 1px solid #CBD6DD; padding-bottom: 20px; margin-bottom: 12px; }
.dv-title { font: 700 clamp(2.2rem, 5vw, 3.4rem)/1.05 'Bricolage Grotesque', sans-serif; letter-spacing: -0.02em; }
.dv-sub { font-size: 1.15rem; color: #4A5D6E; margin-top: 8px; max-width: 620px; }
.dv-h { font: 500 1.35rem 'Bricolage Grotesque', sans-serif; margin: 12px 0 6px; }
[data-testid="stFileUploaderDropzone"] { background: #FFFFFF; border: 2px dashed #9C8BC4; border-radius: 14px; }
.dv-lens { width: min(100%, 360px); aspect-ratio: 1; margin: 22px auto 10px; padding: 14px; border-radius: 50%;
  background: repeating-conic-gradient(#172535 0 0.6deg, #FFFFFF 0.6deg 6deg);
  box-shadow: 0 18px 40px rgba(23,37,53,0.18); }
.dv-glass { width: 100%; height: 100%; border-radius: 50%; border: 10px solid #172535; overflow: hidden;
  background: radial-gradient(circle, #FFFFFF, #DCE4EA); display: flex; align-items: center; justify-content: center;
  text-align: center; color: #4A5D6E; }
.dv-glass img { width: 100%; height: 100%; object-fit: cover; }
.dv-note { text-align: center; color: #5C6F80; font-size: 0.95rem; }
.dv-panel { background: #FFFFFF; border-radius: 18px; padding: 26px; border: 1px solid #DCE4EA; }
.dv-name { font: 700 2rem/1.15 'Bricolage Grotesque', sans-serif; color: #53398F; }
.dv-score { font-size: 1.2rem; font-weight: 600; margin: 6px 0; }
.dv-advice { border-radius: 10px; padding: 12px 14px; margin-top: 14px; }
.dv-cancer { background: #FCE9E7; color: #7A1F16; }
.dv-benign { background: #E5F2EE; color: #14503F; }
.dv-row { margin: 14px 0; }
.dv-label { display: flex; justify-content: space-between; gap: 12px; }
.dv-track { height: 8px; background: #E4EAEF; border-radius: 8px; margin-top: 4px; overflow: hidden; }
.dv-fill { height: 100%; background: #9C8BC4; }
.dv-top .dv-label { font-weight: 600; }
.dv-top .dv-fill { background: #53398F; }
.dv-disclaimer { background: #FFF3D6; color: #5C4200; border-radius: 12px; padding: 18px 22px; margin-top: 36px; }
</style>
""")


@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    class_names = json.loads(CLASS_PATH.read_text())
    if model.output_shape[-1] != len(class_names):
        raise ValueError("Model outputs and class_names.json do not match.")
    return model, class_names


def predict(image):
    # The model has its own Rescaling layer, so pixels stay in the 0-255 range
    pixels = np.asarray(image.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32)
    model, class_names = load_model()
    scores = model.predict(pixels[None, ...], verbose=0)[0]
    return sorted(zip(class_names, scores * 100), key=lambda item: item[1], reverse=True)


def lens(image=None):
    if image is None:
        inside = "Your photo<br>appears here"
    else:
        small = image.copy()
        small.thumbnail((720, 720))
        buffer = io.BytesIO()
        small.save(buffer, format="JPEG", quality=90)
        data = base64.b64encode(buffer.getvalue()).decode()
        inside = f'<img src="data:image/jpeg;base64,{data}" alt="Uploaded skin photo">'
    html(f'<div class="dv-lens"><div class="dv-glass">{inside}</div></div>')


html("""
<div class="dv-head">
<div class="dv-title">DermaVision AI</div>
<div class="dv-sub">Upload a close-up photo of a skin spot and see which of seven lesion types the model finds most similar.</div>
</div>
""")

try:
    with st.spinner("Loading the model..."):
        load_model()
except Exception as e:
    st.error("The model could not be loaded.")
    st.code(str(e))
    st.stop()

left, right = st.columns([5, 6], gap="large")
image = None

with left:
    html('<div class="dv-h">Your photo</div>')
    uploaded = st.file_uploader("Choose a JPG or PNG image", type=["jpg", "jpeg", "png"])
    if uploaded:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        except Exception:
            st.error("This file could not be opened. Choose another JPG or PNG image.")
    lens(image)
    if image:
        html(f'<div class="dv-note">{image.width} × {image.height} pixels. '
             'This circle is a preview; the model reads the whole photo.</div>')

with right:
    html('<div class="dv-h">Result</div>')
    if image is None:
        rows = "".join(f'<div class="dv-row"><b>{name}</b><br>{about}</div>'
                       for name, _, about in CLASS_INFO.values())
        html(f'<div class="dv-panel">The model knows these seven types:{rows}</div>')
    else:
        try:
            with st.spinner("Analyzing the photo..."):
                results = predict(image)
        except Exception as e:
            st.error("The photo could not be analyzed.")
            st.code(str(e))
        else:
            code, score = results[0]
            name, group, about = CLASS_INFO[code]
            if group == "cancer":
                advice = ("This type is a skin cancer or pre-cancer. The model can be wrong, but if this is a real "
                          "spot on someone's skin, show it to a dermatologist soon.")
            else:
                advice = ("A harmless match does not rule out a problem. If a spot is new, changing, bleeding or "
                          "itching, show it to a dermatologist.")
            html(f"""
            <div class="dv-panel">
            <div class="dv-name">{name}</div>
            <div class="dv-score">Model score {score:.2f}%</div>
            <div>{about}</div>
            <div class="dv-advice dv-{group}">{advice}</div>
            </div>
            """)
            html('<div class="dv-h">All seven scores</div>')
            bars = ""
            for i, (code, score) in enumerate(results):
                bars += (f'<div class="dv-row {"dv-top" if i == 0 else ""}">'
                         f'<div class="dv-label"><span>{CLASS_INFO[code][0]}</span><span>{score:.2f}%</span></div>'
                         f'<div class="dv-track"><div class="dv-fill" style="width:{score:.2f}%"></div></div></div>')
            html(f'<div class="dv-panel">{bars}</div>')

html("""
<div class="dv-disclaimer">
<b>This is not a medical diagnosis.</b> DermaVision AI is a student project trained on the HAM10000 dataset.
It is not clinically tested and gives a result for any picture, even one that is not skin.
Do not make health decisions from it.
</div>
""")
