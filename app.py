import base64
import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from chatbot import chatbot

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
.stApp { background: radial-gradient(1100px 500px at 85% -5%, #E4DDF5, transparent), #F4F6FA; color: #172535; }
.stApp p, .stApp li, .stApp label, .stApp small { font-family: 'Source Sans 3', sans-serif; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1160px; padding-top: 3.5rem; padding-bottom: 7rem; }
.dv-hero { display: flex; align-items: center; justify-content: space-between; gap: 32px; overflow: hidden;
  background: linear-gradient(125deg, #15132E 0%, #2F2161 55%, #53398F 100%); color: #FFFFFF;
  border-radius: 28px; padding: 46px 52px; box-shadow: 0 24px 60px rgba(47,33,97,0.28); }
.dv-title { font: 700 clamp(2.3rem, 5vw, 3.9rem)/1.02 'Bricolage Grotesque', sans-serif; letter-spacing: -0.025em; }
.dv-sub { font-size: 1.18rem; color: #DAD3F2; margin-top: 14px; max-width: 540px; }
.dv-orbit { flex: 0 0 190px; height: 190px; border-radius: 50%; padding: 12px;
  background: repeating-conic-gradient(#C9BCF0 0 0.7deg, transparent 0.7deg 7.5deg); }
.dv-orbit div { width: 100%; height: 100%; border-radius: 50%; border: 8px solid #FFFFFF;
  background: radial-gradient(circle at 46% 52%, #5A2E22 0 14%, #9B5A40 15% 27%, #EBC3AC 30% 100%); }
.dv-h { font: 700 1.4rem 'Bricolage Grotesque', sans-serif; margin: 26px 0 8px; }
[data-testid="stFileUploaderDropzone"] { background: #FFFFFF; border: 2px dashed #8D78C4; border-radius: 18px; padding: 22px; }
.dv-lens { width: min(100%, 370px); aspect-ratio: 1; margin: 22px auto 12px; padding: 14px; border-radius: 50%;
  background: repeating-conic-gradient(#2F2161 0 0.6deg, #FFFFFF 0.6deg 6deg);
  box-shadow: 0 24px 54px rgba(47,33,97,0.25); }
.dv-glass { width: 100%; height: 100%; border-radius: 50%; border: 10px solid #1C1840; overflow: hidden;
  background: radial-gradient(circle, #FFFFFF, #DDD8EE); display: flex; align-items: center; justify-content: center;
  text-align: center; color: #5A5478; }
.dv-glass img { width: 100%; height: 100%; object-fit: cover; }
.dv-note { text-align: center; color: #5C6F80; font-size: 0.95rem; }
.dv-panel { background: #FFFFFF; border-radius: 22px; padding: 28px; box-shadow: 0 12px 34px rgba(28,24,64,0.08); }
.dv-name { font: 700 2.2rem/1.12 'Bricolage Grotesque', sans-serif; color: #2F2161; }
.dv-score { font-size: 1.2rem; font-weight: 600; color: #53398F; margin: 8px 0; }
.dv-advice { border-radius: 12px; padding: 14px 16px; margin-top: 16px; }
.dv-cancer { background: #FCE9E7; color: #7A1F16; }
.dv-benign { background: #E5F2EE; color: #14503F; }
.dv-row { margin: 14px 0; }
.dv-label { display: flex; justify-content: space-between; gap: 12px; }
.dv-track { height: 9px; background: #ECEAF4; border-radius: 9px; margin-top: 4px; overflow: hidden; }
.dv-fill { height: 100%; background: #9C8BC4; border-radius: 9px; }
.dv-top .dv-label { font-weight: 600; }
.dv-top .dv-fill { background: linear-gradient(90deg, #2F2161, #7B5CD0); }
.dv-cols { display: flex; align-items: flex-end; gap: 8px; }
.dv-col { flex: 1; min-width: 0; text-align: center; }
.dv-plot { height: 210px; display: flex; flex-direction: column; justify-content: flex-end; align-items: center;
  border-bottom: 1px solid #CBD0DE; }
.dv-bar { width: min(100%, 24px); background: #9C8BC4; border-radius: 4px 4px 0 0; }
.dv-col.dv-top .dv-bar { background: #53398F; }
.dv-val { font-size: 0.8rem; margin-bottom: 3px; }
.dv-axis { font-size: 0.8rem; color: #5C6F80; margin-top: 6px; line-height: 1.2; min-height: 2.4em; }
.dv-donut { width: 210px; height: 210px; margin: 6px auto 16px; border-radius: 50%; display: flex;
  align-items: center; justify-content: center; }
.dv-hole { width: 136px; height: 136px; border-radius: 50%; background: #FFFFFF; display: flex; flex-direction: column;
  align-items: center; justify-content: center; font: 700 1.6rem 'Bricolage Grotesque', sans-serif; }
.dv-hole span { font: 400 0.85rem 'Source Sans 3', sans-serif; color: #5C6F80; }
.dv-key { display: inline-block; width: 11px; height: 11px; border-radius: 3px; margin-right: 8px; }
.dv-disclaimer { background: #FFF3D6; color: #5C4200; border-radius: 14px; padding: 18px 22px; margin-top: 36px; }
[data-testid="stPopover"] { position: fixed; right: 24px; bottom: 72px; z-index: 999990; width: auto !important; }
[data-testid="stPopoverButton"] { width: 64px; height: 64px; border-radius: 50%; border: 3px solid #FFFFFF;
  background: #53398F; box-shadow: 0 12px 30px rgba(47,33,97,0.4); }
[data-testid="stPopoverButton"] p { font-size: 28px; }
[data-testid="stPopoverButton"] [data-testid="stIconMaterial"], [data-testid="stPopoverButton"] svg { display: none; }
[data-testid="stPopoverBody"] { width: min(390px, 92vw); }
@media (max-width: 700px) { .dv-hero { padding: 30px 24px; } .dv-orbit { display: none; } }
@media (max-width: 700px) { .dv-cols { gap: 3px; } .dv-val { font-size: 0.7rem; } .dv-axis { writing-mode: vertical-rl; transform: rotate(180deg); height: 84px; margin: 6px auto 0; } }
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


SHORT = {"mel": "Melanoma", "nv": "Mole", "bcc": "Basal cell", "akiec": "Actinic",
         "bkl": "Keratosis", "df": "Dermato&shy;fibroma", "vasc": "Vascular"}


def charts(results):
    top = results[0][0]
    columns = ""
    # Fixed order, so each class keeps the same place for every photo
    scores = {code: float(score) for code, score in results}
    for code in SHORT:
        score = scores[code]
        columns += (f'<div class="dv-col {"dv-top" if code == top else ""}" title="{CLASS_INFO[code][0]}: {score:.2f}%">'
                    f'<div class="dv-plot"><div class="dv-val">{score:.1f}%</div>'
                    f'<div class="dv-bar" style="height:{score * 1.8:.1f}px"></div></div>'
                    f'<div class="dv-axis">{SHORT[code]}</div></div>')
    cancer = sum(score for code, score in scores.items() if CLASS_INFO[code][1] == "cancer")
    benign = 100 - cancer

    wide, narrow = st.columns([8, 5], gap="large")
    with wide:
        html('<div class="dv-h">Score by lesion type</div>')
        html(f'<div class="dv-panel"><div class="dv-cols">{columns}</div></div>')
    with narrow:
        html('<div class="dv-h">Score by group</div>')
        html(f"""
        <div class="dv-panel">
        <div class="dv-donut" style="background:conic-gradient(#6B4FBB 0 {cancer:.2f}%, #FFFFFF 0 {cancer + 0.6:.2f}%, #009E83 0 99.4%, #FFFFFF 0)">
        <div class="dv-hole">{max(cancer, benign):.1f}%<span>{"cancer group" if cancer >= benign else "harmless group"}</span></div>
        </div>
        <div class="dv-label"><span><i class="dv-key" style="background:#6B4FBB"></i>Cancer or pre-cancer types</span><span>{cancer:.2f}%</span></div>
        <div class="dv-label"><span><i class="dv-key" style="background:#009E83"></i>Harmless types</span><span>{benign:.2f}%</span></div>
        <div class="dv-note">These are model scores, not the chance of having cancer.</div>
        </div>
        """)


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
<div class="dv-hero">
<div>
<div class="dv-title">DermaVision AI</div>
<div class="dv-sub">Upload a close-up photo of a skin spot and see which of seven lesion types the model finds most similar.</div>
</div>
<div class="dv-orbit" aria-hidden="true"><div></div></div>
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
results = None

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

if results:
    charts(results)

html("""
<div class="dv-disclaimer">
<b>This is not a medical diagnosis.</b> DermaVision AI is a student project trained on the HAM10000 dataset.
It is not clinically tested and gives a result for any picture, even one that is not skin.
Do not make health decisions from it.
</div>
""")

chatbot()
