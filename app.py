import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(
    page_title="DermaVision AI",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "skin_cancer_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
IMAGE_SIZE = 180

# ============================================================
# ADVANCED UI
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp {
        background:
            radial-gradient(circle at 10% 5%, rgba(77, 124, 255, .18), transparent 28%),
            radial-gradient(circle at 90% 15%, rgba(0, 210, 180, .12), transparent 25%),
            linear-gradient(135deg, #07111f 0%, #0b1628 45%, #07111f 100%);
        color: #eef5ff;
        font-family: 'Inter', sans-serif;
    }

    [data-testid="stHeader"] {
        background: rgba(0,0,0,0);
    }

    [data-testid="stSidebar"] {
        background: rgba(5, 13, 26, .88);
        border-right: 1px solid rgba(255,255,255,.08);
    }

    .hero {
        padding: 34px 36px;
        border: 1px solid rgba(255,255,255,.10);
        border-radius: 28px;
        background: linear-gradient(135deg, rgba(20,35,61,.82), rgba(8,20,37,.72));
        box-shadow: 0 25px 70px rgba(0,0,0,.28);
        margin-bottom: 22px;
    }

    .badge {
        display: inline-block;
        padding: 7px 13px;
        border-radius: 999px;
        background: rgba(65, 144, 255, .14);
        border: 1px solid rgba(93, 163, 255, .28);
        color: #9dccff;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: .7px;
        text-transform: uppercase;
    }

    .hero h1 {
        margin: 14px 0 8px;
        font-size: 46px;
        line-height: 1.05;
        font-weight: 800;
        letter-spacing: -1.8px;
    }

    .gradient-text {
        background: linear-gradient(90deg, #ffffff, #8fc5ff, #77e6d2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero p {
        color: #aabbd0;
        font-size: 16px;
        max-width: 850px;
        line-height: 1.7;
        margin-bottom: 0;
    }

    .panel {
        padding: 24px;
        border-radius: 22px;
        background: rgba(13, 27, 47, .72);
        border: 1px solid rgba(255,255,255,.09);
        box-shadow: 0 16px 50px rgba(0,0,0,.18);
    }

    .section-title {
        font-size: 20px;
        font-weight: 800;
        margin-bottom: 6px;
    }

    .muted {
        color: #91a5bd;
        font-size: 13px;
        line-height: 1.6;
    }

    .result-card {
        padding: 22px;
        border-radius: 20px;
        background: linear-gradient(135deg, rgba(36,68,105,.65), rgba(15,34,57,.75));
        border: 1px solid rgba(117,183,255,.16);
        margin-top: 18px;
    }

    .result-label {
        color: #93a9c1;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 700;
    }

    .result-value {
        font-size: 34px;
        font-weight: 800;
        margin-top: 4px;
    }

    .metric-card {
        padding: 18px;
        border-radius: 18px;
        background: rgba(255,255,255,.045);
        border: 1px solid rgba(255,255,255,.08);
    }

    .metric-number {
        font-size: 25px;
        font-weight: 800;
        color: #dcecff;
    }

    .metric-label {
        font-size: 12px;
        color: #8fa5bd;
        margin-top: 4px;
    }

    .disclaimer {
        padding: 16px 18px;
        border-radius: 16px;
        background: rgba(255, 174, 66, .08);
        border: 1px solid rgba(255, 174, 66, .20);
        color: #d9c7a8;
        font-size: 12px;
        line-height: 1.65;
        margin-top: 18px;
    }

    .stButton > button {
        width: 100%;
        border-radius: 13px;
        border: 1px solid rgba(115,180,255,.28);
        background: linear-gradient(90deg, #2774d8, #1f9d9a);
        color: white;
        font-weight: 800;
        padding: 12px 18px;
        box-shadow: 0 10px 25px rgba(20,100,180,.20);
    }

    .stButton > button:hover {
        border-color: rgba(255,255,255,.45);
        transform: translateY(-1px);
    }

    [data-testid="stFileUploader"] {
        background: rgba(255,255,255,.025);
        border: 1px dashed rgba(124,181,237,.35);
        border-radius: 18px;
        padding: 10px;
    }

    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# MODEL LOADING
# ============================================================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_data
def load_classes():
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🔬 DermaVision AI")
    st.caption("CNN Skin Lesion Classification")
    st.divider()

    st.markdown("### Project")
    st.write("**Model:** Custom CNN")
    st.write("**Input:** 180 × 180 RGB")
    st.write("**Dataset:** HAM10000")
    st.write("**Framework:** TensorFlow / Keras")

    st.divider()
    st.markdown("### Workflow")
    st.markdown(
        """
        **01** Upload image  
        **02** Run CNN  
        **03** View predicted class  
        **04** Compare class scores
        """
    )

    st.divider()
    st.caption("Academic / educational demonstration")

# ============================================================
# HERO
# ============================================================
st.markdown(
    """
    <div class="hero">
        <span class="badge">AI • Computer Vision • CNN</span>
        <h1><span class="gradient-text">DermaVision AI</span></h1>
        <p>
            An interactive skin-lesion image classification interface powered
            by your trained convolutional neural network. Upload an image,
            run the model, and explore its predicted dataset class and score
            distribution.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# LOAD ASSETS
# ============================================================
if not MODEL_PATH.exists() or not CLASS_NAMES_PATH.exists():
    st.error(
        "Required model files are missing. Put "
        "`skin_cancer_model.keras` and `class_names.json` "
        "in the same folder as `app.py`."
    )
    st.stop()

try:
    model = load_model()
    class_names = load_classes()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

# ============================================================
# MAIN LAYOUT
# ============================================================
left, right = st.columns([1.05, 1], gap="large")

with left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">📤 Upload an image</div>'
        '<div class="muted">Use a JPG, JPEG or PNG image. '
        'For best results, use an image visually similar to the '
        'dermatoscopic images represented in the training dataset.</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        run = st.button("⚡ Run CNN Prediction", type="primary")

        if run:
            with st.spinner("Running the trained CNN..."):
                resized = image.resize((IMAGE_SIZE, IMAGE_SIZE))
                arr = np.asarray(resized, dtype=np.float32)
                arr = np.expand_dims(arr, axis=0)

                probabilities = model.predict(arr, verbose=0)[0]
                index = int(np.argmax(probabilities))
                predicted = str(class_names[index])
                confidence = float(probabilities[index]) * 100

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Predicted dataset class</div>
                    <div class="result-value">{predicted.upper()}</div>
                    <div class="muted">
                        Model score: <b>{confidence:.2f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("### Class score distribution")
            scores = {
                str(class_names[i]).upper(): float(probabilities[i])
                for i in range(len(class_names))
            }
            st.bar_chart(scores)

            st.session_state["last_prediction"] = {
                "class": predicted,
                "confidence": confidence,
            }

    else:
        st.markdown(
            """
            <div style="
                margin-top:18px;
                padding:34px 20px;
                text-align:center;
                border-radius:18px;
                border:1px solid rgba(255,255,255,.07);
                background:rgba(255,255,255,.02);
            ">
                <div style="font-size:42px;">🖼️</div>
                <div style="font-weight:700;margin-top:8px;">
                    Your image preview will appear here
                </div>
                <div class="muted">
                    Upload an image above to begin.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">🧠 Model overview</div>'
        '<div class="muted">Information about the deployed academic model.</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-number">CNN</div>'
            '<div class="metric-label">Architecture</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            '<div class="metric-card">'
            f'<div class="metric-number">{len(class_names)}</div>'
            '<div class="metric-label">Dataset classes</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-number">180×180</div>'
            '<div class="metric-label">Input size</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            '<div class="metric-card">'
            '<div class="metric-number">HAM10000</div>'
            '<div class="metric-label">Training dataset</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Dataset classes")
    st.write(", ".join([str(x).upper() for x in class_names]))

    st.markdown(
        """
        <div class="disclaimer">
            <b>⚠️ Important limitation</b><br>
            This application is an educational machine-learning project.
            Its output is a dataset-class prediction, not a medical diagnosis.
            The model has not been clinically validated and should not be used
            to make health or treatment decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)

# ============================================================
# FOOTER
# ============================================================
st.markdown(
    """
    <div style="
        text-align:center;
        color:#6f849c;
        font-size:12px;
        padding:28px 0 8px;
    ">
        DermaVision AI • Student CNN Project • TensorFlow + Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
