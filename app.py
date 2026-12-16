import streamlit as st
import tensorflow as tf
import numpy as np
import json
import os
from PIL import Image

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DermaVision AI | Skin Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "skin_cancer_model.keras")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

IMG_SIZE = 180

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #08111f, #101e32);
    color: #ffffff;
}

header {
    background: transparent !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #102b46, #123e50);
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #24566a;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff;
    font-size: 42px;
    margin-bottom: 5px;
}

.hero p {
    color: #b8d7e5;
    font-size: 16px;
}

.card {
    background: #14243a;
    padding: 22px;
    border-radius: 16px;
    border: 1px solid #29445e;
    margin-bottom: 18px;
}

.metric-title {
    color: #a9c5d9;
    font-size: 14px;
}

.metric-value {
    color: #ffffff;
    font-size: 28px;
    font-weight: bold;
}

.stButton button {
    background: linear-gradient(90deg, #087e8b, #10a6a6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton button:hover {
    background: #0c9ca5;
    color: white;
    border: none;
}

section[data-testid="stSidebar"] {
    background: #0c1929;
}

div[data-testid="stFileUploader"] {
    background: #14243a;
    border: 1px dashed #34869b;
    border-radius: 14px;
    padding: 15px;
}

.footer {
    text-align: center;
    color: #8da9bd;
    padding: 25px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD CLASS NAMES
# ==========================================

@st.cache_data
def load_class_names():

    if not os.path.exists(CLASS_PATH):
        raise FileNotFoundError(
            "class_names.json file repository mein nahi mili."
        )

    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        classes = data

    elif isinstance(data, dict):
        if "class_names" in data:
            classes = data["class_names"]

        elif "classes" in data:
            classes = data["classes"]

        else:
            try:
                classes = [
                    key for key, value in sorted(
                        data.items(),
                        key=lambda item: int(item[0])
                    )
                ]
            except (ValueError, TypeError):
                classes = list(data.keys())

    else:
        raise ValueError("class_names.json ka format valid nahi hai.")

    if not classes:
        raise ValueError("Class names empty hain.")

    return [str(name) for name in classes]


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "skin_cancer_model.keras file repository mein nahi mili."
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        (IMG_SIZE, IMG_SIZE),
        Image.Resampling.BILINEAR
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==========================================
# CLASS DESCRIPTIONS
# ==========================================

CLASS_DESCRIPTIONS = {

    "MEL": "Melanoma - a type of skin cancer.",

    "NV": "Melanocytic Nevus - commonly known as a mole.",

    "BCC": "Basal Cell Carcinoma - a type of skin cancer.",

    "AKIEC": "Actinic Keratoses / Intraepithelial Carcinoma.",

    "BKL": "Benign Keratosis-like Lesions.",

    "DF": "Dermatofibroma - a usually benign skin lesion.",

    "VASC": "Vascular Lesions."
}


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🔬 DermaVision AI")

    st.caption("AI-Powered Skin Image Classification")

    st.markdown("---")

    st.subheader("Project Information")

    st.write("🧠 Model: Convolutional Neural Network")

    st.write("📊 Dataset: HAM10000")

    st.write("🖼️ Input: Skin Lesion Image")

    st.write("⚙️ Framework: TensorFlow")

    st.markdown("---")

    st.subheader("Supported Classes")

    for class_name in [
        "MEL", "NV", "BCC", "AKIEC",
        "BKL", "DF", "VASC"
    ]:
        st.write(f"• {class_name}")

    st.markdown("---")

    st.caption("Educational and research project.")


# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
<div class="hero">

    <h1>DermaVision AI 🔬</h1>

    <p>
    Intelligent Skin Lesion Image Classification
    Using Deep Learning and Convolutional Neural Networks.
    </p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# MODEL STATUS
# ==========================================

try:

    model = load_model()
    class_names = load_class_names()

    if len(class_names) != model.output_shape[-1]:
        st.error(
            "Model output classes aur class_names.json "
            "ke classes match nahi kar rahe."
        )
        st.stop()

    model_ready = True

except Exception as error:

    model_ready = False

    st.error("Model load nahi ho saka.")

    st.code(str(error))

    st.info(
        "GitHub repository mein model aur class_names.json "
        "ki files aur unke exact filenames check karein."
    )

    st.stop()


# ==========================================
# MODEL STATUS CARD
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="card">
        <div class="metric-title">Model Status</div>
        <div class="metric-value">🟢 Ready</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="card">
        <div class="metric-title">AI Framework</div>
        <div class="metric-value">TensorFlow</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="card">
        <div class="metric-title">Image Size</div>
        <div class="metric-value">180 × 180</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# MAIN APPLICATION
# ==========================================

st.subheader("📤 Upload Skin Image")

st.write(
    "Upload a skin lesion image to see the model's "
    "predicted classification."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"],
    help="Upload a JPG, JPEG or PNG image."
)


if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)

        # ----------------------------------
        # IMAGE PREVIEW
        # ----------------------------------

        with left:

            st.markdown("### Uploaded Image")

            st.image(
                image,
                caption="Uploaded Skin Image",
                use_container_width=True
            )

        # ----------------------------------
        # IMAGE INFORMATION
        # ----------------------------------

        with right:

            st.markdown("### Image Information")

            st.markdown(
                f"""
                <div class="card">

                    <p class="metric-title">Image Format</p>
                    <p class="metric-value">
                    {uploaded_file.type}
                    </p>

                    <p class="metric-title">Image Dimensions</p>
                    <p class="metric-value">
                    {image.width} × {image.height}
                    </p>

                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("---")

        # ----------------------------------
        # PREDICTION BUTTON
        # ----------------------------------

        if st.button("🔍 Analyze Image"):

            with st.spinner("AI model is analyzing the image..."):

                processed_image = preprocess_image(image)

                predictions = model.predict(
                    processed_image,
                    verbose=0
                )

                predictions = np.asarray(predictions)

                if predictions.ndim != 2 or predictions.shape[1] != len(class_names):
                    raise ValueError(
                        "Model output shape expected classes se match nahi karti."
                    )

                scores = predictions[0]

                if not np.all(np.isfinite(scores)):
                    raise ValueError(
                        "Model ne invalid prediction values return ki hain."
                    )

                # ----------------------------------
                # CONVERT LOGITS IF REQUIRED
                # ----------------------------------

                if (
                    np.any(scores < 0)
                    or np.any(scores > 1)
                    or not np.isclose(np.sum(scores), 1.0, atol=0.02)
                ):

                    scores = tf.nn.softmax(scores).numpy()

                predicted_index = int(np.argmax(scores))

                predicted_class = class_names[predicted_index]

                confidence = float(scores[predicted_index]) * 100

            # ----------------------------------
            # RESULT
            # ----------------------------------

            st.success("Image analysis completed!")

            st.markdown("## 🧠 AI Prediction")

            result_col1, result_col2 = st.columns(2)

            with result_col1:

                st.markdown(
                    f"""
                    <div class="card">

                        <div class="metric-title">
                        Predicted Class
                        </div>

                        <div class="metric-value">
                        {predicted_class}
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with result_col2:

                st.markdown(
                    f"""
                    <div class="card">

                        <div class="metric-title">
                        Model Score
                        </div>

                        <div class="metric-value">
                        {confidence:.2f}%
                        </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # ----------------------------------
            # CLASS DESCRIPTION
            # ----------------------------------

            description = CLASS_DESCRIPTIONS.get(
                predicted_class,
                "No description available for this class."
            )

            st.markdown("### Classification Information")

            st.info(description)

            # ----------------------------------
            # ALL CLASS SCORES
            # ----------------------------------

            st.markdown("---")

            st.markdown("## 📊 Class-wise Model Scores")

            chart_data = {
                class_names[i]: float(scores[i]) * 100
                for i in range(len(class_names))
            }

            st.bar_chart(chart_data)

            for name, score in chart_data.items():

                st.write(f"**{name}: {score:.2f}%**")

                st.progress(
                    float(np.clip(score / 100, 0, 1))
                )

            # ----------------------------------
            # DISCLAIMER
            # ----------------------------------

            st.markdown("---")

            st.warning("""
            **Important Medical Disclaimer**

            This application is an educational AI research project.
            It classifies images into categories learned from the
            HAM10000 dataset. Its predictions and confidence scores
            are not medical diagnoses and cannot determine whether
            a person has skin cancer.

            Do not use this application to make healthcare decisions.
            For any skin concern, consult a qualified healthcare
            professional.
            """)

    except Exception as error:

        st.error("Image analysis failed.")

        st.code(str(error))


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div class="footer">

    <h3>DermaVision AI 🔬</h3>

    <p>
    Built with Python, TensorFlow and Streamlit.
    </p>

    <p>
    Academic AI Research Project | HAM10000 Dataset
    </p>

    <p>
    Educational use only — not a medical diagnostic tool.
    </p>

</div>
""", unsafe_allow_html=True)
