import os
import json
import streamlit as st
import numpy as np
from PIL import Image

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="DermaVision AI",
    page_icon="🔬",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "skin_cancer_model.keras"
)

CLASS_PATH = os.path.join(
    BASE_DIR, "class_names.json"
)

IMG_SIZE = 180

# =====================================
# TENSORFLOW IMPORT
# =====================================

try:
    import tensorflow as tf
except ImportError as e:

    st.error("TensorFlow installation failed.")

    st.code(str(e))

    st.warning(
        "Please check requirements.txt and select "
        "Python 3.11 in Streamlit Cloud settings."
    )

    st.stop()


# =====================================
# CUSTOM CSS
# =====================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071321, #10243a);
    color: white;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(120deg, #12334d, #087e8b);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 42px;
}

.hero p {
    color: #d3edf0;
    font-size: 16px;
}

.card {
    background: #152a40;
    border: 1px solid #28516a;
    padding: 22px;
    border-radius: 15px;
    margin-bottom: 15px;
}

.metric-title {
    color: #a8c8d8;
    font-size: 14px;
}

.metric-value {
    color: white;
    font-size: 27px;
    font-weight: bold;
}

.stButton button {
    background: #0796a3;
    color: white;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: bold;
}

.stButton button:hover {
    background: #0bb7be;
    color: white;
}

section[data-testid="stSidebar"] {
    background: #0a1929;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# LOAD CLASS NAMES
# =====================================

@st.cache_data
def load_classes():

    if not os.path.exists(CLASS_PATH):
        raise FileNotFoundError(
            "class_names.json not found."
        )

    with open(CLASS_PATH, "r") as f:
        data = json.load(f)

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
                    value for key, value in sorted(
                        data.items(),
                        key=lambda x: int(x[0])
                    )
                ]
            except (ValueError, TypeError):
                classes = list(data.values())

    else:
        raise ValueError("Invalid class_names.json format.")

    if not classes:
        raise ValueError("No classes found.")

    return [str(x) for x in classes]


# =====================================
# LOAD MODEL
# =====================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "skin_cancer_model.keras not found."
        )

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


# =====================================
# PREPROCESS IMAGE
# =====================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        (IMG_SIZE, IMG_SIZE)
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


# =====================================
# CLASS INFORMATION
# =====================================

CLASS_INFO = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevus",
    "BCC": "Basal Cell Carcinoma",
    "AKIEC": "Actinic Keratoses / Intraepithelial Carcinoma",
    "BKL": "Benign Keratosis-like Lesions",
    "DF": "Dermatofibroma",
    "VASC": "Vascular Lesions"
}


# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.title("🔬 DermaVision AI")

    st.write("AI Skin Image Classification")

    st.markdown("---")

    st.subheader("Project Details")

    st.write("🧠 CNN Deep Learning Model")
    st.write("📊 HAM10000 Dataset")
    st.write("⚙️ TensorFlow Framework")
    st.write("🖼️ Image Classification")

    st.markdown("---")

    st.caption("Academic Research Project")


# =====================================
# HEADER
# =====================================

st.markdown("""
<div class="hero">

    <h1>DermaVision AI 🔬</h1>

    <p>
    Intelligent Skin Lesion Image Classification
    Using Convolutional Neural Networks.
    </p>

</div>
""", unsafe_allow_html=True)


# =====================================
# LOAD MODEL AND CLASSES
# =====================================

try:

    with st.spinner("Loading AI model..."):

        model = load_model()
        class_names = load_classes()

    if model.output_shape[-1] != len(class_names):
        st.error(
            "Model output classes and class names do not match."
        )
        st.stop()

except Exception as e:

    st.error("Unable to load the trained model.")

    st.code(str(e))

    st.stop()


# =====================================
# STATUS CARDS
# =====================================

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="card">
        <div class="metric-title">Model Status</div>
        <div class="metric-value">🟢 Ready</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="card">
        <div class="metric-title">Framework</div>
        <div class="metric-value">TensorFlow</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="card">
        <div class="metric-title">Input Size</div>
        <div class="metric-value">180 × 180</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================
# IMAGE UPLOAD
# =====================================

st.subheader("📤 Upload Skin Image")

uploaded_file = st.file_uploader(
    "Choose a skin lesion image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        left, right = st.columns(2)

        with left:

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        with right:

            st.markdown("### Image Details")

            st.write("Format:", uploaded_file.type)

            st.write(
                "Dimensions:",
                f"{image.width} × {image.height}"
            )

            st.write(
                "File size:",
                f"{uploaded_file.size / 1024:.2f} KB"
            )

        st.markdown("---")

        if st.button("🔍 Analyze Image"):

            with st.spinner("Analyzing image..."):

                processed = preprocess_image(image)

                predictions = model.predict(
                    processed,
                    verbose=0
                )

                scores = np.asarray(
                    predictions[0],
                    dtype=np.float64
                )

                if len(scores) != len(class_names):
                    raise ValueError(
                        "Prediction output does not match classes."
                    )

                if not np.all(np.isfinite(scores)):
                    raise ValueError(
                        "Invalid prediction values."
                    )

                # Convert logits to probabilities if necessary
                if (
                    np.any(scores < 0)
                    or np.any(scores > 1)
                    or not np.isclose(
                        np.sum(scores), 1.0, atol=0.02
                    )
                ):
                    scores = tf.nn.softmax(scores).numpy()

                predicted_index = int(np.argmax(scores))

                predicted_class = class_names[predicted_index]

                confidence = float(
                    scores[predicted_index] * 100
                )

            # =================================
            # RESULTS
            # =================================

            st.success("Analysis completed!")

            st.subheader("🧠 Prediction Results")

            r1, r2 = st.columns(2)

            with r1:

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

            with r2:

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

            st.info(
                CLASS_INFO.get(
                    predicted_class,
                    "No class description available."
                )
            )

            # =================================
            # ALL CLASS SCORES
            # =================================

            st.markdown("---")

            st.subheader("📊 Class-wise Scores")

            chart_data = {
                class_names[i]: float(scores[i] * 100)
                for i in range(len(class_names))
            }

            st.bar_chart(chart_data)

            for name, score in chart_data.items():

                st.write(f"**{name}: {score:.2f}%**")

                st.progress(
                    float(np.clip(score / 100, 0, 1))
                )

    except Exception as e:

        st.error("Image processing failed.")

        st.code(str(e))


# =====================================
# MEDICAL DISCLAIMER
# =====================================

st.markdown("---")

st.warning("""
### Medical Disclaimer

DermaVision AI is an educational and academic research project.

It classifies images into categories learned from the HAM10000
dataset. Its predictions and confidence scores are not medical
diagnoses and cannot determine whether someone has skin cancer.

Do not use this application to make healthcare decisions.
Consult a qualified healthcare professional about skin concerns.
""")


# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#9bb8c9; padding:20px;">

        <h3>DermaVision AI 🔬</h3>

        <p>Built with Python, TensorFlow and Streamlit</p>

        <p>Academic Deep Learning Project | HAM10000 Dataset</p>

    </div>
    """,
    unsafe_allow_html=True
)
