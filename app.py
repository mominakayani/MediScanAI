
import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from streamlit_lottie import st_lottie
from report_utils import generate_pneumonia_report
import requests
from PIL import Image
from io import BytesIO
from datetime import datetime


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MediScanAI",
    layout="wide",
    page_icon="🩺",
)


# ==========================================
# LOAD ANIMATION
# ==========================================

@st.cache_data
def load_lottie_url(url):
    try:
        r = requests.get(url, timeout=10)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


scan_lottie = load_lottie_url(
    "https://assets8.lottiefiles.com/packages/lf20_5njp3vgg.json"
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model_cached():
    try:
        return load_model("pneumonia_model_MediScanAl.keras")
    except Exception as e:
        st.error(f"Model loading failed: {str(e)}")
        return None


model = load_model_cached()

if model is None:
    st.stop()

img_size = (224, 224)


# ==========================================
# GRAD-CAM FUNCTION
# ==========================================

def make_gradcam_heatmap(
    img_array,
    model,
    last_conv_layer_name="block5_conv3"
):

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(last_conv_layer_name).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:

        # Run the model
        conv_outputs, predictions = grad_model(
            [img_array],
            training=False
        )

        # Handle list or tuple predictions
        if isinstance(predictions, (list, tuple)):
            predictions = predictions[0]

        # Binary classification
        if predictions.shape[-1] == 1:
            class_channel = predictions[:, 0]

        # Multiple classes
        else:
            pred_index = tf.argmax(predictions[0])
            class_channel = predictions[:, pred_index]

    # Calculate gradients
    grads = tape.gradient(class_channel, conv_outputs)

    if grads is None:
        raise ValueError(
            "Grad-CAM could not calculate gradients. "
            "Please check the selected convolutional layer."
        )

    # Average gradients
    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    # Generate heatmap
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]

    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)

    # Normalize heatmap safely
    max_value = tf.reduce_max(heatmap)

    heatmap = tf.where(
        max_value > 0,
        heatmap / (max_value + tf.keras.backend.epsilon()),
        heatmap
    )

    # Get model confidence
    confidence = float(predictions[0][0].numpy())

    return heatmap.numpy(), confidence


# ==========================================
# CSS STYLING
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', sans-serif;
    background: linear-gradient(135deg, #000000, #8B0000);
    color: #f0f0f0;
}

.stApp {
    padding: 2rem 4rem;
    max-width: 1200px;
    margin: auto;
}

h1, h2 {
    color: #FF4C4C;
    text-align: center;
    font-weight: 700;
}

.result-card {
    background-color: #ffffff;
    color: #000000;
    padding: 2rem;
    border-radius: 18px;
    text-align: center;
    box-shadow: 0 8px 25px rgba(255, 76, 76, 0.3);
    margin-top: 2rem;
}

.confidence {
    font-size: 1.6rem;
    color: #8B0000;
    margin: 1rem 0;
    font-weight: 600;
}

.step-box {
    background-color: #1f1f1f;
    padding: 1rem;
    border-radius: 10px;
    margin: 1rem;
    text-align: center;
    border: 1px solid #FF4C4C;
    box-shadow: 0 3px 12px rgba(255, 76, 76, 0.1);
    color: #fff;
}

a, p, label {
    color: #ddd;
}

[data-testid="stFileUploader"] {
    border: 2px dashed #FF4C4C;
    background-color: #1a1a1a;
    padding: 1.5rem;
    border-radius: 16px;
    text-align: center;
    box-shadow: 0 6px 16px rgba(255, 76, 76, 0.2);
    margin-top: 2rem;
}

[data-testid="stFileUploader"] > div:first-child {
    justify-content: center;
}

button[kind="primary"] {
    color: white !important;
    background-color: #FF4C4C !important;
    border: none;
}

button[kind="primary"]:hover {
    background-color: #e04343 !important;
}

footer {
    visibility: hidden;
}

.result-card p {
    color: #333 !important;
}

.result-card h2 {
    color: #FF4C4C !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# HEADER
# ==========================================

st.markdown("## 🩺 MediScanAI")

st.markdown(
    "### Revolutionizing Pneumonia Detection through Chest X-rays"
)


# ==========================================
# LAYOUT AND ANIMATION
# ==========================================

col1, col2 = st.columns([2, 1])

with col2:
    if scan_lottie:
        st_lottie(
            scan_lottie,
            height=200,
            key="scan"
        )

with col1:
    uploaded_file = st.file_uploader(
        label="📤 Drag and drop your Chest X-ray here",
        type=["jpg", "jpeg", "png"]
    )


# ==========================================
# PATIENT INFORMATION SIDEBAR
# ==========================================

with st.sidebar:

    st.header("Patient Information")

    clinical_notes = st.text_area(
        "Clinical Notes (optional)",
        placeholder="Patient symptoms, history, etc."
    )

    age = st.number_input(
        "Age",
        min_value=0,
        max_value=120,
        value=30
    )

    gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"]
    )


# ==========================================
# IMAGE ANALYSIS
# ==========================================

if uploaded_file:

    try:

        # Read uploaded image
        file_bytes = np.asarray(
            bytearray(uploaded_file.read()),
            dtype=np.uint8
        )

        opencv_image = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if opencv_image is None:
            st.error("Unable to read this image. Please upload a valid X-ray.")
            st.stop()

        # Resize image
        img = cv2.resize(
            opencv_image,
            img_size
        )

        # Prepare image for model
        img_array = image.img_to_array(img)

        img_array = np.expand_dims(
            img_array,
            axis=0
        ) / 255.0

        # Model prediction and Grad-CAM
        with st.spinner("🔍 Analyzing..."):

            heatmap, confidence_score = make_gradcam_heatmap(
                img_array,
                model
            )

            confidence = float(confidence_score)

        # ==========================================
        # PREDICTION RESULT
        # ==========================================

        prediction = confidence > 0.5

        display_confidence = (
            confidence * 100
            if prediction
            else (1 - confidence) * 100
        )

        if prediction:

            st.markdown(f"""
            <div class="result-card">
                <h2>⚠️ Pneumonia Detected</h2>
                <div class="confidence">
                    {display_confidence:.2f}% Confidence
                </div>
                <p>Please consult a certified radiologist.</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-card">
                <h2>✅ Normal Scan</h2>
                <div class="confidence">
                    {display_confidence:.2f}% Confidence
                </div>
                <p>No signs of pneumonia found.</p>
            </div>
            """, unsafe_allow_html=True)


        # ==========================================
        # HEATMAP VISUALIZATION
        # ==========================================

        heatmap = cv2.resize(
            heatmap,
            img_size
        )

        heatmap = np.uint8(
            255 * heatmap
        )

        heatmap = cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        overlay = cv2.addWeighted(
            img,
            0.6,
            heatmap,
            0.4,
            0
        )

        overlay_rgb = cv2.cvtColor(
            overlay,
            cv2.COLOR_BGR2RGB
        )

        original_rgb = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        st.markdown("### 🧠 Heatmap Visualization")

        colA, colB = st.columns(
            [1, 1],
            gap="medium"
        )

        with colA:

            st.image(
                original_rgb,
                caption="Original X-ray",
                use_container_width=True
            )

        with colB:

            st.image(
                overlay_rgb,
                caption="AI Heatmap",
                use_container_width=True
            )


        # ==========================================
        # DOWNLOAD HEATMAP IMAGE
        # ==========================================

        result_img = Image.fromarray(
            overlay_rgb
        )

        img_buffer = BytesIO()

        result_img.save(
            img_buffer,
            format="JPEG"
        )

        img_buffer.seek(0)

        st.download_button(
            label="📥 Download Heatmap Image",
            data=img_buffer,
            file_name="pneumonia_heatmap.jpg",
            mime="image/jpeg"
        )


        # ==========================================
        # GENERATE PDF REPORT
        # ==========================================

        try:

            pdf_buffer = generate_pneumonia_report(

                original_img=Image.fromarray(original_rgb),

                heatmap_img=Image.fromarray(overlay_rgb),

                prediction=prediction,

                confidence=display_confidence / 100,

                clinical_notes=clinical_notes,

                age=age,

                gender=gender
            )

            st.download_button(
                label="📄 Download Full Medical Report (PDF)",
                data=pdf_buffer,
                file_name=f"pneumonia_report_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf"
            )

        except Exception as e:

            st.error(
                f"Failed to generate PDF report: {str(e)}"
            )


        # ==========================================
        # EXPLANATION
        # ==========================================

        with st.expander("ℹ️ What this means"):

            st.markdown("""
            - 🔴 Red/yellow areas indicate regions highlighted by Grad-CAM.
            - 🧠 Grad-CAM visualizes areas influencing the model's prediction.
            - ⚠️ This tool is for educational/support purposes and does not replace a certified radiologist.
            """)

    except Exception as e:

        st.error(
            f"Image analysis failed: {str(e)}"
        )

        st.exception(e)


else:

    st.info(
        "📁 Upload a chest X-ray image to get started."
    )


# ==========================================
# HOW IT WORKS
# ==========================================

st.markdown("### 🧬 How It Works")

s1, s2, s3 = st.columns(3)

with s1:

    st.markdown(
        "<div class='step-box'><h3>1️⃣</h3><p>Upload your image</p></div>",
        unsafe_allow_html=True
    )

with s2:

    st.markdown(
        "<div class='step-box'><h3>2️⃣</h3><p>AI scans for signs</p></div>",
        unsafe_allow_html=True
    )

with s3:

    st.markdown(
        "<div class='step-box'><h3>3️⃣</h3><p>Get confidence + heatmap</p></div>",
        unsafe_allow_html=True
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown(
    "<br><center style='color: #aaa;'>© 2025 MediScanAI · Built with ❤️ by Team MediScanAI 6B</center>",
    unsafe_allow_html=True
)
