
import streamlit as st
import os
import numpy as np
import tensorflow as tf
from PIL import Image

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Pest Detection System",
    page_icon="🐛",
    layout="centered"
)

st.title("🐛 AI-Based Pest Detection System")
st.write("Upload an image to identify the pest and view recommended control measures.")

# --------------------------------
# LOAD MODEL
# --------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("pest_model.h5")

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# --------------------------------
# PEST CLASSES
# --------------------------------

pest_classes = [
    'Aphid', 'Armyworm', 'Beetle', 'Bollworm',
    'Grasshopper', 'Mites', 'Mosquito',
    'Sawfly', 'Stem Borer'
]

# --------------------------------
# IDENTIFY PEST
# --------------------------------

def identify_pest(uploaded_image):

    img = Image.open(uploaded_image).convert("RGB")
    img = img.resize((150, 150))

    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    predictions = model.predict(img_array, verbose=0)

    class_index = np.argmax(predictions)
    pest_type = pest_classes[class_index]

    confidence = float(predictions[0][class_index]) * 100

    return pest_type, confidence

# --------------------------------
# CONTROL MEASURES
# --------------------------------

def get_control_measures(pest_type):

    measures = {
        'Aphid': {
            'damage': 'Weakens plants by sucking sap, causing leaves to curl and distort.',
            'control': 'Use insecticidal soap, neem oil, or introduce ladybugs to control them.'
        },

        'Armyworm': {
            'damage': 'Chews on plant leaves, creating irregular holes and defoliating crops.',
            'control': 'Apply Bacillus thuringiensis (Bt) or neem oil to manage armyworm infestations.'
        },

        'Beetle': {
            'damage': 'Feeds on plant foliage and roots, causing holes in leaves and stunted growth.',
            'control': 'Use insecticidal soap, neem oil, or hand-pick beetles off plants.'
        },

        'Bollworm': {
            'damage': 'Feeds on cotton bolls and other crops, leading to reduced yield and damaged fruit.',
            'control': 'Apply biological control methods such as Bt or use appropriate insecticides. Hand-picking larvae is also effective.'
        },

        'Grasshopper': {
            'damage': 'Consumes leaves, stems, and flowers, often causing significant crop loss.',
            'control': 'Use appropriate insecticides or introduce natural predators like birds or spiders.'
        },

        'Mites': {
            'damage': 'Sucks plant sap, causing leaves to yellow and dry out, often leading to leaf drop.',
            'control': 'Apply appropriate miticides or neem oil to control mite infestations.'
        },

        'Mosquito': {
            'damage': 'Lays eggs in standing water, potentially spreading diseases.',
            'control': 'Use appropriate larvicides to kill larvae and eliminate standing water.'
        },

        'Sawfly': {
            'damage': 'Feeds on leaves, skeletonizing them or creating notches along leaf edges.',
            'control': 'Apply suitable control measures or manually remove larvae. Remove affected plants where necessary.'
        },

        'Stem Borer': {
            'damage': 'Bores into stems and stalks, causing structural damage and reduced plant vigor.',
            'control': 'Use appropriate insecticides or biological controls such as parasitic wasps.'
        }
    }

    return measures.get(pest_type, {
        'damage': 'No damage information available.',
        'control': 'No control measures available.'
    })

# --------------------------------
# IMAGE UPLOAD
# --------------------------------

st.subheader("Upload Pest Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

# --------------------------------
# PEST DETECTION
# --------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Pest Image",
        use_container_width=True
    )

    if st.button("🔍 Detect Pest", use_container_width=True):

        with st.spinner("Analyzing image..."):

            try:
                pest_type, confidence = identify_pest(uploaded_file)

                control_measures = get_control_measures(pest_type)

                st.success("Pest Detection Completed!")

                st.divider()

                st.subheader("Detection Results")

                st.markdown(f"### 🐛 Detected Pest: {pest_type}")

                st.metric(
                    label="Model Confidence",
                    value=f"{confidence:.2f}%"
                )

                st.progress(min(max(confidence / 100, 0.0), 1.0))

                st.divider()

                st.subheader("Damage Information")

                st.info(control_measures['damage'])

                st.subheader("Recommended Control Measures")

                st.success(control_measures['control'])

            except Exception as e:
                st.error(f"Error during pest detection: {e}")

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption("AI-Based Pest Detection System | CNN Deep Learning Model")
