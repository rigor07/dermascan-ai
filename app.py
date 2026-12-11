import datetime
import logging
import os
import threading

import streamlit as st
from PIL import Image, UnidentifiedImageError
from google import genai
from transformers import pipeline

CLASSIFIER_MODEL = "Anwarkh1/Skin_Cancer-Image_Classification"
log = logging.getLogger("dermascan")

# Limits for the public demo. Every visitor's explanation is paid for with the
# app owner's Gemini key, so these keep a busy day inside the free tier.
SESSION_LIMIT = 5    # analyses per browser session
DAILY_LIMIT = 200    # new Gemini calls per day, shared by every visitor


def get_setting(name, default=None):
    """Read a setting from Streamlit secrets, then the environment."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        # No secrets file at all (e.g. a local run without one).
        pass
    return os.environ.get(name, default)


GEMINI_API_KEY = get_setting("GEMINI_API_KEY")
GEMINI_MODEL = get_setting("GEMINI_MODEL", "gemini-2.5-flash")

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="DermaScan AI", page_icon="🩺", layout="centered")


# --- 1. LOAD THE SPECIALIST MODEL (Cached for Speed) ---
@st.cache_resource
def load_medical_model():
    """
    Loads the Hugging Face model once and keeps it in memory.
    This model is trained to classify 7 types of skin lesions (HAM10000).
    """
    return pipeline("image-classification", model=CLASSIFIER_MODEL)


# --- 2. USAGE LIMITS ---
class LimitReached(Exception):
    pass


@st.cache_resource
def daily_counter():
    """One counter shared by every session on this server."""
    return {"date": None, "count": 0, "lock": threading.Lock()}


def take_daily_slot():
    counter = daily_counter()
    today = datetime.date.today()
    with counter["lock"]:
        if counter["date"] != today:
            counter["date"], counter["count"] = today, 0
        if counter["count"] >= DAILY_LIMIT:
            return False
        counter["count"] += 1
        return True


# --- 3. THE COMMUNICATOR (Gemini) ---
@st.cache_data(show_spinner=False, max_entries=500)
def explain(diagnosis, confidence_pct):
    """
    Ask Gemini to explain a prediction. Only the label and confidence are sent,
    never the image. The answer depends only on those two values, so it is
    cached: repeat results cost nothing and don't count toward the daily limit.
    Errors aren't cached, so a failed call is retried next time.
    """
    if not take_daily_slot():
        raise LimitReached()

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
    You are a specialized dermatologist assistant.
    A computer vision model has analyzed a patient's skin lesion with the following result:
    - Condition: {diagnosis}
    - Confidence: about {confidence_pct}%

    Please provide a response for the user that:
    1. Explains what '{diagnosis}' is in simple, non-alarmist language.
    2. Suggests specific next steps (e.g., "See a doctor immediately" vs "Monitor changes").
    3. Uses a calm, professional tone.
    4. STRICTLY ENDS with a disclaimer that you are an AI and this is not a medical diagnosis.
    """
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return response.text


def show_explanation(diagnosis, confidence):
    if not GEMINI_API_KEY:
        st.info("The plain-language explanation is turned off on this copy of the app "
                "(no Gemini API key is set). The classification above still works.")
        return

    # Round to the nearest 5% so similar results share a cached explanation.
    confidence_pct = int(round(confidence * 20) * 5)
    try:
        with st.spinner("Writing a plain-language explanation..."):
            text = explain(diagnosis, confidence_pct)
    except LimitReached:
        st.info("The demo has used today's explanations. The classification above "
                "still works; please try the explanation again tomorrow.")
        return
    except Exception as error:  # quota, network or API errors
        log.warning("Gemini call failed: %r", error)
        st.info("The plain-language explanation isn't available right now. "
                "The classification above still works.")
        return

    with st.chat_message("assistant"):
        st.write(text)


# Load model immediately so it's ready
with st.spinner("Loading medical diagnostic models..."):
    classifier = load_medical_model()

# --- 4. UI LAYOUT ---
st.title("🩺 DermaScan AI Assistant")
st.markdown("""
This tool uses a **Hybrid AI Architecture**:
1. **Computer Vision** analyzes the lesion pixels.
2. **Gemini** explains the findings. It only sees the prediction, never your photo.

*Disclaimer: For educational purposes only. Not a medical device.*
""")

# --- 5. MAIN APP LOGIC ---
st.session_state.setdefault("analyses", 0)
remaining = SESSION_LIMIT - st.session_state.analyses

uploaded_file = st.file_uploader("Upload a clear photo of the lesion", type=["jpg", "png", "jpeg"])

if uploaded_file:
    try:
        # Convert so PNGs with transparency or grayscale photos work too.
        image = Image.open(uploaded_file).convert("RGB")
    except UnidentifiedImageError:
        st.error("That file couldn't be read as an image. Please upload a JPG or PNG.")
        st.stop()

    st.image(image, caption="Uploaded Scan", width="stretch")

    if remaining <= 0:
        st.warning(f"This demo allows {SESSION_LIMIT} analyses per visit. "
                   "Thanks for trying it!")
    elif st.button("Analyze Lesion"):
        st.session_state.analyses += 1
        remaining -= 1

        # A. THE SPECIALIST (Vision)
        with st.spinner("Analyzing cell patterns..."):
            top_result = classifier(image)[0]
        diagnosis = top_result["label"].replace("_", " ")
        confidence = top_result["score"]

        # Display raw data for transparency
        st.subheader("Technical Analysis")
        st.progress(confidence)
        st.write(f"**Detected Condition:** {diagnosis}")
        st.write(f"**Confidence Score:** {confidence:.2%}")

        # B. THE COMMUNICATOR (Gemini)
        show_explanation(diagnosis, confidence)
        st.caption("This is an AI demo, not a medical diagnosis. "
                   "See a doctor about any skin concern.")
        if remaining == 0:
            st.caption("That was the last analysis for this visit.")

    if 0 < remaining < SESSION_LIMIT:
        st.caption(f"{remaining} of {SESSION_LIMIT} analyses left in this visit.")
