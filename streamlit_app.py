import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tempfile
import urllib.request
from pathlib import Path

# ---------------- CONFIG ----------------

MODEL_URL = (
    "https://huggingface.co/litert-community/"
    "MediaPipe-GestureRecognizer/resolve/main/gesture_recognizer.task"
)

MODEL_PATH = Path(tempfile.gettempdir()) / "gesture_recognizer.task"

GESTURE_NAMES = {
    "Closed_Fist": "Closed Fist (मुट्ठी)",
    "Open_Palm": "Open Palm (खुली हथेली)",
    "Pointing_Up": "Pointing Up (तर्जनी ऊपर)",
    "Thumb_Down": "Thumbs Down (अंगूठा नीचे)",
    "Thumb_Up": "Thumbs Up (अंगूठा ऊपर)",
    "Victory": "Victory / Peace Sign (V)",
    "ILoveYou": "I Love You",
    "None": "Unknown Gesture"
}

# ----------------------------------------


st.set_page_config(
    page_title="AI Sign Language Recognition",
    page_icon="🤟",
    layout="centered"
)

st.title("AI-Based Hand Gesture Recognition System")

st.write(
    "Show a hand gesture to your camera. "
    "The pretrained AI model will recognize supported gestures."
)


@st.cache_resource
def load_gesture_recognizer():

    # Download the pretrained model if it is not already present
    if not MODEL_PATH.exists():
        with urllib.request.urlopen(MODEL_URL, timeout=120) as response:
            MODEL_PATH.write_bytes(response.read())

    BaseOptions = mp.tasks.BaseOptions
    GestureRecognizer = mp.tasks.vision.GestureRecognizer
    GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = GestureRecognizerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=RunningMode.IMAGE,
        num_hands=2
    )

    return GestureRecognizer.create_from_options(options)


# Load pretrained recognizer
try:
    recognizer = load_gesture_recognizer()
    st.success("Pretrained gesture model is ready.")

except Exception as error:
    st.error(f"Model could not be loaded: {error}")
    st.stop()


# Browser webcam input
image_file = st.camera_input("Take a picture of your hand gesture")


if image_file is not None:

    image_bytes = image_file.getvalue()
    image_array = np.frombuffer(image_bytes, np.uint8)

    frame = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if frame is None:
        st.error("Could not read the captured image.")
        st.stop()

    # OpenCV BGR image -> RGB image
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Convert image for MediaPipe Tasks
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Run pretrained gesture recognition
    result = recognizer.recognize(mp_image)

    st.image(
        rgb_frame,
        caption="Captured Image",
        channels="RGB"
    )

    # Check whether any hand was detected
    if not result.hand_landmarks:
        st.warning(
            "No hand detected. Keep your full hand clearly visible "
            "and try again with good lighting."
        )

    else:
        st.subheader("Recognition Result")

        # Show all returned gesture categories and their scores
        if result.gestures:
            for hand_index, categories in enumerate(
                result.gestures,
                start=1
            ):
                st.markdown(f"**Hand {hand_index}**")

                if categories:
                    top_gesture = categories[0]
                    gesture_label = top_gesture.category_name

                    display_name = GESTURE_NAMES.get(
                        gesture_label,
                        gesture_label
                    )

                    st.success(f"Top result: {display_name}")

                    # Show every returned category
                    st.write("All returned categories:")

                    for category in categories:
                        category_label = category.category_name

                        category_name = GESTURE_NAMES.get(
                            category_label,
                            category_label
                        )

                        st.write(
                            f"- {category_name}: "
                            f"{category.score * 100:.2f}%"
                        )

                else:
                    st.info(
                        "Hand detected, but no gesture categories "
                        "were returned."
                    )

        else:
            st.info(
                "Hand detected, but no gesture categories "
                "were returned."
            )

        st.caption(
            "This pretrained model recognizes 7 common hand gestures. "
            "It does not translate complete sign-language sentences."
        )
