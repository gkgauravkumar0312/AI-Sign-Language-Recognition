import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier

# ---------------- CONFIG ----------------

FACE_LMS = [
    33, 133, 362, 263, 159, 145, 386,
    374, 10, 152, 61, 291, 2
]

POSE_LMS = [11, 12, 13, 14, 15, 16]

CONF_THRESHOLD = 0.5

MODEL_PATH = Path("sign_language_model.pkl")

DATASET_PATHS = [
    Path("sign_data.csv"),
    Path("dataset/sign_data.csv")
]

PHRASE_MAPPING = {
    "i sorry": "I am sorry",
    "i hungry": "I am hungry",
    "i fine": "I am fine",
    "where you": "Where are you",
    "i eat": "I am eating",
    "how you": "How are you",
    "i happy": "I am happy",
    "i tired": "I am tired",
    "who you": "Who are you",
    "what you name": "What is your name"
}

# -----------------------------------------


st.set_page_config(
    page_title="AI Sign Language Recognition",
    page_icon="🤟",
    layout="centered"
)

st.title("AI-Based Sign Language Recognition System")

st.write(
    "Show a hand gesture to your camera. "
    "The AI model will recognize the sign."
)


def extract_features(results):

    features = []

    # Pose landmarks
    if results.pose_landmarks:
        for i in POSE_LMS:
            lm = results.pose_landmarks.landmark[i]
            features.extend([
                lm.x, lm.y, lm.z, lm.visibility
            ])
    else:
        features.extend([0.0] * (len(POSE_LMS) * 4))

    # Face landmarks
    if results.face_landmarks:
        for i in FACE_LMS:
            lm = results.face_landmarks.landmark[i]
            features.extend([lm.x, lm.y, lm.z])
    else:
        features.extend([0.0] * (len(FACE_LMS) * 3))

    # Left hand
    if results.left_hand_landmarks:
        for lm in results.left_hand_landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z])
    else:
        features.extend([0.0] * 63)

    # Right hand
    if results.right_hand_landmarks:
        for lm in results.right_hand_landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z])
    else:
        features.extend([0.0] * 63)

    return np.array(features).reshape(1, -1)


@st.cache_resource
def load_or_train_model():

    # Load existing trained model
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    # Find dataset
    dataset_file = None

    for path in DATASET_PATHS:
        if path.exists():
            dataset_file = path
            break

    if dataset_file is None:
        raise FileNotFoundError(
            "Dataset not found. Upload sign_data.csv "
            "or dataset/sign_data.csv to your GitHub repository."
        )

    # Train model using existing dataset
    df = pd.read_csv(dataset_file)

    if "label" not in df.columns:
        raise ValueError("Dataset must contain a 'label' column.")

    X = df.drop("label", axis=1)
    y = df["label"]

    if y.nunique() < 2:
        raise ValueError(
            "At least two different gesture labels are required."
        )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)

    return model


# Load model
try:
    model = load_or_train_model()

    st.success("AI model is ready.")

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

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # MediaPipe setup
    mp_holistic = mp.solutions.holistic

    with mp_holistic.Holistic(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5
    ) as holistic:

        results = holistic.process(rgb_frame)

    # Check hand detection
    if not (
        results.left_hand_landmarks
        or results.right_hand_landmarks
    ):
        st.warning(
            "No hand detected. Please try again with your hand clearly visible."
        )

    else:
        features = extract_features(results)

        # Predict gesture
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(features)

            index = np.argmax(probabilities, axis=1)[0]

            prediction = model.classes_[index]

            confidence = float(probabilities[0][index])

        else:
            prediction = model.predict(features)[0]
            confidence = 1.0

        # Display result
        st.subheader("Recognition Result")

        if confidence >= CONF_THRESHOLD:

            st.success(f"Recognized Sign: {prediction}")

            st.write(
                f"Confidence: {confidence * 100:.2f}%"
            )

            raw_sentence = str(prediction).lower()

            corrected_sentence = PHRASE_MAPPING.get(
                raw_sentence,
                str(prediction)
            )

            if corrected_sentence != prediction:
                st.info(f"Meaning: {corrected_sentence}")

        else:
            st.warning(
                "The model is not confident enough. "
                "Please try another picture."
            )

        st.image(
            rgb_frame,
            caption="Captured Image",
            channels="RGB"
        )
