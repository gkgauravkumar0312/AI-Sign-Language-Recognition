🤟 AI-Based Hand Gesture Recognition System

A hand gesture recognition web application built using Python, MediaPipe, OpenCV, and Streamlit. The application uses a pretrained MediaPipe Gesture Recognizer model to identify common hand gestures from images captured through the camera.

🎓 Team Mini Project | Foundation for our ongoing Sign Language Recognition major project

📖 Overview

This project demonstrates hand gesture recognition using a pretrained machine learning model. Users can show a hand gesture to their camera, capture an image, and view the predicted gesture along with its confidence score.

Unlike the earlier custom-training workflow, the current application uses a pretrained gesture recognition model. It does not require collecting a custom dataset or training a Random Forest classifier to recognize its supported gestures.

The application recognizes common hand gestures. It does not translate complete sign-language sentences.

🎯 Problem Statement

Hand gestures can help people communicate information visually. This project explores how computer vision and a pretrained machine learning model can recognize common hand gestures through a camera.

The goal is to provide a simple, accessible web application that demonstrates gesture recognition without requiring specialized hardware.

✨ Key Features

- 📷 Capture hand gesture images using the browser camera
- 🤖 Recognize supported gestures using a pretrained MediaPipe Gesture Recognizer
- ✋ Detect hand landmarks and classify the gesture
- 📊 Display the predicted gesture and confidence score
- 🌐 Use the application through a Streamlit web interface
- 💡 Work with different hand positions and lighting conditions

🤟 Supported Gestures

The pretrained model supports these 7 common hand gestures:

Gesture| Description
Closed Fist| Closed hand / fist
Open Palm| Open hand with fingers extended
Pointing Up| Index finger pointing upward
Thumbs Down| Thumb pointing downward
Thumbs Up| Thumb pointing upward
Victory| V / peace sign
I Love You| Thumb, index finger, and little finger extended

The model may return Unknown Gesture when the captured hand pose does not match a supported gesture confidently.

🏗️ System Workflow

        Browser Camera
              │
              ▼
       Capture Hand Image
              │
              ▼
      Image Preprocessing
       (OpenCV and NumPy)
              │
              ▼
  MediaPipe Gesture Recognizer
              │
              ▼
      Hand Detection and
     Gesture Classification
              │
              ▼
      Predicted Gesture
       and Confidence Score
              │
              ▼
       Streamlit Web App

⚙️ Project Workflow

1. Open the Streamlit application.
2. Allow camera access when prompted.
3. Show one hand gesture clearly to the camera.
4. Capture the image using the Take Photo button.
5. The application processes the image and sends it to the pretrained gesture recognizer.
6. The predicted gesture and confidence score are displayed in the result section.

🛠️ Technologies Used

Category| Technology
Programming Language| Python
Web Application| Streamlit
Computer Vision| OpenCV
Gesture Recognition| MediaPipe Gesture Recognizer
Image Processing| NumPy
Pretrained Model| MediaPipe Gesture Recognizer ".task" model
Deployment| Streamlit Community Cloud
Version Control| Git and GitHub

📂 Project Structure

AI-Sign-Language-Recognition/
│
├── streamlit_app.py       # Streamlit gesture recognition application
├── requirements.txt       # Python dependencies
├── runtime.txt            # Python runtime configuration
├── packages.txt           # System packages, if required
├── screenshots/           # Project screenshots
└── README.md              # Project documentation

The repository may also contain earlier dataset collection and model-training files. The current Streamlit application uses the pretrained gesture recognizer and does not require those files for its main recognition workflow.

🚀 How to Run Locally

1. Clone the repository

git clone <your-repository-url>
cd AI-Sign-Language-Recognition

2. Install dependencies

pip install -r requirements.txt

3. Run the application

streamlit run streamlit_app.py

The application will open in your browser. Allow camera access, show a gesture, and select Take Photo to view the recognition result.

☁️ Deployment

The application can be deployed using Streamlit Community Cloud:

1. Push the project files to GitHub.
2. Connect the GitHub repository to Streamlit Community Cloud.
3. Select "streamlit_app.py" as the main application file.
4. Deploy the application.

The pretrained gesture model is downloaded by the application when it is first loaded.

⚠️ Limitations

- Recognition quality depends on lighting, camera quality, hand visibility, and hand position.
- The model recognizes only its supported gestures; it does not recognize arbitrary custom gestures automatically.
- The application recognizes individual gestures from captured images, not continuous sign-language sentences.
- The displayed confidence score is the model's confidence for a prediction; it is not the overall accuracy of the project.
- Good lighting and a clearly visible hand improve recognition.

🔮 Future Improvements

- Add support for custom gestures using a separately trained model.
- Improve recognition consistency under different lighting and backgrounds.
- Add continuous gesture recognition from live video.
- Explore sign sequence recognition and sentence generation.
- Add text-to-speech and multilingual output.

🙏 Acknowledgements

This project was developed as part of the Artificial Intelligence and Machine Learning curriculum. We thank our faculty members and mentors for their guidance and support.

👥 Team Members

This project was developed collaboratively as a team mini project.
