import streamlit as st
import torch
import torch.nn as nn
import cv2
import numpy as np
import tempfile
import os
import yt_dlp

from torchvision.models.video import r3d_18

# ==================================
# PAGE CONFIG
# ==================================

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🎥",
    layout="wide"
)

# ==================================
# UCF101 CLASSES
# ==================================

UCF_CLASSES = [
    "BasketballDunk",
    "Biking",
    "BodyWeightSquats",
    "BoxingSpeedBag",
    "JumpingJack",
    "PlayingViolin",
    "PushUps",
    "WalkingWithDog"
]

# ==================================
# HMDB51 CLASSES
# ==================================

HMDB_CLASSES = [
    "brush_hair",
    "cartwheel",
    "catch",
    "chew",
    "clap",
    "climb",
    "climb_stairs",
    "dive",
    "draw_sword",
    "dribble",
    "drink",
    "eat",
    "fall_floor",
    "fencing",
    "flic_flac",
    "golf",
    "handstand",
    "hit",
    "hug",
    "jump",
    "kick",
    "kick_ball",
    "kiss",
    "laugh",
    "pick",
    "pour",
    "pullup",
    "punch",
    "push",
    "pushup",
    "ride_bike",
    "ride_horse",
    "run",
    "shake_hands",
    "shoot_ball",
    "shoot_bow",
    "shoot_gun",
    "sit",
    "situp",
    "smile",
    "smoke",
    "somersault",
    "stand",
    "swing_baseball",
    "sword",
    "sword_exercise",
    "talk",
    "throw",
    "turn",
    "walk",
    "wave"
]

# ==================================
# DEVICE
# ==================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

# ==================================
# MODEL SELECT
# ==================================

selected_model = st.sidebar.selectbox(
    "Choose Model",
    [
        "UCF101 Model",
        "HMDB51 Model"
    ]
)

# ==================================
# LOAD MODEL
# ==================================

@st.cache_resource
def load_model(model_name):

    model = r3d_18(weights=None)

    if model_name == "UCF101 Model":

        model.fc = nn.Linear(
            model.fc.in_features,
            8
        )

        model.load_state_dict(
            torch.load(
                "activity_model.pth",
                map_location=device
            )
        )

        classes = UCF_CLASSES

    else:

        model.fc = nn.Linear(
            model.fc.in_features,
            51
        )

        model.load_state_dict(
            torch.load(
                "hmdb51_r3d18_74.pth",
                map_location=device
            )
        )

        classes = HMDB_CLASSES

    model.to(device)
    model.eval()

    return model, classes


model, classes = load_model(
    selected_model
)

# ==================================
# VIDEO PREPROCESSING
# ==================================

def preprocess_video(video_path):

    cap = cv2.VideoCapture(video_path)

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    indices = np.linspace(
        0,
        max(total_frames - 1, 0),
        16,
        dtype=int
    )

    frames = []

    for idx in indices:

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            idx
        )

        success, frame = cap.read()

        if not success:

            frame = np.zeros(
                (
                    112,
                    112,
                    3
                ),
                dtype=np.uint8
            )

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        frame = cv2.resize(
            frame,
            (
                112,
                112
            )
        )

        frame = frame.astype(
            np.float32
        ) / 255.0

        frames.append(
            frame
        )

    cap.release()

    frames = np.array(
        frames
    )

    frames = np.transpose(
        frames,
        (
            3,
            0,
            1,
            2
        )
    )

    video_tensor = torch.tensor(
        frames,
        dtype=torch.float32
    )

    video_tensor = video_tensor.unsqueeze(
        0
    )

    return video_tensor
# ==================================
# PREDICT
# ==================================

def predict(video_path):

    video_tensor = preprocess_video(
        video_path
    )

    video_tensor = video_tensor.to(
        device
    )

    with torch.no_grad():

        outputs = model(
            video_tensor
        )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        top_probs, top_idx = torch.topk(
            probabilities,
            3
        )

    results = []

    for prob, idx in zip(
            top_probs[0],
            top_idx[0]
    ):

        results.append(
            (
                classes[idx.item()],
                prob.item() * 100
            )
        )

    return results


# ==================================
# YOUTUBE DOWNLOAD
# ==================================

def download_youtube_video(url):

    temp_dir = tempfile.mkdtemp()

    output_path = os.path.join(
        temp_dir,
        "video.%(ext)s"
    )

    ydl_opts = {
        "outtmpl": output_path,
        "format": "mp4/best"
    }

    with yt_dlp.YoutubeDL(
            ydl_opts
    ) as ydl:

        info = ydl.extract_info(
            url,
            download=True
        )

        downloaded_file = ydl.prepare_filename(
            info
        )

    return downloaded_file


# ==================================
# UI
# ==================================

st.title(
    "🎥 Human Activity Recognition"
)

st.markdown(
    """
Upload a video or paste a YouTube URL.

The model will classify the activity.
"""
)

tab1, tab2 = st.tabs(
    [
        "📁 Upload Video",
        "▶️ YouTube URL"
    ]
)


# ==================================
# UPLOAD VIDEO
# ==================================

with tab1:

    uploaded_video = st.file_uploader(
        "Upload video",
        type=[
            "mp4",
            "avi",
            "mov"
        ]
    )

    if uploaded_video:

        st.video(
            uploaded_video
        )

        if st.button(
                "Predict Uploaded Video"
        ):

            with st.spinner(
                    "Analyzing video..."
            ):

                with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".mp4"
                ) as temp_file:

                    temp_file.write(
                        uploaded_video.read()
                    )

                    temp_path = temp_file.name

                results = predict(
                    temp_path
                )

            st.success(
                f"Predicted Activity: {results[0][0]}"
            )

            st.metric(
                "Confidence",
                f"{results[0][1]:.2f}%"
            )

            st.subheader(
                "Top 3 Predictions"
            )

            for label, score in results:

                st.write(
                    f"{label}: {score:.2f}%"
                )


# ==================================
# YOUTUBE
# ==================================

with tab2:

    youtube_url = st.text_input(
        "Paste YouTube URL"
    )

    if st.button(
            "Predict YouTube Video"
    ):

        if youtube_url:

            with st.spinner(
                    "Downloading video..."
            ):

                try:

                    video_path = (
                        download_youtube_video(
                            youtube_url
                        )
                    )

                    results = predict(
                        video_path
                    )

                    st.success(
                        f"Predicted Activity: {results[0][0]}"
                    )

                    st.metric(
                        "Confidence",
                        f"{results[0][1]:.2f}%"
                    )

                    st.subheader(
                        "Top 3 Predictions"
                    )

                    for label, score in results:

                        st.write(
                            f"{label}: {score:.2f}%"
                        )

                    st.video(
                        youtube_url
                    )

                except Exception as e:

                    st.error(
                        f"Error: {str(e)}"
                    )

# ==================================
# SIDEBAR
# ==================================

st.sidebar.markdown("---")

st.sidebar.subheader(
    "Current Model"
)

st.sidebar.info(
    selected_model
)

# ==================================
# ACCURACY
# ==================================

if selected_model == "UCF101 Model":

    st.sidebar.success(
        "Accuracy: 99.19%"
    )

else:

    st.sidebar.success(
        "Accuracy: 74.15%"
    )

# ==================================
# ACTIVITIES
# ==================================

st.sidebar.markdown("---")

st.sidebar.subheader(
    "Supported Activities"
)

for activity in classes:

    st.sidebar.write(
        f"• {activity}"
    )

# ==================================
# FOOTER
# ==================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "Human Activity Recognition using R3D-18"
)

if selected_model == "UCF101 Model":

    st.sidebar.caption(
        "Dataset: UCF101 (8 classes)"
    )

else:

    st.sidebar.caption(
        "Dataset: HMDB51 (51 classes)"
    )


# https://www.youtube.com/watch?v=tPuvwPYjULw