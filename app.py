import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import pandas as pd

# ---------------- Load model & labels ----------------
model = tf.keras.models.load_model("emotion_model.keras", compile=False)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# ---------------- Load emoji images ----------------
EMOJI_PATHS = {
    'Angry': "emojis/angry.png",
    'Disgust': "emojis/disgust.png",
    'Fear': "emojis/fear.png",
    'Happy': "emojis/happy.png",
    'Neutral': "emojis/neutral.png",
    'Sad': "emojis/sad.png",
    'Surprise': "emojis/surprise.png",
}
emoji_images = {}
for k, p in EMOJI_PATHS.items():
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is not None:
        emoji_images[k] = img

# ---------------- Face detector ----------------
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ---------------- Helper functions ----------------
def overlay_rgba(dst_bgr, src_rgba, x, y, w, h):
    if src_rgba is None or w <= 0 or h <= 0:
        return dst_bgr
    H, W = dst_bgr.shape[:2]
    x = max(0, min(x, W - 1))
    y = max(0, min(y, H - 1))
    w = min(w, W - x)
    h = min(h, H - y)
    if w <= 0 or h <= 0:
        return dst_bgr
    overlay = cv2.resize(src_rgba, (w, h), interpolation=cv2.INTER_AREA)
    if overlay.shape[2] == 4:
        rgb = overlay[:, :, :3].astype(np.float32)
        alpha = (overlay[:, :, 3:4].astype(np.float32)) / 255.0
        roi = dst_bgr[y:y+h, x:x+w].astype(np.float32)
        blended = alpha * rgb + (1 - alpha) * roi
        dst_bgr[y:y+h, x:x+w] = blended.astype(np.uint8)
    else:
        dst_bgr[y:y+h, x:x+w] = overlay
    return np.ascontiguousarray(dst_bgr, dtype=np.uint8)

def detect_emotions(image):
    img = np.array(image.convert('RGB'))[:, :, ::-1]
    img = np.ascontiguousarray(img, dtype=np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    emotions_count = {label:0 for label in emotion_labels}

    for (x, y, w, h) in faces:
        roi = gray[y:y+h, x:x+w]
        if roi.size == 0:
            continue
        roi48 = cv2.resize(roi, (48, 48), interpolation=cv2.INTER_AREA)
        roi48 = (roi48.astype(np.float32)/255.0)[None, :, :, None]
        pred = model.predict(roi48, verbose=0)
        idx = int(np.argmax(pred, axis=1)[0])
        label = emotion_labels[idx]
        emotions_count[label] += 1

        cv2.rectangle(img, (x, y), (x+w, y+h), (100, 200, 255), 2)
        cv2.putText(img, label, (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        
        emoji = emoji_images.get(label)
        if emoji is not None:
            ew = max(24, int(0.35*w))
            eh = ew
            ex = x + w + 8
            ey = y - eh // 3
            if ex + ew > img.shape[1]:
                ex = max(0, x - ew - 8)
            ey = max(0, min(ey, img.shape[0]-eh))
            img = overlay_rgba(img, emoji, ex, ey, ew, eh)
    
    return np.ascontiguousarray(img, dtype=np.uint8), emotions_count

# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="Facial Emotion Analyzer", layout="wide", page_icon="🖼️")

st.markdown("<h1 style='text-align:center;color:#4B0082;'>Facial Emotion Analyzer</h1>", unsafe_allow_html=True)

# Tabs for modes
tabs = st.tabs(["Live Camera", "Upload Image"])

# ---------------- Upload Image Tab ----------------
with tabs[1]:
    st.markdown("### Upload Image for Emotion Detection")
    uploaded_file = st.file_uploader("Upload an Image", type=["jpg","jpeg","png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        result_img, emotions_count = detect_emotions(image)

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original Image", use_column_width=True, output_format="auto")
        with col2:
            st.image(result_img[:, :, ::-1], caption="Processed Image", use_column_width=True, output_format="auto")

        st.markdown("### Detected Emotions")
        chart_data = pd.DataFrame.from_dict(emotions_count, orient='index', columns=['Count'])
        st.bar_chart(chart_data)

        with st.expander("Show Emoji Mapping"):
            for label, count in emotions_count.items():
                if count > 0:
                    st.write(f"{label} : {count} ", Image.open(EMOJI_PATHS[label]))

# ---------------- Live Camera Tab ----------------
with tabs[0]:
    st.markdown("### Live Camera Feed with Real-Time Emotion Detection")
    
    class LiveEmotionTransformer(VideoTransformerBase):
        def __init__(self):
            self.emotions_count = {label:0 for label in emotion_labels}

        def transform(self, frame):
            img = frame.to_ndarray(format="bgr24")
            img = np.ascontiguousarray(img, dtype=np.uint8)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
            self.emotions_count = {label:0 for label in emotion_labels}

            for (x, y, w, h) in faces:
                roi = gray[y:y+h, x:x+w]
                if roi.size == 0:
                    continue
                roi48 = cv2.resize(roi, (48,48), interpolation=cv2.INTER_AREA)
                roi48 = (roi48.astype(np.float32)/255.0)[None,:,:,None]
                pred = model.predict(roi48, verbose=0)
                idx = int(np.argmax(pred, axis=1)[0])
                label = emotion_labels[idx]
                self.emotions_count[label] += 1

                cv2.rectangle(img, (x,y), (x+w, y+h), (100,200,255),2)
                cv2.putText(img, label, (x,max(20,y-10)), cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)
                
                emoji = emoji_images.get(label)
                if emoji is not None:
                    ew = max(24,int(0.35*w))
                    eh = ew
                    ex = x + w + 8
                    ey = y - eh//3
                    if ex + ew > img.shape[1]:
                        ex = max(0,x-ew-8)
                    ey = max(0,min(ey,img.shape[0]-eh))
                    img = overlay_rgba(img, emoji, ex, ey, ew, eh)
            return np.ascontiguousarray(img, dtype=np.uint8)

    ctx = webrtc_streamer(
        key="live-emotion",
        video_transformer_factory=LiveEmotionTransformer,
        media_stream_constraints={"video": True, "audio": False},
        async_transform=True
    )

    if ctx.video_transformer:
        st.markdown("### Real-Time Emotion Counts")
        chart_data = pd.DataFrame([ctx.video_transformer.emotions_count])
        st.bar_chart(chart_data)
