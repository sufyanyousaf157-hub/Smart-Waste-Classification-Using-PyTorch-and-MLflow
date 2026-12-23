from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

MODEL_PATH = Path(__file__).parent / "backend" / "models" / "resnet18_waste.pth"
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Same preprocessing as backend/app/main.py
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


@st.cache_resource
def load_model():
    net = models.resnet18(weights=None)
    net.fc = torch.nn.Linear(net.fc.in_features, len(CLASS_NAMES))
    net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    return net.eval()


st.set_page_config(page_title="Smart Waste Classification", page_icon="♻️")
st.title("♻️ Smart Waste Classification")

if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
    st.error("Model weights are missing or are only a Git LFS pointer file.")
    st.stop()

model = load_model()
file = st.file_uploader("Upload a waste photo", type=["jpg", "jpeg", "png", "webp"])

if file:
    try:
        image = Image.open(file).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("That file is not a valid image.")
        st.stop()

    st.image(image, width=350)
    with torch.inference_mode():
        probs = torch.softmax(model(preprocess(image).unsqueeze(0)), dim=1)[0]

    best = int(probs.argmax())
    confidence = probs[best].item() * 100
    st.subheader(f"{CLASS_NAMES[best].title()} ({confidence:.1f}%)")
    if confidence < 60:
        st.warning("Low confidence. Try a clearer photo of a single item.")
    st.bar_chart({name: probs[i].item() * 100 for i, name in enumerate(CLASS_NAMES)},
                 horizontal=True)
