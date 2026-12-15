
from pathlib import Path
from datetime import datetime
import uuid
import gc

import joblib
import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights
from PIL import Image
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

# -------------------------------------------------
# PATHS AND CONFIGURATION
# -------------------------------------------------

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

MODEL_PATH = (
    PROJECT_DIR
    / "results"
    / "vit_b16"
    / "models"
    / "vit_b16_svm.pkl"
)

UPLOAD_DIR = APP_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

CLASS_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe DR",
    4: "Proliferative DR"
}

device = torch.device("cpu")

# -------------------------------------------------
# CPU MEMORY OPTIMIZATION
# -------------------------------------------------

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# -------------------------------------------------
# LOAD SAVED SVM MODEL
# -------------------------------------------------

print("Loading ViT-B/16 + SVM classifier...", flush=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

svm_model = joblib.load(MODEL_PATH)

print("SVM classifier loaded successfully.", flush=True)

# -------------------------------------------------
# LOAD PRETRAINED VIT-B/16 FEATURE EXTRACTOR
# -------------------------------------------------

print("Loading pretrained ViT-B/16...", flush=True)

weights = ViT_B_16_Weights.DEFAULT

vit_model = vit_b_16(weights=weights)
vit_model.heads = nn.Identity()
vit_model.eval()

transform = weights.transforms()

print("ViT-B/16 loaded successfully.", flush=True)

# -------------------------------------------------
# PREDICTION HISTORY
# -------------------------------------------------

prediction_history = []

# -------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in {"png", "jpg", "jpeg"}
    )


def extract_features(image_path):

    with Image.open(image_path) as img:
        image = img.convert("RGB")

    image_tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():
        features = vit_model(image_tensor)

    result = features.cpu().numpy()

    del image_tensor, features
    gc.collect()

    return result


def predict_image(image_path):

    features = extract_features(image_path)

    prediction = int(svm_model.predict(features)[0])

    del features
    gc.collect()

    return CLASS_NAMES[prediction]


# -------------------------------------------------
# HOME AND PREDICTION ROUTE
# -------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None
    image_path = None
    error = None

    if request.method == "POST":

        if "image" not in request.files:
            error = "Please select an image."

        else:
            file = request.files["image"]

            if file.filename == "":
                error = "No image selected."

            elif not allowed_file(file.filename):
                error = "Please upload a JPG, JPEG or PNG image."

            else:
                try:
                    safe_name = secure_filename(file.filename)
                    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
                    save_path = UPLOAD_DIR / unique_name

                    file.save(save_path)

                    prediction = predict_image(save_path)

                    image_path = f"uploads/{unique_name}"

                    prediction_history.insert(0, {
                        "image": image_path,
                        "prediction": prediction,
                        "time": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        )
                    })

                    del prediction_history[10:]

                except Exception as e:
                    error = f"Prediction failed: {str(e)}"

    return render_template(
        "index.html",
        prediction=prediction,
        image_path=image_path,
        error=error,
        history=prediction_history
    )


# -------------------------------------------------
# RUN APPLICATION
# -------------------------------------------------

if __name__ == "__main__":
    app.run(
        debug=False,
        host="127.0.0.1",
        port=5000
    )
