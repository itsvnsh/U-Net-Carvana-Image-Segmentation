import base64
from concurrent.futures import ThreadPoolExecutor
import io
import os
import threading

if os.environ.get("VERCEL"):
    os.environ.setdefault("TORCH_HOME", "/tmp/torch")

from flask import Flask, jsonify, render_template, request, send_from_directory
import numpy as np
from PIL import Image
import requests
import torch
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.transforms.functional import to_tensor

from model import UNet

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
WEIGHTS_PATH = os.path.join(BASE_DIR, "model_weights.pth")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "my_checkpoint.pth.tar")
TMP_WEIGHTS_PATH = "/tmp/model_weights.pth"

SAMPLE_ITEMS = [
    {"file": "car_sedan.jpg", "label": "Car 1 (Sedan)", "kind": "car"},
    {"file": "car_suv.jpg", "label": "Car 2 (SUV)", "kind": "car"},
    {"file": "not_car_person.jpg", "label": "Non-Car 1 (Person)", "kind": "not-car"},
    {"file": "not_car_dog.jpg", "label": "Non-Car 2 (Dog)", "kind": "not-car"},
    {"file": "not_car_tower.jpg", "label": "Non-Car 3 (Tower)", "kind": "not-car"},
]
ALLOWED_SAMPLES = {item["file"] for item in SAMPLE_ITEMS}

IMAGE_HEIGHT = 160
IMAGE_WIDTH = 240
MODEL_ACCURACY_PCT = 97
MODEL_DICE_SCORE = round(0.9441908001899719, 2)
DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)

app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
_MODEL_LOCK = threading.Lock()
_UNET_MODEL = None
_DETECTOR = None
_DETECTOR_CATEGORIES = None


def _resolve_weights_path():
    """Return local weights path, downloading from MODEL_WEIGHTS_URL if needed."""
    if os.path.exists(WEIGHTS_PATH):
        return WEIGHTS_PATH, False
    if os.path.exists(CHECKPOINT_PATH):
        return CHECKPOINT_PATH, True
    if os.path.exists(TMP_WEIGHTS_PATH):
        return TMP_WEIGHTS_PATH, False

    weights_url = os.environ.get("MODEL_WEIGHTS_URL")
    if not weights_url:
        raise FileNotFoundError(
            "Model weights not found locally and MODEL_WEIGHTS_URL is not set."
        )

    part_path = TMP_WEIGHTS_PATH + ".part"
    with requests.get(weights_url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(part_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    os.replace(part_path, TMP_WEIGHTS_PATH)
    return TMP_WEIGHTS_PATH, False


def _load_unet():
    path, is_checkpoint = _resolve_weights_path()
    raw = torch.load(path, map_location=DEVICE)
    state_dict = raw["state_dict"] if is_checkpoint else raw
    state_dict = {
        k: (v.float() if v.is_floating_point() else v)
        for k, v in state_dict.items()
    }
    unet = UNet(in_channels=3, out_channels=1).to(DEVICE)
    unet.load_state_dict(state_dict)
    unet.eval()
    return unet


def _load_detector():
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    detector = ssdlite320_mobilenet_v3_large(weights=weights)
    detector.eval()
    return detector, weights.meta["categories"]


def get_models():
    """Load and cache the Carvana U-Net model and COCO object verifier."""
    global _UNET_MODEL, _DETECTOR, _DETECTOR_CATEGORIES
    if _UNET_MODEL is not None and _DETECTOR is not None:
        return _UNET_MODEL, _DETECTOR, _DETECTOR_CATEGORIES

    with ThreadPoolExecutor(max_workers=2) as pool:
        unet_fut = pool.submit(_load_unet) if _UNET_MODEL is None else None
        det_fut = pool.submit(_load_detector) if _DETECTOR is None else None
        if unet_fut is not None:
            _UNET_MODEL = unet_fut.result()
        if det_fut is not None:
            _DETECTOR, _DETECTOR_CATEGORIES = det_fut.result()

    return _UNET_MODEL, _DETECTOR, _DETECTOR_CATEGORIES


def encode_png_data_url(pil_img):
    """Encode a PIL image as a base64 PNG data URL."""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_previews(orig_rgb, mask_bool):
    """Create original, overlay, and binary mask preview images."""
    display_w = 480
    orig_w, orig_h = orig_rgb.size
    display_h = max(1, int(round(orig_h * (display_w / orig_w))))

    orig_disp = orig_rgb.resize((display_w, display_h), Image.Resampling.BILINEAR)
    mask_disp = Image.fromarray((mask_bool.astype(np.uint8)) * 255, mode="L").resize(
        (display_w, display_h), Image.Resampling.NEAREST
    )

    orig_arr = np.array(orig_disp, dtype=np.float32)
    mask_arr = np.array(mask_disp) > 127
    overlay_arr = orig_arr.copy()
    overlay_arr[mask_arr] = 0.55 * orig_arr[mask_arr] + 0.45 * np.array(
        [34.0, 197.0, 94.0], dtype=np.float32
    )
    overlay_disp = Image.fromarray(np.clip(overlay_arr, 0, 255).astype(np.uint8))

    return (
        encode_png_data_url(orig_disp),
        encode_png_data_url(overlay_disp),
        encode_png_data_url(mask_disp),
    )


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        model_accuracy=MODEL_ACCURACY_PCT,
        model_dice=f"{MODEL_DICE_SCORE:.2f}",
        samples=SAMPLE_ITEMS,
    )


@app.route("/samples/<path:filename>", methods=["GET"])
def serve_sample(filename):
    if filename not in ALLOWED_SAMPLES:
        return jsonify({"error": "Sample not found."}), 404
    return send_from_directory(SAMPLES_DIR, filename)


@app.route("/predict", methods=["POST"])
def predict():
    file_storage = request.files.get("image")
    if not file_storage or not file_storage.filename:
        return jsonify({"error": "No image file provided."}), 400

    try:
        orig_rgb = Image.open(file_storage.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "Uploaded file is not a valid image."}), 400

    orig_rgb.thumbnail((640, 640), Image.Resampling.BILINEAR)
    det_rgb = orig_rgb.copy()
    det_rgb.thumbnail((320, 320), Image.Resampling.BILINEAR)
    resized = orig_rgb.resize((IMAGE_WIDTH, IMAGE_HEIGHT), Image.Resampling.BILINEAR)
    tensor = to_tensor(resized).unsqueeze(0).to(DEVICE)

    try:
        with _MODEL_LOCK:
            unet, detector, categories = get_models()
            with torch.inference_mode():
                probs = torch.sigmoid(unet(tensor)).squeeze().cpu()
                det = detector([to_tensor(det_rgb)])[0]
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500

    car_scores = [
        float(score)
        for label, score in zip(det["labels"], det["scores"])
        if categories[int(label)] in ("car", "truck")
    ]
    vehicle_score = max(car_scores) if car_scores else 0.0

    top_k = max(1, int(0.05 * probs.numel()))
    top5_prob = float(torch.topk(probs.flatten(), top_k).values.mean().item())
    mean_prob = float(probs.mean().item())
    mask_bool = (probs > 0.5).numpy()
    unet_area = float(mask_bool.mean())

    is_car = vehicle_score >= 0.35 and unet_area >= 0.02
    if is_car:
        car_prob = 0.5 * vehicle_score + 0.5 * top5_prob
        car_area = unet_area
    else:
        car_prob = min(vehicle_score, 0.49)
        car_area = 0.0
        mask_bool = np.zeros_like(mask_bool, dtype=bool)

    not_car_prob = 1.0 - car_prob
    orig_url, overlay_url, mask_url = build_previews(orig_rgb, mask_bool)

    return jsonify(
        {
            "car_probability_pct": round(car_prob * 100.0, 2),
            "not_car_probability_pct": round(not_car_prob * 100.0, 2),
            "is_car": bool(is_car),
            "car_area_pct": round(car_area * 100.0, 2),
            "mean_prob_pct": round(mean_prob * 100.0, 2),
            "model_accuracy_pct": MODEL_ACCURACY_PCT,
            "model_dice_score": MODEL_DICE_SCORE,
            "device": DEVICE,
            "original_image": orig_url,
            "overlay_image": overlay_url,
            "mask_image": mask_url,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5050")), debug=False)
