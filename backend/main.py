r"""
ScriptIQ - Phase 7: Production FastAPI Backend Server
Location: D:/CodeAlpha/ScriptIQ/backend/main.py
"""

import base64
import io
import json
import os
import sys
import time
from typing import Optional

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml_engine.predictor import ScriptIQPredictor, DIGIT_LABELS, ALPHABET_LABELS
from ml_engine.gradcam import GradCAMExplainer
from ml_engine.crnn_model import decode_ctc_predictions

MODELS_DIR = os.path.join(ROOT_DIR, "saved_models")

app = FastAPI(
    title="ScriptIQ AI Engine API",
    description="Handwritten Character, Word & Sentence Recognition with Explainable AI (Grad-CAM)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class BuiltinPreprocessor:
    """Self-contained OpenCV Smart Preprocessor (Auto-Polarity, Otsu Denoise, Center-of-Mass 28x28)."""

    def to_grayscale(self, img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return img.astype(np.uint8)
        if img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            rgb = img[:, :, :3].astype(np.float32) * alpha
            return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)
        return cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)

    def denoise_and_threshold(self, gray: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        # Auto-invert if background is light (mean intensity > 127)
        if float(np.mean(blurred)) > 127.0:
            _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            inv = 255 - blurred
        else:
            _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            inv = blurred
        cleaned = cv2.bitwise_and(inv, inv, mask=thresh)
        return cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    def crop_and_center(self, binary_img: np.ndarray) -> np.ndarray:
        coords = cv2.findNonZero(binary_img)
        if coords is None:
            return np.zeros((28, 28), dtype=np.uint8)
        x, y, w, h = cv2.boundingRect(coords)
        cropped = binary_img[y : y + h, x : x + w]
        scale = 20.0 / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((28, 28), dtype=np.uint8)
        py, px = (28 - new_h) // 2, (28 - new_w) // 2
        canvas[py : py + new_h, px : px + new_w] = resized

        M = cv2.moments(canvas)
        if M["m00"] > 0:
            sx = int(np.clip(round(14.0 - (M["m10"] / M["m00"])), -4, 4))
            sy = int(np.clip(round(14.0 - (M["m01"] / M["m00"])), -4, 4))
            canvas = cv2.warpAffine(canvas, np.float32([[1, 0, sx], [0, 1, sy]]), (28, 28))
        return canvas

    def preprocess_single(self, raw_np: np.ndarray):
        gray = self.to_grayscale(raw_np)
        binary = self.denoise_and_threshold(gray)
        centered = self.crop_and_center(binary)
        tensor = np.expand_dims(centered.astype(np.float32) / 255.0, axis=-1)
        return tensor, centered


preprocessor = BuiltinPreprocessor()
predictor: Optional[ScriptIQPredictor] = None
digit_gradcam: Optional[GradCAMExplainer] = None
alphabet_gradcam: Optional[GradCAMExplainer] = None
crnn_model: Optional[tf.keras.Model] = None


def numpy_to_base64_png(img_array: np.ndarray) -> str:
    bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR) if (img_array.ndim == 3 and img_array.shape[2] == 3) else img_array
    _, buf = cv2.imencode(".png", bgr)
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")


@app.on_event("startup")
def load_ai_engines():
    global predictor, digit_gradcam, alphabet_gradcam, crnn_model

    digit_path = os.path.join(MODELS_DIR, "digit_cnn.keras")
    alpha_path = os.path.join(MODELS_DIR, "alphabet_cnn.keras")
    crnn_path = os.path.join(MODELS_DIR, "crnn_sequence_model.keras")

    print("=" * 65)
    print("STARTING SCRIPTIQ FASTAPI AI ENGINE...")
    d_mdl = tf.keras.models.load_model(digit_path) if os.path.exists(digit_path) else None
    a_mdl = tf.keras.models.load_model(alpha_path) if os.path.exists(alpha_path) else None

    if d_mdl and a_mdl:
        predictor = ScriptIQPredictor(
            digit_model=d_mdl,
            alphabet_model=a_mdl,
            confidence_threshold=0.75,
            margin_threshold=0.25,
        )
        digit_gradcam = GradCAMExplainer(d_mdl, target_layer_name="last_conv_layer")
        alphabet_gradcam = GradCAMExplainer(a_mdl, target_layer_name="last_conv_layer")
        print("Digit CNN & Alphabet CNN + Grad-CAM XAI Loaded!")
    else:
        print(f"Warning: CNN models not found in {MODELS_DIR}.")

    if os.path.exists(crnn_path):
        crnn_model = tf.keras.models.load_model(crnn_path, compile=False)
        print("CRNN + BiLSTM + CTC Word Sequence Model Loaded!")
    else:
        print(f"Warning: {crnn_path} not found.")
    print("=" * 65)


def read_upload_to_numpy(file_bytes: bytes) -> np.ndarray:
    try:
        return np.array(Image.open(io.BytesIO(file_bytes)))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(exc)}")


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "models_loaded": {
            "digit_cnn": predictor is not None and predictor.digit_model is not None,
            "alphabet_cnn": predictor is not None and predictor.alphabet_model is not None,
            "crnn_sequence": crnn_model is not None,
        },
    }


@app.post("/api/predict/character")
async def predict_character(file: UploadFile = File(...), mode: str = Form("auto")):
    if predictor is None:
        raise HTTPException(status_code=503, detail="AI models are not loaded. Check saved_models/ directory.")

    start_time = time.perf_counter()
    raw_np = read_upload_to_numpy(await file.read())
    tensor_28x28x1, centered_28 = preprocessor.preprocess_single(raw_np)

    if float(tensor_28x28x1.max()) == 0.0:
        raise HTTPException(status_code=400, detail="No handwriting strokes detected in the image.")

    result = predictor.predict(tensor_28x28x1, mode=mode)
    explainer = digit_gradcam if result["domain"] == "digit" else alphabet_gradcam
    xai_pack = explainer.generate_overlay(
        tensor_28x28x1,
        class_idx=result["class_index"],
        upscale_size=(224, 224),
        alpha=0.55,
    )

    prep_upscaled = cv2.resize(centered_28, (224, 224), interpolation=cv2.INTER_NEAREST)
    latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    return {
        **result,
        "latency_ms": latency_ms,
        "visualizations": {
            "preprocessed_base64": numpy_to_base64_png(prep_upscaled),
            "gradcam_heatmap_base64": numpy_to_base64_png(xai_pack["heatmap_rgb"]),
            "gradcam_overlay_base64": xai_pack["overlay_base64"],
        },
    }


@app.post("/api/predict/sequence")
async def predict_word_or_sentence(file: UploadFile = File(...), prefer_domain: str = Form("alphabet")):
    if predictor is None:
        raise HTTPException(status_code=503, detail="AI models are not loaded yet.")

    start_time = time.perf_counter()
    raw_np = read_upload_to_numpy(await file.read())
    gray = preprocessor.to_grayscale(raw_np)
    binary = preprocessor.denoise_and_threshold(gray)

    if cv2.findNonZero(binary) is None:
        raise HTTPException(status_code=400, detail="No handwriting strokes detected.")

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    img_h, img_w = binary.shape
    min_area = max(8, int(img_h * img_w * 0.0005))

    raw_boxes = [
        [int(stats[i][0]), int(stats[i][1]), int(stats[i][2]), int(stats[i][3])]
        for i in range(1, num_labels)
        if stats[i][4] >= min_area and stats[i][3] >= 5
    ]
    if not raw_boxes:
        raise HTTPException(status_code=400, detail="Could not isolate character strokes.")

    raw_boxes.sort(key=lambda b: b[0])
    merged_boxes = []
    for box in raw_boxes:
        if not merged_boxes:
            merged_boxes.append(box)
        else:
            px, py, pw, ph = merged_boxes[-1]
            cx, cy, cw, ch = box
            overlap_x = min(px + pw, cx + cw) - max(px, cx)
            if overlap_x > 0.35 * min(pw, cw):
                nx, ny = min(px, cx), min(py, cy)
                nw, nh = max(px + pw, cx + cw) - nx, max(py + ph, cy + ch) - ny
                merged_boxes[-1] = [nx, ny, nw, nh]
            else:
                merged_boxes.append(box)

    gaps = [merged_boxes[i + 1][0] - (merged_boxes[i][0] + merged_boxes[i][2]) for i in range(len(merged_boxes) - 1)]
    avg_char_w = float(np.median([b[2] for b in merged_boxes]))
    space_threshold = max(avg_char_w * 0.65, np.median(gaps) * 1.8 if gaps else 25.0)

    vis_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    recognized_chars, words_list, current_word, confidences = [], [], [], []

    for idx, (x, y, w, h) in enumerate(merged_boxes):
        centered_28 = preprocessor.crop_and_center(binary[y : y + h, x : x + w])
        tensor = np.expand_dims(centered_28.astype(np.float32) / 255.0, axis=-1)
        pred_info = predictor.predict(tensor, mode=prefer_domain)

        current_word.append(pred_info["prediction"])
        confidences.append(pred_info["confidence"])
        recognized_chars.append({"char": pred_info["prediction"], "confidence": pred_info["confidence"], "bbox": [x, y, w, h]})

        cv2.rectangle(vis_rgb, (x, y), (x + w, y + h), (16, 185, 129), 2)
        cv2.putText(vis_rgb, pred_info["prediction"], (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 1, cv2.LINE_AA)

        if idx < len(merged_boxes) - 1 and (merged_boxes[idx + 1][0] - (x + w)) > space_threshold:
            words_list.append("".join(current_word))
            current_word = []

    if current_word:
        words_list.append("".join(current_word))

    segmented_sentence = " ".join(words_list)

    crnn_words = []
    if crnn_model is not None and merged_boxes:
        word_groups, cur_grp = [], [merged_boxes[0]]
        for idx in range(len(merged_boxes) - 1):
            if (merged_boxes[idx + 1][0] - (merged_boxes[idx][0] + merged_boxes[idx][2])) > space_threshold:
                word_groups.append(cur_grp)
                cur_grp = [merged_boxes[idx + 1]]
            else:
                cur_grp.append(merged_boxes[idx + 1])
        word_groups.append(cur_grp)

        for grp in word_groups:
            strip = np.zeros((32, 128), dtype=np.uint8)
            n_c = min(6, len(grp))
            slot_w = 120 // max(1, n_c)
            for c_i, (bx, by, bw, bh) in enumerate(grp[:6]):
                crop = binary[by : by + bh, bx : bx + bw]
                scale = 22.0 / max(1, max(bw, bh))
                nw = max(8, min(slot_w - 2, int(round(bw * scale))))
                nh = max(8, min(24, int(round(bh * scale))))
                rsz = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
                xp = 4 + c_i * slot_w + (slot_w - nw) // 2
                yp = (32 - nh) // 2
                strip[yp : yp + nh, xp : xp + nw] = rsz
            probs = crnn_model.predict(np.expand_dims(np.expand_dims(strip.astype(np.float32) / 255.0, -1), 0), verbose=0)
            decoded = decode_ctc_predictions(probs)[0]["text"]
            crnn_words.append(decoded if decoded else segmented_sentence)

    return {
        "text": segmented_sentence,
        "crnn_ctc_text": " ".join(crnn_words) if crnn_words else segmented_sentence,
        "words": words_list,
        "word_count": len(words_list),
        "character_count": len(recognized_chars),
        "confidence": round(float(np.mean(confidences)), 2) if confidences else 0.0,
        "characters": recognized_chars,
        "latency_ms": round((time.perf_counter() - start_time) * 1000.0, 2),
        "annotated_image_base64": numpy_to_base64_png(vis_rgb),
    }


@app.get("/api/analytics")
def get_model_analytics():
    eval_path = os.path.join(MODELS_DIR, "evaluation_metrics.json")
    hist_path = os.path.join(MODELS_DIR, "training_history.json")
    eval_data = json.load(open(eval_path)) if os.path.exists(eval_path) else {}
    hist_data = json.load(open(hist_path)) if os.path.exists(hist_path) else {}
    return {
        "evaluation": eval_data,
        "training_history": hist_data,
    }