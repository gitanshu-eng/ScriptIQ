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

MODELS_DIR = os.path.join(ROOT_DIR, "saved_models")
DIGIT_LABELS = [str(i) for i in range(10)]
ALPHABET_LABELS = [chr(65 + i) for i in range(26)]
VOCAB_CHARS = DIGIT_LABELS + ALPHABET_LABELS
IDX_TO_CHAR = {idx: ch for idx, ch in enumerate(VOCAB_CHARS)}
CTC_BLANK_INDEX = 36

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


class SmartPreprocessor:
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


class ScriptIQPredictor:
    def __init__(self, digit_model, alphabet_model, confidence_threshold=0.75, margin_threshold=0.25):
        self.digit_model = digit_model
        self.alphabet_model = alphabet_model
        self.confidence_threshold = confidence_threshold
        self.margin_threshold = margin_threshold

    @staticmethod
    def _normalized_entropy(probs: np.ndarray) -> float:
        clipped = np.clip(probs, 1e-9, 1.0)
        return float(-np.sum(clipped * np.log(clipped)) / np.log(len(probs)))

    def _analyze(self, probs: np.ndarray, labels: list, domain: str) -> dict:
        top3_idx = np.argsort(probs)[::-1][:3]
        top3 = [
            {
                "label": labels[i],
                "class_index": int(i),
                "confidence": round(float(probs[i]) * 100.0, 2),
                "probability": float(probs[i]),
                "domain": domain,
            }
            for i in top3_idx
        ]
        top1_p, top2_p = float(probs[top3_idx[0]]), float(probs[top3_idx[1]])
        margin = top1_p - top2_p
        norm_ent = self._normalized_entropy(probs)

        reasons = []
        if top1_p < self.confidence_threshold:
            reasons.append(f"Low top confidence ({top1_p*100:.1f}% < {self.confidence_threshold*100:.0f}%)")
        if margin < self.margin_threshold:
            reasons.append(f"Close runner-up '{top3[1]['label']}' ({top2_p*100:.1f}%)")

        is_uncertain = len(reasons) > 0
        return {
            "prediction": top3[0]["label"],
            "class_index": top3[0]["class_index"],
            "confidence": top3[0]["confidence"],
            "top_3": top3,
            "is_uncertain": is_uncertain,
            "uncertainty_reason": " | ".join(reasons) if is_uncertain else "High confidence prediction.",
            "margin": round(margin * 100.0, 2),
            "normalized_entropy": round(norm_ent, 4),
            "domain": domain,
        }

    def predict(self, tensor_28x28x1: np.ndarray, mode: str = "auto") -> dict:
        batch = np.expand_dims(tensor_28x28x1, axis=0) if tensor_28x28x1.ndim == 3 else tensor_28x28x1
        mode = mode.lower().strip()
        if mode == "digit":
            return self._analyze(self.digit_model.predict(batch, verbose=0)[0], DIGIT_LABELS, "digit")
        if mode == "alphabet":
            return self._analyze(self.alphabet_model.predict(batch, verbose=0)[0], ALPHABET_LABELS, "alphabet")

        d_res = self._analyze(self.digit_model.predict(batch, verbose=0)[0], DIGIT_LABELS, "digit")
        a_res = self._analyze(self.alphabet_model.predict(batch, verbose=0)[0], ALPHABET_LABELS, "alphabet")
        d_score = (d_res["confidence"] / 100.0) * (1.0 - d_res["normalized_entropy"])
        a_score = (a_res["confidence"] / 100.0) * (1.0 - a_res["normalized_entropy"])
        winner, runner = (d_res, a_res) if d_score >= a_score else (a_res, d_res)
        winner["alternate_domain_best"] = {
            "label": runner["prediction"],
            "confidence": runner["confidence"],
            "domain": runner["domain"],
        }
        return winner


class GradCAMExplainer:
    def __init__(self, model: tf.keras.Model, target_layer_name: str = "last_conv_layer"):
        target_layer = model.get_layer(target_layer_name)
        self.grad_model = tf.keras.models.Model(inputs=model.inputs, outputs=[target_layer.output, model.output])

    def generate_overlay(self, img_28x28x1: np.ndarray, class_idx: int, upscale_size=(224, 224), alpha=0.55) -> dict:
        batch = tf.cast(np.expand_dims(img_28x28x1, axis=0), tf.float32)
        with tf.GradientTape() as tape:
            conv_out, preds = self.grad_model(batch, training=False)
            score = preds[:, class_idx]
        grads = tape.gradient(score, conv_out)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.squeeze(tf.linalg.matmul(conv_out[0], pooled[..., tf.newaxis]))
        heatmap = tf.maximum(heatmap, 0.0)
        max_v = tf.math.reduce_max(heatmap)
        if max_v > 0:
            heatmap = heatmap / max_v

        heat_28 = np.clip(cv2.resize(heatmap.numpy(), (28, 28), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)
        orig_up = cv2.resize((img_28x28x1[:, :, 0] * 255).astype(np.uint8), upscale_size, interpolation=cv2.INTER_NEAREST)
        heat_up = cv2.resize((heat_28 * 255).astype(np.uint8), upscale_size, interpolation=cv2.INTER_CUBIC)
        heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_up, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay_rgb = cv2.addWeighted(cv2.cvtColor(orig_up, cv2.COLOR_GRAY2RGB), 1.0 - alpha, heat_rgb, alpha, 0)
        return {"heatmap_rgb": heat_rgb, "overlay_rgb": overlay_rgb}


def decode_ctc_text(probs: np.ndarray) -> str:
    input_len = np.ones(probs.shape[0]) * probs.shape[1]
    decoded, _ = tf.keras.backend.ctc_decode(probs, input_length=input_len, greedy=True)
    seq = decoded[0].numpy()[0]
    return "".join([IDX_TO_CHAR[int(i)] for i in seq if 0 <= i < len(VOCAB_CHARS)])


preprocessor = SmartPreprocessor()
predictor: Optional[ScriptIQPredictor] = None
digit_gradcam: Optional[GradCAMExplainer] = None
alphabet_gradcam: Optional[GradCAMExplainer] = None
crnn_model: Optional[tf.keras.Model] = None


def to_b64_png(img_arr: np.ndarray) -> str:
    bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR) if (img_arr.ndim == 3 and img_arr.shape[2] == 3) else img_arr
    _, buf = cv2.imencode(".png", bgr)
    return "data:image/png;base64," + base64.b64encode(buf).decode("utf-8")


@app.on_event("startup")
def load_ai_engines():
    global predictor, digit_gradcam, alphabet_gradcam, crnn_model
    d_path = os.path.join(MODELS_DIR, "digit_cnn.keras")
    a_path = os.path.join(MODELS_DIR, "alphabet_cnn.keras")
    c_path = os.path.join(MODELS_DIR, "crnn_sequence_model.keras")

    print("=" * 60)
    print("STARTING SCRIPTIQ FASTAPI AI ENGINE...")
    d_mdl = tf.keras.models.load_model(d_path) if os.path.exists(d_path) else None
    a_mdl = tf.keras.models.load_model(a_path) if os.path.exists(a_path) else None
    if d_mdl and a_mdl:
        predictor = ScriptIQPredictor(d_mdl, a_mdl)
        digit_gradcam = GradCAMExplainer(d_mdl)
        alphabet_gradcam = GradCAMExplainer(a_mdl)
        print("Digit CNN, Alphabet CNN & Grad-CAM XAI Loaded!")
    else:
        print(f"Warning: .keras CNN models not found in {MODELS_DIR}")

    if os.path.exists(c_path):
        crnn_model = tf.keras.models.load_model(c_path, compile=False)
        print("CRNN + BiLSTM + CTC Sequence Model Loaded!")
    print("=" * 60)


def read_upload(file_bytes: bytes) -> np.ndarray:
    try:
        return np.array(Image.open(io.BytesIO(file_bytes)))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "models_loaded": {
            "digit_cnn": predictor is not None,
            "alphabet_cnn": predictor is not None,
            "crnn_sequence": crnn_model is not None,
        },
    }


@app.post("/api/predict/character")
async def predict_character(file: UploadFile = File(...), mode: str = Form("auto")):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded. Extract .keras files into saved_models/.")
    t0 = time.perf_counter()
    raw_np = read_upload(await file.read())
    tensor, centered_28 = preprocessor.preprocess_single(raw_np)
    if float(tensor.max()) == 0.0:
        raise HTTPException(status_code=400, detail="No handwriting strokes detected.")

    res = predictor.predict(tensor, mode=mode)
    explainer = digit_gradcam if res["domain"] == "digit" else alphabet_gradcam
    xai = explainer.generate_overlay(tensor, class_idx=res["class_index"])
    prep_up = cv2.resize(centered_28, (224, 224), interpolation=cv2.INTER_NEAREST)

    return {
        **res,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "visualizations": {
            "preprocessed_base64": to_b64_png(prep_up),
            "gradcam_heatmap_base64": to_b64_png(xai["heatmap_rgb"]),
            "gradcam_overlay_base64": to_b64_png(xai["overlay_rgb"]),
        },
    }


@app.post("/api/predict/sequence")
async def predict_sequence(file: UploadFile = File(...), prefer_domain: str = Form("auto")):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")
    t0 = time.perf_counter()
    raw_np = read_upload(await file.read())
    binary = preprocessor.denoise_and_threshold(preprocessor.to_grayscale(raw_np))
    if cv2.findNonZero(binary) is None:
        raise HTTPException(status_code=400, detail="No handwriting strokes detected.")

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_area = max(8, int(binary.shape[0] * binary.shape[1] * 0.0005))
    raw_boxes = [
        [int(stats[i][0]), int(stats[i][1]), int(stats[i][2]), int(stats[i][3])]
        for i in range(1, num_labels)
        if stats[i][4] >= min_area and stats[i][3] >= 5
    ]
    if not raw_boxes:
        raise HTTPException(status_code=400, detail="Could not isolate character strokes.")

    raw_boxes.sort(key=lambda b: b[0])
    merged = []
    for box in raw_boxes:
        if not merged:
            merged.append(box)
        else:
            px, py, pw, ph = merged[-1]
            cx, cy, cw, ch = box
            if min(px + pw, cx + cw) - max(px, cx) > 0.35 * min(pw, cw):
                nx, ny = min(px, cx), min(py, cy)
                merged[-1] = [nx, ny, max(px + pw, cx + cw) - nx, max(py + ph, cy + ch) - ny]
            else:
                merged.append(box)

    gaps = [merged[i + 1][0] - (merged[i][0] + merged[i][2]) for i in range(len(merged) - 1)]
    space_thresh = max(float(np.median([b[2] for b in merged])) * 0.65, np.median(gaps) * 1.8 if gaps else 25.0)

    vis_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    chars_out, words, cur_word, confs = [], [], [], []
    for idx, (x, y, w, h) in enumerate(merged):
        c28 = preprocessor.crop_and_center(binary[y : y + h, x : x + w])
        info = predictor.predict(np.expand_dims(c28.astype(np.float32) / 255.0, -1), mode=prefer_domain)
        cur_word.append(info["prediction"])
        confs.append(info["confidence"])
        chars_out.append({"char": info["prediction"], "confidence": info["confidence"], "bbox": [x, y, w, h]})
        cv2.rectangle(vis_rgb, (x, y), (x + w, y + h), (16, 185, 129), 2)
        cv2.putText(vis_rgb, info["prediction"], (x, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (56, 189, 248), 1)
        if idx < len(merged) - 1 and (merged[idx + 1][0] - (x + w)) > space_thresh:
            words.append("".join(cur_word))
            cur_word = []
    if cur_word:
        words.append("".join(cur_word))

    sentence = " ".join(words)
    crnn_words = []
    if crnn_model is not None and merged:
        groups, grp = [], [merged[0]]
        for idx in range(len(merged) - 1):
            if (merged[idx + 1][0] - (merged[idx][0] + merged[idx][2])) > space_thresh:
                groups.append(grp)
                grp = [merged[idx + 1]]
            else:
                grp.append(merged[idx + 1])
        groups.append(grp)
        for g in groups:
            strip = np.zeros((32, 128), dtype=np.uint8)
            slot_w = 120 // max(1, min(6, len(g)))
            for ci, (bx, by, bw, bh) in enumerate(g[:6]):
                scale = 22.0 / max(1, max(bw, bh))
                nw, nh = max(8, min(slot_w - 2, int(round(bw * scale)))), max(8, min(24, int(round(bh * scale))))
                rsz = cv2.resize(binary[by : by + bh, bx : bx + bw], (nw, nh), interpolation=cv2.INTER_AREA)
                xp, yp = 4 + ci * slot_w + (slot_w - nw) // 2, (32 - nh) // 2
                strip[yp : yp + nh, xp : xp + nw] = rsz
            probs = crnn_model.predict(np.expand_dims(np.expand_dims(strip.astype(np.float32) / 255.0, -1), 0), verbose=0)
            dec = decode_ctc_text(probs)
            crnn_words.append(dec if dec else sentence)

    return {
        "text": sentence,
        "crnn_ctc_text": " ".join(crnn_words) if crnn_words else sentence,
        "words": words,
        "word_count": len(words),
        "character_count": len(chars_out),
        "confidence": round(float(np.mean(confs)), 2) if confs else 0.0,
        "characters": chars_out,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "annotated_image_base64": to_b64_png(vis_rgb),
    }


@app.get("/api/analytics")
def get_model_analytics():
    eval_path = os.path.join(MODELS_DIR, "evaluation_metrics.json")
    hist_path = os.path.join(MODELS_DIR, "training_history.json")
    return {
        "evaluation": json.load(open(eval_path)) if os.path.exists(eval_path) else {},
        "training_history": json.load(open(hist_path)) if os.path.exists(hist_path) else {},
    }
