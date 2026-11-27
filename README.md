# ScriptIQ - Explainable AI (XAI) Handwriting Recognition Engine

[![Live Demo](https://img.shields.io/badge/Frontend-Vercel-000000?style=for-the-badge&logo=vercel)](https://scriptiq.vercel.app)
[![Backend API](https://img.shields.io/badge/Backend-HuggingFace%20Spaces-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://gitanshu123-scriptiq-api.hf.space/docs)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18%20(Vite)-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)

**ScriptIQ** is a full-stack Deep Learning and Explainable AI (XAI) web application for handwritten character, word, and multi-word sentence recognition. Developed as a **CodeAlpha Machine Learning Internship** project, ScriptIQ combines specialized Convolutional Neural Networks (**CNNs**), a sequence-to-sequence **CRNN + BiLSTM + CTC** decoder, **Grad-CAM** visual attention heatmaps, and **Shannon Entropy Uncertainty Quantification** inside an interactive React + FastAPI studio.

---

## Key Capabilities

1. **Multi-Domain Character Recognition (`0-9` & `A-Z`)**
   * **Digit CNN:** Trained on 70,000 MNIST samples (`99.47%` test accuracy).
   * **Alphabet CNN:** Trained on 145,600 EMNIST Letters samples (`95.08%` test accuracy across 26 uppercase classes).
   * **Smart Auto-Routing:** Automatically selects the optimal domain (Digit vs. Alphabet) using entropy-weighted confidence scoring, or allows manual domain locking.
2. **Explainable AI (Grad-CAM Visual Attention)**
   * Computes real-time Gradient-weighted Class Activation Maps (`last_conv_layer`) for every prediction.
   * Displays a 3-stage visual pipeline: **Centered 28x28 Input**, **Grad-CAM Thermal Heatmap**, and **Stroke + XAI Attention Overlay** highlighting the exact strokes, loops, or crossbars driving the model's decision.
3. **Uncertainty & Ambiguity Detection**
   * Flags visually ambiguous handwriting (such as `1` vs `I`, `0` vs `O`, `5` vs `S`, and `2` vs `Z`) using Top-1 confidence thresholds, Top-1/Top-2 probability margins, and normalized Shannon entropy.
4. **Word & Multi-Word Sentence Scanner (CRNN + BiLSTM + CTC & Segmentation)**
   * Isolates individual characters via OpenCV 8-connected component analysis, merges multi-stroke characters (`i`, `j`, broken strokes), detects inter-word spaces dynamically, and decodes full handwritten words and sentences alongside a **CRNN + BiLSTM + CTC** sequence stream.
5. **Smart OpenCV Preprocessing Engine**
   * Handles transparent HTML5 canvas drawings and uploaded real-world images using Otsu adaptive thresholding, morphological denoising, aspect-ratio-preserving scaling (`20x20` inside `28x28`), and center-of-mass alignment.

---

## Scientific Model Evaluation

Evaluated on unseen test splits (**10,000 MNIST** test images and **20,800 EMNIST** test images):

| Model Architecture | Dataset | Classes | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Digit Recognition CNN** | MNIST (`0-9`) | 10 | **99.47%** | **99.47%** | **99.46%** | **99.47%** |
| **Alphabet Recognition CNN** | EMNIST Letters (`A-Z`) | 26 | **95.08%** | **95.14%** | **95.08%** | **95.08%** |
| **CRNN + BiLSTM + CTC** | Synthetic Alphanumeric Sequences | 37 (36 + Blank) | Sequence Decoder | - | - | CTC Greedy Decode |

---

## System Architecture

```text
[React + Vite Frontend on Vercel]
  - Interactive 280x280 & 720x180 HTML5 Drawing Canvases + Image Upload
  - Grad-CAM XAI Inspector | Sentence Bounding-Box Viewer | Analytics Dashboard
        |
        | HTTPS REST (multipart/form-data)
        v
[FastAPI + TensorFlow Backend on Hugging Face Spaces]
  - SmartPreprocessor (OpenCV Otsu Thresholding + Center-of-Mass Align)
  - ScriptIQPredictor (Dual-CNN Auto-Router + Entropy Uncertainty Guard)
  - GradCAMExplainer (tf.GradientTape Thermal Saliency Generator)
  - CRNN + BiLSTM + CTC Decoder + Connected-Components Word Segmenter
```

---

## Repository Structure

```text
ScriptIQ/
├── backend/
│   ├── __init__.py
│   └── main.py                     # FastAPI REST endpoints (/predict/character, /predict/sequence, /analytics)
├── ml_engine/                      # Modular preprocessing, inference, and Grad-CAM XAI engine
├── saved_models/
│   ├── digit_cnn.keras             # Trained MNIST CNN weights (21.82 MB)
│   ├── alphabet_cnn.keras          # Trained EMNIST CNN weights (21.87 MB)
│   ├── crnn_sequence_model.keras   # Trained CRNN + BiLSTM + CTC model (2.77 MB)
│   ├── evaluation_metrics.json     # Unseen test set Precision, Recall, F1 & Accuracy
│   └── training_history.json       # Epoch-by-epoch training & validation logs
├── frontend/
│   ├── src/
│   │   ├── App.jsx                 # 3-Tab Interactive XAI Studio & Canvas Engine
│   │   └── App.css                 # Responsive Dark-Mode UI Styling
│   ├── index.html
│   └── package.json
├── notebooks/                      # End-to-end Google Colab training & evaluation notebook
├── Dockerfile                      # Production container for Hugging Face Spaces (Port 7860)
├── requirements.txt                # Python ML & API dependencies
└── README.md
```

---

## Local Setup & Execution

### 1. Clone the Repository
```bash
git clone https://github.com/gitanshu-eng/ScriptIQ.git
cd ScriptIQ
```

### 2. Start the FastAPI Backend (`Port 8000`)
```bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. Start the React Frontend (`Port 5173`)
```bash
cd frontend
npm install
npm run dev
```

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Verifies server status and confirms all 3 `.keras` models are loaded. |
| `POST` | `/api/predict/character` | Accepts an image (`file`) and `mode` (`auto`, `digit`, `alphabet`); returns Top-3 predictions, uncertainty diagnostics, and Base64 Grad-CAM overlays. |
| `POST` | `/api/predict/sequence` | Accepts a handwritten word/sentence image (`file`); returns segmented bounding boxes, decoded text, and CRNN-CTC output. |
| `GET` | `/api/analytics` | Serves test-set evaluation metrics and training history JSONs. |

---

## Author

**Gitanshu**  
*Machine Learning Intern - CodeAlpha*  
GitHub: [@gitanshu-eng](https://github.com/gitanshu-eng)
