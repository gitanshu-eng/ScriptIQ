import React, { useState, useRef, useEffect } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

export default function App() {
  const [activeTab, setActiveTab] = useState("character");
  const [mode, setMode] = useState("auto");
  const [seqMode, setSeqMode] = useState("alphabet");
  const [brushSize, setBrushSize] = useState(16);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [charResult, setCharResult] = useState(null);
  const charCanvasRef = useRef(null);
  const [isDrawingChar, setIsDrawingChar] = useState(false);

  const [seqResult, setSeqResult] = useState(null);
  const seqCanvasRef = useRef(null);
  const [isDrawingSeq, setIsDrawingSeq] = useState(false);

  const [analytics, setAnalytics] = useState(null);

  useEffect(() => {
    if (activeTab === "character" && charCanvasRef.current) {
      initCanvas(charCanvasRef.current, 280, 280);
    } else if (activeTab === "sequence" && seqCanvasRef.current) {
      initCanvas(seqCanvasRef.current, 720, 180);
    } else if (activeTab === "analytics" && !analytics) {
      fetch(`${API_BASE}/api/analytics`)
        .then((r) => r.json())
        .then((data) => setAnalytics(data))
        .catch(() => setError("Could not load analytics from FastAPI server."));
    }
  }, [activeTab]);

  const initCanvas = (canvas, w, h) => {
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
  };

  const getCoords = (e, canvas) => {
    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    return {
      x: (clientX - rect.left) * (canvas.width / rect.width),
      y: (clientY - rect.top) * (canvas.height / rect.height),
    };
  };

  const startDraw = (e, canvasRef, setDrawState) => {
    e.preventDefault();
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const { x, y } = getCoords(e, canvas);
    ctx.beginPath();
    ctx.moveTo(x, y);
    setDrawState(true);
  };

  const moveDraw = (e, canvasRef, isDrawing, strokeWidth) => {
    if (!isDrawing) return;
    e.preventDefault();
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    const { x, y } = getCoords(e, canvas);
    ctx.lineWidth = strokeWidth;
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineTo(x, y);
    ctx.stroke();
  };

  const stopDraw = (setDrawState) => setDrawState(false);

  const runCharacterPrediction = async (fileBlob) => {
    setLoading(true);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", fileBlob, "canvas.png");
      formData.append("mode", mode);

      const res = await fetch(`${API_BASE}/api/predict/character`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Prediction failed");
      setCharResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePredictCharCanvas = () => {
    charCanvasRef.current.toBlob((blob) => {
      if (blob) runCharacterPrediction(blob);
    }, "image/png");
  };

  const handleCharFileUpload = (e) => {
    const file = e.target.files[0];
    if (file) runCharacterPrediction(file);
  };

  const runSequencePrediction = async (fileBlob) => {
    setLoading(true);
    setError("");
    try {
      const formData = new FormData();
      formData.append("file", fileBlob, "sequence.png");
      formData.append("prefer_domain", seqMode);

      const res = await fetch(`${API_BASE}/api/predict/sequence`, {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Sequence prediction failed");
      setSeqResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePredictSeqCanvas = () => {
    seqCanvasRef.current.toBlob((blob) => {
      if (blob) runSequencePrediction(blob);
    }, "image/png");
  };

  const handleSeqFileUpload = (e) => {
    const file = e.target.files[0];
    if (file) runSequencePrediction(file);
  };

  return (
    <div className="app-container">
      <header className="header">
        <div className="brand">
          <div className="brand-logo">IQ</div>
          <div>
            <h1>ScriptIQ — Explainable AI Handwriting Engine</h1>
            <p>CNN (99.47% Digit / 95.08% Alphabet) • Grad-CAM XAI • CRNN + BiLSTM + CTC Sequence Scanner</p>
          </div>
        </div>

        <nav className="nav-tabs">
          <button
            className={`tab-btn ${activeTab === "character" ? "active" : ""}`}
            onClick={() => setActiveTab("character")}
          >
            1. Character & Grad-CAM XAI
          </button>
          <button
            className={`tab-btn ${activeTab === "sequence" ? "active" : ""}`}
            onClick={() => setActiveTab("sequence")}
          >
            2. Word & Sentence Scanner
          </button>
          <button
            className={`tab-btn ${activeTab === "analytics" ? "active" : ""}`}
            onClick={() => setActiveTab("analytics")}
          >
            3. Model Analytics Dashboard
          </button>
        </nav>
      </header>

      {error && (
        <div className="uncertainty-banner warn" style={{ marginBottom: 20 }}>
          ⚠️ {error}
        </div>
      )}

      {activeTab === "character" && (
        <div className="grid-2">
          <div className="card">
            <div className="card-title">
              <span>Interactive Handwriting Input</span>
              <span style={{ fontSize: "0.8rem", color: "#9ca3af" }}>280×280 Canvas</span>
            </div>

            <div className="mode-pills">
              {["auto", "digit", "alphabet"].map((m) => (
                <button
                  key={m}
                  className={`pill ${mode === m ? "active" : ""}`}
                  onClick={() => setMode(m)}
                >
                  {m === "auto" ? "Auto Mode" : m === "digit" ? "Digits (0-9)" : "Letters (A-Z)"}
                </button>
              ))}
            </div>

            <div className="canvas-wrapper">
              <canvas
                ref={charCanvasRef}
                width={280}
                height={280}
                onMouseDown={(e) => startDraw(e, charCanvasRef, setIsDrawingChar)}
                onMouseMove={(e) => moveDraw(e, charCanvasRef, isDrawingChar, brushSize)}
                onMouseUp={() => stopDraw(setIsDrawingChar)}
                onMouseLeave={() => stopDraw(setIsDrawingChar)}
                onTouchStart={(e) => startDraw(e, charCanvasRef, setIsDrawingChar)}
                onTouchMove={(e) => moveDraw(e, charCanvasRef, isDrawingChar, brushSize)}
                onTouchEnd={() => stopDraw(setIsDrawingChar)}
              />
            </div>

            <div className="controls-row">
              <label style={{ fontSize: "0.85rem", color: "#9ca3af" }}>
                Brush: {brushSize}px
              </label>
              <input
                type="range"
                min="8"
                max="26"
                value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
              />
              <button
                className="btn btn-secondary"
                onClick={() => initCanvas(charCanvasRef.current, 280, 280)}
              >
                Clear
              </button>
              <button
                className="btn btn-primary"
                onClick={handlePredictCharCanvas}
                disabled={loading}
              >
                {loading ? "Analyzing..." : "Predict + Explain (XAI)"}
              </button>
            </div>

            <div style={{ borderTop: "1px solid #374151", paddingTop: 12, marginTop: 8 }}>
              <label style={{ fontSize: "0.85rem", color: "#9ca3af", display: "block", marginBottom: 6 }}>
                Or Upload a Handwritten Character Image (JPG/PNG):
              </label>
              <input type="file" accept="image/*" onChange={handleCharFileUpload} />
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span>Prediction Intelligence & Grad-CAM XAI</span>
              {charResult && (
                <span style={{ fontSize: "0.8rem", color: "#38bdf8" }}>
                  Latency: {charResult.latency_ms} ms • Domain: {charResult.domain.toUpperCase()}
                </span>
              )}
            </div>

            {!charResult ? (
              <div style={{ padding: "60px 20px", textAlign: "center", color: "#9ca3af" }}>
                Draw any digit (0–9) or letter (A–Z) on the canvas and click <b>Predict + Explain (XAI)</b> to view Top-3 probabilities, Uncertainty Detection, and Grad-CAM visual attention heatmaps.
              </div>
            ) : (
              <>
                <div className="hero-result">
                  <div className="big-char">{charResult.prediction}</div>
                  <div>
                    <h2 style={{ fontSize: "1.35rem", marginBottom: 4 }}>
                      Confidence: {charResult.confidence}%
                    </h2>
                    <p style={{ color: "#9ca3af", fontSize: "0.9rem" }}>
                      Active Brain: <b>{charResult.domain.toUpperCase()} CNN</b> | Entropy: {charResult.normalized_entropy}
                    </p>
                    {charResult.alternate_domain_best && (
                      <p style={{ color: "#9ca3af", fontSize: "0.82rem", marginTop: 4 }}>
                        Cross-Domain Runner-Up: <b>'{charResult.alternate_domain_best.label}'</b> ({charResult.alternate_domain_best.confidence}% in {charResult.alternate_domain_best.domain})
                      </p>
                    )}
                  </div>
                </div>

                <div className={`uncertainty-banner ${charResult.is_uncertain ? "warn" : "ok"}`}>
                  {charResult.is_uncertain ? "UNCERTAINTY DETECTED: " : "HIGH CERTAINTY: "}
                  {charResult.uncertainty_reason}
                </div>

                <h4 style={{ fontSize: "0.9rem", marginBottom: 10, color: "#9ca3af" }}>
                  TOP-3 RANKED PREDICTIONS
                </h4>
                <div className="top3-list">
                  {charResult.top_3.map((item, idx) => (
                    <div className="top3-item" key={idx}>
                      <span className="top3-label">
                        #{idx + 1} '{item.label}'
                      </span>
                      <div className="progress-track">
                        <div
                          className="progress-fill"
                          style={{ width: `${Math.max(2, item.confidence)}%` }}
                        />
                      </div>
                      <span style={{ width: 62, textAlign: "right", fontSize: "0.88rem", fontWeight: 600 }}>
                        {item.confidence}%
                      </span>
                    </div>
                  ))}
                </div>

                <h4 style={{ fontSize: "0.9rem", marginBottom: 10, color: "#9ca3af" }}>
                  EXPLAINABLE AI (GRAD-CAM ATTENTION MAPS)
                </h4>
                <div className="xai-grid">
                  <div className="xai-box">
                    <img src={charResult.visualizations.preprocessed_base64} alt="Preprocessed 28x28" />
                    <p>1. Centered 28×28 Input</p>
                  </div>
                  <div className="xai-box">
                    <img src={charResult.visualizations.gradcam_heatmap_base64} alt="Grad-CAM Heatmap" />
                    <p>2. Grad-CAM Thermal Map</p>
                  </div>
                  <div className="xai-box">
                    <img src={charResult.visualizations.gradcam_overlay_base64} alt="Grad-CAM Overlay" />
                    <p>3. Stroke + XAI Attention Overlay</p>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {activeTab === "sequence" && (
        <div className="card">
          <div className="card-title">
            <span>Word & Multi-Word Sentence Recognition (CRNN + BiLSTM + CTC & Segmentation)</span>
            <span style={{ fontSize: "0.85rem", color: "#9ca3af" }}>Write a word or full sentence with spaces</span>
          </div>

          <div className="mode-pills">
            {[
              { id: "alphabet", label: "Letters (A-Z)" },
              { id: "auto", label: "Alphanumeric (Auto)" },
              { id: "digit", label: "Digits (0-9)" },
            ].map((m) => (
              <button
                key={m.id}
                className={`pill ${seqMode === m.id ? "active" : ""}`}
                onClick={() => setSeqMode(m.id)}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="canvas-wrapper">
            <canvas
              ref={seqCanvasRef}
              width={720}
              height={180}
              onMouseDown={(e) => startDraw(e, seqCanvasRef, setIsDrawingSeq)}
              onMouseMove={(e) => moveDraw(e, seqCanvasRef, isDrawingSeq, 12)}
              onMouseUp={() => stopDraw(setIsDrawingSeq)}
              onMouseLeave={() => stopDraw(setIsDrawingSeq)}
              onTouchStart={(e) => startDraw(e, seqCanvasRef, setIsDrawingSeq)}
              onTouchMove={(e) => moveDraw(e, seqCanvasRef, isDrawingSeq, 12)}
              onTouchEnd={() => stopDraw(setIsDrawingSeq)}
            />
          </div>

          <div className="controls-row">
            <button
              className="btn btn-secondary"
              onClick={() => initCanvas(seqCanvasRef.current, 720, 180)}
            >
              Clear Banner
            </button>
            <button
              className="btn btn-primary"
              onClick={handlePredictSeqCanvas}
              disabled={loading}
            >
              {loading ? "Decoding Sequence..." : "Decode Handwritten Word / Sentence"}
            </button>
            <input type="file" accept="image/*" onChange={handleSeqFileUpload} />
          </div>

          {seqResult && (
            <div style={{ marginTop: 22 }}>
              <div className="hero-result">
                <div>
                  <p style={{ fontSize: "0.82rem", color: "#9ca3af", textTransform: "uppercase" }}>
                    Decoded Sentence Output ({seqResult.word_count} Words, {seqResult.character_count} Characters)
                  </p>
                  <h2 style={{ fontSize: "2.2rem", color: "#38bdf8", letterSpacing: "0.06em", margin: "6px 0" }}>
                    "{seqResult.text}"
                  </h2>
                  <p style={{ fontSize: "0.88rem", color: "#10b981" }}>
                    Average Confidence: <b>{seqResult.confidence}%</b> • CRNN-CTC Sequence Stream: <b>"{seqResult.crnn_ctc_text}"</b> ({seqResult.latency_ms} ms)
                  </p>
                </div>
              </div>

              <h4 style={{ fontSize: "0.9rem", marginBottom: 10, color: "#9ca3af" }}>
                DETECTED BOUNDING BOXES & CHARACTER SEGMENTATION
              </h4>
              <div style={{ background: "#000", padding: 12, borderRadius: 12, textAlign: "center", marginBottom: 16 }}>
                <img
                  src={seqResult.annotated_image_base64}
                  alt="Annotated Sequence"
                  style={{ maxWidth: "100%", maxHeight: 220, borderRadius: 8 }}
                />
              </div>
            </div>
          )}
        </div>
      )}

      {activeTab === "analytics" && (
        <div className="card">
          <div className="card-title">
            <span>Scientific Model Evaluation Dashboard (Unseen Test Sets: 10,000 MNIST & 20,800 EMNIST)</span>
          </div>

          {!analytics || !analytics.evaluation?.digit_cnn ? (
            <p style={{ color: "#9ca3af" }}>Loading evaluation metrics from `saved_models/evaluation_metrics.json`...</p>
          ) : (
            <>
              <h3 style={{ marginBottom: 12, color: "#38bdf8" }}>1. Digit Recognition CNN (MNIST 0–9)</h3>
              <div className="metrics-grid">
                <div className="stat-box">
                  <h4>Test Accuracy</h4>
                  <div className="val">{analytics.evaluation.digit_cnn.accuracy}%</div>
                </div>
                <div className="stat-box">
                  <h4>Macro Precision</h4>
                  <div className="val">{analytics.evaluation.digit_cnn.precision}%</div>
                </div>
                <div className="stat-box">
                  <h4>Macro Recall</h4>
                  <div className="val">{analytics.evaluation.digit_cnn.recall}%</div>
                </div>
                <div className="stat-box">
                  <h4>Macro F1-Score</h4>
                  <div className="val">{analytics.evaluation.digit_cnn.f1_score}%</div>
                </div>
              </div>

              <h3 style={{ marginBottom: 12, color: "#10b981" }}>2. Alphabet Recognition CNN (EMNIST Letters A–Z)</h3>
              <div className="metrics-grid">
                <div className="stat-box">
                  <h4>Test Accuracy</h4>
                  <div className="val">{analytics.evaluation.alphabet_cnn.accuracy}%</div>
                </div>
                <div className="stat-box">
                  <h4>Macro Precision</h4>
                  <div className="val">{analytics.evaluation.alphabet_cnn.precision}%</div>
                </div>
                <div className="stat-box">
                  <h4>Macro Recall</h4>
                  <div className="val">{analytics.evaluation.alphabet_cnn.recall}%</div>
                </div>
                <div className="stat-box">
                  <h4>Macro F1-Score</h4>
                  <div className="val">{analytics.evaluation.alphabet_cnn.f1_score}%</div>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}