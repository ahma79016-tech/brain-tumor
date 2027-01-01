import json
import time
import urllib.request
from pathlib import Path

import keras
import numpy as np
import streamlit as st
from PIL import Image, ImageEnhance

HERE = Path(__file__).parent

st.set_page_config(
    page_title="NeuroScan AI • Brain MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean modern UI styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%);
        color: #f8fafc;
        padding: 1.5rem 1.75rem;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.12);
        margin-bottom: 1.25rem;
    }
    .hero-card h1 { color: #ffffff !important; margin: 0 0 0.35rem 0; font-size: 1.85rem; }
    .hero-card p { color: #cbd5e1 !important; margin: 0; font-size: 0.98rem; }
    .result-banner {
        background: #f0fdfa;
        border: 1px solid #99f6e4;
        border-left: 6px solid #0d9488;
        padding: 1.1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .result-label { font-size: 1.45rem; font-weight: 700; color: #0f172a; margin: 0; }
    .result-sub { color: #334155; margin: 0.25rem 0 0 0; font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _download_model_if_needed(target_path: Path) -> None:
    if target_path.exists() and target_path.stat().st_size > 0:
        return
    model_url = st.secrets.get("MODEL_URL", "") if hasattr(st, "secrets") else ""
    if model_url:
        with st.spinner("Model file download ho rahi hai..."):
            urllib.request.urlretrieve(model_url, target_path)


def _find_model_file() -> Path | None:
    candidates = [
        HERE / "brain_tumor_model.keras",
        HERE / "model.keras",
        HERE / "brain_tumor_model.h5",
        HERE / "model.h5",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 0:
            return p

    # Fallback: download to brain_tumor_model.keras if MODEL_URL is configured in Secrets
    fallback = HERE / "brain_tumor_model.keras"
    _download_model_if_needed(fallback)
    if fallback.exists() and fallback.stat().st_size > 0:
        return fallback

    # Last fallback: any .keras or .h5 file in repo root
    for pattern in ("*.keras", "*.h5"):
        matches = sorted(HERE.glob(pattern))
        if matches:
            return matches[0]
    return None


@st.cache_resource
def load_assets():
    names_path = HERE / "class_names.json"
    if names_path.exists():
        names = json.loads(names_path.read_text(encoding="utf-8"))
        if not isinstance(names, list) or len(names) == 0:
            names = ["glioma", "meningioma", "notumor", "pituitary"]
    else:
        names = ["glioma", "meningioma", "notumor", "pituitary"]

    model_path = _find_model_file()
    if model_path is None:
        return None, names, None

    model = keras.models.load_model(model_path, compile=False)
    return model, names, model_path.name


# Sidebar controls
with st.sidebar:
    st.markdown("### ⚙️ Controls & Status")
    model, names, loaded_model_name = load_assets()

    if loaded_model_name:
        st.success(f"Model ready: `{loaded_model_name}`")
    else:
        st.error("Model file missing")
        st.caption(
            "Repo mein `brain_tumor_model.keras` rakhein ya Streamlit Secrets mein `MODEL_URL` set karein."
        )

    st.markdown("### 🎨 Preview Adjustments")
    brightness = st.slider("Brightness", 0.5, 1.5, 1.0, 0.05)
    contrast = st.slider("Contrast", 0.5, 1.5, 1.0, 0.05)
    show_raw_table = st.checkbox("Probability table dikhayein", value=True)

    st.markdown("---")
    st.caption(
        "Educational project only — not a medical diagnosis. Consult a qualified doctor."
    )

# Hero Banner
st.markdown(
    """
    <div class="hero-card">
        <h1>🧠 NeuroScan AI — Brain MRI Classifier</h1>
        <p>Interactive MRI analysis dashboard with instant class probabilities, preview controls, and JSON report export.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Yeh sirf educational project hai, medical diagnosis nahi. Asal report ke liye doctor se rujoo karein."
)

if model is None:
    st.info(
        "**Model file abhi repo mein nahi mili.**\n\n"
        "1. Apni trained `brain_tumor_model.keras` file ko repo ke root folder mein upload karein, **ya**\n"
        "2. Agar file 100 MB se badi hai to GitHub Release / Drive direct link ko Streamlit Cloud **Secrets** mein `MODEL_URL` ke naam se add karein."
    )
    st.stop()

col_left, col_right = st.columns([1.05, 1.25], gap="large")

with col_left:
    st.subheader("1. Upload MRI Scan")
    uploaded_file = st.file_uploader(
        "JPG, JPEG, ya PNG scan select karein",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        raw_image = Image.open(uploaded_file).convert("RGB")
        preview_image = ImageEnhance.Brightness(raw_image).enhance(brightness)
        preview_image = ImageEnhance.Contrast(preview_image).enhance(contrast)

        st.image(preview_image, caption=f"Preview • {uploaded_file.name}", use_container_width=True)
        w, h = raw_image.size
        st.caption(f"Original size: `{w} × {h} px` • Mode: `RGB`")

with col_right:
    st.subheader("2. Prediction & Probabilities")
    if uploaded_file is None:
        st.info("Left side se koi Brain MRI image upload karein — analysis yahan show hoga.")
    else:
        # Determine expected input size from model if available
        input_shape = getattr(model, "input_shape", None)
        if isinstance(input_shape, (list, tuple)) and len(input_shape) >= 3:
            target_h = input_shape[1] or 224
            target_w = input_shape[2] or 224
        else:
            target_h, target_w = 224, 224

        resized = raw_image.resize((int(target_w), int(target_h)), Image.Resampling.BILINEAR)
        x = np.asarray(resized, dtype=np.float32)
        batch = np.expand_dims(x, axis=0)

        t0 = time.perf_counter()
        preds = np.asarray(model.predict(batch, verbose=0), dtype=np.float32)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if preds.ndim != 2 or preds.shape[0] < 1:
            st.error(f"Unexpected model output shape: {preds.shape}")
            st.stop()

        probs = preds[0]
        if not np.isclose(np.sum(probs), 1.0, atol=1e-2):
            exp_p = np.exp(probs - np.max(probs))
            probs = exp_p / np.sum(exp_p)

        best_idx = int(np.argmax(probs))
        best_label = names[best_idx] if best_idx < len(names) else f"Class {best_idx}"
        best_conf = float(probs[best_idx])

        st.markdown(
            f"""
            <div class="result-banner">
                <p class="result-label">Prediction: {best_label}</p>
                <p class="result-sub">Confidence: <strong>{best_conf:.1%}</strong> • Inference time: <strong>{elapsed_ms:.0f} ms</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Top Class", best_label)
        m2.metric("Confidence", f"{best_conf:.1%}")
        m3.metric("Speed", f"{elapsed_ms:.0f} ms")

        chart_data = {
            (names[i] if i < len(names) else f"Class {i}"): float(np.clip(probs[i], 0.0, 1.0))
            for i in range(len(probs))
        }
        st.bar_chart(chart_data, height=220)

        for i, p in enumerate(probs):
            label_i = names[i] if i < len(names) else f"Class {i}"
            p_clamped = float(np.clip(p, 0.0, 1.0))
            st.progress(p_clamped, text=f"{label_i}: {p_clamped:.1%}")

        if show_raw_table:
            rows = [
                {"Class": k, "Probability": f"{v:.2%}"}
                for k, v in sorted(chart_data.items(), key=lambda kv: kv[1], reverse=True)
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

        report = {
            "file_name": uploaded_file.name,
            "model_file": loaded_model_name,
            "prediction": best_label,
            "confidence": round(best_conf, 4),
            "inference_ms": round(elapsed_ms, 1),
            "probabilities": {k: round(v, 4) for k, v in chart_data.items()},
        }
        st.download_button(
            "⬇️ Download JSON Report",
            data=json.dumps(report, indent=2),
            file_name="mri_prediction_report.json",
            mime="application/json",
        )
