from __future__ import annotations

import base64
import html
import os
import time
from pathlib import Path

import torch
import streamlit as st

from flap_model import FLAPConfig, load_flap_model, predict_image_probability


APP_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    APP_DIR / "flap_finetune.pth",
    APP_DIR / "模型1 finetune.pth",
    APP_DIR.parent / "模型1 finetune.pth",
]
DEFAULT_MODEL_PATH = next((path for path in MODEL_CANDIDATES if path.exists()), MODEL_CANDIDATES[0])
MODEL_PATH = Path(os.getenv("FLAP_MODEL_PATH", DEFAULT_MODEL_PATH))
DEVICE = os.getenv("FLAP_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CONFIG = FLAPConfig()


@st.cache_resource
def cached_model():
    return load_flap_model(MODEL_PATH, device=DEVICE, config=CONFIG)


def image_data_url(payload: bytes, mime_type: str | None) -> str:
    mime = mime_type or "image/png"
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def risk_profile(probability: float) -> dict[str, str]:
    if probability < 0.30:
        return {
            "level": "Low Risk",
            "badge": "Screen Negative",
            "color": "#008B8B",
            "action": "Routine cardiovascular risk management. Confirmatory testing may still be considered according to local guideline policy.",
            "interpretation": "The model predicts a low probability of Lp(a) >= 150 nmol/L. This is a prescreening output, not a laboratory result.",
        }
    if probability < 0.70:
        return {
            "level": "Moderate Risk",
            "badge": "Borderline Signal",
            "color": "#E65100",
            "action": "Consider confirmatory Lp(a) assay, especially when other cardiovascular risk factors are present.",
            "interpretation": "The predicted probability is in an intermediate range. Clinical context and laboratory confirmation are recommended.",
        }
    return {
        "level": "High Risk",
        "badge": "Screen Positive",
        "color": "#B71C1C",
        "action": "Recommend confirmatory laboratory Lp(a) testing and clinician review of cardiovascular risk.",
        "interpretation": "The model shows a high screening signal for Lp(a) >= 150 nmol/L. This should trigger confirmatory testing, not diagnosis.",
    }


def render_css() -> None:
    st.markdown(
        """
<style>
:root {
  --medical-blue: #003366;
  --medical-teal: #008B8B;
  --medical-orange: #E65100;
  --bg-light: #F9FBFC;
  --text: #233142;
}

html, body, [data-testid="stAppViewContainer"] {
  background: var(--bg-light);
  color: var(--text);
}

.block-container {
  max-width: 1180px;
  padding-top: 1.25rem;
  padding-bottom: 2rem;
}

header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
  display: none;
}

.app-header {
  background: #ffffff;
  border: 1px solid #e5e7eb;
  border-radius: 8px;
  padding: 1rem 1.25rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  box-shadow: 0 2px 12px rgba(15, 23, 42, 0.04);
}

.brand-row {
  display: flex;
  align-items: center;
  gap: 0.8rem;
}

.brand-icon {
  width: 42px;
  height: 42px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  color: #ffffff;
  background: var(--medical-teal);
  font-weight: 800;
  font-size: 1rem;
}

.brand-title {
  color: var(--medical-blue);
  font-size: 1.25rem;
  line-height: 1.1;
  font-weight: 800;
  margin: 0;
}

.brand-subtitle {
  color: #667085;
  font-size: 0.78rem;
  margin-top: 0.18rem;
}

.header-note {
  color: #667085;
  font-size: 0.8rem;
  text-align: right;
  max-width: 360px;
}

.section-card {
  background: #ffffff;
  border: 1px solid #e7edf3;
  border-radius: 8px;
  padding: 1.15rem;
  box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
  margin-bottom: 0.8rem;
}

.step-title {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  color: var(--medical-blue);
  font-weight: 800;
  font-size: 1.03rem;
  margin-bottom: 1rem;
}

.step-badge {
  width: 26px;
  height: 26px;
  border-radius: 50%;
  display: inline-grid;
  place-items: center;
  background: var(--medical-teal);
  color: #ffffff;
  font-size: 0.84rem;
}

.upload-shell {
  border: 2px dashed #d1d5db;
  border-radius: 8px;
  min-height: 292px;
  display: grid;
  place-items: center;
  background: #fbfdff;
  overflow: hidden;
  position: relative;
}

.upload-shell.has-image {
  border-style: solid;
  border-color: #111827;
  background: #05070a;
}

.upload-empty {
  text-align: center;
  color: #667085;
  padding: 2rem;
}

.upload-symbol {
  width: 64px;
  height: 64px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  color: var(--medical-teal);
  background: #e6f5f5;
  margin: 0 auto 0.9rem;
  font-size: 1.8rem;
  font-weight: 800;
}

.preview-img {
  width: 100%;
  height: 292px;
  object-fit: contain;
  background: #05070a;
  display: block;
}

.scan-overlay {
  position: absolute;
  inset: 0;
  background: linear-gradient(180deg, rgba(0, 51, 102, 0.05), rgba(0, 139, 139, 0.10));
  overflow: hidden;
}

.scan-overlay::before {
  content: "";
  position: absolute;
  left: 0;
  width: 100%;
  height: 4px;
  background: var(--medical-orange);
  box-shadow: 0 0 18px rgba(230, 81, 0, 0.85);
  animation: scan 1.55s infinite linear;
}

.scan-overlay::after {
  content: "";
  position: absolute;
  inset: 22px;
  border: 1px solid rgba(0, 139, 139, 0.35);
  border-radius: 8px;
}

.scan-status {
  position: absolute;
  left: 50%;
  bottom: 18px;
  transform: translateX(-50%);
  color: #ffffff;
  background: rgba(0, 51, 102, 0.78);
  border: 1px solid rgba(255, 255, 255, 0.24);
  border-radius: 999px;
  padding: 0.38rem 0.8rem;
  font-size: 0.78rem;
  font-weight: 800;
  letter-spacing: 0;
}

.left-info-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0.75rem;
  margin-top: 0.85rem;
}

.info-tile {
  background: #f8fafc;
  border: 1px solid #edf0f3;
  border-radius: 8px;
  padding: 0.75rem 0.8rem;
  color: #384252;
  font-size: 0.8rem;
  line-height: 1.35;
}

.info-tile strong {
  display: block;
  color: var(--medical-blue);
  font-size: 0.76rem;
  text-transform: uppercase;
  margin-bottom: 0.2rem;
}

.privacy-note {
  display: flex;
  gap: 0.7rem;
  color: var(--medical-blue);
  background: #eef7fb;
  border: 1px solid #d8edf6;
  border-radius: 8px;
  padding: 0.85rem 1rem;
  font-size: 0.83rem;
  line-height: 1.45;
  margin-top: 1rem;
}

.control-gap {
  height: 0.35rem;
}

.result-empty {
  min-height: 458px;
  border: 2px dashed #edf0f3;
  border-radius: 8px;
  display: grid;
  place-items: center;
  text-align: center;
  color: #98a2b3;
  background: #ffffff;
  padding: 2rem;
}

.empty-icon {
  width: 70px;
  height: 70px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  margin: 0 auto 1rem;
  background: #f3f6f8;
  color: #c2cad4;
  font-size: 1.7rem;
  font-weight: 800;
}

.scan-stage {
  min-height: 458px;
  border-radius: 8px;
  border: 1px solid #dbe7ef;
  background: linear-gradient(180deg, #ffffff 0%, #f4fbfb 100%);
  position: relative;
  overflow: hidden;
  display: grid;
  place-items: center;
  text-align: center;
  color: var(--medical-blue);
}

.scan-stage::before {
  content: "";
  position: absolute;
  inset: 28px;
  border: 1px solid rgba(0, 139, 139, 0.25);
  border-radius: 8px;
}

.scan-line {
  position: absolute;
  left: 0;
  width: 100%;
  height: 4px;
  background: var(--medical-orange);
  box-shadow: 0 0 14px rgba(230, 81, 0, 0.7);
  animation: scan 1.6s infinite linear;
}

@keyframes scan {
  0% { top: 0%; opacity: 0; }
  12% { opacity: 1; }
  88% { opacity: 1; }
  100% { top: 100%; opacity: 0; }
}

.scan-copy {
  position: relative;
  z-index: 2;
}

.scan-copy h3 {
  color: var(--medical-blue);
  margin: 0 0 0.3rem;
  font-size: 1.25rem;
}

.scan-copy p {
  color: #667085;
  margin: 0;
  font-size: 0.9rem;
}

.report-card {
  background: #ffffff;
  border: 1px solid #e7edf3;
  border-radius: 8px;
  overflow: hidden;
  box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05);
}

.result-wrap {
  margin-top: 0.8rem;
}

.report-head {
  background: var(--medical-blue);
  color: #ffffff;
  padding: 1.1rem 1.25rem;
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
}

.report-head h3 {
  margin: 0;
  font-size: 1.05rem;
}

.report-meta {
  opacity: 0.82;
  font-size: 0.72rem;
  margin-top: 0.25rem;
}

.risk-badge {
  border: 1px solid rgba(255, 255, 255, 0.35);
  border-radius: 8px;
  color: #ffffff;
  padding: 0.35rem 0.6rem;
  font-size: 0.78rem;
  font-weight: 800;
  white-space: nowrap;
}

.report-body {
  padding: 1.35rem;
}

.metric-row {
  display: flex;
  align-items: center;
  gap: 1.35rem;
  flex-wrap: wrap;
}

.gauge {
  position: relative;
  width: 174px;
  height: 174px;
  flex: 0 0 auto;
}

.gauge svg {
  width: 174px;
  height: 174px;
}

.gauge-progress {
  stroke-dashoffset: 251.3;
  animation: gauge-fill 1.05s ease-out forwards;
}

@keyframes gauge-fill {
  from { stroke-dashoffset: 251.3; }
  to { stroke-dashoffset: var(--gauge-offset); }
}

.gauge-text {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  text-align: center;
}

.gauge-text strong {
  display: block;
  font-size: 2rem;
  color: #1f2937;
}

.gauge-text span {
  display: block;
  font-size: 0.65rem;
  text-transform: uppercase;
  color: #667085;
  line-height: 1.1;
}

.risk-copy {
  flex: 1 1 250px;
}

.risk-label {
  color: #667085;
  text-transform: uppercase;
  font-size: 0.72rem;
  font-weight: 800;
}

.risk-level {
  margin-top: 0.18rem;
  font-size: 1.55rem;
  font-weight: 850;
}

.action-box {
  margin-top: 1rem;
  background: #f8fafc;
  border-left: 4px solid;
  border-radius: 6px;
  padding: 0.8rem 0.9rem;
  color: #384252;
  font-size: 0.86rem;
  line-height: 1.45;
}

.divider {
  border-top: 1px solid #edf0f3;
  margin: 1.25rem 0;
}

.interpretation h4 {
  margin: 0 0 0.45rem;
  color: var(--medical-blue);
  font-size: 0.98rem;
}

.interpretation p {
  color: #5b6472;
  line-height: 1.55;
  margin: 0;
  font-size: 0.9rem;
}

.validation-strip {
  display: flex;
  gap: 1.2rem;
  border-top: 1px solid #edf0f3;
  padding-top: 1rem;
  margin-top: 1rem;
  color: var(--medical-teal);
  font-weight: 850;
}

.validation-strip span {
  display: block;
  color: #667085;
  font-size: 0.68rem;
  text-transform: uppercase;
  font-weight: 700;
}

.disclaimer {
  background: #f8fafc;
  border-top: 1px solid #edf0f3;
  color: #667085;
  font-size: 0.76rem;
  line-height: 1.45;
  padding: 0.9rem 1.25rem;
}

.disclaimer strong {
  color: var(--medical-orange);
}

.stButton > button {
  width: 100%;
  border-radius: 8px;
  background: var(--medical-blue);
  border-color: var(--medical-blue);
  color: #ffffff;
  font-weight: 800;
}

.stButton > button:hover {
  background: #00264d;
  border-color: #00264d;
  color: #ffffff;
}

[data-testid="stFileUploader"] {
  border-radius: 8px;
}

[data-testid="stFileUploader"] section {
  border-radius: 8px;
  border-color: #d1d5db;
  background: #ffffff;
}

[data-testid="stFileUploader"] small {
  color: #667085;
}

@media (max-width: 780px) {
  .app-header {
    align-items: flex-start;
    flex-direction: column;
  }
  .header-note {
    text-align: left;
  }
  .section-card {
    min-height: auto;
  }
  .left-info-grid {
    grid-template-columns: 1fr;
  }
}
</style>
""",
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
<div class="app-header">
  <div class="brand-row">
    <div class="brand-icon">AI</div>
    <div>
      <p class="brand-title">Lp(a)-EyeScreen AI</p>
      <div class="brand-subtitle">Fundus-based prescreening for elevated Lipoprotein(a)</div>
    </div>
  </div>
  <div class="header-note">Research prototype. Confirmatory laboratory Lp(a) testing is required.</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_upload_shell(uploaded_file, scanning: bool = False) -> bytes | None:
    st.markdown(
        '<div class="section-card"><div class="step-title"><span class="step-badge">1</span><span>Upload Fundus Image</span></div>',
        unsafe_allow_html=True,
    )

    payload = uploaded_file.getvalue() if uploaded_file else None
    if payload:
        src = image_data_url(payload, uploaded_file.type)
        overlay = ""
        if scanning:
            overlay = '<div class="scan-overlay"></div><div class="scan-status">Analyzing retinal image...</div>'
        st.markdown(
            f'<div class="upload-shell has-image"><img class="preview-img" src="{src}" alt="Uploaded fundus image">{overlay}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
<div class="upload-shell">
  <div class="upload-empty">
    <div class="upload-symbol">UP</div>
    <strong>Upload a fundus photograph</strong>
    <div>JPG or PNG image</div>
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown(
        """
<div class="left-info-grid">
  <div class="info-tile"><strong>Input</strong>JPG or PNG fundus image, preferably macula-centered.</div>
  <div class="info-tile"><strong>Output</strong>Probability of Lp(a) >= 150 nmol/L.</div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("</div>", unsafe_allow_html=True)
    return payload


def render_step_title(number: int, title: str) -> None:
    st.markdown(
        f'<div class="step-title"><span class="step-badge">{number}</span><span>{title}</span></div>',
        unsafe_allow_html=True,
    )


def render_privacy_note() -> None:
    st.markdown(
        """
<div class="privacy-note">
  <strong>Privacy</strong>
  <div>For local deployment, inference runs on this machine. Images are not sent to a remote service unless you deploy the app that way.</div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_empty_result() -> None:
    st.markdown(
        """
<div class="result-empty">
  <div>
    <div class="empty-icon">ECG</div>
    <strong>Upload an image and start analysis</strong>
    <div style="font-size:0.86rem; margin-top:0.35rem;">The report panel will appear here.</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_scanning() -> None:
    st.markdown(
        """
<div class="scan-stage">
  <div class="scan-line"></div>
  <div class="scan-copy">
    <h3>Analyzing retinal image</h3>
    <p>Running FLAP inference...</p>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def render_result(probability: float, filename: str) -> None:
    profile = risk_profile(probability)
    percent = round(probability * 100)
    circumference = 251.3
    offset = circumference - probability * circumference
    color = profile["color"]
    safe_name = html.escape(filename)

    st.markdown(
        f"""
<div class="report-card">
  <div class="report-head">
    <div>
      <h3>Analysis Report</h3>
      <div class="report-meta">ID: {safe_name}</div>
      <div class="report-meta">Model: FLAP EfficientNet-B4</div>
    </div>
    <div class="risk-badge" style="background:{color};">{profile["badge"]}</div>
  </div>
  <div class="report-body">
    <div class="metric-row">
      <div class="gauge">
        <svg viewBox="0 0 100 100">
          <circle cx="50" cy="50" r="40" fill="none" stroke="#f3f4f6" stroke-width="12" stroke-linecap="round"></circle>
          <circle class="gauge-progress" cx="50" cy="50" r="40" fill="none" stroke="{color}" stroke-width="12" stroke-linecap="round"
            stroke-dasharray="{circumference}" style="--gauge-offset:{offset};" transform="rotate(-90 50 50)"></circle>
        </svg>
        <div class="gauge-text">
          <div>
            <strong>{percent}%</strong>
            <span>Predicted<br>probability</span>
          </div>
        </div>
      </div>
      <div class="risk-copy">
        <div class="risk-label">Risk Assessment Level</div>
        <div class="risk-level" style="color:{color};">{profile["level"]}</div>
        <div class="risk-label" style="margin-top:0.8rem;">Suggested Action</div>
        <div class="action-box" style="border-color:{color};">{profile["action"]}</div>
      </div>
    </div>
    <div class="divider"></div>
    <div class="interpretation">
      <h4>Interpretation</h4>
      <p>{profile["interpretation"]}</p>
    </div>
    <div class="validation-strip">
      <div><span>Specificity</span>~90.8%</div>
      <div><span>NPV</span>~94.9%</div>
    </div>
  </div>
  <div class="disclaimer"><strong>Note:</strong> This output is an AI prescreening probability only and must not be used as a diagnosis. Laboratory Lipoprotein(a) assay is required for confirmation.</div>
</div>
""",
        unsafe_allow_html=True,
    )


def reset_if_new_file(uploaded_file) -> None:
    new_key = f"{uploaded_file.name}:{uploaded_file.size}" if uploaded_file else None
    if st.session_state.get("file_key") != new_key:
        st.session_state.file_key = new_key
        st.session_state.probability = None
        st.session_state.filename = uploaded_file.name if uploaded_file else None


def main() -> None:
    st.set_page_config(page_title="Lp(a)-EyeScreen AI", layout="wide", initial_sidebar_state="collapsed")
    render_css()
    render_header()
    st.write("")

    if "probability" not in st.session_state:
        st.session_state.probability = None
    if "filename" not in st.session_state:
        st.session_state.filename = None
    if "uploader_version" not in st.session_state:
        st.session_state.uploader_version = 0

    left, right = st.columns([0.48, 0.52], gap="large", vertical_alignment="top")

    with left:
        upload_key = f"fundus_upload_{st.session_state.uploader_version}"
        uploaded = st.session_state.get(upload_key)
        reset_if_new_file(uploaded)
        preview_slot = st.empty()
        with preview_slot.container():
            payload = render_upload_shell(uploaded)
        st.markdown('<div class="control-gap"></div>', unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Fundus image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key=upload_key,
        )
        if uploaded is not None and payload is None:
            payload = uploaded.getvalue()
        button_left, button_right = st.columns([0.68, 0.32], gap="small")
        with button_left:
            analyze = st.button("Start AI Analysis", type="primary", disabled=uploaded is None)
        with button_right:
            reset = st.button("Reset", disabled=uploaded is None and st.session_state.probability is None)
        if reset:
            st.session_state.probability = None
            st.session_state.filename = None
            st.session_state.file_key = None
            st.session_state.uploader_version += 1
            st.rerun()
        render_privacy_note()

    with right:
        render_step_title(2, "Review AI Output")
        result_slot = st.empty()

    if analyze and payload:
        with preview_slot.container():
            render_upload_shell(uploaded, scanning=True)
        start = time.perf_counter()
        probability = predict_image_probability(
            cached_model(),
            payload,
            device=DEVICE,
            image_size=CONFIG.image_size,
        )
        elapsed = time.perf_counter() - start
        if elapsed < 1.2:
            time.sleep(1.2 - elapsed)
        st.session_state.probability = max(0.0, min(1.0, probability))
        st.session_state.filename = uploaded.name
        st.rerun()

    with result_slot.container():
        st.markdown('<div class="result-wrap">', unsafe_allow_html=True)
        if st.session_state.probability is None:
            render_empty_result()
        else:
            render_result(st.session_state.probability, st.session_state.filename or "fundus_image")
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
