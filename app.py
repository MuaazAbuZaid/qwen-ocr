# ============================================================
#  app.py — Streamlit UI for Qwen VL OCR Project
# ============================================================
"""
Run with:
    streamlit run app.py
"""

import io

import streamlit as st
from PIL import Image

import config
from pipeline import OCRPipeline, export_as_markdown, export_as_txt

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — clean monochrome research-tool aesthetic
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    /* ── Google Font import ── */
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    /* Header bar */
    .ocr-header {
        background: #0f0f0f;
        color: #f0f0f0;
        padding: 1.4rem 2rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .ocr-header h1 {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.6rem;
        margin: 0;
        letter-spacing: -0.03em;
    }
    .ocr-header p {
        margin: 0.2rem 0 0;
        font-size: 0.85rem;
        color: #aaa;
    }

    /* Source badge */
    .badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 600;
        letter-spacing: 0.05em;
    }
    .badge-qwen      { background: #d4edda; color: #155724; }
    .badge-tesseract { background: #fff3cd; color: #856404; }
    .badge-error     { background: #f8d7da; color: #721c24; }

    /* Output textarea-like box */
    .output-box {
        background: #fafafa;
        border: 1px solid #ddd;
        border-radius: 6px;
        padding: 1rem 1.2rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.82rem;
        line-height: 1.65;
        white-space: pre-wrap;
        word-break: break-word;
        max-height: 480px;
        overflow-y: auto;
        color: #1a1a1a;
    }

    /* Metric cards */
    .metric-row { display: flex; gap: 1rem; margin: 0.8rem 0; }
    .metric-card {
        flex: 1;
        background: #f5f5f5;
        border-radius: 6px;
        padding: 0.7rem 1rem;
        text-align: center;
    }
    .metric-card .label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #888;
    }
    .metric-card .value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.1rem;
        font-weight: 600;
        color: #111;
    }

    /* ── Sidebar: full dark theme ── */
    section[data-testid="stSidebar"] {
        background: #0f0f0f !important;
    }
    section[data-testid="stSidebar"] * {
        color: #e8e8e8 !important;
    }
    /* Sidebar header text */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #ffffff !important;
        font-family: 'IBM Plex Mono', monospace;
        letter-spacing: -0.02em;
    }
    /* Input fields inside sidebar */
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] textarea {
        background: #1e1e1e !important;
        color: #e8e8e8 !important;
        border: 1px solid #333 !important;
        border-radius: 5px !important;
    }
    section[data-testid="stSidebar"] input:focus,
    section[data-testid="stSidebar"] textarea:focus {
        border-color: #555 !important;
        outline: none !important;
        box-shadow: 0 0 0 2px rgba(255,255,255,0.07) !important;
    }
    /* Select / dropdown */
    section[data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #1e1e1e !important;
        border: 1px solid #333 !important;
        color: #e8e8e8 !important;
    }
    /* Number input */
    section[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
        background: #1e1e1e !important;
        color: #e8e8e8 !important;
    }
    /* Toggle / checkbox */
    section[data-testid="stSidebar"] [data-testid="stToggle"] span {
        background: #333 !important;
    }
    /* Divider line */
    section[data-testid="stSidebar"] hr {
        border-color: #2a2a2a !important;
    }
    /* Caption / small text */
    section[data-testid="stSidebar"] small,
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #888 !important;
    }
    /* Label text above inputs */
    section[data-testid="stSidebar"] label {
        color: #ccc !important;
        font-size: 0.82rem;
    }
    /* Sidebar top collapse button area */
    section[data-testid="stSidebar"] > div:first-child {
        background: #0f0f0f !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="ocr-header">
        <div style="font-size:2.2rem">{config.APP_ICON}</div>
        <div>
            <h1>{config.APP_TITLE}</h1>
            <p>{config.APP_DESCRIPTION}</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar — settings
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Settings")

    st.subheader("Model")
    model_name = st.text_input("Ollama model", value=config.OLLAMA_MODEL)
    ollama_url = st.text_input("Ollama base URL", value=config.OLLAMA_BASE_URL)

    st.subheader("Extraction")
    extra_instructions = st.text_area(
        "Extra instructions (optional)",
        placeholder="e.g. 'This is an Arabic document' or 'Focus on the table only'",
        height=90,
    )

    st.subheader("Fallback")
    use_fallback = st.toggle(
        "Enable Tesseract fallback",
        value=config.ENABLE_TESSERACT_FALLBACK,
    )
    fallback_threshold = st.number_input(
        "Fallback threshold (chars)",
        min_value=0,
        max_value=500,
        value=config.TESSERACT_FALLBACK_THRESHOLD,
        help="If Qwen returns fewer characters than this, Tesseract is tried.",
    )

    st.subheader("Export")
    export_format = st.selectbox("Export format", config.EXPORT_FORMATS)
    export_filename = st.text_input("Filename (no extension)", value=config.DEFAULT_EXPORT_FILENAME)

    st.markdown("---")
    st.caption("**Model requirements**\n`ollama pull qwen2.5vl:7b`")

# ---------------------------------------------------------------------------
# Override config at runtime from sidebar values
# ---------------------------------------------------------------------------

config.OLLAMA_MODEL = model_name
config.OLLAMA_BASE_URL = ollama_url
config.ENABLE_TESSERACT_FALLBACK = use_fallback
config.TESSERACT_FALLBACK_THRESHOLD = fallback_threshold

# ---------------------------------------------------------------------------
# Main layout — two columns
# ---------------------------------------------------------------------------

col_left, col_right = st.columns([1, 1], gap="large")

# ── Left column: upload & preview ────────────────────────────────────────────
with col_left:
    st.subheader("📁 Upload Image")

    uploaded_file = st.file_uploader(
        label="Choose an image",
        type=config.SUPPORTED_EXTENSIONS,
        label_visibility="collapsed",
    )

    pil_image: Image.Image | None = None

    if uploaded_file is not None:
        try:
            pil_image = Image.open(io.BytesIO(uploaded_file.read()))
        except Exception as exc:
            st.error(f"Could not open image: {exc}")
            pil_image = None

        if pil_image:
            st.image(pil_image, caption=uploaded_file.name, width='stretch')
            w, h = pil_image.size
            file_kb = uploaded_file.size / 1024
            st.markdown(
                f"""
                <div class="metric-row">
                    <div class="metric-card">
                        <div class="label">Width</div>
                        <div class="value">{w}px</div>
                    </div>
                    <div class="metric-card">
                        <div class="label">Height</div>
                        <div class="value">{h}px</div>
                    </div>
                    <div class="metric-card">
                        <div class="label">File size</div>
                        <div class="value">{file_kb:.1f} KB</div>
                    </div>
                    <div class="metric-card">
                        <div class="label">Mode</div>
                        <div class="value">{pil_image.mode}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("Upload a JPG, PNG, WEBP, BMP, or TIFF image to get started.")

# ── Right column: results ────────────────────────────────────────────────────
with col_right:
    st.subheader("📝 Extracted Text")

    run_button = st.button(
        "🔍 Extract Text",
        disabled=pil_image is None,
        width='stretch',
        type="primary",
    )

    # Session state — persist last result across reruns
    if "last_result" not in st.session_state:
        st.session_state.last_result = None

    if run_button and pil_image is not None:
        pipeline = OCRPipeline()

        with st.spinner("Running OCR — this may take a moment …"):
            result = pipeline.run(pil_image, extra_instructions=extra_instructions)

        st.session_state.last_result = result

    result = st.session_state.last_result

    if result is not None:
        # ── Warnings ────────────────────────────────────────────────────
        for w in result.warnings:
            st.warning(w)

        # ── Error state ─────────────────────────────────────────────────
        if result.error:
            st.error(f"**Pipeline error:** {result.error}")

        else:
            # ── Source badge + stats ────────────────────────────────────
            badge_class = f"badge-{result.source}"
            st.markdown(
                f"""
                <div style="display:flex; align-items:center; gap:1rem; margin-bottom:0.6rem;">
                    <span class="badge {badge_class}">Source: {result.source.upper()}</span>
                    <span style="font-size:0.82rem; color:#666;">
                        ⏱ {result.processing_time_s:.2f}s &nbsp;·&nbsp;
                        📐 {result.image_size[0]}×{result.image_size[1]} px &nbsp;·&nbsp;
                        🔤 {len(result.cleaned_text)} chars
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # ── Tabs: cleaned vs raw ────────────────────────────────────
            tab_clean, tab_raw = st.tabs(["✅ Cleaned output", "⚙️ Raw model output"])

            with tab_clean:
                st.markdown(
                    f'<div class="output-box">{result.cleaned_text or "<em>(empty)</em>"}</div>',
                    unsafe_allow_html=True,
                )

                # Editable version for quick corrections
                edited_text = st.text_area(
                    "✏️ Edit before exporting",
                    value=result.cleaned_text,
                    height=200,
                    label_visibility="visible",
                    key="edit_area",
                )

                # ── Export ──────────────────────────────────────────────
                if export_format == "txt":
                    dl_data = export_as_txt(edited_text)
                    mime = "text/plain"
                    dl_filename = f"{export_filename}.txt"
                else:
                    dl_data = export_as_markdown(edited_text, title=export_filename)
                    mime = "text/markdown"
                    dl_filename = f"{export_filename}.md"

                st.download_button(
                    label=f"⬇️ Download as .{export_format}",
                    data=dl_data,
                    file_name=dl_filename,
                    mime=mime,
                    width='stretch',
                )

            with tab_raw:
                st.markdown(
                    f'<div class="output-box">{result.raw_text or "<em>(empty)</em>"}</div>',
                    unsafe_allow_html=True,
                )

    elif not run_button:
        st.markdown(
            """
            <div style="text-align:center; padding:3rem 1rem; color:#aaa;">
                <div style="font-size:3rem">🖼️</div>
                <p style="margin-top:0.5rem">Upload an image and press <strong>Extract Text</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.caption(
    "**Stack:** Streamlit · Qwen2.5-VL · Ollama · Pillow · pytesseract (optional)  "
    "| **Learning project** — generative AI / OCR"
)