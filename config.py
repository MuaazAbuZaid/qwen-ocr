# ============================================================
#  config.py — Central configuration for Qwen VL OCR Project
# ============================================================

# ---------------------
#  Model Configuration
# ---------------------

# Ollama model identifier — must match what you pulled via `ollama pull`
OLLAMA_MODEL: str = "qwen2.5vl:3b"

# Ollama API base URL (default local instance)
OLLAMA_BASE_URL: str = "http://localhost:11434"

# Request timeout in seconds for Ollama inference
OLLAMA_TIMEOUT: int = 240

# --------------------------
#  OCR Prompt Configuration
# --------------------------

# System prompt sent to Qwen VL for OCR tasks
OCR_SYSTEM_PROMPT: str = (
    "You are a precise OCR engine. Your sole task is to extract every piece of "
    "text visible in the provided image exactly as it appears. "
    "Preserve original line breaks, spacing patterns, and structure. "
    "Do NOT add commentary, explanations, or markdown formatting unless the "
    "source document itself contains them. Output raw extracted text only."
)

# User prompt template; {extra_instructions} is filled at runtime
OCR_USER_PROMPT_TEMPLATE: str = (
    "Extract all text from this image verbatim. "
    "Maintain the original layout as much as possible.\n"
    "{extra_instructions}"
)

# ----------------------------
#  Image Handling / Validation
# ----------------------------

# Accepted MIME types for upload validation
SUPPORTED_IMAGE_TYPES: list[str] = ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff"]

# Accepted file extensions (shown in Streamlit uploader)
SUPPORTED_EXTENSIONS: list[str] = ["jpg", "jpeg", "png", "webp", "bmp", "tiff"]

# Maximum upload size in megabytes
MAX_IMAGE_SIZE_MB: int = 10

# Pillow resize limit — images larger than this (in px on longest side) are downscaled
# before sending to Qwen to stay within context limits
IMAGE_MAX_DIMENSION: int = 1920

# JPEG quality used when re-encoding resized images
IMAGE_ENCODE_QUALITY: int = 92

# --------------------------------
#  pytesseract Fallback (Optional)
# --------------------------------

# Enable Tesseract fallback when Qwen returns empty / very short output
ENABLE_TESSERACT_FALLBACK: bool = True

# Minimum character count from Qwen output before fallback is triggered
TESSERACT_FALLBACK_THRESHOLD: int = 20

# Tesseract language string (e.g. "eng", "ara+eng", "chi_sim")
TESSERACT_LANG: str = "eng"

# Path to tesseract binary — set to None to rely on system PATH
TESSERACT_CMD: str | None = None  # e.g. r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ----------------------
#  Output Configuration
# ----------------------

# Default exported filename (without extension)
DEFAULT_EXPORT_FILENAME: str = "extracted_text"

# Supported export formats shown in the UI
EXPORT_FORMATS: list[str] = ["txt", "md"]

# Automatically strip leading/trailing whitespace from each line in post-processing
CLEAN_STRIP_LINES: bool = True

# Collapse sequences of 3+ blank lines into a single blank line
CLEAN_COLLAPSE_BLANK_LINES: bool = True

# ---------------
#  UI / App Meta
# ---------------

APP_TITLE: str = "Qwen VL · OCR Studio"
APP_ICON: str = "🔬"
APP_DESCRIPTION: str = (
    "Extract text from images using **Qwen2.5-VL** running locally via Ollama. "
    "Optionally falls back to Tesseract for difficult images."
)
