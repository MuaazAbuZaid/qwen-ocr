# ============================================================
#  pipeline.py — Core OCR logic for Qwen VL OCR Project
# ============================================================
"""
Responsibilities
----------------
1. Validate & pre-process uploaded images (Pillow)
2. Encode image → base64 for the Ollama multimodal API
3. Call Qwen2.5-VL via Ollama /api/chat (vision)
4. Optionally fall back to pytesseract for weak results
5. Clean & format the raw extracted text
6. Provide export helpers

Typical usage
-------------
    from pipeline import OCRPipeline
    pipeline = OCRPipeline()
    result = pipeline.run(pil_image, extra_instructions="")
    print(result.text)
"""

from __future__ import annotations

import base64
import io
import logging
import re
import textwrap
import time
from dataclasses import dataclass, field
from typing import Optional

import requests
from PIL import Image, ImageOps

import config

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("ocr_pipeline")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class OCRResult:
    """Holds all artefacts produced by a single pipeline run."""
    raw_text: str                          # Text exactly as returned by the model
    cleaned_text: str                      # Post-processed text
    source: str                            # "qwen" | "tesseract" | "error"
    image_size: tuple[int, int] = (0, 0)   # (width, height) of the processed image
    processing_time_s: float = 0.0        # Wall-clock seconds for inference
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.cleaned_text.strip())


# ---------------------------------------------------------------------------
# Image utilities
# ---------------------------------------------------------------------------

def validate_image(pil_image: Image.Image) -> list[str]:
    """
    Return a list of warning strings for anything unusual about the image.
    Does NOT raise — callers decide whether to abort.
    """
    warnings: list[str] = []
    w, h = pil_image.size

    if w < 50 or h < 50:
        warnings.append(f"Image is very small ({w}×{h} px). OCR quality may be poor.")

    if max(w, h) > config.IMAGE_MAX_DIMENSION:
        warnings.append(
            f"Image ({w}×{h} px) exceeds the resize threshold "
            f"({config.IMAGE_MAX_DIMENSION} px) and will be downscaled."
        )

    if pil_image.mode not in ("RGB", "L", "RGBA"):
        warnings.append(f"Unusual colour mode '{pil_image.mode}' — will be converted to RGB.")

    return warnings


def preprocess_image(pil_image: Image.Image) -> Image.Image:
    """
    Normalise orientation (EXIF), convert to RGB, and resize if needed.
    Returns a new PIL Image ready for encoding.
    """
    # Fix EXIF rotation
    img = ImageOps.exif_transpose(pil_image)

    # Ensure RGB (handles RGBA, L, P, CMYK, …)
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Downscale if the longest side exceeds the limit
    max_dim = config.IMAGE_MAX_DIMENSION
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        new_size = (int(w * scale), int(h * scale))
        img = img.resize(new_size, Image.LANCZOS)
        logger.info("Image resized from %dx%d to %dx%d", w, h, *new_size)

    return img


def image_to_base64(pil_image: Image.Image) -> str:
    """Encode a PIL Image to a base64 JPEG string."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=config.IMAGE_ENCODE_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def clean_text(raw: str) -> str:
    """
    Apply post-processing rules defined in config to the raw model output.
    
    Steps
    -----
    1. Strip leading/trailing whitespace per line (if enabled)
    2. Collapse excessive blank lines (if enabled)
    3. Strip overall leading/trailing whitespace
    """
    lines = raw.splitlines()

    if config.CLEAN_STRIP_LINES:
        lines = [line.strip() for line in lines]

    if config.CLEAN_COLLAPSE_BLANK_LINES:
        # Replace 3+ consecutive blank lines with exactly 2 blank lines
        text = "\n".join(lines)
        text = re.sub(r"\n{3,}", "\n\n", text)
        lines = text.splitlines()

    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Qwen VL via Ollama
# ---------------------------------------------------------------------------

def _build_ollama_payload(b64_image: str, extra_instructions: str) -> dict:
    """Construct the JSON body for the Ollama /api/chat endpoint."""
    user_prompt = config.OCR_USER_PROMPT_TEMPLATE.format(
        extra_instructions=extra_instructions.strip()
    )
    return {
        "model": config.OLLAMA_MODEL,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": config.OCR_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
                "images": [b64_image],   # Ollama multimodal format
            },
        ],
    }


def call_qwen_ocr(b64_image: str, extra_instructions: str = "") -> tuple[str, float]:
    """
    Send an image to Qwen2.5-VL via Ollama and return (raw_text, elapsed_seconds).
    Raises requests.RequestException on network / server errors.
    """
    url = f"{config.OLLAMA_BASE_URL}/api/chat"
    payload = _build_ollama_payload(b64_image, extra_instructions)

    logger.info("Sending request to Ollama (%s) …", config.OLLAMA_MODEL)
    t0 = time.perf_counter()
    response = requests.post(url, json=payload, timeout=config.OLLAMA_TIMEOUT)
    elapsed = time.perf_counter() - t0

    response.raise_for_status()
    data = response.json()

    # Ollama /api/chat response structure:  data["message"]["content"]
    raw_text: str = data.get("message", {}).get("content", "")
    logger.info("Qwen inference completed in %.2fs (%d chars)", elapsed, len(raw_text))
    return raw_text, elapsed


# ---------------------------------------------------------------------------
# pytesseract fallback
# ---------------------------------------------------------------------------

def call_tesseract(pil_image: Image.Image) -> str:
    """
    Run pytesseract on the image and return extracted text.
    Returns an empty string if pytesseract is not installed.
    """
    try:
        import pytesseract  # optional dependency

        if config.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

        text = pytesseract.image_to_string(pil_image, lang=config.TESSERACT_LANG)
        logger.info("Tesseract extracted %d chars", len(text))
        return text
    except ImportError:
        logger.warning("pytesseract not installed; skipping fallback.")
        return ""
    except Exception as exc:
        logger.error("Tesseract error: %s", exc)
        return ""


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class OCRPipeline:
    """
    End-to-end OCR pipeline.

    Example
    -------
    >>> from PIL import Image
    >>> from pipeline import OCRPipeline
    >>> img = Image.open("scan.png")
    >>> pipeline = OCRPipeline()
    >>> result = pipeline.run(img)
    >>> print(result.cleaned_text)
    """

    def run(
        self,
        pil_image: Image.Image,
        extra_instructions: str = "",
    ) -> OCRResult:
        """
        Execute the full OCR pipeline on a PIL Image.

        Parameters
        ----------
        pil_image:            Raw PIL Image from the uploader.
        extra_instructions:   Optional free-text hint appended to the user prompt.

        Returns
        -------
        OCRResult dataclass with all output fields populated.
        """
        warnings: list[str] = []

        # ── 1. Validate ──────────────────────────────────────────────────────
        warnings.extend(validate_image(pil_image))

        # ── 2. Pre-process ───────────────────────────────────────────────────
        processed = preprocess_image(pil_image)
        img_size = processed.size

        # ── 3. Encode ────────────────────────────────────────────────────────
        b64 = image_to_base64(processed)

        # ── 4. Qwen inference ────────────────────────────────────────────────
        raw_text = ""
        elapsed = 0.0
        source = "qwen"

        try:
            raw_text, elapsed = call_qwen_ocr(b64, extra_instructions)
        except requests.exceptions.ConnectionError:
            msg = (
                "Cannot reach Ollama at "
                f"{config.OLLAMA_BASE_URL}. "
                "Is Ollama running? (`ollama serve`)"
            )
            logger.error(msg)
            return OCRResult(
                raw_text="", cleaned_text="", source="error",
                image_size=img_size, error=msg, warnings=warnings
            )
        except requests.exceptions.Timeout:
            msg = f"Ollama request timed out after {config.OLLAMA_TIMEOUT}s."
            logger.error(msg)
            return OCRResult(
                raw_text="", cleaned_text="", source="error",
                image_size=img_size, error=msg, warnings=warnings
            )
        except Exception as exc:
            msg = f"Unexpected error calling Qwen: {exc}"
            logger.error(msg)
            return OCRResult(
                raw_text="", cleaned_text="", source="error",
                image_size=img_size, error=msg, warnings=warnings
            )

        # ── 5. Tesseract fallback ────────────────────────────────────────────
        if (
            config.ENABLE_TESSERACT_FALLBACK
            and len(raw_text.strip()) < config.TESSERACT_FALLBACK_THRESHOLD
        ):
            logger.info(
                "Qwen output too short (%d chars) — trying Tesseract fallback.",
                len(raw_text.strip()),
            )
            warnings.append(
                "Qwen returned minimal text. Tesseract fallback was used."
            )
            tess_text = call_tesseract(processed)
            if len(tess_text.strip()) > len(raw_text.strip()):
                raw_text = tess_text
                source = "tesseract"

        # ── 6. Clean ─────────────────────────────────────────────────────────
        cleaned = clean_text(raw_text)

        return OCRResult(
            raw_text=raw_text,
            cleaned_text=cleaned,
            source=source,
            image_size=img_size,
            processing_time_s=elapsed,
            warnings=warnings,
        )


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def export_as_txt(text: str) -> bytes:
    """Encode text as UTF-8 bytes for .txt download."""
    return text.encode("utf-8")


def export_as_markdown(text: str, title: str = "Extracted Text") -> bytes:
    """Wrap text in a minimal Markdown document."""
    md = textwrap.dedent(f"""\
        # {title}

        {text}
    """)
    return md.encode("utf-8")
