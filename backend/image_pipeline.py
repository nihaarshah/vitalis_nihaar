"""
Image pipeline: photo + prognosis visual_delta → Path A and Path B future images.
Uses Google Gemini 2.5 Flash Image (Nano Banana) when GEMINI_API_KEY is set;
falls back to Replicate InstantID if REPLICATE_API_TOKEN is set; otherwise placeholders.
"""
import base64
import io
import os
from pathlib import Path
from typing import Optional, Tuple

import requests

from backend.schemas import PrognosisResult

# Placeholder images for demo when no API key
DEMO_ASSETS_DIR = Path(__file__).resolve().parent.parent / "sample_assets"
PATH_A_PLACEHOLDER = DEMO_ASSETS_DIR / "path_a_placeholder.png"
PATH_B_PLACEHOLDER = DEMO_ASSETS_DIR / "path_b_placeholder.png"

# Google Gemini 2.5 Flash Image (Nano Banana) – image editing / generation
GEMINI_IMAGE_MODEL = "gemini-2.5-flash-image"

# Replicate InstantID fallback
REPLICATE_MODEL = "zsxkib/instant-id:2e4785a4d80dadf580077b2244c8d7c05d8e3faac04a04c02d8e099dd2876789"
NEGATIVE_PROMPT = (
    "(lowres, low quality, worst quality:1.2), (text:1.2), watermark, painting, drawing, "
    "illustration, glitch, deformed, mutated, cross-eyed, ugly, disfigured"
)


def _create_placeholder_image(label: str, width: int = 512, height: int = 512) -> bytes:
    """Generate a simple placeholder PNG with text (no external deps beyond PIL)."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return _minimal_png(256, 256)
    img = Image.new("RGB", (width, height), color=(240, 248, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    draw.text(((width - tw) // 2, (height - th) // 2), label, fill=(70, 70, 70), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _minimal_png(width: int = 256, height: int = 256) -> bytes:
    """Build a minimal visible PNG without PIL (light gray rectangle)."""
    import zlib
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = (
        width.to_bytes(4, "big") + height.to_bytes(4, "big") +
        b"\x08\x02\x00\x00\x00"
    )
    ihdr_crc = zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF
    ihdr = (len(ihdr_data).to_bytes(4, "big") + b"IHDR" + ihdr_data + ihdr_crc.to_bytes(4, "big"))
    raw = b""
    for _ in range(height):
        raw += b"\x00" + bytes([0xE8, 0xF0, 0xFF] * width)
    idat_compressed = zlib.compress(raw, 9)
    idat_crc = zlib.crc32(b"IDAT" + idat_compressed) & 0xFFFFFFFF
    idat = (len(idat_compressed).to_bytes(4, "big") + b"IDAT" + idat_compressed + idat_crc.to_bytes(4, "big"))
    iend_crc = zlib.crc32(b"IEND") & 0xFFFFFFFF
    iend = b"\x00\x00\x00\x00IEND" + iend_crc.to_bytes(4, "big")
    return signature + ihdr + idat + iend


def _mime_for_image(data: bytes) -> str:
    """Return image/jpeg or image/png based on magic bytes."""
    if data[:8].startswith(b"\x89PNG"):
        return "image/png"
    return "image/jpeg"


def _run_gemini_image(image_bytes: bytes, prompt: str) -> Optional[bytes]:
    """
    Call Google Gemini 2.5 Flash Image (Nano Banana) for image editing.
    Sends the user photo + text prompt; returns generated image bytes or None.
    """
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        from google.genai import types
        client = genai.Client(api_key=api_key)
        mime = _mime_for_image(image_bytes)
        full_prompt = (
            "Edit this portrait photo to show the same person in the future. "
            "Keep the person's identity and face recognizable. "
            "Apply only the following visual changes: "
            f"{prompt}. "
            "Output a single realistic portrait photo, same aspect ratio."
        )
        model_id = os.getenv("GEMINI_IMAGE_MODEL", GEMINI_IMAGE_MODEL)
        contents = [
            types.Part.from_bytes(data=image_bytes, mime_type=mime),
            full_prompt,
        ]
        try:
            config = types.GenerateContentConfig(
                response_modalities=["IMAGE"],
                image_config=types.ImageConfig(aspect_ratio="1:1"),
            )
        except (AttributeError, TypeError):
            config = types.GenerateContentConfig(response_modalities=["IMAGE"])
        response = client.models.generate_content(
            model=model_id,
            contents=contents,
            config=config,
        )
        # Response has .parts (flat list) or .candidates[0].content.parts
        parts = getattr(response, "parts", None)
        if not parts and response.candidates:
            parts = getattr(response.candidates[0].content, "parts", [])
        if not parts:
            return None
        for part in parts:
            inline = getattr(part, "inline_data", None) or getattr(part, "inlineData", None)
            if not inline:
                continue
            data = getattr(inline, "data", None)
            if data is None:
                continue
            if isinstance(data, bytes):
                return data
            if isinstance(data, str):
                return base64.b64decode(data)
        return None
    except Exception as e:
        # Surface error for debugging (e.g. in logs or response)
        import logging
        logging.getLogger(__name__).warning("Gemini image generation failed: %s", e)
        return None


def _run_instant_id(image_bytes: bytes, prompt: str) -> Optional[bytes]:
    """Call Replicate InstantID; return PNG bytes or None on failure."""
    token = os.getenv("REPLICATE_API_TOKEN") or os.getenv("REPLICATE_API_KEY")
    if not token:
        return None
    try:
        import replicate
        image_fp = io.BytesIO(image_bytes)
        full_prompt = (
            f"high quality portrait photo, realistic, 8k, detailed face, "
            f"{prompt}"
        )
        output = replicate.run(
            REPLICATE_MODEL,
            input={
                "image": image_fp,
                "prompt": full_prompt,
                "sdxl_weights": "protovision-xl-high-fidel",
                "guidance_scale": 5,
                "negative_prompt": NEGATIVE_PROMPT,
            },
        )
        if output is None:
            return None
        if isinstance(output, list) and len(output) > 0:
            first = output[0]
        else:
            first = output
        if hasattr(first, "read"):
            return first.read()
        if hasattr(first, "url"):
            url = first.url
        elif isinstance(first, str):
            url = first
        else:
            return None
        if isinstance(url, str) and url.startswith("http"):
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.content
        return None
    except Exception:
        return None


def generate_future_images(
    image_bytes: Optional[bytes],
    prognosis: PrognosisResult,
    use_mock: Optional[bool] = None,
) -> Tuple[bytes, bytes, str, str]:
    """
    Return (path_a_image_bytes, path_b_image_bytes, source_a, source_b).
    source is "placeholder" | "gemini" | "replicate".
    """
    force_mock = use_mock is True or (use_mock is None and os.getenv("USE_MOCK_IMAGES", "").lower() in ("1", "true", "yes"))
    has_gemini = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    has_replicate = bool(os.getenv("REPLICATE_API_TOKEN") or os.getenv("REPLICATE_API_KEY"))
    use_ai = (has_gemini or has_replicate) and image_bytes and not force_mock

    source_a, source_b = "placeholder", "placeholder"

    if use_ai:
        delta = prognosis.visual_delta
        prompt_a = delta.prompt_suffix_a or "portrait, realistic, same person, aged"
        prompt_b = delta.prompt_suffix_b or "portrait, realistic, same person, healthy, active"
        img_a, img_b = None, None
        if has_gemini:
            img_a = _run_gemini_image(image_bytes, prompt_a)
            if img_a is not None:
                source_a = "gemini"
            img_b = _run_gemini_image(image_bytes, prompt_b)
            if img_b is not None:
                source_b = "gemini"
        if (img_a is None or img_b is None) and has_replicate:
            if img_a is None:
                img_a = _run_instant_id(image_bytes, prompt_a)
                if img_a is not None:
                    source_a = "replicate"
            if img_b is None:
                img_b = _run_instant_id(image_bytes, prompt_b)
                if img_b is not None:
                    source_b = "replicate"
        if img_a is None or len(img_a) == 0:
            img_a = _create_placeholder_image("Path A: You in 5 years\n(no change)")
            source_a = "placeholder"
        if img_b is None or len(img_b) == 0:
            img_b = _create_placeholder_image("Path B: You in 5 years\n(with intervention)")
            source_b = "placeholder"
        return (img_a, img_b, source_a, source_b)

    if PATH_A_PLACEHOLDER.exists() and PATH_B_PLACEHOLDER.exists():
        return PATH_A_PLACEHOLDER.read_bytes(), PATH_B_PLACEHOLDER.read_bytes(), "placeholder", "placeholder"
    return (
        _create_placeholder_image("Path A: You in 5 years\n(no change)"),
        _create_placeholder_image("Path B: You in 5 years\n(with intervention)"),
        "placeholder",
        "placeholder",
    )
