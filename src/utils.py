"""
Helper utilities: PDF -> images, OCR box visualization, image preprocessing.
All pip-only (no system packages) so it deploys cleanly on Streamlit Cloud.
"""
from __future__ import annotations

import io
from typing import List

from PIL import Image, ImageDraw, ImageFont, ImageOps


# ───────────────────────────────────────────────────────────── PDF support ──
def pdf_to_images(file_bytes: bytes, dpi: int = 200, max_pages: int = 10) -> List[Image.Image]:
    """Render each page of a PDF into a PIL image."""
    import pymupdf  # PyMuPDF

    images: List[Image.Image] = []
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)
    for i, page in enumerate(doc):
        if i >= max_pages:
            break
        pix = page.get_pixmap(matrix=mat)
        images.append(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))
    doc.close()
    return images


def load_images(uploaded_file) -> List[Image.Image]:
    """Return a list of PIL images from an uploaded image OR pdf file."""
    name = (getattr(uploaded_file, "name", "") or "").lower()
    data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    if name.endswith(".pdf"):
        return pdf_to_images(data)
    return [Image.open(io.BytesIO(data)).convert("RGB")]


# ─────────────────────────────────────────────────────── box visualization ──
def draw_boxes(image: Image.Image, lines) -> Image.Image:
    """Draw OCR bounding boxes + confidence-tinted outlines on a copy of image."""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    for idx, (text, conf, box) in enumerate(lines, 1):
        if not box:
            continue
        pts = [(float(p[0]), float(p[1])) for p in box]
        # green (high conf) -> red (low conf)
        g = int(200 * conf)
        r = int(200 * (1 - conf))
        color = (r + 40, g + 40, 60)
        draw.polygon(pts, outline=color, width=2)
        x, y = pts[0]
        draw.rectangle([x, y - 15, x + 18, y], fill=(108, 92, 231, 220))
        draw.text((x + 2, y - 15), str(idx), fill="white", font=font)
    return img


def make_iq_avatar(path: str = "sample_data/_iq_avatar.png") -> str:
    """Create (once) a small circular 'IQ' logo avatar for the chat assistant."""
    import os
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    size = 128
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([4, 4, size - 4, size - 4], fill=(108, 92, 231, 255))
    d.ellipse([4, 4, size - 4, size - 4], outline=(0, 206, 201, 255), width=5)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 58)
    except OSError:
        font = ImageFont.load_default()
    bbox = d.textbbox((0, 0), "IQ", font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text(((size - tw) / 2 - bbox[0], (size - th) / 2 - bbox[1]), "IQ",
           font=font, fill="white")
    img.save(path)
    return path


# ───────────────────────────────────────────────────────────── preprocessing ──
def preprocess(image: Image.Image, grayscale: bool = False,
               autocontrast: bool = False, upscale: bool = False) -> Image.Image:
    """Optional light preprocessing to help OCR on faint/low-res scans."""
    img = image.convert("RGB")
    if upscale and max(img.size) < 1600:
        w, h = img.size
        img = img.resize((w * 2, h * 2), Image.LANCZOS)
    if grayscale:
        img = ImageOps.grayscale(img).convert("RGB")
    if autocontrast:
        img = ImageOps.autocontrast(img)
    return img
