"""
Multi-engine OCR layer.

We benchmarked several free OCR engines (see ~/ocr-research) and expose them
behind one interface so the app can switch between — or compare — them:

    - PaddleOCR  : best accuracy/speed trade-off on invoices (default)
    - RapidOCR   : lightweight ONNX, very fast, no heavy deps
    - EasyOCR    : popular, multi-language, torch-based

Every engine returns a list of (text, confidence, box) tuples. Boxes that sit
on the same visual row are merged so that a label ("Subtotal:") and its value
("Rs 84000.00") end up on one line for downstream parsing.
"""
from __future__ import annotations

import os
import time
import logging
import warnings
from functools import lru_cache
from typing import List, Tuple, Dict, Callable

import numpy as np

warnings.filterwarnings("ignore")
logging.getLogger("ppocr").setLevel(logging.ERROR)
os.environ.setdefault("FLAGS_call_stack_level", "0")

Line = Tuple[str, float, list]  # (text, confidence, 4-point box)

# Engines that are actually importable in this environment (filled lazily).
AVAILABLE_ENGINES: List[str] = []


# ----------------------------------------------------------- engine loaders ---
@lru_cache(maxsize=1)
def _paddle():
    from paddleocr import PaddleOCR
    try:
        return PaddleOCR(use_textline_orientation=True, lang="en")
    except TypeError:
        return PaddleOCR(use_angle_cls=True, lang="en", show_log=False)


@lru_cache(maxsize=1)
def _rapid():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


@lru_cache(maxsize=1)
def _easy():
    import easyocr
    return easyocr.Reader(["en"], gpu=False, verbose=False)


@lru_cache(maxsize=1)
def _got():
    """GOT-OCR2 (transformer) — strong on handwriting / messy text."""
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText
    name = "stepfun-ai/GOT-OCR-2.0-hf"
    proc = AutoProcessor.from_pretrained(name)
    model = AutoModelForImageTextToText.from_pretrained(
        name, low_cpu_mem_usage=True, dtype=torch.float32).eval()
    return proc, model


# ---------------------------------------------------------- per-engine run ----
def _run_paddle(image) -> List[Line]:
    ocr = _paddle()
    lines: List[Line] = []
    try:
        for res in ocr.predict(image):
            data = res if isinstance(res, dict) else getattr(res, "json", {}).get("res", res)
            texts = data.get("rec_texts", [])
            scores = data.get("rec_scores", [])
            polys = data.get("rec_polys", data.get("dt_polys", []))
            for i, txt in enumerate(texts):
                conf = float(scores[i]) if i < len(scores) else 0.0
                box = polys[i].tolist() if i < len(polys) and hasattr(polys[i], "tolist") else []
                lines.append((txt, conf, box))
        if lines:
            return lines
    except Exception:
        pass
    result = ocr.ocr(image)
    if result and result[0]:
        for item in result[0]:
            box, (txt, conf) = item[0], item[1]
            lines.append((txt, float(conf), box))
    return lines


def _run_rapid(image) -> List[Line]:
    res, _ = _rapid()(image)
    lines: List[Line] = []
    if res:
        for box, txt, conf in res:
            lines.append((txt, float(conf), [list(map(float, p)) for p in box]))
    return lines


def _run_easy(image) -> List[Line]:
    res = _easy().readtext(image)
    lines: List[Line] = []
    for box, txt, conf in res:
        lines.append((txt, float(conf), [list(map(float, p)) for p in box]))
    return lines


def _run_got(image) -> List[Line]:
    """Handwriting mode: RapidOCR finds line boxes, GOT-OCR2 reads each crop."""
    import cv2
    import torch
    from PIL import Image as PILImage

    proc, model = _got()
    rgb = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    res, _ = _rapid()(rgb)
    lines: List[Line] = []
    if not res:
        return lines

    for box, _rtext, _c in res:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x1, y1, x2, y2 = int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))
        pad = 6
        crop = rgb[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        if crop.size == 0:
            continue
        h, w = crop.shape[:2]
        if h < 48:  # upscale tiny crops — helps the model a lot
            scale = 48 / h
            crop = cv2.resize(crop, (int(w * scale), 48), interpolation=cv2.INTER_CUBIC)
        tmp = "/tmp/_gotline.png"
        PILImage.fromarray(crop).save(tmp)
        inputs = proc(tmp, return_tensors="pt")
        with torch.no_grad():
            gen = model.generate(**inputs, do_sample=False, tokenizer=proc.tokenizer,
                                 stop_strings="<|im_end|>", max_new_tokens=128)
        text = proc.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if text:
            lines.append((text, 0.9, [[float(x1), float(y1)], [float(x2), float(y1)],
                                     [float(x2), float(y2)], [float(x1), float(y2)]]))
    return lines


_ENGINES: Dict[str, Callable] = {
    "PaddleOCR": _run_paddle,
    "RapidOCR": _run_rapid,
    "EasyOCR": _run_easy,
    "GOT-OCR (handwriting)": _run_got,
}


def list_engines() -> List[str]:
    """Return engines whose libraries are importable right now."""
    import importlib.util

    def has(*mods):
        return all(importlib.util.find_spec(m) is not None for m in mods)

    engines = []
    if has("paddleocr"):
        engines.append("PaddleOCR")
    if has("rapidocr_onnxruntime"):
        engines.append("RapidOCR")
    if has("easyocr"):
        engines.append("EasyOCR")
    # GOT needs RapidOCR (for line detection) + transformers + torch
    if has("rapidocr_onnxruntime", "transformers", "torch"):
        engines.append("GOT-OCR (handwriting)")
    return engines


# -------------------------------------------------------------- row merging ---
def _y_center(box):
    return sum(p[1] for p in box) / len(box) if box else 0.0


def _x_left(box):
    return min(p[0] for p in box) if box else 0.0


def _box_height(box):
    ys = [p[1] for p in box]
    return (max(ys) - min(ys)) if box else 0.0


def _merge_rows(raw: List[Line]) -> List[Line]:
    """Group detections on the same visual row into single lines."""
    if not raw:
        return []
    boxed = [l for l in raw if l[2]]
    if not boxed:
        return raw

    heights = sorted(_box_height(b) for _, _, b in boxed)
    med_h = heights[len(heights) // 2] or 15.0
    tol = med_h * 0.6

    boxed.sort(key=lambda l: _y_center(l[2]))
    rows: List[List[Line]] = []
    for line in boxed:
        yc = _y_center(line[2])
        if rows and abs(yc - _y_center(rows[-1][-1][2])) <= tol:
            rows[-1].append(line)
        else:
            rows.append([line])

    merged: List[Line] = []
    for row in rows:
        row.sort(key=lambda l: _x_left(l[2]))
        text = " ".join(t for t, _, _ in row).strip()
        conf = sum(c for _, c, _ in row) / len(row)
        xs = [p[0] for _, _, b in row for p in b]
        ys = [p[1] for _, _, b in row for p in b]
        box = [[min(xs), min(ys)], [max(xs), min(ys)],
               [max(xs), max(ys)], [min(xs), max(ys)]]
        merged.append((text, conf, box))
    return merged


# -------------------------------------------------------------- public API ----
def _to_rgb_array(image):
    """Normalize PIL image / path / numpy array to an RGB numpy array."""
    if isinstance(image, str):
        from PIL import Image as _PILImage
        image = _PILImage.open(image)
    if hasattr(image, "convert"):
        image = np.array(image.convert("RGB"))
    return image


def extract_text_lines(image, engine: str = "PaddleOCR") -> List[Line]:
    """Run the chosen OCR engine and return ordered, row-merged lines."""
    image = _to_rgb_array(image)
    runner = _ENGINES.get(engine, _run_paddle)
    return _merge_rows(runner(image))


def extract_full_text(image, engine: str = "PaddleOCR") -> str:
    return "\n".join(t for t, _, _ in extract_text_lines(image, engine))


def run_with_stats(image, engine: str = "PaddleOCR") -> Dict:
    """Run one engine and return text, lines and timing — used by compare mode."""
    image = _to_rgb_array(image)
    t0 = time.time()
    lines = _merge_rows(_ENGINES.get(engine, _run_paddle)(image))
    dt = time.time() - t0
    confs = [c for _, c, _ in lines if c]
    return {
        "engine": engine,
        "lines": lines,
        "text": "\n".join(t for t, _, _ in lines),
        "seconds": round(dt, 2),
        "num_lines": len(lines),
        "avg_conf": round(sum(confs) / len(confs), 3) if confs else 0.0,
    }
