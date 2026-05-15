import os
import re
import unicodedata

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import easyocr

CONFIDENCE_THRESHOLD = 0.25

OCR_SCALE = 3.0
OCR_SMALL_IMAGE_MIN_DIMENSION = 800
OCR_MAX_IMAGE_DIMENSION = 2200
OCR_FALLBACK_CONFIDENCE = 0.15
OCR_SHORT_WORDS = {
    "a", "i", "is", "to", "go", "on", "in", "of",
    "we", "us", "it", "be", "my", "me", "at", "by", "do",
    "or", "no",
}


def enhance_image_for_ocr(image):
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light_channel, a_channel, b_channel = cv2.split(lab_image)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    light_channel = clahe.apply(light_channel)

    enhanced_image = cv2.merge((light_channel, a_channel, b_channel))
    enhanced_image = cv2.cvtColor(enhanced_image, cv2.COLOR_LAB2BGR)
    enhanced_image = cv2.convertScaleAbs(enhanced_image, alpha=1.2, beta=0)

    return enhanced_image


def resize_for_ocr(image, scale=OCR_SCALE):
    height, width = image.shape[:2]
    max_dimension = max(width, height)

    if max_dimension < OCR_SMALL_IMAGE_MIN_DIMENSION:
        scale = min(scale, OCR_SMALL_IMAGE_MIN_DIMENSION / max_dimension)
    elif max_dimension > OCR_MAX_IMAGE_DIMENSION:
        scale = max(1.0, OCR_MAX_IMAGE_DIMENSION / max_dimension)
    else:
        scale = 1.0

    if scale == 1.0:
        return image, 1.0

    new_size = (int(width * scale), int(height * scale))
    resized_image = cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)
    return resized_image, scale


def create_reader(language_list=None):
    return easyocr.Reader(language_list or ["en"], gpu=False)


def normalize_ocr_text(text):
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = text.strip()
    text = text.replace("|", "I")
    text = text.replace("&", " ")
    text = text.replace(";", "")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    text = text.replace("–", "-").replace("—", "-")
    text = text.replace("…", "...")

    text = "".join(ch if ch.isprintable() else " " for ch in text)
    text = re.sub(r"[\s\u00A0]+", " ", text)
    text = text.strip(" .,:;!?\"'")
    text = " ".join(text.split())

    return text


def is_valid_ocr_text(text):
    cleaned = text.strip()
    if not cleaned:
        return False

    if not any(char.isalpha() for char in cleaned):
        return False

    alnum_count = sum(1 for char in cleaned if char.isalnum())
    non_alnum_count = len(cleaned) - alnum_count
    if len(cleaned) > 0 and non_alnum_count / len(cleaned) > 0.5:
        return False

    if len(cleaned) <= 2 and cleaned.lower() not in OCR_SHORT_WORDS:
        return False

    return True


def _extract_results(raw_results, scale, confidence_threshold):
    results = []
    seen_texts = set()

    for bbox, text, confidence in raw_results:
        if confidence < confidence_threshold:
            continue    

        normalized_text = normalize_ocr_text(text)
        if not normalized_text or not is_valid_ocr_text(normalized_text):
            continue

        normalized_key = normalized_text.lower()
        if normalized_key in seen_texts:
            continue

        seen_texts.add(normalized_key)
        points = [[int(point[0] / scale), int(point[1] / scale)] for point in bbox]
        results.append({
            "bbox": points,
            "text": normalized_text,
            "confidence": float(confidence),
        })

    return results


def detect_text(image, reader=None, confidence_threshold=CONFIDENCE_THRESHOLD):
    if image is None:
        return []

    if reader is None:
        reader = create_reader()

    ocr_image = enhance_image_for_ocr(image)
    ocr_image, scale = resize_for_ocr(ocr_image)

    def run_ocr(**kwargs):
        return reader.readtext(
            ocr_image,
            decoder="beamsearch",
            beamWidth=5,
            detail=1,
            paragraph=False,
            **kwargs,
        )

    raw_results = run_ocr(
        text_threshold=0.28,
        low_text=0.18,
        link_threshold=0.2,
        width_ths=0.7,
        contrast_ths=0.03,
        adjust_contrast=0.8,
    )

    ocr_results = _extract_results(raw_results, scale, confidence_threshold)
    if not ocr_results:
        raw_results = run_ocr(
            text_threshold=0.23,
            low_text=0.15,
            link_threshold=0.15,
            width_ths=0.6,
            contrast_ths=0.025,
            adjust_contrast=0.9,
        )
        ocr_results = _extract_results(raw_results, scale, max(confidence_threshold * 0.75, OCR_FALLBACK_CONFIDENCE))

    ocr_results.sort(
        key=lambda item: (
            min(point[1] for point in item["bbox"]),
            min(point[0] for point in item["bbox"]),
        )
    )
    return ocr_results
