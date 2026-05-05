import os

# Tránh lỗi OpenMP bị nạp trùng trong một số môi trường Anaconda/Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import easyocr

from modules.image_handler import CONFIDENCE_THRESHOLD


OCR_SCALE = 2.0


def enhance_image_for_ocr(image):
    """Tăng tương phản để OCR đọc chữ nhỏ/mờ tốt hơn."""
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light_channel, a_channel, b_channel = cv2.split(lab_image)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    light_channel = clahe.apply(light_channel)

    enhanced_image = cv2.merge((light_channel, a_channel, b_channel))
    enhanced_image = cv2.cvtColor(enhanced_image, cv2.COLOR_LAB2BGR)
    return enhanced_image


def resize_for_ocr(image, scale=OCR_SCALE):
    """Phóng to ảnh trước khi OCR, đồng thời trả về tỉ lệ để quy đổi bbox."""
    if scale <= 1:
        return image, 1.0

    height, width = image.shape[:2]
    new_size = (int(width * scale), int(height * scale))
    resized_image = cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)
    return resized_image, scale


def create_reader():
    """Tạo bộ nhận dạng EasyOCR cho tiếng Anh."""
    return easyocr.Reader(["en"], gpu=False)


def normalize_ocr_text(text):
    """Chuẩn hóa nhẹ văn bản OCR nhưng không đoán/sửa từ theo ảnh cụ thể."""
    if not text:
        return ""

    fixed_text = text.strip()
    fixed_text = fixed_text.replace("&", " ")
    fixed_text = fixed_text.replace(";", "")
    fixed_text = " ".join(fixed_text.split())
    return fixed_text


def is_valid_ocr_text(text):
    """Loại bỏ các vùng nhận dạng giống nhiễu hơn là chữ thật."""
    text_without_space = text.replace(" ", "")

    if not any(character.isalpha() for character in text_without_space):
        return False

    short_words = {"is", "to", "go", "on", "in", "of", "we", "us", "it", "be", "my", "me"}
    if len(text_without_space) <= 2 and text.lower() not in short_words:
        return False

    return True


def detect_text(image, reader=None, confidence_threshold=CONFIDENCE_THRESHOLD):
    """Nhận dạng chữ trong ảnh và lọc kết quả theo confidence."""
    if image is None:
        return []

    if reader is None:
        reader = create_reader()

    ocr_image = enhance_image_for_ocr(image)
    ocr_image, scale = resize_for_ocr(ocr_image)
    raw_results = reader.readtext(
        ocr_image,
        decoder="beamsearch",
        beamWidth=5,
        detail=1,
        paragraph=False,
        text_threshold=0.4,
        low_text=0.3,
        link_threshold=0.3,
        width_ths=0.8,
        contrast_ths=0.05,
        adjust_contrast=0.7,
    )
    ocr_results = []

    for bbox, text, confidence in raw_results:
        if confidence > confidence_threshold:
            fixed_text = normalize_ocr_text(text)
            if not fixed_text or not is_valid_ocr_text(fixed_text):
                continue

            points = [
                [int(point[0] / scale), int(point[1] / scale)]
                for point in bbox
            ]
            ocr_results.append(
                {
                    "bbox": points,
                    "text": fixed_text,
                    "confidence": float(confidence),
                }
            )

    # Sắp xếp từ trên xuống dưới, trái sang phải để ghép câu dễ đọc hơn.
    ocr_results.sort(
        key=lambda item: (
            min(point[1] for point in item["bbox"]),
            min(point[0] for point in item["bbox"]),
        )
    )
    return ocr_results
