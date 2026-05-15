from pathlib import Path

import cv2

from modules.drawer import draw_no_text_message, draw_ocr_results, save_result_image
from modules.ocr_module import detect_text
from modules.translator import translate_text_to_vietnamese

DEFAULT_IMAGE_PATH = "images/test.jpg"
DEFAULT_OUTPUT_PATH = "outputs/result.jpg"


def ensure_directories():
    Path("images").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)


def read_image(image_path):
    path = Path(image_path)
    if not path.exists():
        return None

    return cv2.imread(str(path))


def join_english_text(ocr_results):
    texts = [item["text"] for item in ocr_results if item["text"]]
    return " ".join(texts)


def process_image(
    image_path=DEFAULT_IMAGE_PATH,
    output_path=DEFAULT_OUTPUT_PATH,
    reader=None,
    translate=True,
):
    ensure_directories()

    image = read_image(image_path)
    if image is None:
        return {
            "success": False,
            "message": f"Không đọc được ảnh: {image_path}",
            "english_text": "",
            "vietnamese_text": "",
            "ocr_results": [],
            "output_path": output_path,
        }

    try:
        ocr_results = detect_text(image, reader=reader)
    except Exception as error:
        return {
            "success": False,
            "message": f"Lỗi khi nhận dạng chữ: {error}",
            "english_text": "",
            "vietnamese_text": "",
            "ocr_results": [],
            "output_path": output_path,
        }

    if not ocr_results:
        result_image = draw_no_text_message(image)
        save_result_image(result_image, output_path)
        return {
            "success": False,
            "message": "Không nhận dạng được chữ.",
            "english_text": "",
            "vietnamese_text": "Không có văn bản để dịch.",
            "ocr_results": [],
            "output_path": output_path,
        }

    english_text = join_english_text(ocr_results)
    vietnamese_text = ""
    if translate:
        vietnamese_text = translate_text_to_vietnamese(english_text)

    result_image = draw_ocr_results(image, ocr_results)
    save_result_image(result_image, output_path)

    return {
        "success": True,
        "message": "Hoàn thành.",
        "english_text": english_text,
        "vietnamese_text": vietnamese_text,
        "ocr_results": ocr_results,
        "output_path": output_path,
    }
