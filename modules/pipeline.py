from modules.drawer import draw_no_text_message, draw_ocr_results, save_result_image
from modules.image_handler import DEFAULT_IMAGE_PATH, DEFAULT_OUTPUT_PATH, ensure_directories, read_image
from modules.ocr_module import detect_text
from modules.translator import translate_text_to_vietnamese


def join_english_text(ocr_results):
    """Ghép các dòng chữ OCR thành một đoạn tiếng Anh."""
    texts = [item["text"] for item in ocr_results if item["text"]]
    return " ".join(texts)


def process_image(
    image_path=DEFAULT_IMAGE_PATH,
    output_path=DEFAULT_OUTPUT_PATH,
    reader=None,
    translate=True,
):
    """Pipeline chính: đọc ảnh, OCR, vẽ khung, tùy chọn dịch và lưu kết quả."""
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
            "message": "Không nhận dạng được chữ có confidence > 0.4.",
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
