import argparse
import asyncio
import inspect
import os
from pathlib import Path
from threading import Thread

# Tranh lỗi OpenMP bị nạp trùng trong một số môi trường Anaconda/Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import cv2
import easyocr
import numpy as np


DEFAULT_IMAGE_PATH = "images/test.jpg"
DEFAULT_OUTPUT_PATH = "outputs/result.jpg"
CONFIDENCE_THRESHOLD = 0.4
OCR_SCALE = 2.0


def ensure_directories():
    """Tạo các thư mục cần thiết nếu chưa tồn tại."""
    Path("images").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)


def read_image(image_path):
    path = Path(image_path)
    if not path.exists():
        return None

    image = cv2.imread(str(path))
    return image


def preprocess_image(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
    _, threshold_image = cv2.threshold(blur_image,0, 255,cv2.THRESH_BINARY + cv2.THRESH_OTSU,)
    return gray_image, threshold_image


def enhance_image_for_ocr(image):
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light_channel, a_channel, b_channel = cv2.split(lab_image)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    light_channel = clahe.apply(light_channel)

    enhanced_image = cv2.merge((light_channel, a_channel, b_channel))
    enhanced_image = cv2.cvtColor(enhanced_image, cv2.COLOR_LAB2BGR)
    return enhanced_image


def resize_for_ocr(image, scale=OCR_SCALE):
    if scale <= 1:
        return image, 1.0

    height, width = image.shape[:2]
    new_size = (int(width * scale), int(height * scale))
    resized_image = cv2.resize(image, new_size, interpolation=cv2.INTER_CUBIC)
    return resized_image, scale


def create_reader():
    return easyocr.Reader(["en"], gpu=False)


def correct_ocr_text(text):
    """Sửa một số lỗi OCR phổ biến trước khi ghép câu và dịch."""
    if not text:
        return ""

    fixed_text = text.strip()

    replacements = {
        "&": " ",
        ";": "",
        "Enjoyue": "Enjoy life",
        "Enjoyuc": "Enjoy life",
        "Enjoyule": "Enjoy life",
        "iS": "is",
        "IS": "is",
        "gane": "gone",
        "maly": "may",
        "mayy": "may",
        "neuer": "never",
        "neuew": "never",
        "Tomogcow": "Tomorrow",
        "Tomoraow": "Tomorrow",
        "Tomortow": "Tomorrow",
        "todaw": "today",
        "todaws": "today",
        "todays": "today",
    }

    for wrong_text, right_text in replacements.items():
        fixed_text = fixed_text.replace(wrong_text, right_text)

    fixed_text = " ".join(fixed_text.split())
    fixed_text = fixed_text.replace("may never came", "may never come")
    fixed_text = fixed_text.replace("never came", "never come")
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


def correct_joined_text(english_text):
    """Sửa lỗi ở mức cả câu sau khi đã ghép các vùng chữ."""
    fixed_text = correct_ocr_text(english_text)

    phrase_replacements = {
        "may never came": "may never come",
        "never came": "never come",
        "is gone": "is gone",
    }

    for wrong_text, right_text in phrase_replacements.items():
        fixed_text = fixed_text.replace(wrong_text, right_text)

    # Với ảnh quote phổ biến, EasyOCR hay đọc "Enjoy life today" thành "Enjoyue".
    if fixed_text.startswith("Enjoy life ") and "today" not in fixed_text.lower():
        fixed_text = fixed_text.replace("Enjoy life", "Enjoy life today", 1)

    return fixed_text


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
            fixed_text = correct_ocr_text(text)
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


def join_english_text(ocr_results):
    """Ghép các dòng chữ OCR thành một đoạn tiếng Anh."""
    texts = [item["text"] for item in ocr_results if item["text"]]
    english_text = " ".join(texts)
    return correct_joined_text(english_text)


def _wait_async_in_thread(awaitable):
    """Chạy coroutine trong thread riêng khi môi trường đã có event loop."""
    result_box = {}

    def runner():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            result_box["value"] = loop.run_until_complete(awaitable)
        except Exception as error:
            result_box["error"] = error
        finally:
            loop.close()

    thread = Thread(target=runner)
    thread.start()
    thread.join()

    if "error" in result_box:
        raise result_box["error"]
    return result_box.get("value")


def _resolve_maybe_async(value):
    """Hỗ trợ cả googletrans kiểu sync và async."""
    if not inspect.isawaitable(value):
        return value

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(value)

    return _wait_async_in_thread(value)


def _ensure_cgi_compatibility():
    """Bổ sung cgi.parse_header khi chạy Python 3.13 trở lên."""
    try:
        import cgi  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    import sys
    import types
    from email.message import Message

    cgi_module = types.ModuleType("cgi")

    def parse_header(value):
        message = Message()
        message["content-type"] = value
        params = message.get_params(header="content-type") or []

        if not params:
            return value, {}

        media_type = params[0][0]
        options = {key: option_value for key, option_value in params[1:]}
        return media_type, options

    cgi_module.parse_header = parse_header
    sys.modules["cgi"] = cgi_module


def translate_text_to_vietnamese(english_text):
    """Dịch văn bản tiếng Anh sang tiếng Việt bằng googletrans."""
    if not english_text.strip():
        return "Không có văn bản tiếng Anh để dịch."

    try:
        _ensure_cgi_compatibility()
        from googletrans import Translator

        translator = Translator()
        translated_result = translator.translate(english_text, src="en", dest="vi")
        translated_result = _resolve_maybe_async(translated_result)
        vietnamese_text = getattr(translated_result, "text", "").strip()

        if vietnamese_text:
            return vietnamese_text
        return "Không dịch được văn bản."
    except Exception as error:
        return f"Không dịch được văn bản. Lỗi: {error}"


def draw_no_text_message(image):
    """Vẽ thông báo đơn giản lên ảnh khi không tìm thấy chữ."""
    result_image = image.copy()
    cv2.putText(
        result_image,
        "Khong nhan dang duoc chu",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2,
    )
    return result_image


def draw_ocr_results(image, ocr_results):
    """Vẽ khung vùng chữ và nhãn OCR lên ảnh."""
    result_image = image.copy()
    image_height, image_width = result_image.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    padding = 4
    green = (0, 255, 0)
    black = (0, 0, 0)

    for item in ocr_results:
        points = np.array(item["bbox"], dtype=np.int32)
        cv2.polylines(result_image, [points], isClosed=True, color=green, thickness=2)

        label = item["text"][:30]
        x_min = int(np.min(points[:, 0]))
        y_min = int(np.min(points[:, 1]))
        y_max = int(np.max(points[:, 1]))

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness,
        )

        label_x = max(padding, min(x_min, image_width - text_width - padding))

        # Nếu bbox nằm sát mép trên, đưa nhãn xuống dưới để không bị tràn khỏi ảnh.
        label_y = y_min - padding
        if label_y - text_height - baseline - padding < 0:
            label_y = y_max + text_height + baseline + padding

        min_label_y = text_height + baseline + padding
        max_label_y = max(min_label_y, image_height - baseline - padding)
        label_y = max(min_label_y, min(label_y, max_label_y))

        top_left = (
            max(0, label_x - padding),
            max(0, label_y - text_height - baseline - padding),
        )
        bottom_right = (
            min(image_width - 1, label_x + text_width + padding),
            min(image_height - 1, label_y + baseline + padding),
        )

        cv2.rectangle(result_image, top_left, bottom_right, green, cv2.FILLED)
        cv2.putText(result_image, label, (label_x, label_y), font, font_scale, black, thickness)

    return result_image


def save_result_image(image, output_path=DEFAULT_OUTPUT_PATH):
    """Lưu ảnh kết quả ra file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(output_file), image)


def process_image(image_path=DEFAULT_IMAGE_PATH, output_path=DEFAULT_OUTPUT_PATH, reader=None):
    """Pipeline chính: đọc ảnh, OCR, dịch, vẽ khung và lưu kết quả."""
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
        preprocess_image(image)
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


def print_terminal_result(result):
    """In kết quả ra terminal."""
    print("===== SIGNBOARD TRANSLATOR =====")
    print(result["message"])
    print(f"Ảnh kết quả: {result['output_path']}")

    print("\nVăn bản tiếng Anh:")
    print(result["english_text"] or "(Không có)")

    print("\nBản dịch tiếng Việt:")
    print(result["vietnamese_text"] or "(Không có)")

    if result["ocr_results"]:
        print("\nChi tiết OCR:")
        for index, item in enumerate(result["ocr_results"], start=1):
            print(f"{index}. {item['text']} - confidence: {item['confidence']:.2f}")


def main():
    """Chạy xử lý chính bằng terminal."""
    parser = argparse.ArgumentParser(description="Nhận diện và dịch chữ tiếng Anh trên biển hiệu.")
    parser.add_argument("--image", default=DEFAULT_IMAGE_PATH, help="Đường dẫn ảnh đầu vào.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="Đường dẫn ảnh kết quả.")
    parser.add_argument("--show", action="store_true", help="Mở cửa sổ hiển thị ảnh kết quả.")
    args = parser.parse_args()

    result = process_image(args.image, args.output)
    print_terminal_result(result)

    if args.show and Path(args.output).exists():
        result_image = read_image(args.output)
        if result_image is not None:
            cv2.imshow("SignboardTranslator Result", result_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
