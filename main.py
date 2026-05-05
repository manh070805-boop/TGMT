import argparse
from pathlib import Path

import cv2

from modules.image_handler import DEFAULT_IMAGE_PATH, DEFAULT_OUTPUT_PATH, read_image
from modules.pipeline import process_image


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
