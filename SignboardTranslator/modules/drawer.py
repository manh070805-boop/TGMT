import cv2
import numpy as np

from pathlib import Path


def draw_no_text_message(image):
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


def save_result_image(image, output_path):
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(output_file), image)
