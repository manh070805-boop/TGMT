from pathlib import Path

import cv2


DEFAULT_IMAGE_PATH = "images/test.jpg"
DEFAULT_OUTPUT_PATH = "outputs/result.jpg"
CONFIDENCE_THRESHOLD = 0.4


def ensure_directories():
    """Tạo các thư mục cần thiết nếu chưa tồn tại."""
    Path("images").mkdir(exist_ok=True)
    Path("outputs").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)


def read_image(image_path):
    """Đọc ảnh bằng OpenCV. Trả về None nếu ảnh không tồn tại hoặc không đọc được."""
    path = Path(image_path)
    if not path.exists():
        return None

    image = cv2.imread(str(path))
    return image


def preprocess_image(image):
    """Tiền xử lý ảnh đơn giản: ảnh xám, làm mờ và phân ngưỡng."""
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
    _, threshold_image = cv2.threshold(
        blur_image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    return gray_image, threshold_image
