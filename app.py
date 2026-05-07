from pathlib import Path
import hashlib

import streamlit as st

from modules.image_handler import DEFAULT_OUTPUT_PATH
from modules.ocr_module import create_reader
from modules.pipeline import process_image
from modules.translator import translate_text_to_vietnamese


st.set_page_config(
    page_title="Signboard Translator AI",
    layout="wide",
    page_icon="🪧",
    initial_sidebar_state="expanded",
)


STYLE_PATH = Path(__file__).with_name("styles.css")


def load_css():
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


load_css()


SESSION_KEYS = (
    "file_id",
    "ocr_result",
    "edited_english_text",
    "vietnamese_text",
    "last_translated_text",
)


@st.cache_resource
def load_reader():
    """Tải EasyOCR một lần để Streamlit chạy nhanh hơn."""
    return create_reader()


def reset_processing_state():
    for key in SESSION_KEYS:
        st.session_state.pop(key, None)


def get_uploaded_file_id(uploaded_file):
    uploaded_bytes = uploaded_file.getvalue()
    return hashlib.md5(uploaded_bytes).hexdigest(), uploaded_bytes


def get_output_image_bytes(output_path):
    path = Path(output_path)
    if not path.exists():
        return None
    return path.read_bytes()


def get_average_confidence(ocr_results):
    if not ocr_results:
        return 0
    total_confidence = sum(item.get("confidence", 0) for item in ocr_results)
    return round((total_confidence / len(ocr_results)) * 100)


def render_header():
    st.markdown(
        """
        <div class="app-header">
            <div>
                <div class="app-eyebrow">OCR & Translation Workspace</div>
                <h1 class="app-title">Signboard Translator AI</h1>
                <div class="app-subtitle">
                    Nhận diện chữ tiếng Anh trên biển hiệu, cho phép rà soát lại nội dung OCR và dịch sang tiếng Việt trong một không gian làm việc gọn, rõ trạng thái.
                </div>
            </div>
            <div class="header-badge">English → Vietnamese</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(result, english_text, vietnamese_text):
    detected_count = len(result.get("ocr_results", []))
    average_confidence = get_average_confidence(result.get("ocr_results", []))
    translation_status = "Đã dịch" if vietnamese_text.strip() else "Chưa dịch"
    word_count = len(english_text.split())

    st.markdown(
        f"""
        <div class="metric-row">
            <div class="metric-card">
                <div class="metric-label">Vùng chữ</div>
                <div class="metric-value">{detected_count}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Độ tin cậy TB</div>
                <div class="metric-value">{average_confidence}%</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Từ OCR / Dịch</div>
                <div class="metric-value">{word_count} / {translation_status}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_status(result):
    if result["success"]:
        detected_count = len(result.get("ocr_results", []))
        st.markdown(
            f'<div class="status-line status-success">OCR hoàn tất. Đã phát hiện {detected_count} vùng chữ có thể dùng để dịch.</div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f'<div class="status-line status-warning">{result["message"]}</div>',
        unsafe_allow_html=True,
    )


def render_ocr_detail_table(ocr_results):
    if not ocr_results:
        st.info("Chưa có chi tiết OCR để hiển thị.")
        return

    st.dataframe(
        [
            {
                "STT": index,
                "Văn bản": item.get("text", ""),
                "Confidence": f"{item.get('confidence', 0):.2f}",
            }
            for index, item in enumerate(ocr_results, start=1)
        ],
        hide_index=True,
        use_container_width=True,
    )


with st.sidebar:
    st.title("Signboard Translator")
    st.markdown(
        '<div class="sidebar-caption">Tải ảnh biển hiệu, bấm phân tích ảnh, kiểm tra nội dung nhận diện rồi dịch sang tiếng Việt.</div>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Ảnh biển hiệu",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Hỗ trợ JPG, JPEG, PNG và BMP.",
    )

    if uploaded_file is not None:
        st.markdown(
            f"""
            <div class="sidebar-status">
                <strong>Tệp hiện tại</strong><br>
                {uploaded_file.name}<br>
                {uploaded_file.size / 1024:.1f} KB<br>
                Sẵn sàng phân tích.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="sidebar-status">
                <strong>Trạng thái</strong><br>
                Đang chờ ảnh đầu vào.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    analyze_clicked = st.button(
        "Phân tích ảnh",
        disabled=uploaded_file is None,
        use_container_width=True,
        type="primary",
    )


render_header()

if uploaded_file is None:
    st.markdown(
        """
        <div class="empty-state">
            <div>
                <div class="empty-icon">+</div>
                <div class="empty-title">Chưa có ảnh để xử lý</div>
                <p class="empty-copy">Tải ảnh biển hiệu từ thanh bên trái để bắt đầu nhận diện chữ và chuẩn bị bản dịch.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


Path("images").mkdir(exist_ok=True)
input_path = Path("images/uploaded_image.jpg")
file_id, uploaded_bytes = get_uploaded_file_id(uploaded_file)

if st.session_state.get("file_id") and st.session_state.get("file_id") != file_id:
    reset_processing_state()

if analyze_clicked:
    input_path.write_bytes(uploaded_bytes)

    with st.spinner("Đang nhận diện chữ bằng AI..."):
        result = process_image(
            image_path=str(input_path),
            output_path=DEFAULT_OUTPUT_PATH,
            reader=load_reader(),
            translate=False,
        )

    st.session_state["file_id"] = file_id
    st.session_state["ocr_result"] = result
    st.session_state["edited_english_text"] = result["english_text"]
    st.session_state["vietnamese_text"] = ""
    st.session_state["last_translated_text"] = ""


if st.session_state.get("file_id") != file_id or "ocr_result" not in st.session_state:
    preview_column, guide_column = st.columns([1, 1], gap="large")

    with preview_column:
        with st.container(border=True):
            st.markdown(
                '<div class="section-heading"><h2 class="section-title">Ảnh đã chọn</h2><span class="section-note">Chưa phân tích</span></div>',
                unsafe_allow_html=True,
            )
            st.image(uploaded_bytes, use_container_width=True)

    with guide_column:
        st.markdown(
            """
            <div class="empty-state">
                <div>
                    <div class="empty-icon">+</div>
                    <div class="empty-title">Sẵn sàng phân tích ảnh</div>
                    <p class="empty-copy">Bấm nút <strong>Phân tích ảnh</strong> ở thanh bên trái để chạy OCR. Sau khi có kết quả, bạn có thể chỉnh văn bản nhận diện rồi dịch sang tiếng Việt.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.stop()


result = st.session_state["ocr_result"]
edited_english_text = st.session_state.get("edited_english_text", "")
vietnamese_text = st.session_state.get("vietnamese_text", "")

if vietnamese_text and st.session_state.get("last_translated_text") != edited_english_text:
    st.session_state["vietnamese_text"] = ""
    st.session_state["last_translated_text"] = ""
    vietnamese_text = ""

render_metrics(result, edited_english_text, vietnamese_text)

image_column, work_column = st.columns([1, 1], gap="large")

with image_column:
    with st.container(border=True):
        st.markdown(
            '<div class="section-heading"><h2 class="section-title">Ảnh xử lý</h2><span class="section-note">Gốc và vùng OCR</span></div>',
            unsafe_allow_html=True,
        )

        result_image_bytes = get_output_image_bytes(result.get("output_path", DEFAULT_OUTPUT_PATH))
        original_tab, result_tab, detail_tab = st.tabs(["Ảnh gốc", "Ảnh OCR", "Chi tiết"])

        with original_tab:
            st.image(uploaded_bytes, use_container_width=True)

        with result_tab:
            if result_image_bytes:
                st.image(result_image_bytes, use_container_width=True)
            else:
                st.warning("Chưa tạo được ảnh kết quả OCR.")

        with detail_tab:
            render_ocr_detail_table(result.get("ocr_results", []))

with work_column:
    with st.container(border=True):
        st.markdown(
            '<div class="section-heading"><h2 class="section-title">Văn bản & bản dịch</h2><span class="section-note">Có thể sửa text OCR trước khi dịch</span></div>',
            unsafe_allow_html=True,
        )

        render_result_status(result)

        st.markdown('<div class="section-title">Văn bản tiếng Anh</div>', unsafe_allow_html=True)
        edited_english_text = st.text_area(
            "English text",
            height=190,
            key="edited_english_text",
            label_visibility="collapsed",
            placeholder="Văn bản OCR sẽ xuất hiện ở đây...",
        )

        translate_disabled = not edited_english_text.strip()
        if st.button("Dịch sang tiếng Việt", disabled=translate_disabled):
            with st.spinner("Đang dịch..."):
                st.session_state["vietnamese_text"] = translate_text_to_vietnamese(
                    edited_english_text
                )
                st.session_state["last_translated_text"] = edited_english_text
                vietnamese_text = st.session_state["vietnamese_text"]

        if translate_disabled:
            st.markdown(
                '<div class="status-line status-danger">Chưa có văn bản tiếng Anh hợp lệ để dịch.</div>',
                unsafe_allow_html=True,
            )
        elif not st.session_state.get("vietnamese_text"):
            st.markdown(
                '<div class="status-line status-warning">Bản dịch sẽ được tạo từ nội dung tiếng Anh hiện tại.</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-title">Bản dịch tiếng Việt</div>', unsafe_allow_html=True)
        st.text_area(
            "Vietnamese translation",
            value=st.session_state.get("vietnamese_text", ""),
            height=190,
            label_visibility="collapsed",
            placeholder="Bản dịch sẽ xuất hiện ở đây...",
        )
