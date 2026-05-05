from pathlib import Path
import hashlib

import streamlit as st

from modules.image_handler import DEFAULT_OUTPUT_PATH
from modules.ocr_module import create_reader
from modules.pipeline import process_image
from modules.translator import translate_text_to_vietnamese


st.set_page_config(page_title="SignboardTranslator", layout="wide")
st.title("SignboardTranslator")


@st.cache_resource
def load_reader():
    """Tải EasyOCR một lần để Streamlit chạy nhanh hơn."""
    return create_reader()


uploaded_file = st.file_uploader(
    "Chọn ảnh biển hiệu",
    type=["jpg", "jpeg", "png", "bmp"],
)

if uploaded_file is not None:
    Path("images").mkdir(exist_ok=True)
    input_path = Path("images/uploaded_image.jpg")
    uploaded_bytes = uploaded_file.getvalue()
    file_id = hashlib.md5(uploaded_bytes).hexdigest()

    if st.session_state.get("file_id") != file_id:
        input_path.write_bytes(uploaded_bytes)

        with st.spinner("Đang nhận diện chữ..."):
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

    result = st.session_state["ocr_result"]

    left_column, right_column = st.columns(2)

    with left_column:
        st.subheader("Ảnh gốc")
        st.image(uploaded_bytes, use_container_width=True)

    with right_column:
        st.subheader("Ảnh kết quả")
        if Path(result["output_path"]).exists():
            st.image(result["output_path"], use_container_width=True)
        else:
            st.error("Chưa tạo được ảnh kết quả.")

    if result["success"]:
        st.success(result["message"])
    else:
        st.warning(result["message"])

    st.subheader("Văn bản tiếng Anh")
    edited_english_text = st.text_area(
        "English",
        height=140,
        key="edited_english_text",
        label_visibility="collapsed",
    )

    if st.button("Dịch văn bản", disabled=not edited_english_text.strip()):
        with st.spinner("Đang dịch sang tiếng Việt..."):
            st.session_state["vietnamese_text"] = translate_text_to_vietnamese(
                edited_english_text
            )

    st.subheader("Bản dịch tiếng Việt")
    st.text_area(
        "Vietnamese",
        value=st.session_state.get("vietnamese_text", ""),
        height=140,
        label_visibility="collapsed",
    )
else:
    st.info("Hãy upload một ảnh để bắt đầu.")
