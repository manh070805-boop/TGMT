import asyncio
import inspect
from threading import Thread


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
