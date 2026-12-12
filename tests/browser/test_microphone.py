"""Browser check for microphone failures. Skipped when Playwright is not installed.

Install with ``pip install playwright`` and ``python -m playwright install chromium``,
or set VOICERAG_CHROMIUM to an existing Chromium binary.
"""
import os
import socket
import threading
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")
uvicorn = pytest.importorskip("uvicorn")

from voicerag.api.main import Settings, create_app


def serve(app):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}", server, thread


@pytest.fixture(scope="module")
def origin(tmp_path_factory):
    folder = tmp_path_factory.mktemp("browser")
    url, server, thread = serve(create_app(Settings("mock", folder / "chat.sqlite3", folder / "log.jsonl", 2)))
    yield url
    server.should_exit = True
    thread.join(5)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        executable = os.environ.get("VOICERAG_CHROMIUM")
        try:
            # A fake capture device exists, so a refusal is a permission refusal.
            instance = playwright.chromium.launch(executable_path=executable or None,
                                                  args=["--use-fake-device-for-media-stream"])
        except Exception as exc:  # noqa: BLE001 - missing browser binary
            pytest.skip(f"Chromium is not available: {exc}")
        yield instance
        instance.close()


def record_and_read_status(browser, origin, *, script=None, permissions=None):
    context = browser.new_context(permissions=permissions or [])
    if script:
        context.add_init_script(script)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(origin)
    sync_api.expect(page.locator("#record")).to_be_enabled(timeout=10_000)
    page.locator("#record").click()
    status = page.locator("#status")
    sync_api.expect(page.locator("#voice-card")).to_have_attribute("data-phase", "error", timeout=10_000)
    # The app returns to a usable state after the failure.
    sync_api.expect(page.locator("#record")).to_be_enabled()
    sync_api.expect(page.locator("#question")).to_be_enabled()
    text = status.text_content()
    context.close()
    assert errors == []
    return text


def reject_with(name):
    return ("navigator.mediaDevices.getUserMedia = () => "
            f"Promise.reject(new DOMException('blocked', '{name}'));")


def test_denied_microphone_permission(browser, origin):
    assert record_and_read_status(browser, origin, script=reject_with("NotAllowedError")) == \
        "Bạn cần cấp quyền dùng micro."


def test_denied_permission_without_override(browser, origin):
    # Headless Chromium refuses the permission prompt when the context has not granted it.
    assert record_and_read_status(browser, origin) == "Bạn cần cấp quyền dùng micro."


def test_missing_microphone(browser, origin):
    assert record_and_read_status(browser, origin, script=reject_with("NotFoundError")) == \
        "Không tìm thấy micro. Hãy cắm micro rồi thử lại."


def test_speech_model_loading_status(browser, tmp_path):
    from tests.integration.test_e2e_scenarios import FakeASRService, make_app

    gate = threading.Event()
    app, _ = make_app(tmp_path, FakeASRService("Xin chào", gate=gate))
    url, server, thread = serve(app)
    try:
        page = browser.new_page()
        page.goto(url)
        status = page.locator("#status")
        sync_api.expect(status).to_have_text("Đang nạp mô hình nhận dạng giọng nói…", timeout=10_000)
        sync_api.expect(page.locator("#question")).to_be_enabled()  # text chat stays usable
        gate.set()
        sync_api.expect(status).to_have_text("Micro đang tắt", timeout=10_000)
        page.close()
    finally:
        server.should_exit = True
        thread.join(5)


def test_voice_mode_round_trip(browser, origin):
    """One click listens hands-free: the fake microphone is cut, sent and answered without more clicks."""
    context = browser.new_context(permissions=["microphone"])
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(origin)
    card = page.locator("#voice-card")
    sync_api.expect(page.locator("#record")).to_be_enabled(timeout=10_000)
    sync_api.expect(card).to_have_attribute("data-open", "false")
    page.locator("#record").click()
    sync_api.expect(card).to_have_attribute("data-open", "true")
    sync_api.expect(card).to_have_attribute("data-phase", "recording", timeout=10_000)
    # No second click: the VAD ends the utterance and the transcript appears by itself.
    sync_api.expect(page.locator("#caption-user")).not_to_be_empty(timeout=20_000)
    sync_api.expect(page.locator("#caption-answer")).not_to_be_empty(timeout=15_000)
    page.locator("#voice-done").click()
    sync_api.expect(card).to_have_attribute("data-open", "false")
    sync_api.expect(page.locator(".message[data-role='user']").first).to_be_visible()
    context.close()
    assert errors == []
