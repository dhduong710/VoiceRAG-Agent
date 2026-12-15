"""Browser check for microphone failures. Skipped when Playwright is not installed.

Install with ``pip install playwright`` and ``python -m playwright install chromium``,
or set VOICERAG_CHROMIUM to an existing Chromium binary.
"""
import math
import os
import struct
import wave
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


def launch_browser(playwright, *, capture_file=None):
    executable = os.environ.get("VOICERAG_CHROMIUM")
    # Use full Chromium in new headless mode, not the separate headless shell.
    # Native permission handling and media capture differ between the two builds.
    options = {"executable_path": executable} if executable else {"channel": "chromium"}
    args = ["--use-fake-device-for-media-stream"]
    if capture_file is not None:
        # Only the positive capture test auto-accepts the permission prompt.
        args += ["--use-fake-ui-for-media-stream", f"--use-file-for-fake-audio-capture={capture_file}"]
    return playwright.chromium.launch(**options, args=args)


@pytest.fixture(scope="module")
def playwright_session():
    # The sync API owns an event loop. Share it across both browser fixtures.
    with sync_api.sync_playwright() as playwright:
        yield playwright


@pytest.fixture(scope="module")
def browser(playwright_session):
    instance = launch_browser(playwright_session)
    try:
        yield instance
    finally:
        instance.close()


@pytest.fixture(scope="module")
def capture_browser(tmp_path_factory, playwright_session):
    # Real Chromium getUserMedia + AudioWorklet, with a repeatable native fake
    # microphone. A tone followed by silence triggers the mock server's VAD.
    path = tmp_path_factory.mktemp("fake_microphone") / "capture.wav"
    rate = 48000
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        pcm = (int(5000 * math.sin(2 * math.pi * 440 * i / rate))
               if rate // 2 <= i < rate * 2 else 0 for i in range(rate * 4))
        wav.writeframes(b"".join(struct.pack("<h", x) for x in pcm))
    instance = launch_browser(playwright_session, capture_file=path)
    try:
        yield instance
    finally:
        instance.close()


def record_and_read_status(browser, origin, *, script=None, permissions=None, deny_native=False):
    context = browser.new_context(permissions=permissions or [])
    if script:
        context.add_init_script(script)
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda msg: print(msg.text) if msg.type == "warning" and "VoiceRAG microphone" in msg.text else None)
    page.goto(origin)
    if deny_native:
        # Explicitly deny native Chromium permission. Do not rely on how a
        # particular headless version handles an unanswered permission prompt.
        cdp = context.new_cdp_session(page)
        target = cdp.send("Target.getTargetInfo")["targetInfo"]
        cdp.send("Browser.setPermission", {
            "permission": {"name": "microphone"}, "setting": "denied",
            "origin": origin, "browserContextId": target["browserContextId"],
        })
        assert page.evaluate("async () => (await navigator.permissions.query({name: 'microphone'})).state") == "denied"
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
    # Native permission denial; getUserMedia is not replaced by JavaScript.
    assert record_and_read_status(browser, origin, deny_native=True) == "Bạn cần cấp quyền dùng micro."


def test_unsupported_microphone(browser, origin):
    assert record_and_read_status(browser, origin, script=reject_with("NotSupportedError")) == \
        "Trình duyệt không hỗ trợ cấu hình micro này. Hãy thử Chrome hoặc Edge mới."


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


def test_voice_mode_round_trip(capture_browser, origin):
    """One click listens hands-free: the fake microphone is cut, sent and answered without more clicks."""
    context = capture_browser.new_context(permissions=["microphone"])
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda msg: print(msg.text) if msg.type == "warning" and "VoiceRAG microphone" in msg.text else None)
    page.goto(origin)
    card = page.locator("#voice-card")
    sync_api.expect(page.locator("#record")).to_be_enabled(timeout=10_000)
    sync_api.expect(card).to_have_attribute("data-open", "false")
    page.locator("#record").click()
    sync_api.expect(card).to_have_attribute("data-open", "true")
    # A short native fake utterance may already have reached processing.
    # The transcript/answer assertions below still require actual audio delivery.
    try:
        page.wait_for_function("['recording','processing','speaking'].includes(document.querySelector('#voice-card').dataset.phase) && document.querySelector('#status').textContent !== 'Đang mở micro…'", timeout=10_000)
        # No second click: the VAD ends the utterance and the transcript appears by itself.
        sync_api.expect(page.locator("#caption-user")).not_to_be_empty(timeout=20_000)
        sync_api.expect(page.locator("#caption-answer")).not_to_be_empty(timeout=15_000)
    except Exception as exc:
        raise AssertionError(f"Native fake microphone round trip failed: {page.locator('#status').text_content()}") from exc
    page.locator("#voice-done").click()
    sync_api.expect(card).to_have_attribute("data-open", "false")
    sync_api.expect(page.locator(".message[data-role='user']").first).to_be_visible()
    context.close()
    assert errors == []


def test_home_composer_moves_between_home_and_chat(browser, origin):
    """One composer keeps the original controls, handlers and history across navigation."""
    context = browser.new_context(viewport={"width": 1440, "height": 900}, color_scheme="dark")
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        page.goto(origin)
        # Shared module-scoped server may already contain a conversation.
        sync_api.expect(page.locator("#new-chat")).to_be_enabled(timeout=10_000)
        page.locator("#new-chat").click()
        sync_api.expect(page.locator("#home-composer #chat-form")).to_be_visible()
        sync_api.expect(page.locator(".empty h3")).to_have_text("Chào bạn!")
        assert page.locator("#question").count() == 1
        assert page.locator("#chat-form").bounding_box()["y"] < page.locator(".suggestions").bounding_box()["y"]
        page.locator("#theme-toggle").click()
        sync_api.expect(page.locator("html")).to_have_attribute("data-theme", "light")
        page.locator("#question").fill("Theo tài liệu, overfitting là gì?")
        page.locator("#send").click()
        sync_api.expect(page.locator("#stage > #chat-form")).to_be_visible()
        sync_api.expect(page.locator(".citation summary").first).to_be_visible(timeout=10_000)
        page.reload()
        sync_api.expect(page.locator("#stage > #chat-form")).to_be_visible()
        sync_api.expect(page.locator(".citation summary").first).to_be_visible(timeout=10_000)
        page.locator("#new-chat").click()
        sync_api.expect(page.locator("#home-composer #chat-form")).to_be_visible()
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        sync_api.expect(page.locator("#record")).to_be_visible()
        assert not errors, errors
    finally:
        context.close()


@pytest.mark.parametrize("viewport,theme", [
    ({"width": 1440, "height": 900}, "dark"),
    ({"width": 390, "height": 844}, "light"),
    ({"width": 844, "height": 390}, "dark"),
])
def test_voice_transcript_scroll(browser, origin, viewport, theme):
    """Long answers remain readable without moving the orb or controls."""
    context = browser.new_context(viewport=viewport, color_scheme=theme, reduced_motion="reduce")
    page = context.new_page()
    try:
        page.goto(origin)
        # Open the existing surface without a real mic. Exercise the same caption
        # rendering helper used by transcript and answer_delta events.
        page.evaluate("""async () => {
          const card = document.querySelector('#voice-card');
          card.dataset.open = 'true'; card.inert = false;
          card.removeAttribute('aria-hidden');
          card.dataset.phase = 'speaking';
          const interrupt = document.querySelector('#interrupt');
          interrupt.hidden = false; interrupt.disabled = false;
          const {updateVoiceCaptions} = await import('/static/voice.js');
          window.setCaptions = (user, answer) => updateVoiceCaptions({
            user: document.querySelector('#caption-user'),
            answer: document.querySelector('#caption-answer')}, user, answer);
          window.longAnswer = Array.from({length: 45}, (_,i) =>
            `Dòng ${i+1}: Đây là nội dung câu trả lời dài để kiểm tra thanh cuộn.`).join('\\n');
          window.setCaptions('Câu hỏi thử nghiệm', window.longAnswer + '\\nKẾT THÚC');
        }""")
        region = page.locator('#voice-transcript')
        sync_api.expect(region).to_be_visible()
        assert page.locator('#caption-answer').text_content().endswith('KẾT THÚC')
        assert region.evaluate('(el) => el.scrollHeight > el.clientHeight && el.clientHeight > 0')
        assert region.evaluate('(el) => el.scrollTop') == 0
        for selector in ('#orb', '#status', '#interrupt', '#talk', '#voice-done'):
            box = page.locator(selector).bounding_box()
            assert box and box['y'] >= -1 and box['y'] + box['height'] <= viewport['height'] + 1
        region.focus()
        page.keyboard.press('End')
        page.wait_for_function("""() => { const el = document.querySelector('#voice-transcript');
          return el.scrollHeight - el.clientHeight - el.scrollTop < 2; }""")
        region.evaluate('(el) => { el.scrollTop = 80; }')
        previous = region.evaluate('(el) => el.scrollTop')
        page.evaluate("window.setCaptions(undefined, window.longAnswer + '\\nTHÊM NỘI DUNG')")
        assert abs(region.evaluate('(el) => el.scrollTop') - previous) < 2
        page.evaluate("window.setCaptions('Câu hỏi mới', '')")
        assert region.evaluate('(el) => el.scrollTop') == 0
        assert page.locator('#caption-answer').text_content() == ''
        page.evaluate("window.setCaptions(undefined, 'Câu trả lời ngắn.')")
        assert region.evaluate('(el) => el.scrollHeight <= el.clientHeight + 1')
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        # Closing the actual voice UI still works.
        page.locator('#voice-done').click()
        sync_api.expect(page.locator('#voice-card')).to_have_attribute('data-open', 'false')
    finally:
        context.close()
