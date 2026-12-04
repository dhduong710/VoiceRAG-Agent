import { playback } from "./playback.js";

export function readAloud(request) {
  let current;
  const player = document.createElement("audio");
  player.controls = true;
  player.hidden = true;
  player.setAttribute("aria-label", "Âm thanh câu trả lời");

  const output = playback(player, message => {
    if (current) current.status.textContent = message;
  });

  function stop() {
    if (!current) return;
    current.controller.abort();
    output.stop();
    player.remove();
    current.button.textContent = "Đọc thành tiếng";
    delete current.button.dataset.state;
    current.status.textContent = "";
    current = undefined;
  }

  async function play(controls, conversationId, messageId) {
    const same = controls.button === current?.button;
    stop();
    if (same) return;

    const reading = { ...controls, controller: new AbortController() };
    current = reading;
    const { button, footer, status, controller } = reading;
    status.textContent = "Đang tạo giọng đọc…";
    button.textContent = "Hủy đọc";
    button.dataset.state = "active";

    function fail(message) {
      stop();
      status.textContent = message;
    }

    try {
      const { chunks } = await request(conversationId, messageId, controller.signal);
      if (current !== reading) return;
      if (!chunks.length) {
        fail("Không có âm thanh để phát.");
        return;
      }
      status.textContent = "";
      button.textContent = "Dừng đọc";
      footer.append(player);
      let index = 0;
      function next() {
        if (current !== reading) return;
        if (index >= chunks.length) {
          stop();
          return;
        }
        status.textContent = "";
        output.play(chunks[index++], next, fail);
      }
      next();
    } catch (error) {
      if (current === reading) fail(error.message || "Không đọc được câu trả lời.");
    }
  }

  function controls(conversationId, messageId, disabled) {
    const footer = document.createElement("div");
    footer.className = "message-read";
    const button = document.createElement("button");
    button.className = "read-aloud-button";
    button.type = "button";
    button.textContent = "Đọc thành tiếng";
    button.disabled = disabled;
    const status = document.createElement("span");
    status.className = "read-aloud-status";
    status.setAttribute("role", "status");
    button.addEventListener("click", () => play({ button, footer, status }, conversationId, messageId));
    footer.append(button, status);
    return footer;
  }

  return { controls, stop };
}
