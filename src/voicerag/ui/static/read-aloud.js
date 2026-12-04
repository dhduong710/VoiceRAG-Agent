import { playback } from "./playback.js";

export function readAloud(request) {
  let current;
  const player = document.createElement("audio");
  player.hidden = true;

  function setLabel(button, label, active = false) {
    button.setAttribute("aria-label", label);
    button.title = label;
    if (active) button.dataset.state = "active";
    else delete button.dataset.state;
  }

  function needsGesture() {
    if (!current) return;
    current.needsGesture = true;
    setLabel(current.button, "Bấm để phát");
    current.status.textContent = "Bấm nút phát để bắt đầu đọc.";
  }

  const output = playback(player, needsGesture, { showPlayer: false });

  function stop(error = "") {
    if (!current) return;
    current.controller.abort();
    output.stop();
    player.remove();
    setLabel(current.button, "Đọc thành tiếng");
    current.status.textContent = error;
    if (error) current.button.title = error;
    current = undefined;
  }

  async function play(controls, conversationId, messageId) {
    if (current?.button === controls.button) {
      if (current.needsGesture) {
        const reading = current;
        reading.needsGesture = false;
        reading.status.textContent = "";
        setLabel(reading.button, "Dừng đọc", true);
        player.play().catch(() => {
          if (current === reading) needsGesture();
        });
      } else {
        stop();
      }
      return;
    }
    stop();

    const reading = { ...controls, controller: new AbortController() };
    current = reading;
    const { button, footer, status, controller } = reading;
    status.textContent = "Đang tạo giọng đọc.";
    setLabel(button, "Hủy đọc", true);

    try {
      const { chunks } = await request(conversationId, messageId, controller.signal);
      if (current !== reading) return;
      if (!chunks.length) {
        stop("Không có âm thanh để phát.");
        return;
      }
      status.textContent = "";
      setLabel(button, "Dừng đọc", true);
      footer.append(player);
      let index = 0;
      function next() {
        if (current !== reading) return;
        if (index >= chunks.length) {
          stop();
          return;
        }
        output.play(chunks[index++], next, stop);
      }
      next();
    } catch (error) {
      if (current === reading) stop(error.message || "Không đọc được câu trả lời.");
    }
  }

  function controls(conversationId, messageId, disabled) {
    const footer = document.createElement("div");
    footer.className = "message-read";
    const button = document.createElement("button");
    button.className = "read-aloud-button";
    button.type = "button";
    setLabel(button, "Đọc thành tiếng");
    button.disabled = disabled;
    const status = document.createElement("span");
    status.className = "sr-only";
    status.setAttribute("role", "status");
    button.addEventListener("click", () => play({ button, footer, status }, conversationId, messageId));
    footer.append(button, status);
    return footer;
  }

  return { controls, stop };
}
