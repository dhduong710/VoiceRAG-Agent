import { openMic } from "./mic-stream.js";
import { playback } from "./playback.js";
import { stripMarkdown } from "./markdown.js";

// Live input/output level for the orb. Audio keeps playing normally if Web Audio is unavailable.
function levelMeter(card, player) {
  let context;
  let micSource;
  let playerAnalyser;
  let current;
  let frame;
  const data = new Uint8Array(512);

  function ensure() {
    if (!context) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return null;
      context = new AudioCtx();
    }
    if (context.state === "suspended") context.resume().catch(() => {});
    return context;
  }

  function analyser() {
    const node = context.createAnalyser();
    node.fftSize = 512;
    node.smoothingTimeConstant = 0.7;
    return node;
  }

  function loop() {
    let level = 0;
    if (current) {
      current.getByteTimeDomainData(data);
      let sum = 0;
      for (const value of data) sum += (value - 128) ** 2;
      level = Math.min(1, Math.sqrt(sum / data.length) / 40);
    }
    card.style.setProperty("--level", level.toFixed(3));
    frame = current ? requestAnimationFrame(loop) : undefined;
  }

  function follow(node) {
    current = node;
    if (node && !frame) frame = requestAnimationFrame(loop);
    if (!node) card.style.setProperty("--level", "0");
  }

  return {
    // Called from the click that starts recording, so the AudioContext may start.
    prepare() {
      try {
        ensure();
      } catch {
        context = undefined;
      }
    },
    mic(stream) {
      try {
        if (!ensure()) return;
        micSource?.disconnect();
        micSource = context.createMediaStreamSource(stream);
        const node = analyser();
        micSource.connect(node);
        follow(node);
      } catch {
        follow(null);
      }
    },
    speaker() {
      try {
        // Route playback through the analyser only while the context runs, so audio is never muted.
        if (!context || context.state !== "running") return;
        if (!playerAnalyser) {
          const source = context.createMediaElementSource(player);
          playerAnalyser = analyser();
          source.connect(playerAnalyser);
          playerAnalyser.connect(context.destination);
        }
        follow(playerAnalyser);
      } catch {
        follow(null);
      }
    },
    stop() {
      micSource?.disconnect();
      micSource = undefined;
      follow(null);
    },
  };
}

// Keep the reader at the same position as a response updates. A new turn
// starts at the top, including when the whole answer arrives in one event.
export function updateVoiceCaptions(captions, user, answer) {
  const region = captions.answer?.closest(".captions") || captions.user?.closest(".captions");
  const previous = region?.scrollTop ?? 0;
  if (user !== undefined && captions.user) captions.user.textContent = user;
  if (answer !== undefined && captions.answer) captions.answer.textContent = stripMarkdown(answer);
  if (region) region.scrollTop = user !== undefined ? 0 : previous;
}

export function voiceControls({
  record, talk, recordLabel, interrupt, player, conversation, status, busy, preview, refresh,
  card, closers = [], captions = {},
}) {
  let socket;
  let mic;
  let live = false; // the microphone is open and the server is listening
  let muted = false;
  let serverTurn = false; // an utterance is being answered
  let hadError = false;
  let errorText = "";
  let interrupted = false;
  let generation = 0;
  const output = playback(player, message => {
    if (interrupted) return;
    card.dataset.needsTap = "true";
    player.hidden = false;
    status(message, "speaking");
  }, { showPlayer: false });
  const meter = levelMeter(card, player);

  function caption(user, answer) {
    updateVoiceCaptions(captions, user, answer);
  }

  function open() {
    card.dataset.open = "true";
    card.removeAttribute("aria-hidden");
    card.inert = false;
  }

  function close() {
    if (live) stopLive();
    card.dataset.open = "false";
    card.setAttribute("aria-hidden", "true");
    card.inert = true;
    if (!record.disabled) record.focus({ preventScroll: true });
  }
  card.inert = card.dataset.open !== "true";

  function send(event) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(event));
  }

  function idle() {
    live = false;
    muted = false;
    serverTurn = false;
    interrupt.disabled = true;
    interrupt.hidden = true;
    recordLabel.textContent = "Nhấn để nói";
    talk.disabled = false;
    delete card.dataset.needsTap;
    meter.stop();
    busy(false);
  }

  // Waiting for the next thing the user says.
  function listening(message) {
    serverTurn = false;
    hadError = false;
    interrupted = false;
    interrupt.disabled = true;
    interrupt.hidden = true;
    talk.disabled = false;
    delete card.dataset.needsTap;
    if (muted) {
      recordLabel.textContent = "Nghe tiếp";
      meter.stop();
      status("Đã tạm dừng micro. Nhấn để nghe tiếp.");
      return;
    }
    recordLabel.textContent = "Tạm dừng";
    if (mic) meter.mic(mic.stream);
    status(message ?? "Đang nghe… cứ nói, mình tự gửi khi bạn dừng.", "recording");
  }

  function stopLive() {
    generation += 1;
    mic?.stop();
    mic = undefined;
    output.stop();
    if (socket?.readyState === WebSocket.OPEN) send({ type: "stop" });
    idle();
  }

  function stopTurn() {
    if (!serverTurn) return;
    interrupted = true;
    output.stop();
    interrupt.disabled = true;
    send({ type: "interrupt" });
    status("Đang ngắt phản hồi…");
  }

  function renderEvent(event) {
    if (!live) return;
    if (event.conversation_id !== conversation() && event.conversation_id !== null) return;
    if (event.type === "speech_start" && !serverTurn && !muted) {
      hadError = false;
      status("Đang nghe bạn nói…", "recording");
      caption("", "");
    }
    if (!interrupted && event.type === "transcript") {
      preview("user", event.text, { label: "Bạn · Giọng nói" });
      caption(event.text, "");
    }
    if (!interrupted && event.type === "answer_delta") {
      preview("assistant", event.answer.text, { citations: event.answer.citations });
      caption(undefined, event.answer.text);
    }
    if (!interrupted && event.type === "audio_chunk") {
      meter.speaker();
      output.play(event, () => send({ type: "playback_ack", response_id: event.response_id,
                                     segment_id: event.segment_id, sequence: event.sequence }),
                  message => {
                    hadError = true;
                    errorText = message;
                    stopTurn();
                    status(message, "error");
                  });
    }
    if (event.type === "error") {
      hadError = true;
      errorText = event.error.message;
      status(errorText, "error");
    }
    if (event.type === "response_cancelled") {
      interrupted = true;
      output.stop();
    }
    if (event.type !== "state") return;
    if (event.state === "IDLE") {
      output.stop();
      serverTurn = false;
      const failed = hadError;
      const wasInterrupted = interrupted;
      interrupt.disabled = true;
      refresh().catch(error => status(error.message, "error")).finally(() => {
        if (!live) return;
        if (failed) {
          listening(errorText + " Cứ nói tiếp, mình đang nghe.");
          status(errorText + " Cứ nói tiếp, mình đang nghe.", "error");
        } else {
          listening(wasInterrupted ? "Đã ngắt phản hồi. Mình đang nghe." : undefined);
        }
      });
      return;
    }
    if (interrupted) return;
    if (event.state === "TRANSCRIBING") {
      serverTurn = true;
      recordLabel.textContent = "Đang xử lý";
      talk.disabled = true;
      interrupt.hidden = false;
      interrupt.disabled = false;
      meter.stop();
      status("Đang nhận diện lời nói…", "processing");
    }
    if (event.state === "ROUTING") status("Đang tìm câu trả lời…", "processing");
    if (event.state === "SYNTHESIZING") status("Đang tạo giọng đọc…", "processing");
    if (event.state === "SPEAKING") {
      recordLabel.textContent = "Đang phát";
      status("Đang phát câu trả lời", "speaking");
    }
  }

  async function getSocket() {
    if (socket?.readyState === WebSocket.OPEN) return socket;
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const connection = new WebSocket(protocol + "//" + location.host + "/ws/voice/" + crypto.randomUUID());
    socket = connection;
    connection.addEventListener("message", ({ data }) => renderEvent(JSON.parse(data)));
    connection.addEventListener("close", () => {
      if (socket === connection && live) {
        stopLive();
        status("Kết nối giọng nói đã đóng.", "error");
      }
    });
    await new Promise((resolve, reject) => {
      connection.addEventListener("open", resolve, { once: true });
      connection.addEventListener("error", () => reject(new Error("Không kết nối được giọng nói.")), { once: true });
      connection.addEventListener("close", () => reject(new Error("Kết nối giọng nói đã đóng.")), { once: true });
    });
    return connection;
  }

  async function start() {
    if (live || !conversation()) return;
    meter.prepare();
    caption("", "");
    const activeConversation = conversation();
    const current = ++generation;
    try {
      live = true;
      muted = false;
      hadError = false;
      interrupted = false;
      serverTurn = false;
      busy(true);
      recordLabel.textContent = "Đang mở micro";
      talk.disabled = true;
      status("Đang mở micro…", "processing");
      const connection = await getSocket();
      if (current !== generation) return;
      await refresh();
      const opened = await openMic(chunk => {
        if (live && !muted && !serverTurn && connection.readyState === WebSocket.OPEN) connection.send(chunk);
      });
      if (current !== generation) {
        opened.stop();
        return;
      }
      mic = opened;
      send({ type: "start", conversation_id: activeConversation, sample_rate: 16000, live: true });
      listening();
    } catch (error) {
      if (current !== generation) return;
      mic?.stop();
      mic = undefined;
      idle();
      const micMessages = {
        NotAllowedError: "Bạn cần cấp quyền dùng micro.",
        SecurityError: "Bạn cần cấp quyền dùng micro.",
        NotFoundError: "Không tìm thấy micro. Hãy cắm micro rồi thử lại.",
        NotSupportedError: "Trình duyệt không hỗ trợ cấu hình micro này. Hãy thử Chrome hoặc Edge mới.",
        NotReadableError: "Micro đang được ứng dụng khác sử dụng.",
      };
      status(micMessages[error.name] ?? (error.message || "Không mở được micro."), "error");
    }
  }

  record.addEventListener("click", () => {
    open();
    start();
  });
  // Pause or resume listening; the microphone stays open but nothing is sent.
  talk.addEventListener("click", () => {
    if (!live) {
      start();
      return;
    }
    if (serverTurn) return;
    muted = !muted;
    listening();
  });
  for (const button of closers) button.addEventListener("click", close);
  document.addEventListener("keydown", event => {
    if (event.key === "Escape" && card.dataset.open === "true" && !document.querySelector("dialog[open]")) close();
  });
  interrupt.addEventListener("click", stopTurn);
}
