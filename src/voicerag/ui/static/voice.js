import { playback } from "./playback.js";

async function pcm16(blob) {
  const context = new AudioContext();
  try {
    const decoded = await context.decodeAudioData(await blob.arrayBuffer());
    const samples = Math.ceil(decoded.duration * 16_000);
    if (!samples || samples > 480_000) throw new Error("Chỉ nhận tối đa 30 giây ghi âm.");
    const resampler = new OfflineAudioContext(1, samples, 16_000);
    const source = resampler.createBufferSource();
    source.buffer = decoded;
    source.connect(resampler.destination);
    source.start();
    const mono = (await resampler.startRendering()).getChannelData(0);
    const bytes = new ArrayBuffer(mono.length * 2);
    const view = new DataView(bytes);
    for (let i = 0; i < mono.length; i++) {
      const sample = Math.min(1, Math.max(-1, mono[i]));
      view.setInt16(i * 2, sample * (sample < 0 ? 32768 : 32767), true);
    }
    return bytes;
  } finally {
    await context.close();
  }
}

export function voiceControls({
  record, recordLabel, interrupt, player, conversation, status, busy, preview, refresh,
}) {
  let socket;
  let recording;
  let viaVoice = false;
  let hadError = false;
  let interrupted = false;
  let serverTurn = false;
  let generation = 0;
  const output = playback(player, message => {
    if (!interrupted) status(message, "speaking");
  });

  function send(event) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(event));
  }

  function idle() {
    viaVoice = false;
    serverTurn = false;
    interrupt.disabled = true;
    interrupt.hidden = true;
    recordLabel.textContent = "Bắt đầu nói";
    busy(false);
  }

  function finishRecording() {
    if (recording?.state === "recording") {
      recordLabel.textContent = "Đang xử lý";
      record.disabled = true;
      recording.stop();
      if (!interrupted) status("Đang chuẩn bị câu hỏi…", "processing");
    }
  }

  function abortVoice() {
    generation += 1;
    interrupted = true;
    finishRecording();
    output.stop();
    if (serverTurn && socket?.readyState === WebSocket.OPEN) {
      interrupt.disabled = true;
      send({ type: "interrupt" });
      return;
    }
    idle();
  }

  function renderEvent(event) {
    if (event.conversation_id !== conversation() && event.conversation_id !== null) return;
    if (!interrupted && event.type === "transcript") preview("user", event.text, { label: "Bạn · Giọng nói" });
    if (!interrupted && event.type === "answer_delta") {
      preview("assistant", event.answer.text, { citations: event.answer.citations });
    }
    if (!interrupted && event.type === "audio_chunk" && viaVoice) {
      output.play(event, () => send({ type: "playback_ack", response_id: event.response_id,
                                     segment_id: event.segment_id, sequence: event.sequence }),
                  message => {
                    hadError = true;
                    abortVoice();
                    status(message, "error");
                  });
    }
    if (event.type === "error") {
      hadError = true;
      status(event.error.message, "error");
    }
    if (event.type === "response_cancelled") {
      interrupted = true;
      output.stop();
      if (!hadError) status("Đã ngắt phản hồi.");
    }
    if (event.type !== "state") return;
    if (event.state === "IDLE") {
      output.stop();
      if (hadError) {
        idle();
      } else {
        interrupt.disabled = true;
        status(interrupted ? "Đã ngắt phản hồi." : "Micro đang tắt");
        refresh().catch(error => status(error.message, "error")).finally(idle);
      }
      return;
    }
    if (interrupted) return;
    if (event.state === "TRANSCRIBING") status("Đang nhận diện lời nói…", "processing");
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
      if (socket === connection && viaVoice) {
        abortVoice();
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

  record.addEventListener("click", async () => {
    if (recording?.state === "recording") {
      finishRecording();
      return;
    }
    if (viaVoice || !conversation()) return;
    const activeConversation = conversation();
    const current = ++generation;
    let stream;
    try {
      viaVoice = true;
      hadError = false;
      interrupted = false;
      busy(true);
      interrupt.hidden = false;
      interrupt.disabled = false;
      recordLabel.textContent = "Đang mở micro";
      status("Đang mở micro…", "processing");
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Trình duyệt chưa hỗ trợ micro ở địa chỉ này.");
      }
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (current !== generation) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      const connection = await getSocket();
      if (current !== generation) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      const recorder = new MediaRecorder(stream);
      recording = recorder;
      const chunks = [];
      let timer;
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      recorder.onerror = () => {
        abortVoice();
        status("Ghi âm thất bại.", "error");
      };
      recorder.onstop = async () => {
        clearTimeout(timer);
        stream.getTracks().forEach(track => track.stop());
        if (recording === recorder) recording = null;
        if (current !== generation) return;
        try {
          const pcm = await pcm16(new Blob(chunks, { type: recorder.mimeType }));
          if (current !== generation || activeConversation !== conversation()) return;
          if (connection.readyState !== WebSocket.OPEN) throw new Error("Kết nối giọng nói đã đóng.");
          status("Đang nhận diện lời nói…", "processing");
          serverTurn = true;
          send({ type: "start", conversation_id: activeConversation, sample_rate: 16000 });
          for (let offset = 0; offset < pcm.byteLength; offset += 32_000) {
            connection.send(pcm.slice(offset, offset + 32_000));
          }
          send({ type: "end_input" });
        } catch (error) {
          idle();
          status(error.message || "Không đọc được đoạn ghi âm.", "error");
        }
      };
      await refresh();
      if (current !== generation) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      recorder.start();
      timer = setTimeout(finishRecording, 29_000);
      status("Đang nghe", "recording");
      recordLabel.textContent = "Gửi câu nói";
      record.disabled = false;
    } catch (error) {
      stream?.getTracks().forEach(track => track.stop());
      if (current !== generation) return;
      idle();
      const micMessages = {
        NotAllowedError: "Bạn cần cấp quyền dùng micro.",
        SecurityError: "Bạn cần cấp quyền dùng micro.",
        NotFoundError: "Không tìm thấy micro. Hãy cắm micro rồi thử lại.",
        NotReadableError: "Micro đang được ứng dụng khác sử dụng.",
      };
      status(micMessages[error.name] ?? (error.message || "Không mở được micro."), "error");
    }
  });
  interrupt.addEventListener("click", () => {
    abortVoice();
    status("Đã ngắt phản hồi.");
  });
}
