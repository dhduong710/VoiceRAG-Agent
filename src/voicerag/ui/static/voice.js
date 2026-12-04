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

export function voiceControls({ record, interrupt, player, conversation, status, busy, preview, refresh }) {
  let socket;
  let recording;
  let viaVoice = false;
  let hadError = false;
  let serverTurn = false;
  let generation = 0;
  const output = playback(player, status);

  function send(event) {
    if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(event));
  }

  function idle() {
    viaVoice = false;
    serverTurn = false;
    interrupt.disabled = true;
    record.textContent = "Bắt đầu ghi âm";
    busy(false);
  }

  function finishRecording() {
    if (recording?.state === "recording") {
      record.textContent = "Đang xử lý…";
      record.disabled = true;
      recording.stop();
    }
  }

  function abortVoice() {
    generation += 1;
    finishRecording();
    output.stop();
    if (serverTurn && socket?.readyState === WebSocket.OPEN) {
      send({ type: "interrupt" });
      return;
    }
    idle();
  }

  async function getSocket() {
    if (socket?.readyState === WebSocket.OPEN) return socket;
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    socket = new WebSocket(protocol + "//" + location.host + "/ws/voice/" + crypto.randomUUID());
    socket.addEventListener("message", ({ data }) => {
      const event = JSON.parse(data);
      if (event.conversation_id !== conversation() && event.conversation_id !== null) return;
      if (event.type === "transcript") preview("Bạn (giọng nói)", event.text);
      if (event.type === "answer_delta") preview("VoiceRAG", event.answer.text, event.answer.citations);
      if (event.type === "audio_chunk" && viaVoice) {
        output.play(event, () => send({ type: "playback_ack", response_id: event.response_id,
                                      segment_id: event.segment_id, sequence: event.sequence }),
                    message => {
                      hadError = true;
                      abortVoice();
                      status(message);
                    });
      }
      if (event.type === "error") {
        hadError = true;
        status(event.error.message);
      }
      if (event.type === "response_cancelled") {
        output.stop();
        if (!hadError) status("Đã ngắt phản hồi.");
      }
      if (event.type === "state" && event.state === "SYNTHESIZING") status("Đang tạo âm thanh…");
      if (event.type === "state" && event.state === "SPEAKING") status("Đang phát câu trả lời.");
      if (event.type === "state" && event.state === "IDLE") {
        output.stop();
        idle();
        if (!hadError) {
          if (status() !== "Đã ngắt phản hồi.") status("");
          refresh().catch(error => status(error.message));
        }
      }
    });
    socket.addEventListener("close", () => {
      if (viaVoice) {
        abortVoice();
        status("Kết nối giọng nói đã đóng.");
      }
    });
    await new Promise((resolve, reject) => {
      socket.addEventListener("open", resolve, { once: true });
      socket.addEventListener("error", () => reject(new Error("Không kết nối được giọng nói.")), { once: true });
      socket.addEventListener("close", () => reject(new Error("Kết nối giọng nói đã đóng.")), { once: true });
    });
    return socket;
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
      busy(true);
      interrupt.disabled = false;
      status("Đang mở micro…");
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
        status("Ghi âm thất bại.");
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
          status("Đang xử lý câu hỏi…");
          serverTurn = true;
          send({ type: "start", conversation_id: activeConversation, sample_rate: 16000 });
          for (let offset = 0; offset < pcm.byteLength; offset += 32_000) {
            connection.send(pcm.slice(offset, offset + 32_000));
          }
          send({ type: "end_input" });
        } catch (error) {
          idle();
          status(error.message || "Không đọc được đoạn ghi âm.");
        }
      };
      await refresh();
      if (current !== generation) {
        stream.getTracks().forEach(track => track.stop());
        return;
      }
      recorder.start();
      timer = setTimeout(finishRecording, 29_000);
      status("Đang ghi âm.");
      record.textContent = "Dừng ghi âm và gửi";
      record.disabled = false;
    } catch (error) {
      stream?.getTracks().forEach(track => track.stop());
      if (current !== generation) return;
      idle();
      status(error.name === "NotAllowedError" ? "Bạn cần cấp quyền dùng micro." :
             error.message || "Không mở được micro.");
    }
  });
  interrupt.addEventListener("click", () => {
    abortVoice();
    status("Đã ngắt phản hồi.");
  });
}
