// Streams the microphone as 16 kHz mono PCM16 in 40 ms chunks, for the server's VAD.
const WORKLET = `
class Pcm16Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000;
    this.position = 0;
    this.sum = 0;
    this.count = 0;
    this.chunk = new Int16Array(640);
    this.filled = 0;
  }
  process(inputs) {
    const channel = inputs[0][0];
    if (!channel) return true;
    for (let i = 0; i < channel.length; i++) {
      this.sum += channel[i];
      this.count += 1;
      this.position += 1;
      if (this.position < this.step) continue;
      this.position -= this.step;
      const mean = Math.max(-1, Math.min(1, this.sum / this.count));
      this.sum = 0;
      this.count = 0;
      this.chunk[this.filled++] = mean < 0 ? mean * 32768 : mean * 32767;
      if (this.filled === this.chunk.length) {
        this.port.postMessage(this.chunk.buffer, [this.chunk.buffer]);
        this.chunk = new Int16Array(640);
        this.filled = 0;
      }
    }
    return true;
  }
}
registerProcessor("pcm16-capture", Pcm16Capture);
`;

export async function openMic(onChunk) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Trình duyệt chưa hỗ trợ micro ở địa chỉ này.");
  }
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (!AudioCtx || !window.AudioWorkletNode) {
    throw new Error("Trình duyệt này chưa hỗ trợ nghe liên tục. Hãy dùng Chrome, Edge hoặc Safari mới.");
  }
  const context = new AudioCtx();
  let stream;
  let stage = "getUserMedia";
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
    });
    stage = "audioWorklet.addModule";
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" }));
    try {
      await context.audioWorklet.addModule(url);
    } finally {
      URL.revokeObjectURL(url);
    }
    stage = "AudioContext.resume";
    if (context.state === "suspended") await context.resume();
    stage = "AudioWorkletNode/connect";
    const source = context.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(context, "pcm16-capture", { numberOfOutputs: 0 });
    node.port.onmessage = event => onChunk(event.data);
    source.connect(node);
    return {
      stream,
      stop() {
        node.port.onmessage = null;
        source.disconnect();
        stream.getTracks().forEach(track => track.stop());
        context.close().catch(() => {});
      },
    };
  } catch (error) {
    console.warn("VoiceRAG microphone initialization failed", stage, error.name, error.message);
    stream?.getTracks().forEach(track => track.stop());
    context.close().catch(() => {});
    throw error;
  }
}
