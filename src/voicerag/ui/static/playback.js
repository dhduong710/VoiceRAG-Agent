const mimeTypes = {
  wav: "audio/wav", wave: "audio/wav", ogg: "audio/ogg",
  opus: "audio/ogg", mp3: "audio/mpeg", flac: "audio/flac",
};

export function playback(player, onStatus, { showPlayer = true } = {}) {
  let url;
  function stop() {
    player.onended = null;
    player.onerror = null;
    player.pause();
    player.removeAttribute("src");
    player.load();
    player.hidden = true;
    if (url) URL.revokeObjectURL(url);
    url = null;
  }

  function play(event, onComplete, onError) {
    stop();
    const mime = mimeTypes[event.format.toLowerCase()];
    if (!mime) {
      onError("Định dạng âm thanh chưa được hỗ trợ.");
      return;
    }
    const binary = atob(event.audio);
    const bytes = Uint8Array.from(binary, character => character.charCodeAt(0));
    url = URL.createObjectURL(new Blob([bytes], { type: mime }));
    const clipUrl = url;
    player.src = clipUrl;
    player.hidden = !showPlayer;
    player.onended = onComplete;
    player.onerror = () => onError("Trình duyệt không phát được đoạn âm thanh.");
    player.play().catch(() => {
      if (url === clipUrl) onStatus("Nhấn nút phát trên thanh âm thanh để nghe.");
    });
  }

  return { play, stop };
}
