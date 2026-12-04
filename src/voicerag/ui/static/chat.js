import { voiceControls } from "./voice.js";

const byId = id => document.getElementById(id);
const history = byId("messages");
const conversations = byId("conversations");
const question = byId("question");
const record = byId("record");

function setStatus(message) {
  if (message !== undefined) byId("status").textContent = message;
  return byId("status").textContent;
}

function busy(value) {
  for (const id of ["question", "send", "record", "conversations", "new-chat"]) byId(id).disabled = value;
}

async function request(path, method = "GET", body) {
  const response = await fetch("/api/" + path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (response.status === 204) return;
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error?.message || (typeof data.detail === "string" && data.detail) || "Yêu cầu thất bại.");
  }
  return data;
}

function message(role, text, citations = []) {
  const row = document.createElement("article");
  const label = document.createElement("strong");
  const content = document.createElement("p");
  label.textContent = role;
  content.textContent = text;
  row.append(label, content);
  if (citations.length) {
    const list = document.createElement("ul");
    for (const citation of citations) {
      const entry = document.createElement("li");
      entry.textContent = citation.doc_id + " · trang " + citation.page + " · " + citation.chunk_id;
      list.append(entry);
    }
    row.append(list);
  }
  history.append(row);
}

async function refresh() {
  const id = conversations.value;
  if (!id) return;
  const rows = await request("conversations/" + id + "/messages");
  if (id !== conversations.value) return;
  history.replaceChildren();
  for (const row of rows) {
    const label = row.role === "user" ? "Bạn" : "VoiceRAG";
    const content = row.status === "interrupted" && !row.content ? "Chưa có đoạn nào được phát xong." : row.content;
    message(row.status === "interrupted" ? label + " (đã ngắt)" : label, content, row.citations);
  }
}

async function list(preferred) {
  const rows = await request("conversations");
  conversations.replaceChildren();
  for (const row of rows) {
    const created = new Date(row.created_at.replace(" ", "T") + "Z").toLocaleString("vi-VN");
    conversations.add(new Option(created + " · " + row.id.slice(0, 6), row.id));
  }
  if (preferred) conversations.value = preferred;
  await refresh();
}

async function newChat() {
  const conversation = await request("conversations", "POST");
  await list(conversation.id);
}

byId("chat-form").addEventListener("submit", async event => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text) return;
  busy(true);
  setStatus("Đang xử lý câu hỏi…");
  try {
    await request("chat", "POST", { conversation_id: conversations.value, text });
    question.value = "";
    await refresh();
    setStatus("");
  } catch (error) {
    setStatus(error.message);
  } finally {
    busy(false);
    question.focus();
  }
});

conversations.addEventListener("change", () => refresh().catch(error => setStatus(error.message)));
byId("new-chat").addEventListener("click", async () => {
  busy(true);
  try {
    await newChat();
    setStatus("");
  } catch (error) {
    setStatus(error.message);
  } finally {
    busy(false);
  }
});

voiceControls({ record, interrupt: byId("interrupt"), player: byId("playback"),
                conversation: () => conversations.value, status: setStatus, busy,
                preview: message, refresh });

busy(true);
try {
  const { mode } = await request("health");
  byId("mode").textContent = {
    mock: "Chế độ giả lập · câu hỏi từ micro và câu trả lời dùng dữ liệu mẫu.",
    pilot: "Thử TV4/TV5 · LLM và giọng đọc thật, nhận diện giọng nói và tài liệu dùng dữ liệu mẫu.",
    real: "Chế độ module thật",
  }[mode];
  await list();
  if (!conversations.options.length) await newChat();
  busy(false);
} catch (error) {
  setStatus(error.message);
}
