import { voiceControls } from "./voice.js";

const byId = id => document.getElementById(id);
const history = byId("messages");
const thread = byId("thread");
const empty = byId("empty");
const conversations = byId("conversations");
const question = byId("question");
const record = byId("record");
const form = byId("chat-form");
const sidebar = byId("sidebar");
const menu = byId("menu-toggle");
const scrim = byId("sidebar-scrim");
const narrow = window.matchMedia("(max-width: 860px)");
let rows = [];
let activeId = "";
let locked = false;

const modeLabels = {
  mock: ["Giả lập", "Bản giả lập dùng câu hỏi và câu trả lời mẫu."],
  pilot: ["Bản thử nghiệm", "Nhận diện giọng nói dùng câu mẫu. AI tạo câu trả lời và giọng đọc."],
  real: ["Module thật", ""],
};

function chatStatus(text, isError = false) {
  const status = byId("chat-status");
  status.textContent = text;
  status.dataset.error = String(isError);
}

function voiceStatus(text, phase = "idle") {
  byId("voice-card").dataset.phase = phase;
  byId("status").textContent = text;
}

function busy(value) {
  locked = value;
  for (const id of ["question", "send", "record", "new-chat"]) byId(id).disabled = value;
  for (const button of document.querySelectorAll("#conversations button, .suggestions button")) {
    button.disabled = value;
  }
}

function toggleSidebar(open, restoreFocus = false) {
  sidebar.dataset.open = String(open);
  menu.setAttribute("aria-expanded", String(open));
  scrim.hidden = !open;
  byId("stage").inert = open;
  if (open) byId("sidebar-close").focus();
  if (!open && restoreFocus && narrow.matches) menu.focus();
}

menu.addEventListener("click", () => toggleSidebar(menu.getAttribute("aria-expanded") === "false"));
scrim.addEventListener("click", () => toggleSidebar(false, true));
byId("sidebar-close").addEventListener("click", () => toggleSidebar(false, true));
narrow.addEventListener("change", () => toggleSidebar(false));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && sidebar.dataset.open === "true") toggleSidebar(false, true);
});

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

function titleOf(row) {
  return row.title?.replace(/\s+/g, " ").trim() || "Cuộc trò chuyện mới";
}

function dateOf(row) {
  return new Date(row.created_at.replace(" ", "T") + "Z").toLocaleString("vi-VN");
}

function activeConversation() {
  return rows.find(row => row.id === activeId);
}

function repaintHistoryLabels() {
  byId("chat-title").textContent = titleOf(activeConversation() ?? {});
  for (const button of conversations.querySelectorAll("button")) {
    const row = rows.find(item => item.id === button.dataset.id);
    const label = row.title?.trim() ? titleOf(row) : "Chưa đặt câu hỏi";
    button.textContent = label;
    button.title = label + " · " + dateOf(row);
    if (row.title?.trim()) button.removeAttribute("aria-label");
    else button.setAttribute("aria-label", button.title);
    if (row.id === activeId) button.setAttribute("aria-current", "true");
    else button.removeAttribute("aria-current");
  }
}

function renderConversations() {
  const fragment = document.createDocumentFragment();
  for (const row of rows) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "history-item";
    button.dataset.id = row.id;
    button.disabled = locked;
    fragment.append(button);
  }
  conversations.replaceChildren(fragment);
  repaintHistoryLabels();
}

function citationCard(citation) {
  const item = document.createElement("details");
  item.className = "citation";
  const title = document.createElement("summary");
  title.textContent = [citation.doc_id, citation.page > 0 ? "Trang " + citation.page : ""].filter(Boolean).join(" · ");
  item.append(title);
  if (citation.text?.trim()) {
    const excerpt = document.createElement("blockquote");
    excerpt.textContent = citation.text;
    item.append(excerpt);
  }
  return item;
}

function message(role, text, { label, citations = [], interrupted = false } = {}) {
  const row = document.createElement("article");
  row.className = "message";
  row.dataset.role = role;

  const name = document.createElement("strong");
  name.className = "message-label";
  name.textContent = (label ?? (role === "user" ? "Bạn" : "VoiceRAG")) + (interrupted ? " · Đã ngắt" : "");

  const body = document.createElement("div");
  body.className = "message-body";
  const content = document.createElement("p");
  content.textContent = text;
  body.append(content);

  if (citations.length) {
    const sources = document.createElement("div");
    sources.className = "citation-list";
    sources.setAttribute("role", "group");
    sources.setAttribute("aria-label", "Nguồn trích dẫn");
    for (const citation of citations) sources.append(citationCard(citation));
    body.append(sources);
  }

  row.append(name, body);
  empty.hidden = true;
  history.append(row);
  return row;
}

function scrollToLatest() {
  thread.scrollTop = thread.scrollHeight;
}

function preview(role, text, details) {
  message(role, text, details);
  const current = activeConversation();
  if (role === "user" && current && !current.title) {
    current.title = text.slice(0, 96);
    repaintHistoryLabels();
  }
  scrollToLatest();
}

function renderMessages(messages) {
  history.replaceChildren();
  empty.hidden = messages.length > 0;
  for (const row of messages) {
    const interrupted = row.status === "interrupted";
    const content = interrupted && !row.content ? "Chưa có đoạn nào được phát xong." : row.content;
    message(row.role, content, { citations: row.citations, interrupted });
  }
  const first = messages.find(row => row.role === "user");
  if (first) activeConversation().title = first.content.slice(0, 96);
  repaintHistoryLabels();
  scrollToLatest();
}

async function refresh() {
  const id = activeId;
  if (!id) return;
  const messages = await request("conversations/" + id + "/messages");
  if (id === activeId) renderMessages(messages);
}

async function selectConversation(id) {
  const messages = await request("conversations/" + id + "/messages");
  activeId = id;
  renderMessages(messages);
}

async function newChat() {
  const row = await request("conversations", "POST");
  rows.unshift(row);
  activeId = row.id;
  history.replaceChildren();
  empty.hidden = false;
  renderConversations();
}

function resizeComposer() {
  question.style.height = "";
  question.style.height = Math.min(question.scrollHeight, 128) + "px";
}

question.addEventListener("input", resizeComposer);
question.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!locked) form.requestSubmit();
  }
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  const text = question.value.trim();
  if (!text || !activeId || locked) return;
  busy(true);
  chatStatus("Đang xử lý câu hỏi…");
  const pending = message("user", text);
  scrollToLatest();
  try {
    await request("chat", "POST", { conversation_id: activeId, text });
    question.value = "";
    resizeComposer();
    await refresh();
    chatStatus("");
  } catch (error) {
    pending.remove();
    empty.hidden = history.childElementCount > 0;
    chatStatus(error.message, true);
  } finally {
    busy(false);
    question.focus();
  }
});

for (const button of document.querySelectorAll(".suggestions button")) {
  button.addEventListener("click", () => {
    question.value = button.dataset.question;
    resizeComposer();
    form.requestSubmit();
  });
}

conversations.addEventListener("click", async event => {
  const target = event.target.closest("button[data-id]");
  if (!target || locked) return;
  if (target.dataset.id === activeId) {
    toggleSidebar(false, true);
    return;
  }
  busy(true);
  chatStatus("");
  try {
    await selectConversation(target.dataset.id);
    voiceStatus("Micro đang tắt");
    toggleSidebar(false, true);
  } catch (error) {
    chatStatus(error.message, true);
  } finally {
    busy(false);
  }
});
byId("new-chat").addEventListener("click", async () => {
  busy(true);
  try {
    await newChat();
    chatStatus("");
    voiceStatus("Micro đang tắt");
    toggleSidebar(false);
  } catch (error) {
    chatStatus(error.message, true);
  } finally {
    busy(false);
    if (narrow.matches) record.focus({ preventScroll: true });
    else question.focus();
  }
});

voiceControls({
  record, recordLabel: byId("record-label"), interrupt: byId("interrupt"), player: byId("playback"),
  conversation: () => activeId, status: voiceStatus, busy, preview, refresh,
});

busy(true);
try {
  const { mode } = await request("health");
  const [label, note] = modeLabels[mode] ?? [mode, ""];
  byId("mode").textContent = label;
  byId("mode").hidden = false;
  byId("voice-note").textContent = note;
  rows = await request("conversations");
  renderConversations();
  if (rows.length) await selectConversation(rows[0].id);
  else await newChat();
  busy(false);
} catch (error) {
  chatStatus(error.message, true);
}
