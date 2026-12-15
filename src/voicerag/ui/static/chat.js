import { citationLabel } from "./citation-labels.js";
import { voiceControls } from "./voice.js";
import { conversationActions } from "./conversation-actions.js";
import { readAloud } from "./read-aloud.js";
import { renderMarkdown } from "./markdown.js";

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
const actions = conversationActions({ rename: renameConversation, remove: deleteConversation });
const narration = readAloud((conversationId, messageId, signal) =>
  request(`conversations/${conversationId}/messages/${messageId}/speech`, "POST", undefined, signal));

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
  if (value) narration.stop();
  for (const id of ["question", "send", "record", "new-chat"]) byId(id).disabled = value;
  for (const button of document.querySelectorAll("#conversations button, .suggestions button, .read-aloud-button")) {
    button.disabled = value;
  }
}

function toggleSidebar(open, restoreFocus = false) {
  if (!open) actions.closeMenu();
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
  if (event.key === "Escape" && sidebar.dataset.open === "true" && !actions.isOpen()) toggleSidebar(false, true);
});

async function request(path, method = "GET", body, signal) {
  const response = await fetch("/api/" + path, {
    method, signal,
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
  return (row.custom_title ?? row.title)?.replace(/\s+/g, " ").trim() || "Cuộc trò chuyện mới";
}

function dateOf(row) {
  return new Date(row.created_at.replace(" ", "T") + "Z").toLocaleString("vi-VN");
}

function activeConversation() {
  return rows.find(row => row.id === activeId);
}

function repaintHistoryLabels() {
  const title = titleOf(activeConversation() ?? {});
  byId("chat-title").textContent = title;
  document.title = "VoiceRAG · " + title;
  for (const wrapper of conversations.querySelectorAll(".history-row")) {
    const row = rows.find(item => item.id === wrapper.dataset.id);
    const button = wrapper.querySelector(".history-item");
    const trigger = wrapper.querySelector(".history-actions");
    const named = (row.custom_title ?? row.title)?.trim();
    const label = named ? titleOf(row) : "Chưa đặt câu hỏi";
    button.textContent = label;
    button.title = label + " · " + dateOf(row);
    if (named) button.removeAttribute("aria-label");
    else button.setAttribute("aria-label", button.title);
    trigger.setAttribute("aria-label", "Thao tác: " + label);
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

    const trigger = document.createElement("button");
    trigger.type = "button";
    trigger.className = "history-actions";
    trigger.disabled = locked;
    trigger.setAttribute("aria-haspopup", "menu");
    trigger.setAttribute("aria-controls", "conversation-menu");
    trigger.setAttribute("aria-expanded", "false");
    const dots = document.createElement("span");
    dots.className = "more-dots";
    dots.setAttribute("aria-hidden", "true");
    trigger.append(dots);
    trigger.addEventListener("click", () => actions.open(trigger, row, titleOf(row)));

    const wrapper = document.createElement("div");
    wrapper.className = "history-row";
    wrapper.dataset.id = row.id;
    wrapper.append(button, trigger);
    fragment.append(wrapper);
  }
  conversations.replaceChildren(fragment);
  repaintHistoryLabels();
}

function citationCard(citation) {
  const item = document.createElement("details");
  item.className = "citation";
  const title = document.createElement("summary");
  title.textContent = citationLabel(citation);
  title.title = citation.doc_id ?? "";
  item.append(title);
  if (citation.text?.trim()) {
    const excerpt = document.createElement("blockquote");
    excerpt.textContent = citation.text;
    item.append(excerpt);
  }
  return item;
}

function addCopyControl(footer, text) {
  const button = document.createElement("button");
  button.className = "copy-reply-button";
  button.type = "button";
  button.setAttribute("aria-label", "Sao chép");
  button.title = "Sao chép";

  const status = document.createElement("span");
  status.className = "sr-only";
  status.setAttribute("role", "status");

  let reset;
  button.addEventListener("click", async () => {
    clearTimeout(reset);
    delete button.dataset.copied;
    status.textContent = "";
    try {
      await navigator.clipboard.writeText(text);
      button.dataset.copied = "true";
      button.title = status.textContent = "Đã sao chép";
    } catch {
      button.title = status.textContent = "Không sao chép được";
    }
    reset = setTimeout(() => {
      delete button.dataset.copied;
      button.title = "Sao chép";
      status.textContent = "";
    }, 1600);
  });
  footer.append(button, status);
}

// Move the same form, preserving handlers and the current draft. No duplicate IDs.
function setEmpty(isEmpty) {
  const target = isEmpty ? byId("home-composer") : byId("stage");
  empty.hidden = !isEmpty;
  if (form.parentElement !== target) {
    target.append(form);
    resizeComposer();
  }
}

function message(role, text, { label, citations = [], interrupted = false, messageId } = {}) {
  const row = document.createElement("article");
  row.className = "message";
  row.dataset.role = role;

  const name = document.createElement("strong");
  name.className = "message-label";
  name.textContent = (label ?? (role === "user" ? "Bạn" : "VoiceRAG")) + (interrupted ? " · Đã ngắt" : "");

  const body = document.createElement("div");
  body.className = "message-body";
  if (role === "assistant") {
    body.append(renderMarkdown(text));
  } else {
    const content = document.createElement("p");
    content.textContent = text;
    body.append(content);
  }

  if (citations.length) {
    const sources = document.createElement("div");
    sources.className = "citation-list";
    sources.setAttribute("role", "group");
    sources.setAttribute("aria-label", "Nguồn trích dẫn");
    for (const citation of citations) sources.append(citationCard(citation));
    body.append(sources);
  }

  row.append(name, body);
  if (role === "assistant" && text.trim() && (!interrupted || messageId !== undefined)) {
    const footer = document.createElement("div");
    footer.className = "message-actions";
    addCopyControl(footer, text);
    if (messageId !== undefined) narration.addControls(footer, activeId, messageId, locked);
    row.append(footer);
  }
  setEmpty(false);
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
  narration.stop();
  history.replaceChildren();
  setEmpty(messages.length === 0);
  for (const row of messages) {
    const interrupted = row.status === "interrupted";
    const content = interrupted && !row.content ? "Chưa có đoạn nào được phát xong." : row.content;
    const messageId = row.content.trim() ? row.id : undefined;
    message(row.role, content, { citations: row.citations, interrupted, messageId });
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
  setEmpty(true);
  renderConversations();
}

async function renameConversation(id, title) {
  const updated = await request("conversations/" + id, "PATCH", { title });
  rows.find(row => row.id === id).custom_title = updated.custom_title;
  repaintHistoryLabels();
}

async function deleteConversation(id) {
  await request("conversations/" + id, "DELETE");
  const deletedIndex = rows.findIndex(row => row.id === id);
  rows = rows.filter(row => row.id !== id);
  if (id !== activeId) {
    renderConversations();
    return;
  }

  activeId = "";
  narration.stop();
  history.replaceChildren();
  setEmpty(true);
  chatStatus("");
  voiceStatus("Micro đang tắt");
  renderConversations();
  try {
    const next = rows[deletedIndex] ?? rows.at(-1);
    if (next) await selectConversation(next.id);
    else await newChat();
  } catch (error) {
    chatStatus(error.message, true);
  }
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
  const draft = question.value;
  const text = draft.trim();
  if (!text || !activeId || locked) return;
  question.value = "";
  resizeComposer();
  busy(true);
  chatStatus("Đang xử lý câu hỏi…");
  const pending = message("user", text);
  scrollToLatest();
  let sent = false;
  try {
    await request("chat", "POST", { conversation_id: activeId, text });
    sent = true;
    await refresh();
    chatStatus("");
  } catch (error) {
    if (!sent) {
      pending.remove();
      setEmpty(history.childElementCount === 0);
      question.value = draft;
      resizeComposer();
    }
    chatStatus(sent ? "Câu hỏi đã được gửi nhưng chưa tải lại được hội thoại." : error.message, true);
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

conversations.addEventListener("scroll", actions.closeMenu);
conversations.addEventListener("click", async event => {
  const target = event.target.closest(".history-item");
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

// Whisper loads in the background after start-up; tell the user before the first voice turn.
// Only the idle message or this message is replaced, never a voice turn's status.
async function watchSpeechModel(asr) {
  const loading = "Đang nạp mô hình nhận dạng giọng nói…";
  const idleText = () => ["Micro đang tắt", loading].includes(byId("status").textContent);
  for (let state = asr?.state; state === "loading" || state === "idle"; state = asr?.state) {
    record.dataset.loading = "true";
    record.title = loading;
    if (idleText()) voiceStatus(loading, "processing");
    await new Promise(resolve => setTimeout(resolve, 1000));
    try {
      ({ asr } = await request("health"));
    } catch {
      return;
    }
  }
  delete record.dataset.loading;
  record.title = "Hỏi bằng giọng nói";
  if (!idleText()) return;
  if (asr?.state === "failed") {
    voiceStatus("Chưa nạp được mô hình nhận dạng giọng nói. Hãy kiểm tra cài đặt ASR.", "error");
  } else {
    voiceStatus("Micro đang tắt");
  }
}

voiceControls({
  record, talk: byId("talk"), recordLabel: byId("record-label"), interrupt: byId("interrupt"),
  player: byId("playback"), conversation: () => activeId, status: voiceStatus, busy, preview, refresh,
  card: byId("voice-card"), closers: [byId("voice-close"), byId("voice-done")],
  captions: { user: byId("caption-user"), answer: byId("caption-answer") },
});

// Light/dark theme: follows the system until the user picks one.
byId("theme-toggle").addEventListener("click", () => {
  const root = document.documentElement;
  const current = root.dataset.theme ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const next = current === "dark" ? "light" : "dark";
  root.dataset.theme = next;
  try {
    localStorage.setItem("voicerag-theme", next);
  } catch {}
});

setEmpty(true);
busy(true);
try {
  const { mode, asr, documents, models } = await request("health");
  const [modeLabel, note] = modeLabels[mode] ?? [mode, ""];
  let label = modeLabel;
  // Pilot and real runs show the model that answers; the tooltip lists every role.
  if (mode !== "mock" && models?.length) {
    const shortName = ({ name }) => name.replace(/ Q\d\w*$/, "").replace(/^Piper .*/, "Piper").replace(/ \+ FAISS$/, "");
    // One representative name: the language model, which is what answers.
    label = shortName(models.find(m => m.role === "Mô hình ngôn ngữ") ?? models[0]);
    byId("mode").title = models.map(m => `${m.role}: ${m.name}`).join("\n");
  }
  byId("mode").textContent = label;
  byId("mode").hidden = false;
  byId("voice-note").textContent = documents === false
    ? "Bản demo: hỏi đáp chung đã dùng được, hỏi đáp theo tài liệu đang được hoàn thiện."
    : asr?.backend === "whisper" && mode !== "real"
      ? "Nhận dạng giọng nói dùng Whisper thật. Phần còn lại theo chế độ " + modeLabel.toLowerCase() + "."
      : note;
  watchSpeechModel(asr);
  rows = await request("conversations");
  renderConversations();
  if (rows.length) await selectConversation(rows[0].id);
  else await newChat();
  busy(false);
} catch (error) {
  chatStatus(error.message, true);
}
