export function conversationActions({ rename, remove }) {
  const byId = id => document.getElementById(id);
  const popup = byId("conversation-menu");
  const dialog = byId("conversation-dialog");
  const form = byId("conversation-dialog-form");
  const field = byId("conversation-name");
  const error = byId("dialog-error");
  const confirm = byId("confirm-action");
  const cancel = byId("cancel-action");
  const items = [byId("rename-action"), byId("delete-action")];
  let selected;
  let pending;
  let submitting = false;

  function unmarkTrigger() {
    selected?.trigger.setAttribute("aria-expanded", "false");
    selected = undefined;
  }

  function closeMenu() {
    if (popup.matches(":popover-open")) popup.hidePopover();
    unmarkTrigger();
  }

  function open(trigger, row, title) {
    const wasOpen = selected?.trigger === trigger && popup.matches(":popover-open");
    closeMenu();
    if (wasOpen) return;

    selected = { trigger, row, title };
    trigger.setAttribute("aria-expanded", "true");
    popup.showPopover();
    const anchor = trigger.getBoundingClientRect();
    const { width, height } = popup.getBoundingClientRect();
    popup.style.left = Math.max(8, Math.min(window.innerWidth - width - 8, anchor.right - width)) + "px";
    const top = anchor.bottom + height + 5 <= window.innerHeight - 8
      ? anchor.bottom + 5
      : Math.max(8, anchor.top - height - 5);
    popup.style.top = top + "px";
    items[0].focus();
  }

  popup.addEventListener("toggle", () => {
    if (!popup.matches(":popover-open")) unmarkTrigger();
  });
  popup.addEventListener("keydown", event => {
    const index = items.indexOf(document.activeElement);
    const step = event.key === "ArrowDown" ? 1 : event.key === "ArrowUp" ? -1 : 0;
    if (step) {
      event.preventDefault();
      items[(index + step + items.length) % items.length].focus();
    }
    if (event.key === "Tab") closeMenu();
  });
  window.addEventListener("resize", closeMenu);

  function showDialog(action) {
    if (!selected) return;
    pending = { ...selected, action };
    closeMenu();
    const deleting = action === "delete";
    byId("conversation-dialog-title").textContent = deleting ? "Xóa hội thoại?" : "Đổi tên hội thoại";
    byId("rename-field").hidden = deleting;
    field.disabled = deleting;
    field.required = !deleting;
    field.value = deleting ? "" : pending.title.slice(0, 80);
    const description = byId("delete-description");
    description.hidden = !deleting;
    description.textContent = deleting ? `“${pending.title}” và toàn bộ tin nhắn sẽ bị xóa.` : "";
    if (deleting) dialog.setAttribute("aria-describedby", "delete-description");
    else dialog.removeAttribute("aria-describedby");
    confirm.textContent = deleting ? "Xóa hội thoại" : "Lưu";
    confirm.classList.toggle("danger-button", deleting);
    error.textContent = "";
    dialog.showModal();
    if (deleting) cancel.focus();
    else field.select();
  }

  items[0].addEventListener("click", () => showDialog("rename"));
  items[1].addEventListener("click", () => showDialog("delete"));
  cancel.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", event => {
    if (submitting) event.preventDefault();
  });
  dialog.addEventListener("close", () => {
    if (pending?.trigger.isConnected) pending.trigger.focus();
    else byId("new-chat").focus();
    pending = undefined;
  });

  form.addEventListener("submit", async event => {
    event.preventDefault();
    if (submitting || !pending) return;
    const { action, row } = pending;
    const title = field.value.trim();
    if (action === "rename" && !title) {
      error.textContent = "Hãy nhập tên hội thoại.";
      field.focus();
      return;
    }
    submitting = true;
    confirm.disabled = cancel.disabled = field.disabled = true;
    error.textContent = "";
    try {
      if (action === "rename") await rename(row.id, title);
      else await remove(row.id);
      dialog.close();
    } catch (failure) {
      error.textContent = failure.message;
    } finally {
      submitting = false;
      confirm.disabled = cancel.disabled = false;
      field.disabled = action === "delete";
    }
  });

  return { open, closeMenu, isOpen: () => dialog.open || popup.matches(":popover-open") };
}
