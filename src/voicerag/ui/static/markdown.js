// Small, safe Markdown for assistant replies: paragraphs, headings, bullet and numbered
// lists, **bold**, *italic* and `code`. Everything is built with createElement and
// textContent, never by assigning HTML strings, so model output cannot inject HTML or scripts.

const BULLET = /^\s*[-*•]\s+(.*)$/;
const NUMBER = /^\s*\d+[.)]\s+(.*)$/;
const HEADING = /^\s*#{1,6}\s+(.*)$/;
const INLINE = /\*\*(.+?)\*\*|`([^`]+)`|(?<![*\w])\*(?!\s)([^*]+?)(?<!\s)\*(?![*\w])/g;

export function parseInline(text) {
  const parts = [];
  let last = 0;
  for (const match of text.matchAll(INLINE)) {
    if (match.index > last) parts.push({ t: "text", v: text.slice(last, match.index) });
    if (match[1] !== undefined) parts.push({ t: "b", v: match[1] });
    else if (match[2] !== undefined) parts.push({ t: "code", v: match[2] });
    else parts.push({ t: "i", v: match[3] });
    last = match.index + match[0].length;
  }
  if (last < text.length) parts.push({ t: "text", v: text.slice(last) });
  return parts;
}

export function parseMarkdown(source) {
  const blocks = [];
  let paragraph = [];
  let list = null;
  const flushParagraph = () => {
    if (paragraph.length) blocks.push({ type: "p", lines: paragraph.map(parseInline) });
    paragraph = [];
  };
  const flushList = () => {
    if (list) blocks.push(list);
    list = null;
  };
  for (const line of String(source).replace(/\r\n?/g, "\n").split("\n")) {
    const bullet = BULLET.exec(line);
    const number = bullet ? null : NUMBER.exec(line);
    const heading = bullet || number ? null : HEADING.exec(line);
    if (bullet || number) {
      flushParagraph();
      const type = bullet ? "ul" : "ol";
      if (list?.type !== type) {
        flushList();
        list = { type, items: [] };
      }
      list.items.push(parseInline((bullet ?? number)[1]));
    } else if (heading) {
      flushParagraph();
      flushList();
      blocks.push({ type: "h", inline: parseInline(heading[1]) });
    } else if (!line.trim()) {
      flushParagraph();
      flushList();
    } else {
      flushList();
      paragraph.push(line.trim());
    }
  }
  flushParagraph();
  flushList();
  return blocks;
}

// Plain text without Markdown markers, for captions where formatting is not shown.
export function stripMarkdown(source) {
  return parseMarkdown(source)
    .map(block => {
      const flat = inline => inline.map(part => part.v).join("");
      if (block.type === "p") return block.lines.map(flat).join("\n");
      if (block.type === "h") return flat(block.inline);
      return block.items.map(flat).join("\n");
    })
    .join("\n");
}

function appendInline(parent, parts) {
  for (const part of parts) {
    if (part.t === "text") {
      parent.append(document.createTextNode(part.v));
    } else {
      const node = document.createElement(part.t === "b" ? "strong" : part.t === "i" ? "em" : "code");
      node.textContent = part.v;
      parent.append(node);
    }
  }
}

export function renderMarkdown(source) {
  const fragment = document.createDocumentFragment();
  for (const block of parseMarkdown(source)) {
    if (block.type === "p") {
      const p = document.createElement("p");
      block.lines.forEach((parts, index) => {
        if (index) p.append(document.createElement("br"));
        appendInline(p, parts);
      });
      fragment.append(p);
    } else if (block.type === "h") {
      const p = document.createElement("p");
      const strong = document.createElement("strong");
      appendInline(strong, block.inline);
      p.append(strong);
      fragment.append(p);
    } else {
      const list = document.createElement(block.type);
      for (const item of block.items) {
        const li = document.createElement("li");
        appendInline(li, item);
        list.append(li);
      }
      fragment.append(list);
    }
  }
  return fragment;
}
