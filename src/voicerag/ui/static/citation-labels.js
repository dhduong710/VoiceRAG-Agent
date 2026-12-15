// Display-only labels for the current 11-document corpus; preserve original IDs.
const labels = new Map(Object.entries({
  "doc_dl_l01_2e2da12e818bc8cc": "L1 · Introduction to Deep Learning",
  "doc_dl_l02_6c1cee7ebb13980f": "L2 · Convolutional Networks",
  "doc_dl_l04_ecfd7f75c44b3ae8": "L4 · Training Neural Networks",
  "doc_dl_l05_f2c4eb5a2c036e36": "L5 · Training Neural Networks (2)",
  "doc_dl_l06_56c470b0624c6fbc": "L6 · Hardware and Software",
  "doc_dl_l07_9ab645c0ee495352": "L7 · Object Detection",
  "doc_dl_l08_992905d0e54e8830": "L8 · Recurrent Neural Networks",
  "doc_dl_l09_e639671067e3d0bd": "L9 · Neural Machine Translation",
  "doc_dl_l10_950a7e61d8ef2abe": "L10 · Semantic Segmentation",
  "doc_dl_l11_6e90cd63b69f132b": "L11 · NLP and Word Embeddings",
  "doc_dl_l12_b811499ea3a3e6c5": "L12 · Generative Models"
}));
export function citationLabel(citation) {
  const name = labels.get(citation.doc_id) ?? citation.doc_id ?? "Tài liệu";
  return [name, citation.page > 0 ? "Trang " + citation.page : ""].filter(Boolean).join(" · ");
}
