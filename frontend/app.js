/* RAG Engine — frontend logic (vanilla JS, no build step) */

const API = "/api";

const $ = (sel) => document.querySelector(sel);
const els = {
  dropzone: $("#dropzone"),
  fileInput: $("#file-input"),
  reindex: $("#reindex-btn"),
  docList: $("#doc-list"),
  statDocs: $("#stat-docs"),
  statChunks: $("#stat-chunks"),
  modelPill: $("#model-pill"),
  rerankPill: $("#rerank-pill"),
  question: $("#question"),
  topk: $("#topk"),
  wordCount: $("#word-count"),
  askBtn: $("#ask-btn"),
  result: $("#result"),
  answer: $("#answer"),
  grounding: $("#grounding"),
  sourcesWrap: $("#sources-wrap"),
  sources: $("#sources"),
  empty: $("#empty-state"),
  loader: $("#loader"),
  loaderText: $("#loader-text"),
  toast: $("#toast"),
};

/* ---------------- utilities ---------------- */
function toast(msg, isError = false) {
  els.toast.textContent = msg;
  els.toast.className = "toast" + (isError ? " error" : "");
  els.toast.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (els.toast.hidden = true), 3200);
}

function escapeHTML(s) {
  return s.replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

/* tiny markdown-lite renderer: paragraphs, bold, inline code, lists, and
   clickable [n] citation chips */
function renderAnswer(text) {
  const lines = escapeHTML(text).split(/\n/);
  let html = "";
  let inList = false, listTag = "ul";

  const inline = (s) => s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+?)`/g, "<code>$1</code>")
    .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (m, nums) =>
      nums.split(/\s*,\s*/).map((n) =>
        `<sup class="cite" data-src="${n}">[${n}]</sup>`).join(""));

  for (let raw of lines) {
    const line = raw.trim();
    const h = line.match(/^(#{1,6})\s+(.*)/);
    if (h) {
      if (inList) { html += `</${listTag}>`; inList = false; }
      const level = Math.min(h[1].length, 6);
      html += `<h${level}>${inline(h[2])}</h${level}>`;
      continue;
    }
    const ol = line.match(/^\d+\.\s+(.*)/);
    const ul = line.match(/^[-*]\s+(.*)/);
    if (ol || ul) {
      const tag = ol ? "ol" : "ul";
      if (!inList || listTag !== tag) {
        if (inList) html += `</${listTag}>`;
        listTag = tag; inList = true; html += `<${tag}>`;
      }
      html += `<li>${inline((ol || ul)[1])}</li>`;
    } else {
      if (inList) { html += `</${listTag}>`; inList = false; }
      if (line) html += `<p>${inline(line)}</p>`;
    }
  }
  if (inList) html += `</${listTag}>`;
  return html;
}

function extOf(name) {
  const i = name.lastIndexOf(".");
  return i >= 0 ? name.slice(i + 1).toUpperCase() : "DOC";
}

/* ---------------- API calls ---------------- */
async function api(path, opts = {}) {
  const res = await fetch(API + path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

async function loadHealth() {
  try {
    const h = await api("/health");
    els.modelPill.textContent = h.chat_model;
    els.rerankPill.textContent = h.reranker_enabled ? "rerank: on" : "rerank: off";
    if (!h.api_key_configured) {
      els.modelPill.textContent = "⚠ no API key";
      toast("Set GOOGLE_API_KEY in .env to enable the engine.", true);
    }
  } catch (e) {
    els.modelPill.textContent = "offline";
  }
}

async function loadDocuments() {
  try {
    const data = await api("/documents");
    els.statDocs.textContent = data.total_documents;
    els.statChunks.textContent = data.total_chunks;
    renderDocList(data.documents);
  } catch (e) {
    renderDocList([]);
  }
}

function renderDocList(docs) {
  els.docList.innerHTML = "";
  if (!docs.length) {
    els.docList.innerHTML = `<li class="doc-empty">No documents indexed yet.</li>`;
    return;
  }
  docs.forEach((d, i) => {
    const li = document.createElement("li");
    li.className = "doc-item";
    li.style.animationDelay = `${i * 35}ms`;
    li.innerHTML = `
      <span class="doc-ico">${extOf(d.file)}</span>
      <span class="doc-meta">
        <span class="doc-name" title="${escapeHTML(d.file)}">${escapeHTML(d.file)}</span>
        <span class="doc-sub">${d.chunks} chunks</span>
      </span>
      <button class="doc-del" title="Remove">&times;</button>`;
    li.querySelector(".doc-del").addEventListener("click", () => removeDoc(d.file));
    els.docList.appendChild(li);
  });
}

async function uploadFile(file) {
  const fd = new FormData();
  fd.append("file", file);
  showLoader(`Chunking & embedding ${file.name}…`);
  try {
    const r = await api("/upload", { method: "POST", body: fd });
    toast(`${r.status}: ${r.file} (${r.chunks} chunks)`);
    await loadDocuments();
  } catch (e) {
    toast(e.message, true);
  } finally {
    hideLoader();
  }
}

async function reindex() {
  showLoader("Re-scanning documents folder…");
  try {
    const r = await api("/ingest", { method: "POST" });
    const changed = r.results.filter((x) => x.status !== "skipped").length;
    toast(`Sync complete · ${changed} changed · ${r.total_documents} docs`);
    await loadDocuments();
  } catch (e) {
    toast(e.message, true);
  } finally {
    hideLoader();
  }
}

async function removeDoc(name) {
  try {
    await api(`/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
    toast(`Removed ${name}`);
    await loadDocuments();
  } catch (e) {
    toast(e.message, true);
  }
}

async function ask() {
  const question = els.question.value.trim();
  if (!question) { els.question.focus(); return; }

  els.askBtn.disabled = true;
  els.empty.hidden = true;
  els.result.hidden = true;
  showLoader("Retrieving · reranking · generating…");

  try {
    const body = JSON.stringify({
      question,
      top_k: parseInt(els.topk.value, 10) || undefined,
      word_count: parseInt(els.wordCount.value, 10) || undefined,
    });
    const r = await api("/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });
    renderResult(r);
  } catch (e) {
    toast(e.message, true);
    els.empty.hidden = false;
  } finally {
    hideLoader();
    els.askBtn.disabled = false;
  }
}

/* ---------------- rendering ---------------- */
function renderResult(r) {
  els.answer.innerHTML = renderAnswer(r.answer);

  els.grounding.className = "grounding " + (r.used_documents ? "docs" : "general");
  els.grounding.textContent = r.used_documents
    ? "grounded in documents"
    : "general knowledge";

  if (r.sources && r.sources.length) {
    els.sources.innerHTML = "";
    r.sources.forEach((s) => {
      const card = document.createElement("div");
      card.className = "source-card";
      card.id = `src-${s.index}`;
      card.innerHTML = `
        <div class="src-head">
          <span class="src-num">${s.index}</span>
          <span class="src-doc">${escapeHTML(s.document)}</span>
          ${s.location ? `<span class="src-loc">${escapeHTML(s.location)}</span>` : ""}
        </div>
        <div class="src-snip">${escapeHTML(s.snippet)}</div>
        ${s.score != null ? `<div class="src-score">relevance ${s.score}</div>` : ""}`;
      els.sources.appendChild(card);
    });
    els.sourcesWrap.hidden = false;
  } else {
    els.sourcesWrap.hidden = true;
  }

  // wire citation chips -> scroll to source card
  els.answer.querySelectorAll(".cite").forEach((chip) => {
    chip.addEventListener("click", () => {
      const card = document.getElementById(`src-${chip.dataset.src}`);
      if (card) {
        card.scrollIntoView({ behavior: "smooth", block: "center" });
        card.classList.remove("flash");
        void card.offsetWidth; // restart animation
        card.classList.add("flash");
      }
    });
  });

  els.result.hidden = false;
}

function showLoader(text) {
  els.loaderText.textContent = text;
  els.loader.hidden = false;
  els.empty.hidden = true;
}
function hideLoader() { els.loader.hidden = true; }

/* ---------------- events ---------------- */
els.dropzone.addEventListener("click", () => els.fileInput.click());
els.dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); }
});
els.fileInput.addEventListener("change", (e) => {
  if (e.target.files[0]) uploadFile(e.target.files[0]);
  e.target.value = "";
});
["dragenter", "dragover"].forEach((ev) =>
  els.dropzone.addEventListener(ev, (e) => {
    e.preventDefault(); els.dropzone.classList.add("drag");
  }));
["dragleave", "drop"].forEach((ev) =>
  els.dropzone.addEventListener(ev, (e) => {
    e.preventDefault(); els.dropzone.classList.remove("drag");
  }));
els.dropzone.addEventListener("drop", (e) => {
  if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
});

els.reindex.addEventListener("click", reindex);
els.askBtn.addEventListener("click", ask);
els.question.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(); }
});

/* ---------------- init ---------------- */
loadHealth();
loadDocuments();
