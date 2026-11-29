const $ = (id) => document.getElementById(id);
const chat = $("chat"), input = $("input"), form = $("composer"), sendBtn = $("send");
let controller = null;

// ── Setup ──────────────────────────────────────────
async function loadMeta() {
  try {
    const meta = await (await fetch("/api/meta")).json();
    const models = meta.models.length ? meta.models : [meta.default_model];
    $("model").innerHTML = models.map((m) =>
      `<option ${m === meta.default_model ? "selected" : ""}>${esc(m)}</option>`).join("");
    $("chapter").innerHTML += meta.chapters.map((c) =>
      `<option value="${c.number}">${c.number}. ${esc(c.title)}</option>`).join("");
    $("ctype").innerHTML += meta.content_types.map((t) =>
      `<option>${esc(t)}</option>`).join("");

    const status = $("status");
    if (meta.models.length) {
      status.textContent = "● Ollama connected";
      status.className = "status ok";
    } else {
      status.textContent = "● Ollama not reachable";
      status.className = "status err";
    }
  } catch {
    $("status").textContent = "● Server error";
    $("status").className = "status err";
  }
}

// ── Tiny markdown renderer ─────────────────────────
function esc(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function inline(s) {
  return esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
}

function renderMarkdown(text) {
  const out = [];
  const lines = text.split("\n");
  let list = null, para = [];

  const flushPara = () => { if (para.length) { out.push(`<p>${inline(para.join(" "))}</p>`); para = []; } };
  const closeList = () => { if (list) { out.push(`</${list}>`); list = null; } };

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    if (line.trim().startsWith("```")) {
      flushPara(); closeList();
      const code = [];
      while (++i < lines.length && !lines[i].trim().startsWith("```")) code.push(lines[i]);
      out.push(`<pre><code>${esc(code.join("\n"))}</code></pre>`);
      continue;
    }

    const h = line.match(/^(#{1,4})\s+(.*)/);
    const ul = line.match(/^\s*[-*]\s+(.*)/);
    const ol = line.match(/^\s*\d+[.)]\s+(.*)/);

    if (h) {
      flushPara(); closeList();
      out.push(`<h4>${inline(h[2])}</h4>`);
    } else if (ul || ol) {
      flushPara();
      const type = ul ? "ul" : "ol";
      if (list !== type) { closeList(); out.push(`<${type}>`); list = type; }
      out.push(`<li>${inline((ul || ol)[1])}</li>`);
    } else if (!line.trim()) {
      flushPara(); closeList();
    } else if (list && /^\s{2,}/.test(line)) {
      out[out.length - 1] = out[out.length - 1].replace(/<\/li>$/, ` ${inline(line.trim())}</li>`);
    } else {
      closeList();
      para.push(line.trim());
    }
  }
  flushPara(); closeList();
  return out.join("\n");
}

// ── Chat ───────────────────────────────────────────
function addMessage(role, html) {
  $("empty")?.remove();
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.innerHTML = html;
  chat.appendChild(el);
  chat.scrollTop = chat.scrollHeight;
  return el;
}

function setBusy(busy) {
  sendBtn.textContent = busy ? "Stop" : "Send";
  sendBtn.classList.toggle("stop", busy);
}

const LOADER_HTML = `
  <div class="loader">
    <div class="loader-head">
      <span class="typing"><i></i><i></i><i></i></span>
      <span class="stage">Searching the book</span>
      <span class="elapsed">0s</span>
    </div>
    <div class="skeleton"><i></i><i></i><i></i></div>
  </div>`;

// Shown while waiting for the first token; CPU models spend most time reading context.
function startLoader(bot) {
  const stageEl = bot.querySelector(".stage");
  const elapsedEl = bot.querySelector(".elapsed");
  const t0 = performance.now();
  let found = null;

  const tick = () => {
    const s = Math.floor((performance.now() - t0) / 1000);
    elapsedEl.textContent = `${s}s`;
    if (found === null) return;
    stageEl.textContent =
      s < 10 ? `Found ${found} relevant section${found === 1 ? "" : "s"} — sending to ${$("model").value}`
      : s < 35 ? "Model is reading the book excerpts"
      : "Composing the answer";
  };
  const timer = setInterval(tick, 500);

  return {
    sourcesFound(n) { found = n; tick(); },
    stop() { clearInterval(timer); bot.querySelector(".loader")?.remove(); },
  };
}

async function ask(question) {
  addMessage("user", esc(question));
  const bot = addMessage("bot", `<div class="answer">${LOADER_HTML}</div><div class="meta" hidden></div>`);
  const answerEl = bot.querySelector(".answer");
  const metaEl = bot.querySelector(".meta");
  const loader = startLoader(bot);

  controller = new AbortController();
  setBusy(true);
  bot.classList.add("streaming");
  const started = performance.now();
  let text = "", sources = [];

  try {
    const res = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        question,
        model: $("model").value,
        top_k: Number($("topk").value) || 5,
        chapter: $("chapter").value,
        content_type: $("ctype").value,
      }),
    });
    if (!res.ok) throw new Error((await res.json()).error || res.statusText);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();

      for (const line of lines) {
        if (!line.trim()) continue;
        const ev = JSON.parse(line);
        if (ev.type === "sources") {
          sources = ev.sources;
          loader.sourcesFound(sources.length);
        } else if (ev.type === "token") {
          loader.stop();
          text += ev.text;
          answerEl.innerHTML = renderMarkdown(text);
        } else if (ev.type === "error") {
          loader.stop();
          bot.classList.add("error");
          answerEl.textContent = ev.message;
        }
      }
      const nearBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 120;
      if (nearBottom) chat.scrollTop = chat.scrollHeight;
    }
  } catch (err) {
    loader.stop();
    if (err.name === "AbortError") {
      answerEl.innerHTML = renderMarkdown(text) + `<p class="stopped"><em>(stopped)</em></p>`;
    } else {
      bot.classList.add("error");
      answerEl.textContent = `Request failed: ${err.message}`;
    }
  } finally {
    loader.stop();
    bot.classList.remove("streaming");
    controller = null;
    setBusy(false);
    const secs = ((performance.now() - started) / 1000).toFixed(1);
    const seen = new Set();
    const chips = sources.filter((s) => {
      const key = `${s.chapter_number}-${s.section_number}`;
      return !seen.has(key) && seen.add(key);
    }).map((s) =>
      `<span class="chip" title="${esc(s.chapter)} — ${esc(s.section)} (${esc(s.content_type)})">` +
      `Ch${s.chapter_number} §${esc(s.section_number)} · pp. ${s.page_start}–${s.page_end}</span>`);
    metaEl.innerHTML = (chips.length ? `📚 ${chips.join("")}` : "") + `<span>· ${secs}s</span>`;
    metaEl.hidden = false;
    input.focus();
  }
}

// ── Events ─────────────────────────────────────────
form.addEventListener("submit", (e) => {
  e.preventDefault();
  if (controller) { controller.abort(); return; }
  const q = input.value.trim();
  if (!q) return;
  input.value = "";
  input.style.height = "auto";
  ask(q);
});

input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
});

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
});

document.querySelectorAll(".suggestions button").forEach((b) =>
  b.addEventListener("click", () => { if (!controller) ask(b.textContent); }));

loadMeta();
