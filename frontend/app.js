/* ============================================================
   DeutschPilot — Unified AI German Studio
   Persistent SQLite Chat History + Opt-in Cross-Chat Memory
   Light: Serene Daylight Sky Glass  |  Dark: Cosmic Violet + Lime
   ============================================================ */

const THEME_KEY = "deutschpilot-theme";
const BG_KEY = "deutschpilot-bg";
const MEMORY_KEY = "deutschpilot-memory";
const COUNT_KEY = "deutschpilot-today-v2";

const BACKGROUNDS = [
  { id: "meadow",  label: "Meadow Sky",   thumb: 'url("backgrounds/meadow.jpg") center bottom / cover' },
  { id: "shelf",   label: "Cozy Shelf",   thumb: 'url("backgrounds/shelf.jpg") center / cover' },
  { id: "lantern", label: "Soft Lantern", thumb: 'url("backgrounds/lantern-blur.jpg") center / cover' },
  { id: "bokeh",   label: "Night Bokeh",  thumb: 'url("backgrounds/night-bokeh.jpg") center / cover' },
  { id: "aurora",  label: "Aurora Glass", thumb: 'linear-gradient(135deg,#8b5cf6,#38bdf8,#f472b6)' },
  { id: "alpine",  label: "Alpine Dawn",  thumb: 'linear-gradient(180deg,#5c8fa8,#9dc0d0,#eddccf)' },
];

const TOOLS = [
  { label: "Dativ",     icon: "🧭", bg: "linear-gradient(135deg,#38bdf8,#6366f1)", q: "Dativ Pronomen" },
  { label: "Akkusativ", icon: "🎯", bg: "linear-gradient(135deg,#60a5fa,#2563eb)", q: "Akkusativ Artikel" },
  { label: "Compare",   icon: "⚖️", bg: "linear-gradient(135deg,#a78bfa,#ec4899)", q: "What is the difference between dative and accusative?" },
  { label: "Verbs",     icon: "⚡", bg: "linear-gradient(135deg,#34d399,#059669)", q: "How do you conjugate sein?" },
  { label: "Clock",     icon: "🕒", bg: "linear-gradient(135deg,#fbbf24,#f97316)", q: "How do I tell the time in German?" },
  { label: "Pronouns",  icon: "🧩", bg: "linear-gradient(135deg,#f472b6,#8b5cf6)", q: "Explain German personal pronouns." },
];

const EXPLORE = [
  { title: "obwohl vs trotzdem", sub: "Contrast & word order",   icon: "🔗", q: "What is the difference between obwohl and trotzdem?" },
  { title: "Konjunktiv II",      sub: "Polite wishes & requests", icon: "💫", q: "Explain Konjunktiv II for polite requests and wishes" },
  { title: "Relative clauses",   sub: "Linking nouns naturally",  icon: "💬", q: "How do relative clauses (Relativsätze) work?" },
];

const REFS = [
  { title: "Dative Personal Pronouns",    sub: "mir, dir, ihm, ihr, ihm, uns, euch, ihnen, Ihnen", icon: "🧭", bg: "linear-gradient(135deg,#38bdf8,#6366f1)", q: "Dativ Pronomen" },
  { title: "Accusative Personal Pronouns", sub: "mich, dich, ihn, sie, es, uns, euch, sie, Sie",   icon: "🎯", bg: "linear-gradient(135deg,#60a5fa,#2563eb)", q: "Personalpronomen im Akkusativ" },
  { title: "Dative Articles",              sub: "dem, der, dem, den (+ -n plural)",                 icon: "📘", bg: "linear-gradient(135deg,#818cf8,#7c3aed)", q: "Dativ Artikel" },
  { title: "Accusative Articles",          sub: "den/einen, die/eine, das/ein, die",                icon: "📗", bg: "linear-gradient(135deg,#34d399,#059669)", q: "Akkusativ Artikel" },
  { title: "Dativ vs Akkusativ",           sub: "Complete side-by-side comparison table",           icon: "⚖️", bg: "linear-gradient(135deg,#f472b6,#8b5cf6)", q: "What is the difference between dative and accusative?" },
  { title: "All Personal Pronouns",        sub: "Nominative, Accusative & Dative overview",         icon: "🧩", bg: "linear-gradient(135deg,#fb923c,#ec4899)", q: "Explain German personal pronouns." },
  { title: "Telling the Time",             sub: "Everyday halb/Viertel + official 24-hour clock",   icon: "🕒", bg: "linear-gradient(135deg,#fbbf24,#f97316)", q: "How do I tell the time in German?" },
  { title: "Conjugate sein",               sub: "Full present tense + Perfekt form",                icon: "⚡", bg: "linear-gradient(135deg,#2dd4bf,#0ea5e9)", q: "How do you conjugate sein?" },
];

const RESPONSE_STYLES = [
  { id: "quick",    label: "Quick response", desc: "Direct, concise answer",        prefix: "" },
  { id: "simple",   label: "Explain simply", desc: "Step-by-step beginner phrasing", prefix: "Explain simply: " },
  { id: "examples", label: "With examples",  desc: "3 natural German sentences",    prefix: "Give 3 natural German examples of: " },
  { id: "quiz",     label: "Quiz mode",      desc: "Test yourself with practice",   prefix: "Quiz me on " },
];

// DOM Refs
const appShell = document.querySelector(".app-shell");
const sidebar = document.getElementById("history-sidebar");
const backdrop = document.getElementById("sidebar-backdrop");
const toggleSidebarBtn = document.getElementById("toggle-sidebar");
const closeSidebarBtn = document.getElementById("close-sidebar");
const sideNewChatBtn = document.getElementById("side-new-chat");
const historySearch = document.getElementById("history-search");
const historyListEl = document.getElementById("chat-history-list");
const clearHistoryBtn = document.getElementById("clear-history");
const memoryToggle = document.getElementById("memory-toggle");
const memoryBadge = document.getElementById("memory-badge");

const canvas = document.getElementById("canvas");
const chat = document.getElementById("chat");
const heroComposerSlot = document.getElementById("hero-composer-slot");
const composerDock = document.getElementById("composer-dock");
const form = document.getElementById("form");
const input = document.getElementById("input");
const sendBtn = document.getElementById("send");
const stopBtn = document.getElementById("stop");
const clearBtn = document.getElementById("clear-btn");
const styleDropdown = document.getElementById("style-dropdown");
const styleToggle = document.getElementById("style-toggle");
const styleMenu = document.getElementById("style-menu");
const styleLabel = document.getElementById("style-label");
const themeToggle = document.getElementById("theme-toggle");
const themeIcon = document.getElementById("theme-icon");
const themeLabel = document.getElementById("theme-label");
const bgDropdown = document.getElementById("bg-dropdown");
const bgToggle = document.getElementById("bg-toggle");
const bgMenu = document.getElementById("bg-menu");
const bgGrid = document.getElementById("bg-grid");
const newChatBtn = document.getElementById("new-chat");
const brandHome = document.getElementById("brand-home");
const mobFab = document.getElementById("mob-fab");
const recentList = document.getElementById("recent-list");
const todayCountEl = document.getElementById("today-count");

const history = [];
let activeChatId = null;
let savedChats = [];
let styleIdx = 0;
let controller = null;
let searchTimer = null;

const isMobile = () => window.matchMedia("(max-width: 820px)").matches;

function el(tag, className = "", text = "") {
  const n = document.createElement(tag);
  if (className) n.className = className;
  if (text) n.textContent = text;
  return n;
}

// Theme
const welcomeScreen = document.getElementById("welcome-screen");
const tapStartBtn = document.getElementById("tap-start");
const signoutBtn = document.getElementById("signout-btn");
const welcomeThemeToggle = document.getElementById("welcome-theme-toggle");
const welcomeThemeIcon = document.getElementById("welcome-theme-icon");
const welcomeThemeLabel = document.getElementById("welcome-theme-label");

function applyTheme(theme) {
  const mode = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", mode);
  const icon = mode === "dark" ? "☀️" : "🌙";
  const label = mode === "dark" ? "Light" : "Dark";
  themeIcon.textContent = icon;
  themeLabel.textContent = label;
  if (welcomeThemeIcon) welcomeThemeIcon.textContent = icon;
  if (welcomeThemeLabel) welcomeThemeLabel.textContent = label;
  try { localStorage.setItem(THEME_KEY, mode); } catch {}
}

if (welcomeThemeToggle) {
  welcomeThemeToggle.onclick = () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
  };
}

if (tapStartBtn && welcomeScreen) {
  let alreadyEntered = false;
  try { alreadyEntered = sessionStorage.getItem("deutschpilot-entered") === "1"; } catch {}
  if (alreadyEntered) {
    document.body.classList.remove("welcome-active");
    welcomeScreen.hidden = true;
  }

  tapStartBtn.onclick = () => {
    try { sessionStorage.setItem("deutschpilot-entered", "1"); } catch {}
    document.body.classList.remove("welcome-active");
    welcomeScreen.classList.add("is-leaving");
    setTimeout(() => {
      welcomeScreen.hidden = true;
      input.focus();
    }, 360);
  };
}

if (signoutBtn && welcomeScreen) {
  signoutBtn.onclick = () => {
    try { sessionStorage.removeItem("deutschpilot-entered"); } catch {}
    if (typeof closeMobileDrawer === "function") closeMobileDrawer();
    welcomeScreen.classList.remove("is-leaving");
    welcomeScreen.hidden = false;
    document.body.classList.add("welcome-active");
  };
}
function initTheme() {
  let saved = null;
  try { saved = localStorage.getItem(THEME_KEY); } catch {}
  if (saved === "dark" || saved === "light") applyTheme(saved);
  else applyTheme(window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}

// Background preferences
let activeBg = "meadow";
function applyBackground(id) {
  const valid = BACKGROUNDS.some(b => b.id === id) ? id : "meadow";
  activeBg = valid;
  document.documentElement.setAttribute("data-bg", valid);
  try { localStorage.setItem(BG_KEY, valid); } catch {}
  renderBgGrid();
}
function initBackground() {
  let saved = null;
  try { saved = localStorage.getItem(BG_KEY); } catch {}
  applyBackground(saved || "meadow");
}
function setBgMenuOpen(open) {
  bgMenu.hidden = !open;
  bgToggle.setAttribute("aria-expanded", String(open));
}
function renderBgGrid() {
  bgGrid.replaceChildren();
  for (const bg of BACKGROUNDS) {
    const active = bg.id === activeBg;
    const btn = el("button", `bg-swatch${active ? " active" : ""}`);
    btn.type = "button";
    btn.setAttribute("role", "menuitemradio");
    btn.setAttribute("aria-checked", String(active));
    const thumb = el("div", "bg-thumb");
    thumb.style.background = bg.thumb;
    const row = el("div", "bg-swatch-row");
    row.append(el("span", "", bg.label), el("span", "bg-check", active ? "✓" : ""));
    btn.append(thumb, row);
    btn.onclick = (e) => {
      e.stopPropagation();
      applyBackground(bg.id);
    };
    bgGrid.appendChild(btn);
  }
}

// Memory toggle
function applyMemory(on) {
  memoryToggle.checked = Boolean(on);
  memoryBadge.hidden = !on;
  try { localStorage.setItem(MEMORY_KEY, on ? "1" : "0"); } catch {}
}
function initMemory() {
  try { applyMemory(localStorage.getItem(MEMORY_KEY) === "1"); } catch { applyMemory(false); }
}

// Sidebar open / collapse
function closeMobileDrawer() {
  sidebar.classList.remove("mobile-open");
  backdrop.hidden = true;
}
function toggleSidebar() {
  if (isMobile()) {
    const open = !sidebar.classList.contains("mobile-open");
    sidebar.classList.toggle("mobile-open", open);
    backdrop.hidden = !open;
  } else {
    appShell.classList.toggle("sidebar-collapsed");
  }
}

// Greeting & Today count
function setGreeting() {
  const h = new Date().getHours();
  const hi = h < 12 ? "Guten Morgen!" : h < 18 ? "Guten Tag!" : "Guten Abend!";
  document.getElementById("greeting").innerHTML = `${hi}<br>What’s on your mind?`;
}
function todayKey() { return new Date().toISOString().slice(0, 10); }
function bumpCount() {
  let s = { day: todayKey(), count: 0 };
  try {
    const raw = JSON.parse(localStorage.getItem(COUNT_KEY) || "null");
    if (raw && raw.day === todayKey()) s = raw;
  } catch {}
  s.count += 1;
  try { localStorage.setItem(COUNT_KEY, JSON.stringify(s)); } catch {}
  todayCountEl.textContent = `${s.count} today`;
}
function renderTodayCount() {
  try {
    const raw = JSON.parse(localStorage.getItem(COUNT_KEY) || "null");
    todayCountEl.textContent = `${raw && raw.day === todayKey() ? raw.count : 0} today`;
  } catch { todayCountEl.textContent = "0 today"; }
}

function relativeTime(iso) {
  if (!iso) return "";
  const mins = Math.floor((Date.now() - new Date(iso).getTime()) / 60000);
  if (mins < 1) return "Just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return new Date(iso).toLocaleDateString([], { month: "short", day: "numeric" });
}

// Backend Chat History API
async function refreshHistory(query = "") {
  try {
    const url = query ? `/api/chats?q=${encodeURIComponent(query)}` : "/api/chats";
    const res = await fetch(url);
    if (!res.ok) return;
    const data = await res.json();
    savedChats = data.chats || [];
    renderHistorySidebar();
    if (!query) renderJumpBackIn();
  } catch {}
}

function renderHistorySidebar() {
  historyListEl.replaceChildren();
  if (!savedChats.length) {
    historyListEl.appendChild(el("div", "history-empty", historySearch.value.trim() ? "No matching chats." : "No saved chats yet."));
    return;
  }
  for (const item of savedChats) {
    const wrap = el("div", `history-item${item.id === activeChatId ? " active" : ""}`);
    const open = el("button", "history-open");
    open.type = "button";
    open.append(
      el("div", "history-title", item.title || "Untitled chat"),
      el("div", "history-meta", `${relativeTime(item.updated_at)} · ${item.message_count} msg`),
    );
    open.onclick = () => !controller && openSavedChat(item.id);

    const del = el("button", "history-del", "×");
    del.type = "button";
    del.title = "Delete chat";
    del.onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/chats/${item.id}`, { method: "DELETE" });
      if (activeChatId === item.id) startFresh();
      refreshHistory(historySearch.value.trim());
    };
    wrap.append(open, del);
    historyListEl.appendChild(wrap);
  }
}

function renderJumpBackIn() {
  recentList.replaceChildren();
  const top = savedChats.slice(0, 3);
  if (top.length) {
    for (const item of top) {
      const row = el("button", "bento-row");
      row.type = "button";
      const body = el("div", "bento-row-body");
      body.append(el("div", "bento-row-title", item.title), el("div", "bento-row-sub", relativeTime(item.updated_at)));
      row.append(el("div", "bento-row-ic", "💬"), body, el("span", "bento-row-arrow", "›"));
      row.onclick = () => !controller && openSavedChat(item.id);
      recentList.appendChild(row);
    }
    return;
  }
  const fallback = [
    { q: "Was ist der Dativ?", t: "Starter" },
    { q: "How do I introduce myself in German?", t: "Starter" },
    { q: "Explain Perfekt with sein vs haben", t: "Starter" },
  ];
  for (const item of fallback) {
    const row = el("button", "bento-row");
    row.type = "button";
    const body = el("div", "bento-row-body");
    body.append(el("div", "bento-row-title", item.q), el("div", "bento-row-sub", item.t));
    row.append(el("div", "bento-row-ic", "💬"), body, el("span", "bento-row-arrow", "›"));
    row.onclick = () => !controller && ask(item.q);
    recentList.appendChild(row);
  }
}

async function openSavedChat(chatId) {
  try {
    const res = await fetch(`/api/chats/${chatId}`);
    if (!res.ok) return;
    const data = await res.json();
    activeChatId = data.id;
    history.length = 0;
    chat.replaceChildren();

    let lastUserQ = "";
    for (const m of data.messages || []) {
      history.push({ role: m.role, content: m.content });
      if (m.role === "user") {
        lastUserQ = m.content;
        appendUser(m.content);
      } else {
        const ui = appendBot();
        renderMarkdown(ui.body, m.content);
        const meta = m.meta || {};
        renderToolbar(
          ui.toolbar,
          m.content,
          { total_s: meta.total_s },
          {
            route: meta.route || "llm",
            sources: meta.sources || [],
            lowConfidence: Boolean(meta.low_confidence),
            threshold: meta.cosine_threshold ?? 0.20,
            memoryUsed: meta.memory_used || 0,
          },
          lastUserQ,
        );
      }
    }
    switchView("chat");
    closeMobileDrawer();
    renderHistorySidebar();
  } catch {}
}

// Render home grids
function renderTools() {
  const grid = document.getElementById("tool-grid");
  grid.replaceChildren();
  for (const t of TOOLS) {
    const btn = el("button", "tool-tile");
    btn.type = "button";
    const ic = el("div", "tool-tile-ic", t.icon);
    ic.style.background = t.bg;
    btn.append(ic, el("span", "", t.label));
    btn.onclick = () => !controller && ask(t.q);
    grid.appendChild(btn);
  }
}
function renderExplore() {
  const list = document.getElementById("explore-list");
  list.replaceChildren();
  for (const e of EXPLORE) {
    const row = el("button", "bento-row");
    row.type = "button";
    const body = el("div", "bento-row-body");
    body.append(el("div", "bento-row-title", e.title), el("div", "bento-row-sub", e.sub));
    row.append(el("div", "bento-row-ic", e.icon), body, el("span", "bento-row-arrow", "›"));
    row.onclick = () => !controller && ask(e.q);
    list.appendChild(row);
  }
}
function renderRefs() {
  const grid = document.getElementById("ref-grid");
  grid.replaceChildren();
  for (const r of REFS) {
    const c = el("button", "ref-card");
    c.type = "button";
    const ic = el("div", "ref-ic", r.icon);
    ic.style.background = r.bg;
    const body = el("div");
    body.append(el("div", "ref-title", r.title), el("div", "ref-sub", r.sub));
    c.append(ic, body);
    c.onclick = () => !controller && ask(r.q);
    grid.appendChild(c);
  }
}

function switchView(view) {
  document.querySelectorAll(".view").forEach(v => v.classList.toggle("active", v.id === `view-${view}`));
  document.querySelectorAll(".seg-btn, .mob-btn").forEach(b => b.classList.toggle("active", b.dataset.view === view));
  if (view === "home") {
    heroComposerSlot.appendChild(form);
    composerDock.hidden = true;
  } else {
    composerDock.appendChild(form);
    composerDock.hidden = false;
  }
  canvas.scrollTop = view === "chat" ? canvas.scrollHeight : 0;
}

// Safe Markdown renderer
function appendInline(parent, text) {
  for (const part of text.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g)) {
    if (!part) continue;
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) parent.appendChild(el("strong", "", part.slice(2, -2)));
    else if (part.startsWith("*") && part.endsWith("*") && part.length > 2) parent.appendChild(el("em", "", part.slice(1, -1)));
    else if (part.startsWith("`") && part.endsWith("`") && part.length > 2) parent.appendChild(el("code", "", part.slice(1, -1)));
    else parent.appendChild(document.createTextNode(part));
  }
}
const parseRow = l => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map(c => c.trim());
const isSep = l => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(l);

function renderMarkdown(container, text) {
  container.replaceChildren();
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }
    if (line.includes("|") && i + 1 < lines.length && isSep(lines[i + 1])) {
      const wrap = el("div", "table-wrap"), table = el("table"), thead = el("thead"), hr = el("tr");
      parseRow(line).forEach(c => { const th = el("th"); appendInline(th, c); hr.appendChild(th); });
      thead.appendChild(hr); table.appendChild(thead);
      const tbody = el("tbody"); i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        const tr = el("tr");
        parseRow(lines[i]).forEach(c => { const td = el("td"); appendInline(td, c); tr.appendChild(td); });
        tbody.appendChild(tr); i++;
      }
      table.appendChild(tbody); wrap.appendChild(table); container.appendChild(wrap); continue;
    }
    const h = line.match(/^(#{1,3})\s+(.+)$/);
    if (h) { const n = el(h[1].length === 1 ? "h2" : "h3"); appendInline(n, h[2]); container.appendChild(n); i++; continue; }
    if (/^\s*[-*•]\s+/.test(line)) {
      const ul = el("ul");
      while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) {
        const li = el("li"); appendInline(li, lines[i].replace(/^\s*[-*•]\s+/, "")); ul.appendChild(li); i++;
      }
      container.appendChild(ul); continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const ol = el("ol");
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        const li = el("li"); appendInline(li, lines[i].replace(/^\s*\d+\.\s+/, "")); ol.appendChild(li); i++;
      }
      container.appendChild(ol); continue;
    }
    const para = [];
    while (i < lines.length && lines[i].trim() && !lines[i].match(/^(#{1,3})\s+/) && !/^\s*[-*•]\s+/.test(lines[i]) && !/^\s*\d+\.\s+/.test(lines[i]) && !(lines[i].includes("|") && i + 1 < lines.length && isSep(lines[i + 1]))) {
      para.push(lines[i]); i++;
    }
    const p = el("p"); appendInline(p, para.join(" ")); container.appendChild(p);
  }
}

function setBusy(busy) {
  sendBtn.hidden = busy;
  stopBtn.hidden = !busy;
  input.disabled = busy;
  if (!busy) input.focus();
}

function appendUser(q) {
  const row = el("div", "chat-row user");
  row.appendChild(el("div", "bubble-user", q));
  chat.appendChild(row);
  canvas.scrollTop = canvas.scrollHeight;
}

function appendBot() {
  const row = el("div", "chat-row bot");
  row.appendChild(el("div", "bot-avatar"));
  const wrap = el("div", "bubble-bot-wrap");
  const bubble = el("div", "bubble-bot");
  const err = el("div", "err"), status = el("div", "status"), body = el("div", "msg-body");
  bubble.append(err, status, body);
  const toolbar = el("div", "bot-toolbar");
  wrap.append(bubble, toolbar);
  row.appendChild(wrap);
  chat.appendChild(row);
  canvas.scrollTop = canvas.scrollHeight;
  return { row, err, status, body, toolbar };
}

function renderToolbar(toolbar, text, done, meta, originalQ) {
  toolbar.replaceChildren();

  if (meta.memoryUsed > 0) {
    toolbar.appendChild(el("span", "badge badge-ok", `🧠 ${meta.memoryUsed} recalled`));
  }

  if (meta.lowConfidence) {
    toolbar.appendChild(el("span", "badge badge-warn", "Low match"));
  }

  
  if (text) {
    const copy = el("button", "tool-btn");
    copy.type = "button";
    copy.title = "Copy";
    copy.setAttribute("aria-label", "Copy");

    const copyIcon = () => `
      <svg viewBox="0 0 24 24" width="17" height="17"
           fill="none" stroke="currentColor" stroke-width="2"
           stroke-linecap="round" stroke-linejoin="round"
           aria-hidden="true">
        <rect x="8" y="8" width="13" height="13" rx="2"/>
        <path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"/>
      </svg>`;

    copy.innerHTML = copyIcon();

    copy.onclick = async () => {
      await navigator.clipboard.writeText(text);
      copy.innerHTML = "✓";
      copy.title = "Copied!";
      copy.setAttribute("aria-label", "Copied!");
      setTimeout(() => {
        copy.innerHTML = copyIcon();
        copy.title = "Copy";
        copy.setAttribute("aria-label", "Copy");
      }, 1400);
    };

    const ex = el("button", "tool-btn", "Another example");
    ex.type = "button";
    ex.onclick = () => !controller && ask(`Give another example of: ${originalQ}`);

    const listen = el("button", "tool-btn", "🔊 Pronounce");
    listen.type = "button";
    listen.onclick = () => openVoiceModal();

    toolbar.append(copy, ex, listen);
  }
}

async function ask(question) {
  switchView("chat");
  closeMobileDrawer();
  bumpCount();
  appendUser(question);
  const ui = appendBot();

  let text = "", waiting = "Thinking…", problem = "";
  const meta = { route: "", sources: [], lowConfidence: false, threshold: 0.20, memoryUsed: 0 };
  controller = new AbortController();
  setBusy(true);
  const t0 = Date.now();
  const timer = setInterval(() => { if (!text && waiting) ui.status.textContent = `${waiting} ${Math.round((Date.now() - t0) / 1000)}s`; }, 500);
  ui.status.textContent = `${waiting} 0s`;

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        history: history.slice(-6),
        chat_id: activeChatId,
        use_memory: memoryToggle.checked,
      }),
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(`Server error ${res.status}`);
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop();
      for (const raw of events) {
        if (!raw.startsWith("data: ")) continue;
        const e = JSON.parse(raw.slice(6));
        if (e.type === "meta") {
          if (e.chat_id) activeChatId = e.chat_id;
          meta.route = e.route || "";
          meta.sources = e.sources || [];
          meta.lowConfidence = Boolean(e.low_confidence);
          meta.threshold = e.cosine_threshold ?? 0.20;
          meta.memoryUsed = e.memory_used || 0;
          waiting = e.route === "llm" ? "Writing answer…" : "";
          if (!waiting) ui.status.textContent = "";
        } else if (e.type === "queued") {
          waiting = `Queued (${e.ahead} ahead)…`;
        } else if (e.type === "token") {
          if (!text) { ui.status.textContent = ""; }
          text += e.text;
          renderMarkdown(ui.body, text);
        } else if (e.type === "error") {
          problem = e.message; waiting = ""; ui.status.textContent = ""; ui.err.textContent = problem;
        } else if (e.type === "done") {
          renderToolbar(ui.toolbar, text, e, meta, question);
        }
        canvas.scrollTop = canvas.scrollHeight;
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      if (!text) ui.row.remove(); else ui.toolbar.appendChild(el("span", "source-chip", "Stopped"));
    } else {
      ui.status.textContent = ""; ui.err.textContent = "Could not reach the tutor: " + err.message;
    }
  } finally {
    clearInterval(timer);
    controller = null;
    setBusy(false);
    refreshHistory(historySearch.value.trim());
  }

  if (text && !problem) history.push({ role: "user", content: question }, { role: "assistant", content: text });
}

function startFresh() {
  if (controller) return;
  activeChatId = null;
  history.length = 0;
  chat.replaceChildren();
  switchView("home");
  closeMobileDrawer();
  renderHistorySidebar();
  input.value = "";
  input.focus();
}

// Events
document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => switchView(b.dataset.view));
document.querySelectorAll("[data-goto]").forEach(b => b.onclick = () => switchView(b.dataset.goto));
document.querySelectorAll(".quick-pill").forEach(p => p.onclick = () => { input.value = p.dataset.prompt; input.focus(); });

toggleSidebarBtn.onclick = toggleSidebar;
closeSidebarBtn.onclick = () => isMobile() ? closeMobileDrawer() : appShell.classList.add("sidebar-collapsed");
backdrop.onclick = closeMobileDrawer;
themeToggle.onclick = () => applyTheme((document.documentElement.getAttribute("data-theme") || "light") === "dark" ? "light" : "dark");
memoryToggle.onchange = () => applyMemory(memoryToggle.checked);
function setStyleMenuOpen(open) {
  styleMenu.hidden = !open;
  styleToggle.setAttribute("aria-expanded", String(open));
}
function renderStyleMenu() {
  styleMenu.replaceChildren();
  RESPONSE_STYLES.forEach((opt, idx) => {
    const active = idx === styleIdx;
    const btn = el("button", `style-option${active ? " active" : ""}`);
    btn.type = "button";
    btn.setAttribute("role", "menuitemradio");
    btn.setAttribute("aria-checked", String(active));
    const main = el("div", "style-option-main");
    main.append(el("span", "style-option-title", opt.label), el("span", "style-option-desc", opt.desc));
    btn.append(main, el("span", "style-check", active ? "✓" : ""));
    btn.onclick = (e) => {
      e.stopPropagation();
      styleIdx = idx;
      styleLabel.textContent = opt.label;
      renderStyleMenu();
      setStyleMenuOpen(false);
      input.focus();
    };
    styleMenu.appendChild(btn);
  });
}
styleToggle.onclick = (e) => {
  e.stopPropagation();
  setStyleMenuOpen(styleMenu.hidden);
};
bgToggle.onclick = (e) => {
  e.stopPropagation();
  setBgMenuOpen(bgMenu.hidden);
};
document.addEventListener("click", (e) => {
  if (!styleDropdown.contains(e.target)) setStyleMenuOpen(false);
  if (!bgDropdown.contains(e.target)) setBgMenuOpen(false);
});
const voiceOpenBtn = document.getElementById("voice-open");
const voiceModal = document.getElementById("voice-modal");
const voiceCloseBtn = document.getElementById("voice-close");
const voiceStatusLine = document.getElementById("voice-status-line");
const voiceForm = document.getElementById("voice-form");
const voiceInput = document.getElementById("voice-input");
const voiceSubmit = document.getElementById("voice-submit");
const voicePlayer = document.getElementById("voice-player");
const voicePlayBtn = document.getElementById("voice-play-btn");
const voicePlayIcon = document.getElementById("voice-play-icon");
const voicePhraseText = document.getElementById("voice-phrase-text");
const voiceTimeEl = document.getElementById("voice-time");
const voiceProgressFill = document.getElementById("voice-progress-fill");
const voiceError = document.getElementById("voice-error");
const voiceSpellWrap = document.getElementById("voice-spell-wrap");
const voiceSpellGrid = document.getElementById("voice-spell-grid");

let ttsReady = false;
let voiceAudio = null;
let voiceAudioUrl = null;
let voiceRate = 1;

function formatAudioTime(sec) {
  if (!Number.isFinite(sec)) return "0:00";
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

function setPlayIcon(playing) {
  voicePlayer.classList.toggle("playing", playing);
  voicePlayIcon.innerHTML = playing
    ? '<rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/>'
    : '<polygon points="6 4 20 12 6 20 6 4"/>';
}

function stopVoiceAudio() {
  if (voiceAudio) { voiceAudio.pause(); }
  setPlayIcon(false);
}

function openVoiceModal(prefill = "") {
  voiceModal.hidden = false;
  if (prefill) voiceInput.value = prefill;
  voiceInput.focus();
}

function closeVoiceModal() {
  stopVoiceAudio();
  voiceModal.hidden = true;
}

async function fetchSpelling(text) {
  voiceSpellWrap.hidden = true;
  voiceSpellGrid.replaceChildren();
  try {
    const res = await fetch("/api/spell", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) return;
    const data = await res.json();
    const letters = data.letters || [];
    if (!letters.length) return;
    for (const item of letters) {
      if (item === "SPACE") {
        voiceSpellGrid.appendChild(el("span", "spell-space"));
        continue;
      }
      const tile = el("div", "spell-tile");
      tile.append(el("span", "spell-char", item.letter), el("span", "spell-name", item.name));
      voiceSpellGrid.appendChild(tile);
    }
    voiceSpellWrap.hidden = false;
  } catch {}
}

async function speakText(rawText) {
  const text = (rawText || "").trim();
  if (!text) return;
  voiceError.hidden = true;
  voiceSubmit.disabled = true;
  voiceSubmit.textContent = "…";
  stopVoiceAudio();

  // Always show spelling immediately for words/short phrases (works even before Piper voice is downloaded).
  fetchSpelling(text);

  try {
    const res = await fetch("/api/speak", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) {
      let detail = `Audio error (${res.status})`;
      try { detail = (await res.json()).detail || detail; } catch {}
      voicePlayer.hidden = true;
      voiceError.textContent = detail;
      voiceError.hidden = false;
      return;
    }
    const blob = await res.blob();
    if (voiceAudioUrl) URL.revokeObjectURL(voiceAudioUrl);
    voiceAudioUrl = URL.createObjectURL(blob);
    voiceAudio = new Audio(voiceAudioUrl);
    voiceAudio.playbackRate = voiceRate;
    voicePhraseText.textContent = text;
    voiceProgressFill.style.width = "0%";
    voiceTimeEl.textContent = "0:00";
    voicePlayer.hidden = false;

    voiceAudio.ontimeupdate = () => {
      if (!voiceAudio) return;
      const pct = voiceAudio.duration ? (voiceAudio.currentTime / voiceAudio.duration) * 100 : 0;
      voiceProgressFill.style.width = `${pct}%`;
      voiceTimeEl.textContent = formatAudioTime(voiceAudio.currentTime);
    };
    voiceAudio.onloadedmetadata = () => {
      if (voiceAudio) voiceTimeEl.textContent = formatAudioTime(voiceAudio.duration);
    };
    voiceAudio.onplay = () => setPlayIcon(true);
    voiceAudio.onpause = () => setPlayIcon(false);
    voiceAudio.onended = () => {
      setPlayIcon(false);
      voiceProgressFill.style.width = "100%";
    };
    await voiceAudio.play();
  } catch (err) {
    voicePlayer.hidden = true;
    voiceError.textContent = "Could not play offline audio: " + err.message;
    voiceError.hidden = false;
  } finally {
    voiceSubmit.disabled = false;
    voiceSubmit.textContent = "Speak";
  }
}

voiceOpenBtn.onclick = () => openVoiceModal();
voiceCloseBtn.onclick = closeVoiceModal;
voiceModal.onclick = (e) => { if (e.target === voiceModal) closeVoiceModal(); };
voiceForm.addEventListener("submit", (e) => {
  e.preventDefault();
  speakText(voiceInput.value);
});
voicePlayBtn.onclick = () => {
  if (!voiceAudio) return;
  if (voiceAudio.paused) {
    if (voiceAudio.ended) voiceAudio.currentTime = 0;
    voiceAudio.playbackRate = voiceRate;
    voiceAudio.play();
  } else {
    voiceAudio.pause();
  }
};
document.querySelectorAll(".voice-sample").forEach(btn => {
  btn.onclick = () => {
    voiceInput.value = btn.dataset.say;
    speakText(btn.dataset.say);
  };
});
document.querySelectorAll(".speed-pill").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".speed-pill").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    voiceRate = parseFloat(btn.dataset.rate) || 1;
    if (voiceAudio) voiceAudio.playbackRate = voiceRate;
  };
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    setStyleMenuOpen(false);
    setBgMenuOpen(false);
    if (!voiceModal.hidden) closeVoiceModal();
  }
});

historySearch.addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => refreshHistory(historySearch.value.trim()), 180);
});
clearHistoryBtn.onclick = async () => {
  if (controller || !savedChats.length) return;
  await fetch("/api/chats", { method: "DELETE" });
  startFresh();
  refreshHistory();
};

newChatBtn.onclick = startFresh;
sideNewChatBtn.onclick = startFresh;
clearBtn.onclick = startFresh;
brandHome.onclick = () => { switchView("home"); closeMobileDrawer(); };
mobFab.onclick = () => { switchView("home"); input.focus(); };

form.addEventListener("submit", e => {
  e.preventDefault();
  let q = input.value.trim();
  if (!q || controller) return;
  const pref = RESPONSE_STYLES[styleIdx].prefix;
  if (pref && !q.toLowerCase().startsWith(pref.toLowerCase().trim())) q = pref + q;
  input.value = "";
  ask(q);
});
stopBtn.addEventListener("click", () => controller && controller.abort());

// Init
initTheme();
initBackground();
initMemory();
setGreeting();
renderTodayCount();
renderStyleMenu();
renderJumpBackIn();
renderTools();
renderExplore();
renderRefs();
switchView("home");
refreshHistory();

fetch("/api/health")
  .then(r => r.json())
  .then(h => {
    const dot = document.getElementById("health-dot");
    const txt = document.getElementById("status-text");
    if (!h.ollama) { dot.className = "status-dot bad"; txt.textContent = "Instant lookup ready"; }
    else if (!h.model_ready) { dot.className = "status-dot bad"; txt.textContent = `Pull ${h.model}`; }
    else { dot.className = "status-dot ok"; txt.textContent = "Online"; }
    ttsReady = Boolean(h.tts_ready);
    voiceStatusLine.textContent = ttsReady
      ? `Offline voice ready · ${h.tts_voice}`
      : `Offline voice not downloaded yet (${h.tts_voice})`;
    voiceStatusLine.className = `voice-status-line ${ttsReady ? "ok" : "bad"}`;
  })
  .catch(() => { document.getElementById("status-text").textContent = "Offline"; });
