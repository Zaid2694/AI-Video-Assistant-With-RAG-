import json
import time

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question

load_dotenv()

st.set_page_config(
    page_title="AI Video Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ───────────────────────────── Streamlit-level CSS ──────────────────────────────
# (Tailwind can't run in st.markdown, so this only skins Streamlit's own widgets.
#  All "website" sections below are real Tailwind, rendered via components.html.)
st.markdown(
    """
<style>
#MainMenu, footer, [data-testid="stHeader"], [data-testid="stToolbar"],
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none !important; }
.stApp {
    background:
      radial-gradient(900px 500px at 15% -10%, rgba(124,58,237,.25), transparent 60%),
      radial-gradient(700px 400px at 100% 0%, rgba(34,211,238,.14), transparent 60%),
      #07070c;
}
.block-container { max-width:1180px; padding:1rem 1.25rem 6rem; }
iframe { border:0 !important; background:transparent !important; }

/* inputs */
.stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
    background:rgba(255,255,255,.04) !important; border:1px solid rgba(255,255,255,.10) !important;
    border-radius:14px !important; color:#f1f1f7 !important; min-height:48px;
}
.stTextInput input:focus { border-color:#8b5cf6 !important; box-shadow:0 0 0 3px rgba(139,92,246,.25) !important; }
label, .stMarkdown p, .stCaption { color:#a1a1b8 !important; }

/* buttons */
.stButton > button, .stDownloadButton > button {
    background:linear-gradient(135deg,#7c3aed,#4f46e5) !important; color:#fff !important;
    border:0 !important; border-radius:14px !important; min-height:48px; font-weight:600 !important;
    box-shadow:0 8px 30px -8px rgba(124,58,237,.7); transition:all .2s;
}
.stButton > button:hover, .stDownloadButton > button:hover { transform:translateY(-1px); filter:brightness(1.12); }

/* chat */
[data-testid="stChatMessage"] {
    background:rgba(255,255,255,.035); border:1px solid rgba(255,255,255,.08);
    border-radius:18px; padding:1rem 1.1rem; backdrop-filter:blur(8px);
}
[data-testid="stChatInput"] { background:rgba(15,15,25,.85); border-radius:16px; border:1px solid rgba(255,255,255,.1); }
[data-testid="stStatusWidget"], [data-testid="stExpander"] { border-radius:14px; }
</style>
""",
    unsafe_allow_html=True,
)

# ───────────────────────────── Session state ────────────────────────────────────
for k, v in {"result": None, "chat_history": [], "pipeline_steps": {}}.items():
    if k not in st.session_state:
        st.session_state[k] = v

STEPS = [
    ("audio", "Audio"), ("transcript", "Transcribe"), ("title", "Title"),
    ("summary", "Summary"), ("extract", "Extract"), ("rag", "RAG"),
]

# ───────────────────────────── Tailwind plumbing ────────────────────────────────
HEAD = """
<script src="https://cdn.tailwindcss.com"></script>
<script>
tailwind.config = { theme: { extend: {
  fontFamily: { sans: ['Inter','system-ui','sans-serif'], mono: ['JetBrains Mono','monospace'] },
  colors: { brand:'#7c3aed', glow:'#a78bfa', cy:'#22d3ee' },
  keyframes: { up:{from:{opacity:0,transform:'translateY(12px)'},to:{opacity:1,transform:'none'}} },
  animation: { up:'up .5s ease both' }
}}}
</script>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
  html,body{background:transparent;color:#e8e8f0}
  .glass{background:rgba(255,255,255,.035);border:1px solid rgba(255,255,255,.08);backdrop-filter:blur(10px)}
  .glass:hover{border-color:rgba(139,92,246,.45)}
  .md p{margin:.45rem 0}.md ul{list-style:disc;padding-left:1.25rem;margin:.45rem 0}
  .md ol{list-style:decimal;padding-left:1.25rem;margin:.45rem 0}.md li{margin:.25rem 0}
  .md strong{color:#fff}.md h1,.md h2,.md h3{color:#fff;font-weight:700;margin:.6rem 0 .2rem}
  mark{background:#7c3aed;color:#fff;border-radius:3px;padding:0 2px}
  ::-webkit-scrollbar{width:6px}::-webkit-scrollbar-thumb{background:#2f2f48;border-radius:4px}
</style>
<script src="https://cdnjs.cloudflare.com/ajax/libs/marked/12.0.2/marked.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.1.6/purify.min.js"></script>
<script>
/* make the iframe auto-fit its content */
function fit(){ try{ window.frameElement.style.height = document.documentElement.scrollHeight + 'px'; }catch(e){} }
addEventListener('load', ()=>{ fit(); new ResizeObserver(fit).observe(document.body); });
</script>
"""


def page(body: str, height: int) -> None:
    components.html(
        f'<html><head>{HEAD}</head><body class="font-sans antialiased">{body}</body></html>',
        height=height,
        scrolling=False,
    )


def safe_json(o) -> str:
    return json.dumps(o).replace("</", "<\\/")


def text_of(v) -> str:
    if isinstance(v, (list, tuple)):
        return "\n".join(f"- {x}" for x in v)
    return str(v if v is not None else "")


# ───────────────────────────── Sections ─────────────────────────────────────────
def navbar():
    page(
        """
<nav class="flex items-center justify-between rounded-2xl glass px-5 py-3 animate-up">
  <div class="flex items-center gap-3">
    <div class="grid place-items-center w-9 h-9 rounded-xl bg-gradient-to-br from-brand to-cy text-lg">🎬</div>
    <span class="font-extrabold tracking-tight text-white">AI Video<span class="text-glow">.</span>Assistant</span>
  </div>
  <div class="hidden md:flex items-center gap-6 text-sm text-slate-400">
    <span class="hover:text-white cursor-default">Transcribe</span>
    <span class="hover:text-white cursor-default">Summarise</span>
    <span class="hover:text-white cursor-default">Chat</span>
  </div>
  <span class="flex items-center gap-2 text-xs px-3 py-1.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30">
    <span class="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse"></span>Live
  </span>
</nav>""",
        72,
    )


def hero(compact: bool):
    if compact:
        return
    page(
        """
<section class="text-center pt-10 pb-4 animate-up">
  <span class="inline-block text-[11px] font-semibold uppercase tracking-[.25em] text-glow px-3 py-1 rounded-full border border-violet-500/30 bg-violet-500/10">Meeting Intelligence</span>
  <h1 class="mt-5 text-4xl md:text-6xl font-black tracking-tight leading-[1.05]">
    Turn any video into<br>
    <span class="bg-gradient-to-r from-white via-glow to-cy bg-clip-text text-transparent">answers, actions &amp; decisions</span>
  </h1>
  <p class="mt-4 mx-auto max-w-xl text-slate-400 leading-7">
    Paste a YouTube link or a file path. Get a transcript, summary, action items and a chatbot that knows your meeting.
  </p>
  <div class="mt-6 flex flex-wrap justify-center gap-2 text-xs">
    <span class="px-3 py-1.5 rounded-full glass">🎙 Whisper</span>
    <span class="px-3 py-1.5 rounded-full glass">🌐 Hinglish → English</span>
    <span class="px-3 py-1.5 rounded-full glass">🧠 RAG Chat</span>
    <span class="px-3 py-1.5 rounded-full glass">⚡ Instant Insights</span>
  </div>
</section>""",
        380,
    )


def stepper(steps: dict):
    items = []
    for key, label in STEPS:
        s = steps.get(key, "pending")
        if s == "done":
            dot, txt = "bg-emerald-400 text-black", "text-emerald-300"
            icon = "✓"
        elif s == "active":
            dot, txt = "bg-violet-500 text-white animate-pulse ring-4 ring-violet-500/30", "text-white"
            icon = "●"
        else:
            dot, txt = "bg-white/10 text-slate-500", "text-slate-500"
            icon = "○"
        items.append(
            f'<div class="flex-1 min-w-[90px] flex flex-col items-center gap-2">'
            f'<div class="w-8 h-8 rounded-full grid place-items-center text-xs font-bold {dot}">{icon}</div>'
            f'<span class="text-[11px] font-medium {txt}">{label}</span></div>'
        )
    page(
        '<div class="glass rounded-2xl px-4 py-4 flex gap-2 flex-wrap animate-up">' + "".join(items) + "</div>",
        110,
    )


DASH = """
<div class="space-y-4 animate-up">

  <!-- title banner -->
  <div class="relative overflow-hidden rounded-3xl glass p-6 md:p-8">
    <div class="absolute -top-20 -right-10 w-72 h-72 rounded-full bg-brand/25 blur-3xl"></div>
    <div class="relative flex flex-wrap items-start justify-between gap-4">
      <div class="min-w-0">
        <span class="text-[11px] font-semibold uppercase tracking-[.25em] text-glow">Session</span>
        <h2 id="title" class="mt-1 text-2xl md:text-4xl font-extrabold text-white leading-tight"></h2>
      </div>
      <button id="copyAll" onclick="copyText(fullText(),'copyAll','⧉ Copy all')"
        class="px-4 py-2.5 text-sm font-semibold rounded-xl bg-brand hover:bg-violet-500 transition shadow-lg shadow-brand/30">⧉ Copy all</button>
    </div>
    <div class="relative mt-6 grid grid-cols-2 md:grid-cols-4 gap-3" id="stats"></div>
  </div>

  <!-- bento grid -->
  <div class="grid grid-cols-1 lg:grid-cols-3 gap-4">
    <section class="lg:col-span-2 rounded-3xl glass p-6 transition">
      <header class="flex items-center justify-between mb-2">
        <h3 class="text-sm font-bold uppercase tracking-widest text-slate-400">📋 Summary</h3>
        <button id="b_summary" onclick="copyText(toText(D.summary),'b_summary','⧉')" class="text-xs text-slate-500 hover:text-white">⧉</button>
      </header>
      <div id="summary" class="md text-[15px] leading-7 text-slate-200"></div>
    </section>

    <section class="rounded-3xl glass p-6 transition border-l-4 !border-l-emerald-400/70">
      <header class="flex items-center justify-between mb-2">
        <h3 class="text-sm font-bold uppercase tracking-widest text-slate-400">✅ Action Items</h3>
        <button id="b_action" onclick="copyText(toText(D.action_items),'b_action','⧉')" class="text-xs text-slate-500 hover:text-white">⧉</button>
      </header>
      <div id="action" class="md text-sm leading-6 text-slate-200"></div>
    </section>

    <section class="rounded-3xl glass p-6 transition border-l-4 !border-l-cyan-400/70">
      <header class="flex items-center justify-between mb-2">
        <h3 class="text-sm font-bold uppercase tracking-widest text-slate-400">🔑 Key Decisions</h3>
        <button id="b_dec" onclick="copyText(toText(D.key_decisions),'b_dec','⧉')" class="text-xs text-slate-500 hover:text-white">⧉</button>
      </header>
      <div id="dec" class="md text-sm leading-6 text-slate-200"></div>
    </section>

    <section class="lg:col-span-2 rounded-3xl glass p-6 transition border-l-4 !border-l-amber-400/70">
      <header class="flex items-center justify-between mb-2">
        <h3 class="text-sm font-bold uppercase tracking-widest text-slate-400">❓ Open Questions</h3>
        <button id="b_q" onclick="copyText(toText(D.open_questions),'b_q','⧉')" class="text-xs text-slate-500 hover:text-white">⧉</button>
      </header>
      <div id="q" class="md text-sm leading-6 text-slate-200"></div>
    </section>
  </div>

  <!-- transcript accordion -->
  <section class="rounded-3xl glass p-6">
    <button onclick="toggleT()" class="w-full flex items-center justify-between text-left">
      <h3 class="text-sm font-bold uppercase tracking-widest text-slate-400">📝 Full Transcript</h3>
      <span id="chev" class="text-slate-400 transition-transform">▾</span>
    </button>
    <div id="tbox" class="hidden mt-4">
      <input id="tq" type="text" placeholder="Search transcript…"
        class="w-full px-4 py-3 rounded-xl bg-white/5 border border-white/10 text-sm focus:outline-none focus:border-brand focus:ring-2 focus:ring-brand/30">
      <div id="hits" class="mt-1 mb-2 text-xs text-slate-500"></div>
      <div id="tx" class="font-mono text-[13px] leading-7 text-slate-300 whitespace-pre-wrap max-h-[420px] overflow-y-auto pr-2"></div>
    </div>
  </section>
</div>

<script>
const D = __DATA__;
const toText = v => Array.isArray(v) ? v.map(x => "- " + x).join("\\n") : String(v ?? "");
const md = v => DOMPurify.sanitize(marked.parse(toText(v)));
const count = v => { const m = toText(v).match(/^\\s*([-*•]|\\d+[.)])\\s+/gm); return m ? m.length : (toText(v).trim() ? 1 : 0); };

document.getElementById("title").textContent = D.title;
document.getElementById("summary").innerHTML = md(D.summary);
document.getElementById("action").innerHTML  = md(D.action_items);
document.getElementById("dec").innerHTML     = md(D.key_decisions);
document.getElementById("q").innerHTML       = md(D.open_questions);

const words = toText(D.transcript).trim().split(/\\s+/).length;
const stats = [
  ["Words", words, "text-white"], ["Read time", Math.max(1, Math.round(words/200)), "text-white", " min"],
  ["Actions", count(D.action_items), "text-emerald-400"], ["Decisions", count(D.key_decisions), "text-cyan-400"]
];
const sEl = document.getElementById("stats");
stats.forEach(([label, val, cls, suf]) => {
  const d = document.createElement("div");
  d.className = "rounded-2xl bg-black/30 border border-white/10 p-4";
  d.innerHTML = '<div class="text-[11px] uppercase tracking-wider text-slate-400">' + label +
                '</div><div class="text-2xl font-extrabold ' + cls + '"><span data-n="' + val + '">0</span>' + (suf || "") + '</div>';
  sEl.appendChild(d);
});
/* count-up animation */
document.querySelectorAll("[data-n]").forEach(el => {
  const end = +el.dataset.n, t0 = performance.now();
  const tick = t => { const p = Math.min(1, (t - t0) / 900); el.textContent = Math.round(end * (1 - Math.pow(1 - p, 3))).toLocaleString(); if (p < 1) requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
});

function copyText(text, id, restore) {
  const done = () => { const b = document.getElementById(id); b.textContent = "✓ Copied"; setTimeout(() => b.textContent = restore, 1300); };
  if (navigator.clipboard && window.isSecureContext) { navigator.clipboard.writeText(text).then(done).catch(() => fallback(text, done)); }
  else fallback(text, done);
}
function fallback(text, done) {
  const t = document.createElement("textarea"); t.value = text; document.body.appendChild(t);
  t.select(); try { document.execCommand("copy"); done(); } catch (e) {} t.remove();
}
function fullText() {
  return "# " + D.title + "\\n\\n## Summary\\n" + toText(D.summary) + "\\n\\n## Action Items\\n" + toText(D.action_items) +
         "\\n\\n## Key Decisions\\n" + toText(D.key_decisions) + "\\n\\n## Open Questions\\n" + toText(D.open_questions) +
         "\\n\\n## Transcript\\n" + toText(D.transcript);
}

/* transcript */
const esc = s => s.replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const tx = document.getElementById("tx"), tq = document.getElementById("tq");
function renderT() {
  const q = tq.value.trim(), text = toText(D.transcript);
  if (!q) { tx.innerHTML = esc(text); document.getElementById("hits").textContent = ""; return; }
  const re = new RegExp(q.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\\\$&"), "gi"); let n = 0;
  tx.innerHTML = esc(text).replace(re, m => { n++; return "<mark>" + m + "</mark>"; });
  document.getElementById("hits").textContent = n + " match" + (n === 1 ? "" : "es");
  const f = tx.querySelector("mark"); if (f) f.scrollIntoView({block: "center"});
}
tq.addEventListener("input", renderT); renderT();
function toggleT() {
  const b = document.getElementById("tbox"); b.classList.toggle("hidden");
  document.getElementById("chev").style.transform = b.classList.contains("hidden") ? "" : "rotate(180deg)";
  fit();
}
</script>
"""


def dashboard(r: dict):
    data = {
        "title": r["title"],
        "summary": r["summary"],
        "action_items": r["action_items"],
        "key_decisions": r["key_decisions"],
        "open_questions": r["open_questions"],
        "transcript": r["transcript"],
    }
    page(DASH.replace("__DATA__", safe_json(data)), 1200)


def export_markdown(r: dict) -> str:
    return (
        f"# {r['title']}\n\n## Summary\n{text_of(r['summary'])}\n\n"
        f"## Action Items\n{text_of(r['action_items'])}\n\n"
        f"## Key Decisions\n{text_of(r['key_decisions'])}\n\n"
        f"## Open Questions\n{text_of(r['open_questions'])}\n\n"
        f"## Transcript\n{text_of(r['transcript'])}\n"
    )


# ───────────────────────────── Page ─────────────────────────────────────────────
navbar()
hero(compact=st.session_state.result is not None)

# Input card (main area, like a real landing page)
with st.container():
    c1, c2, c3 = st.columns([5, 1.6, 1.4], gap="small", vertical_alignment="bottom")
    with c1:
        source = st.text_input("YouTube URL or file path",
                               placeholder="https://youtube.com/watch?v=...  or  /path/to/file.mp4")
    with c2:
        language = st.selectbox("Language", ["english", "hinglish"], index=0)
    with c3:
        run_btn = st.button("⚡ Analyse", use_container_width=True)

progress_slot = st.empty()
if st.session_state.pipeline_steps and not st.session_state.result:
    with progress_slot.container():
        stepper(st.session_state.pipeline_steps)

if run_btn:
    if not source.strip():
        st.error("Please enter a YouTube URL or file path.")
    else:
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {}

        def step(key, state):
            st.session_state.pipeline_steps[key] = state
            with progress_slot.container():
                stepper(st.session_state.pipeline_steps)

        try:
            step("audio", "active");      chunks = process_input(source);                 step("audio", "done")
            step("transcript", "active"); transcript = transcribe_all(chunks, language); step("transcript", "done")
            step("title", "active");      title = generate_title(transcript);            step("title", "done")
            step("summary", "active");    summary = summarize(transcript);               step("summary", "done")
            step("extract", "active")
            action_items = extract_action_items(transcript)
            decisions = extract_key_decisions(transcript)
            questions = extract_questions(transcript)
            step("extract", "done")
            step("rag", "active");        rag_chain = build_rag_chain(transcript);       step("rag", "done")

            st.session_state.result = {
                "title": title, "transcript": transcript, "summary": summary,
                "action_items": action_items, "key_decisions": decisions,
                "open_questions": questions, "rag_chain": rag_chain,
            }
            time.sleep(0.4)
            st.rerun()
        except Exception as e:
            for k, _ in STEPS:
                if st.session_state.pipeline_steps.get(k) == "active":
                    st.session_state.pipeline_steps[k] = "pending"
            st.error(f"❌ Error: {e}")

# Results
if st.session_state.result:
    r = st.session_state.result
    dashboard(r)

    st.download_button("⬇ Download report (.md)", export_markdown(r),
                       file_name="meeting_report.md", mime="text/markdown")

    st.markdown("### 💬 Chat with your meeting")
    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if not st.session_state.chat_history:
        st.caption("Ask anything about the transcript — e.g. “What were the main decisions?”")

    q = st.chat_input("Ask about your meeting…")
    if q and q.strip():
        st.session_state.chat_history.append({"role": "user", "content": q.strip()})
        with st.chat_message("user"):
            st.markdown(q.strip())
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                ans = ask_question(r["rag_chain"], q.strip())
            st.markdown(ans)
        st.session_state.chat_history.append({"role": "assistant", "content": ans})

    if st.session_state.chat_history and st.button("🗑️ Clear chat"):
        st.session_state.chat_history = []
        st.rerun()