"""Visual identity for DocMind.

Two looks in one stylesheet:

* Everywhere in the app: clean white and purple. Cool white paper, deep violet sidebar,
  one purple accent that marks where an answer touches the source.
* Landing page only (the screen that contains .hero-copy): midnight canvas, glowing
  gradient spheres and frosted glass. It switches on with :has(.hero-copy), so no Python
  changes are needed.

Type: Outfit for the interface, Source Serif 4 for anything read at length.

Keep Streamlit's base theme on LIGHT (do not set base = "dark").
"""

from __future__ import annotations

import streamlit as st

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@200..700&family=Source+Serif+4:ital,opsz,wght@0,8..60,400..700;1,8..60,400..700&display=swap');

:root {
  --ink: #2A1B5E;
  --ink-soft: #4B2FA0;
  --page: #F8F6FF;
  --paper: #FFFFFF;
  --accent: #7C3AED;
  --accent-deep: #6D28D9;
  --accent-soft: #EDE5FF;
  --accent-wash: #F4EFFF;
  --muted: #6B6490;
  --line: #E3DCF5;
  --danger: #B3261E;
  --grad: linear-gradient(135deg, #FF5CF4 0%, #8B5CF6 52%, #4F7CFF 100%);
  --sans: 'Outfit', 'Segoe UI', system-ui, -apple-system, sans-serif;
  --serif: 'Source Serif 4', 'Georgia', 'Times New Roman', serif;
}

/* =====================================================================
   BASE: white and purple (every screen)
   ===================================================================== */
.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button,
.stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp summary {
  font-family: var(--sans);
}
.stApp { background: var(--page); }
.stApp, .stApp p, .stApp li, .stApp label, .stApp summary, .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
[data-testid="stMain"], [data-testid="stSidebar"], [data-testid="stBottom"] { position: relative; z-index: 1; }
.block-container { max-width: 880px; padding-top: 2.2rem; padding-bottom: 7rem; }
h1, h2, h3 { letter-spacing: -0.02em; font-weight: 600; }
a { color: var(--accent-deep); }
:focus-visible { outline: 3px solid var(--accent) !important; outline-offset: 2px; border-radius: 6px; }
::selection { background: rgba(124,58,237,.25); }

/* orbs exist in the markup but only show on the landing page.
   z-index -1 keeps them BEHIND all buttons and text (stMain is its own stacking context). */
[data-testid="stElementContainer"]:has(.orbs) { height: 0; margin: 0; padding: 0; }
.orb { display: none; position: fixed; border-radius: 50%; pointer-events: none; z-index: -1; }

/* FRONT LAYER: buttons, popovers, uploader and text always sit above the spheres */
[data-testid="stMain"] button,
[data-testid="stMain"] [data-testid="stPopover"],
[data-testid="stMain"] [data-testid="stHorizontalBlock"],
[data-testid="stMain"] [data-testid="stFileUploader"],
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {
  position: relative; z-index: 10;
}

/* ---------- buttons ---------- */
.stApp .stButton > button, .stApp .stDownloadButton > button {
  border-radius: 10px; font-weight: 500; border: 1px solid var(--line);
  background: var(--paper); color: var(--ink); transition: background .15s, border-color .15s, box-shadow .15s;
}
.stApp .stButton > button:hover, .stApp .stDownloadButton > button:hover {
  border-color: var(--accent); background: var(--accent-wash); color: var(--accent-deep);
}
.stApp .stButton > button[kind="primary"] { background: var(--accent); color: #fff; border-color: var(--accent); }
.stApp .stButton > button[kind="primary"]:hover { background: var(--accent-deep); border-color: var(--accent-deep); color: #fff; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #2B1763 0%, #3A1D86 100%); border-right: 0; }
[data-testid="stSidebar"] * { color: #F1ECFF; }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.4rem; }
.brand { font-weight: 300; font-size: 1.2rem; letter-spacing: .34em; text-transform: uppercase; color: #fff; line-height: 1; padding-bottom: .55rem; }
.brand::after { content: ""; display: block; width: 3rem; height: 3px; margin-top: .6rem; border-radius: 3px; background: #C4A8FF; }
.side-note { font-size: .78rem; color: #CBBDF5 !important; line-height: 1.5; margin: .2rem 0 1rem; }
.side-group { font-size: .72rem; font-weight: 400; letter-spacing: .22em; text-transform: uppercase; color: #CBBDF5 !important; margin: 1.2rem 0 .3rem .2rem; }

[data-testid="stSidebar"] .stButton > button {
  width: 100%; justify-content: flex-start; background: transparent; border: 0;
  color: #F1ECFF; font-weight: 400; padding: .5rem .7rem; border-radius: 9px; box-shadow: none;
}
[data-testid="stSidebar"] .stButton > button p { text-align: left; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; width: 100%; }
[data-testid="stSidebar"] .stButton > button:hover { background: rgba(255,255,255,.1); color: #fff; }
[data-testid="stSidebar"] .st-key-new_thread button { background: #fff; color: var(--accent-deep); font-weight: 600; justify-content: center; border-radius: 10px; padding: .6rem .8rem; }
[data-testid="stSidebar"] .st-key-new_thread button p { text-align: center; color: var(--accent-deep); }
[data-testid="stSidebar"] .st-key-new_thread button:hover { background: var(--accent-soft); color: var(--accent-deep); }
[data-testid="stSidebar"] [class*="st-key-thread_active"] button { background: rgba(255,255,255,.16); color: #fff; font-weight: 600; box-shadow: inset 3px 0 0 #C4A8FF; }
[data-testid="stSidebar"] input { background: rgba(255,255,255,.1) !important; color: #fff !important; border: 1px solid rgba(255,255,255,.22) !important; border-radius: 8px; }
[data-testid="stSidebar"] input::placeholder { color: #CBBDF5 !important; }
.engine { font-size: .8rem; line-height: 1.5; padding: .7rem .8rem; border-radius: 10px; background: rgba(255,255,255,.09); margin-top: 1.2rem; }
.engine b { color: #fff; }
.engine .dot { display: inline-block; width: .5rem; height: .5rem; border-radius: 50%; background: #6EE7A8; margin-right: .45rem; }
.engine .dot.off { background: #FFD76E; }
.engine .dot.down { background: #FF8A80; }

/* ---------- thread header and documents ---------- */
.thread-title { font-size: 1.8rem; font-weight: 600; letter-spacing: -0.025em; line-height: 1.15; margin: 0; color: var(--ink); }
.thread-sub { color: var(--muted); font-size: .9rem; margin-top: .25rem; }
.docrow { display: flex; flex-wrap: wrap; gap: .45rem; margin: .8rem 0 1.2rem; }
.docchip { display: inline-flex; align-items: baseline; gap: .55rem; max-width: 100%; background: var(--paper); border: 1px solid var(--line);
  border-radius: 999px; padding: .3rem .8rem; font-size: .85rem; }
.docchip-name { font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 22rem; }
.docchip-meta { color: var(--muted); font-size: .78rem; white-space: nowrap; }

[data-testid="stFileUploaderDropzone"] { background: var(--paper); border: 2px dashed #C9B8F0; border-radius: 14px; padding: 1.6rem; }
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--accent); background: var(--accent-wash); }
.drop-title { font-size: 1.35rem; font-weight: 600; letter-spacing: -0.02em; margin: 1.6rem 0 .2rem; }
.drop-sub { color: var(--muted); margin-bottom: .9rem; font-size: .95rem; }

/* ---------- chat ---------- */
.bubble-row { display: flex; justify-content: flex-end; margin: 1.5rem 0 .6rem; }
.bubble { max-width: 82%; background: var(--accent); color: #fff; padding: .7rem 1.05rem; border-radius: 16px 16px 4px 16px;
  font-size: 1rem; line-height: 1.5; overflow-wrap: anywhere; }
.who { display: flex; align-items: center; gap: .5rem; font-size: .85rem; font-weight: 600; color: var(--muted); margin: .4rem 0 .15rem; }
.swatch { width: .8rem; height: .8rem; border-radius: 50%; background: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] p,
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] li {
  font-family: var(--serif); font-size: 1.07rem; line-height: 1.72; color: #2B2160; max-width: 68ch;
}
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] table { font-family: var(--sans); font-size: .92rem; }
[class*="st-key-msg_"] [data-testid="stMarkdownContainer"] code { background: var(--accent-soft); color: var(--ink-soft); border-radius: 4px; padding: .1rem .3rem; }

.cite { display: inline-block; font-family: var(--sans); font-size: .72rem; font-weight: 600; line-height: 1; letter-spacing: .01em;
  padding: .22rem .5rem .24rem; margin: 0 .12rem; border-radius: 999px; background: var(--accent); color: #fff;
  vertical-align: .12em; white-space: nowrap; }
mark { background: linear-gradient(transparent 14%, #E2D3FF 14%, #E2D3FF 90%, transparent 90%); color: inherit; padding: 0 .1em; border-radius: 2px; }

.src { background: var(--paper); border: 1px solid var(--line); border-left: 4px solid var(--accent); border-radius: 3px 10px 10px 3px;
  padding: .75rem 1rem .85rem; margin: .55rem 0; }
.src-head { display: flex; align-items: center; gap: .6rem; font-size: .8rem; color: var(--muted); margin-bottom: .4rem; }
.src-file { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.src-text { font-family: var(--serif); font-size: .96rem; line-height: 1.62; color: #342A6B; white-space: pre-wrap; overflow-wrap: anywhere; }
[data-testid="stExpander"] { border: 0; background: transparent; }
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 12px; background: rgba(255,255,255,.7); }
[data-testid="stExpander"] summary { font-weight: 500; font-size: .9rem; color: var(--muted); }
.meta { font-size: .78rem; color: var(--muted); margin: .25rem 0 .2rem; }

.status { display: flex; align-items: center; gap: .6rem; color: var(--muted); font-size: .92rem; padding: .25rem 0; }
.pulse { width: .55rem; height: .55rem; border-radius: 50%; background: var(--accent); animation: pulse 1.1s ease-in-out infinite; }
@keyframes pulse { 0%, 100% { opacity: .25; transform: scale(.8); } 50% { opacity: 1; transform: scale(1.1); } }
.caret { display: inline-block; width: .5rem; height: 1.05em; background: var(--accent); vertical-align: text-bottom; margin-left: 2px; }
@media (prefers-reduced-motion: reduce) { .pulse { animation: none; opacity: .8; } }

.empty { text-align: left; padding: 1.6rem 0 .4rem; }
.empty h3 { font-size: 1.4rem; font-weight: 600; margin: 0 0 .25rem; }
.empty p { color: var(--muted); margin: 0 0 1rem; }
.stApp .error-box { background: #FDECEA; border: 1px solid #F5C2BE; color: var(--danger); border-radius: 10px; padding: .8rem 1rem; font-size: .95rem; }

/* ---------- chat input ---------- */
[data-testid="stBottom"] > div { background: linear-gradient(to top, var(--page) 70%, transparent); }
[data-testid="stChatInput"] { border-radius: 16px; border: 1px solid var(--line); background: var(--paper); box-shadow: 0 10px 30px -22px rgba(75,47,160,.55); }
[data-testid="stChatInput"]:focus-within { border-color: var(--accent); }
[data-testid="stChatInput"] textarea { font-family: var(--sans); font-size: 1rem; }
[data-testid="stChatInput"] button { background: var(--accent); color: #fff; border-radius: 10px; }
[data-testid="stPopoverBody"] { border-radius: 12px; }


/* ---------- native buttons (uploader, popovers, primary/secondary) ---------- */
[data-testid="stFileUploaderDropzone"] button, [data-testid="stPopover"] > button,
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-popover"] {
  background: var(--paper); border: 1px solid var(--line); border-radius: 10px; font-weight: 500;
}
[data-testid="stFileUploaderDropzone"] button *, [data-testid="stPopover"] > button *,
[data-testid="stBaseButton-secondary"] *, [data-testid="stBaseButton-popover"] * { color: var(--ink) !important; }
[data-testid="stFileUploaderDropzone"] button:hover, [data-testid="stPopover"] > button:hover,
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stBaseButton-popover"]:hover { border-color: var(--accent); background: var(--accent-wash); }
[data-testid="stBaseButton-primary"] { background: var(--accent); border: 1px solid var(--accent); border-radius: 10px; }
[data-testid="stBaseButton-primary"] * { color: #fff !important; }
[data-testid="stBaseButton-primary"]:hover { background: var(--accent-deep); border-color: var(--accent-deep); }

/* ---------- button row (Documents / More): packed to the left ---------- */
[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([data-testid="stPopover"]) {
  justify-content: flex-start !important; gap: .6rem !important;
}
[data-testid="stMain"] [data-testid="stHorizontalBlock"]:has([data-testid="stPopover"]) > [data-testid="stColumn"] {
  flex: 0 0 auto !important; width: auto !important; min-width: 0 !important;
}

/* =====================================================================
   LANDING PAGE ONLY: midnight glass + glowing spheres
   Active whenever the page contains the hero block.
   ===================================================================== */
.stApp:has(.hero-copy, .drop-title) {
  background-color: #060620;
  background-image:
    linear-gradient(rgba(255,255,255,.028) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,.028) 1px, transparent 1px),
    radial-gradient(ellipse 80% 60% at 70% 0%, #14125A 0%, transparent 70%),
    radial-gradient(ellipse 70% 60% at 0% 100%, #0F0C4A 0%, transparent 70%);
  background-size: 46px 46px, 46px 46px, 100% 100%, 100% 100%;
  background-attachment: fixed;
}
.stApp:has(.hero-copy, .drop-title) .orb { display: block; }
.stApp:has(.hero-copy, .drop-title) :is(p, li, label, summary, h1, h2, h3, h4) { color: #EEECFF; }
.stApp:has(.hero-copy, .drop-title) a { color: #C9B8FF; }
.stApp:has(.hero-copy, .drop-title) ::selection { background: rgba(255,92,244,.45); color: #fff; }

.o1 { width: min(46vw, 640px); aspect-ratio: 1; top: -15vw; right: -18vw;
  background: radial-gradient(circle at 30% 26%, #FFE4FF 0%, #FF5CF4 26%, #9B5CFF 58%, #3F6BFF 100%);
  box-shadow: inset -40px -50px 110px rgba(18,26,170,.6), 0 0 140px rgba(255,92,244,.35); opacity: .92; }
.o2 { width: min(30vw, 420px); aspect-ratio: 1; bottom: -9vw; left: 24vw;
  background: radial-gradient(circle at 32% 28%, #FFD6FF 0%, #F25CFF 30%, #8F5CFF 62%, #3B3FD6 100%);
  box-shadow: inset -30px -36px 80px rgba(12,16,130,.65), 0 0 110px rgba(139,92,246,.4); opacity: .8; }
.o3 { width: 92px; aspect-ratio: 1; top: 11vh; left: 27vw;
  background: radial-gradient(circle at 32% 28%, #FFD6FF 0%, #F25CFF 40%, #7C5CFF 100%); box-shadow: 0 0 40px rgba(255,92,244,.5); opacity: .9; }
.o4 { width: 56px; aspect-ratio: 1; bottom: 26vh; right: 30vw;
  background: radial-gradient(circle at 32% 28%, #FFD6FF 0%, #E85CFF 40%, #6B5CFF 100%); box-shadow: 0 0 30px rgba(139,92,246,.6); opacity: .85; }
.o5 { width: 22px; aspect-ratio: 1; bottom: 15vh; right: 8vw;
  background: radial-gradient(circle at 32% 28%, #FFD6FF 0%, #FF5CF4 60%, #8B5CF6 100%); box-shadow: 0 0 20px rgba(255,92,244,.7); }
@media (prefers-reduced-motion: no-preference) {
  .o3 { animation: drift 14s ease-in-out infinite; }
  .o4 { animation: drift 18s ease-in-out infinite reverse; }
}
@keyframes drift { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-14px); } }

/* hero copy: solid, always-visible text (no transparent fills) */
.hero-copy { padding-top: 1.6rem; }
.stApp .hero-copy h1 {
  font-size: 3.4rem; line-height: 1.05; font-weight: 300; letter-spacing: -0.035em; margin: 0 0 1.1rem;
  color: #FFFFFF !important; text-shadow: 0 0 30px rgba(255,92,244,.55), 0 0 60px rgba(139,92,246,.35);
}
.stApp .hero-copy p { font-size: 1.1rem; line-height: 1.6; color: #D8D6F7 !important; margin: 0 0 1.4rem; max-width: 30rem; font-weight: 300; }
.page-art { position: relative; margin: 1rem 1.2rem 2.2rem 0; background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.2); border-radius: 18px;
  padding: 1.6rem 1.5rem 1.8rem; backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px); transform: rotate(-1.4deg);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.28), 0 30px 60px -30px rgba(0,0,0,.7); }
.page-art .title { height: 14px; width: 55%; background: rgba(255,255,255,.88); border-radius: 4px; margin-bottom: 1.1rem; }
.page-art .ln { height: 8px; border-radius: 4px; background: rgba(255,255,255,.16); margin: .62rem 0; }
.page-art .ln.hl { background: var(--grad); box-shadow: 0 0 22px rgba(255,92,244,.45); }
.page-art .note { position: absolute; right: -1.1rem; bottom: -1.5rem; max-width: 62%; background: var(--grad); color: #fff; font-size: .82rem; line-height: 1.4;
  padding: .7rem .9rem; border-radius: 14px 14px 3px 14px; transform: rotate(1.4deg); box-shadow: 0 14px 30px -12px rgba(255,92,244,.7); }
.stApp .page-art .note .cite { background: rgba(255,255,255,.94); color: #3A1D8F; }
.howto { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.4rem; margin-top: 3.2rem; padding-top: 1.4rem; border-top: 1px solid rgba(255,255,255,.18); }
.howto b { display: block; margin-bottom: .2rem; font-weight: 600; color: #fff; }
.howto span { color: #C9C7EE; font-size: .92rem; line-height: 1.55; font-weight: 300; }
@media (max-width: 760px) { .howto { grid-template-columns: 1fr; } .stApp .hero-copy h1 { font-size: 2.4rem; } .o1 { right: -30vw; } }

/* landing: glass sidebar */
.stApp:has(.hero-copy, .drop-title) [data-testid="stSidebar"] {
  background: rgba(8,8,40,.55); backdrop-filter: blur(26px) saturate(140%); -webkit-backdrop-filter: blur(26px) saturate(140%);
  border-right: 1px solid rgba(255,255,255,.1);
}
.stApp:has(.hero-copy, .drop-title) [data-testid="stSidebar"] .brand::after { background: var(--grad); box-shadow: 0 0 14px rgba(255,92,244,.6); }
.stApp:has(.hero-copy, .drop-title) [data-testid="stSidebar"] .st-key-new_thread button { background: var(--grad); color: #fff; box-shadow: 0 10px 28px -12px rgba(255,92,244,.8); }
.stApp:has(.hero-copy, .drop-title) [data-testid="stSidebar"] .st-key-new_thread button p { color: #fff; }
.stApp:has(.hero-copy, .drop-title) [data-testid="stSidebar"] .st-key-new_thread button:hover { filter: brightness(1.12); background: var(--grad); }
.stApp:has(.hero-copy, .drop-title) .engine { background: rgba(255,255,255,.07); border: 1px solid rgba(255,255,255,.18); backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); }

/* landing: glass uploader and input */
.stApp:has(.hero-copy, .drop-title) [data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.07); border: 1.5px dashed rgba(255,255,255,.32); border-radius: 20px;
  backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px); }
.stApp:has(.hero-copy, .drop-title) [data-testid="stFileUploaderDropzone"]:hover { border-color: #FF5CF4; background: rgba(255,255,255,.12); box-shadow: 0 0 28px rgba(255,92,244,.35); }
.stApp:has(.hero-copy, .drop-title) [data-testid="stFileUploaderDropzone"] * { color: #EEECFF; }
.stApp:has(.hero-copy, .drop-title) [data-testid="stFileUploaderDropzone"] small { color: #B9B8E6; }
.stApp:has(.hero-copy, .drop-title) .drop-title { color: #fff; font-weight: 300; }
.stApp:has(.hero-copy, .drop-title) .drop-sub { color: #C9C7EE; }
.stApp:has(.hero-copy, .drop-title) .stButton > button:not([kind="primary"]) { background: rgba(255,255,255,.08); color: #fff; border-color: rgba(255,255,255,.22); }
.stApp:has(.hero-copy, .drop-title) .stButton > button[kind="primary"] { background: var(--grad); border: 0; }
.stApp:has(.hero-copy, .drop-title) [data-testid="stBottom"] > div { background: linear-gradient(to top, rgba(6,6,32,.85) 45%, transparent); }
.stApp:has(.hero-copy, .drop-title) [data-testid="stChatInput"] { background: rgba(255,255,255,.09); border-color: rgba(255,255,255,.22); backdrop-filter: blur(22px); -webkit-backdrop-filter: blur(22px); }
.stApp:has(.hero-copy, .drop-title) [data-testid="stChatInput"] textarea { color: #fff; background: transparent; }

/* landing: native buttons as visible glass (uploader "Upload", Documents popover, etc.) */
.stApp:has(.hero-copy, .drop-title) [data-testid="stFileUploaderDropzone"] button, .stApp:has(.hero-copy, .drop-title) [data-testid="stPopover"] > button,
.stApp:has(.hero-copy, .drop-title) [data-testid="stBaseButton-secondary"], .stApp:has(.hero-copy, .drop-title) [data-testid="stBaseButton-popover"] {
  background: rgba(255,255,255,.12) !important; border: 1px solid rgba(255,255,255,.35) !important; border-radius: 12px;
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
}
.stApp:has(.hero-copy, .drop-title) [data-testid="stFileUploaderDropzone"] button *, .stApp:has(.hero-copy, .drop-title) [data-testid="stPopover"] > button *,
.stApp:has(.hero-copy, .drop-title) [data-testid="stBaseButton-secondary"] *, .stApp:has(.hero-copy, .drop-title) [data-testid="stBaseButton-popover"] * { color: #FFFFFF !important; }
.stApp:has(.hero-copy, .drop-title) [data-testid="stFileUploaderDropzone"] button:hover, .stApp:has(.hero-copy, .drop-title) [data-testid="stPopover"] > button:hover,
.stApp:has(.hero-copy, .drop-title) [data-testid="stBaseButton-secondary"]:hover, .stApp:has(.hero-copy, .drop-title) [data-testid="stBaseButton-popover"]:hover {
  background: rgba(255,255,255,.2) !important; border-color: #FF5CF4 !important; box-shadow: 0 0 22px rgba(255,92,244,.45);
}
.stApp:has(.hero-copy, .drop-title) [data-testid="stBaseButton-primary"] { background: var(--grad) !important; border: 0 !important; box-shadow: 0 8px 24px -10px rgba(255,92,244,.8); }
.stApp:has(.hero-copy, .drop-title) [data-testid="stBaseButton-primary"] * { color: #FFFFFF !important; }
.stApp:has(.hero-copy, .drop-title) [data-testid="stBaseButton-primary"]:hover { filter: brightness(1.12); }

/* landing: white text everywhere, white buttons with black text */
.stApp:has(.hero-copy, .drop-title) .thread-title, .stApp:has(.hero-copy, .drop-title) .thread-title * { color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF; text-shadow: 0 0 28px rgba(255,92,244,.6); }
.stApp:has(.hero-copy, .drop-title) .thread-sub, .stApp:has(.hero-copy, .drop-title) .thread-sub * { color: #E4E2FA !important; }
.stApp:has(.hero-copy, .drop-title) .drop-title, .stApp:has(.hero-copy, .drop-title) .drop-title * { color: #FFFFFF !important; }
.stApp:has(.hero-copy, .drop-title) .drop-sub, .stApp:has(.hero-copy, .drop-title) .drop-sub * { color: #E4E2FA !important; }
.stApp:has(.hero-copy, .drop-title) [data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(h1, h2, h3, h4, p, li, b, strong) { color: #FFFFFF; }
.stApp:has(.hero-copy, .drop-title) [data-testid="stMain"] button,
.stApp:has(.hero-copy, .drop-title) [data-testid="stMain"] [data-testid="stPopoverButton"],
.stApp:has(.hero-copy, .drop-title) [data-testid="stMain"] [data-testid^="stBaseButton"] {
  background: #FFFFFF !important; background-image: none !important; border: 1px solid #FFFFFF !important; box-shadow: 0 6px 20px -8px rgba(255,92,244,.6);
  backdrop-filter: none;
}
.stApp:has(.hero-copy, .drop-title) [data-testid="stMain"] button, .stApp:has(.hero-copy, .drop-title) [data-testid="stMain"] button * { color: #000000 !important; fill: #000000; -webkit-text-fill-color: #000000; opacity: 1; }
.stApp:has(.hero-copy, .drop-title) [data-testid="stMain"] button:hover { background: #F3E8FF !important; border-color: #FF5CF4 !important; box-shadow: 0 0 22px rgba(255,92,244,.55); }

/* landing: hard override for the Documents / more (...) popover buttons and any select-style control */
html body .stApp:has(.hero-copy, .drop-title) [data-testid="stPopover"], html body .stApp:has(.hero-copy, .drop-title) [data-testid="stPopover"] > div { background: transparent !important; }
html body .stApp:has(.hero-copy, .drop-title) :is([data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"]) :is(button, [role="button"], [data-testid="stPopoverButton"], [data-baseweb="select"] > div, [data-baseweb="popover"] > button) {
  background: #FFFFFF !important; background-image: none !important; border: 1px solid #FFFFFF !important; opacity: 1 !important;
  backdrop-filter: none !important; box-shadow: 0 6px 20px -8px rgba(255,92,244,.6) !important;
}
html body .stApp:has(.hero-copy, .drop-title) :is([data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"]) :is(button, [role="button"], [data-testid="stPopoverButton"], [data-baseweb="select"] > div) :is(*, p, span, div, svg, path) {
  color: #000000 !important; fill: #000000 !important; -webkit-text-fill-color: #000000 !important; opacity: 1 !important;
}
html body .stApp:has(.hero-copy, .drop-title) [data-testid="stSidebar"] button, html body .stApp:has(.hero-copy, .drop-title) [data-testid="stSidebar"] button * { -webkit-text-fill-color: unset; }
"""

# Decorative spheres, fixed behind the app. Hidden everywhere except the landing page.
ORBS = (
    '<div class="orbs" aria-hidden="true">'
    '<span class="orb o1"></span><span class="orb o2"></span><span class="orb o3"></span>'
    '<span class="orb o4"></span><span class="orb o5"></span></div>'
)


def inject() -> None:
    st.markdown(f"<style>{CSS}</style>{ORBS}", unsafe_allow_html=True)