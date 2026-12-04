"""Visual theme for SEM-Twin: page CSS, matplotlib style and the animated pixel-art hero banner.

The banner stars an original 8-bit 'SEM-bot' (our own character). It walks over a row of sample
tiles, fires its beam into Al, Cu and Au and emits backscattered electrons in proportion to each
metal's BSE coefficient eta (Hunger-Kuchler, 20 keV), hops over a charging insulator, and sends
secondary electrons to an Everhart-Thornley detector.
"""
from __future__ import annotations

import matplotlib as mpl
import numpy as np


def _stretch_kw():
    """Full-width keyword for this Streamlit version: width="stretch" where supported (use_container_width is
    deprecated and scheduled for removal), else use_container_width=True."""
    try:
        import inspect
        import streamlit as _st
        if "width" in inspect.signature(_st.button).parameters:
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


FW = _stretch_kw()


def full_width(fn, *a, **k):
    """Call a Streamlit element (st.image, st.dataframe, ...) stretched to the container width."""
    return fn(*a, **FW, **k)


NAVY = "#0b1f4b"
INK = "#14213d"
BEAM = "#1aa7ec"
MAGENTA = "#e0115f"
AMBER = "#ffb020"
GREEN = "#2e9d4f"
VIOLET = "#6c4ce0"
PAPER = "#f5f7fb"

PALETTE = [BEAM, MAGENTA, AMBER, GREEN, VIOLET, INK, "#8c96a6"]


def apply_matplotlib():
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": "#c7cfdb", "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titleweight": "bold", "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "xtick.color": "#4a5568", "ytick.color": "#4a5568", "xtick.labelsize": 8, "ytick.labelsize": 8,
        "grid.color": "#e3e8f0", "grid.linewidth": 0.8, "axes.grid": True,
        "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
        "lines.linewidth": 1.8, "image.cmap": "magma",
    })


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Press+Start+2P&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, label, button, input, select, textarea {{
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}}
.block-container {{ padding-top: 1.2rem; max-width: 1360px; }}
h1, h2, h3, h4 {{ color: {INK}; letter-spacing: -0.01em; }}
h3 {{ font-weight: 700; }}

/* tabs as pills */
.stTabs [data-baseweb="tab-list"] {{
  gap: 6px; background: white; padding: 6px; border-radius: 14px;
  box-shadow: 0 1px 2px rgba(20,33,61,.06), 0 4px 14px rgba(20,33,61,.06);
  flex-wrap: wrap;
}}
.stTabs [data-baseweb="tab"] {{
  height: 44px; padding: 0 16px; border-radius: 10px; background: transparent;
  color: #4a5568; font-weight: 600;
}}
.stTabs [data-baseweb="tab"]:hover {{ background: #eef3fb; color: {INK}; }}
.stTabs [aria-selected="true"] {{ background: {NAVY} !important; color: white !important; }}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {{ display: none; }}

/* metric cards */
[data-testid="stMetric"] {{
  background: white; border: 1px solid #e3e8f0; border-radius: 12px; padding: 10px 14px;
  box-shadow: 0 1px 2px rgba(20,33,61,.05);
}}
[data-testid="stMetricLabel"] p {{ color: #5a6478; font-size: 0.78rem; font-weight: 600; }}
[data-testid="stMetricValue"] {{ color: {INK}; font-weight: 700; font-size: 1.35rem; }}

/* expanders, tables, images */
[data-testid="stExpander"] {{
  background: white; border: 1px solid #e3e8f0 !important; border-radius: 12px;
  box-shadow: 0 1px 2px rgba(20,33,61,.05);
}}
[data-testid="stExpander"] summary p {{ font-weight: 600; color: {INK}; }}
[data-testid="stTable"] table, [data-testid="stDataFrame"] {{ border-radius: 10px; overflow: hidden; }}
[data-testid="stImage"] img, [data-testid="stPyplot"] img {{ border-radius: 10px; }}
[data-testid="stAlert"] {{ border-radius: 10px; }}

/* buttons and inputs */
.stButton > button {{ border-radius: 10px; font-weight: 600; min-height: 44px; }}
.stButton > button[kind="primary"] {{ background: {MAGENTA}; border-color: {MAGENTA}; }}

/* section heading helper */
.twin-kicker {{ font-size: .8rem; font-weight: 700; color: {BEAM}; margin-bottom: -.4rem; }}
.twin-card {{ background: white; border: 1px solid #e3e8f0; border-radius: 14px; padding: 14px 18px;
  box-shadow: 0 1px 2px rgba(20,33,61,.05); }}
footer {{ visibility: hidden; }}

/* ---------- inputs ---------- */
[data-baseweb="select"] > div, [data-testid="stNumberInput"] input, [data-testid="stTextInput"] input,
[data-baseweb="input"] {{ border-radius: 10px !important; }}
[data-baseweb="select"] > div {{ border-color: #d5dbe5 !important; background: white; }}
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"]:focus-within {{
  border-color: {BEAM} !important; box-shadow: 0 0 0 3px rgba(26,167,236,.18); }}
[data-baseweb="tag"] {{ background: #e8f4fd !important; border: 1px solid #bfe3f8; border-radius: 8px !important; }}
[data-baseweb="tag"] span {{ color: {NAVY} !important; font-weight: 600; }}
[data-baseweb="tag"] svg {{ fill: {NAVY} !important; }}
[data-testid="stWidgetLabel"] p {{ font-weight: 600; color: #3a4558; font-size: .86rem; }}
/* sliders */
[data-testid="stSlider"] [role="slider"] {{ background: white !important; border: 3px solid {MAGENTA};
  box-shadow: 0 2px 6px rgba(224,17,95,.25); width: 18px; height: 18px; }}
[data-testid="stSliderThumbValue"] {{ color: {NAVY}; font-weight: 700; }}
/* radios as pills */
[data-testid="stRadio"] [role="radiogroup"] {{ gap: 6px; flex-wrap: wrap; }}
[data-testid="stRadio"] [role="radiogroup"] > label {{ background: white; border: 1px solid #d5dbe5;
  border-radius: 999px; padding: 5px 14px 5px 10px; margin: 0 !important; transition: all .12s ease; }}
[data-testid="stRadio"] [role="radiogroup"] > label:hover {{ border-color: {BEAM}; }}
[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {{ background: {NAVY};
  border-color: {NAVY}; }}
[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) p {{ color: white !important; }}
/* toggles / checkboxes */
[data-testid="stCheckbox"] label p {{ font-weight: 500; }}
/* bordered containers = cards */
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {{
  border-radius: 16px !important; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-color: #e3e8f0 !important; }}
div[data-testid="stVerticalBlockBorderWrapper"] > div:only-child {{ border-radius: 16px; }}
/* secondary buttons */
.stButton > button[kind="secondary"] {{ background: white; border: 1px solid #d5dbe5; color: {INK}; }}
.stButton > button[kind="secondary"]:hover {{ border-color: {BEAM}; color: {NAVY}; background: #f3f9fe; }}

/* ---------- component header card ---------- */
.tw-comp-head {{ display: flex; gap: 16px; align-items: center; padding: 14px 18px; border-radius: 16px;
  background: linear-gradient(120deg, {NAVY} 0%, #17357a 100%); color: white; margin-bottom: 12px;
  box-shadow: 0 6px 18px rgba(11,31,75,.18); }}
.tw-comp-num {{ font-family: 'Press Start 2P', monospace; font-size: 22px; color: {AMBER};
  text-shadow: 3px 3px 0 {MAGENTA}; white-space: nowrap; }}
.tw-comp-num span {{ font-size: 10px; color: #9fb4e0; text-shadow: none; margin-left: 2px; }}
.tw-comp-title {{ font-size: 22px; font-weight: 700; letter-spacing: -.01em; line-height: 1.2; }}
.tw-comp-sub {{ color: #cfe0ff; font-size: 14px; }}
.tw-comp-src {{ margin-top: 14px; padding: 10px 14px; border-left: 3px solid #7aa2ff; background: rgba(122,162,255,0.08);
               border-radius: 6px; font-size: 13px; line-height: 1.45; opacity: 0.92; }}

/* ---------- section sub-headings (#### in markdown) ---------- */
.stMarkdown h4 {{ font-size: 1.02rem; font-weight: 700; color: {NAVY}; margin-top: .4rem;
  padding-left: 10px; border-left: 4px solid {MAGENTA}; }}
</style>
"""


def inject_css(st):
    st.markdown(CSS, unsafe_allow_html=True)


HERO_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Inter:wght@500;600;700&display=swap" rel="stylesheet">
<style>
html,body{margin:0;background:transparent;overflow:hidden}
.hero{position:relative;border-radius:18px;overflow:hidden;background:#0b1f4b;height:262px;
  box-shadow:0 8px 28px rgba(11,31,75,.28)}
canvas{position:absolute;left:0;top:0;image-rendering:pixelated;image-rendering:crisp-edges}
.title{position:absolute;left:26px;top:22px;color:#fff;font-family:'Press Start 2P',monospace;font-size:26px;
  letter-spacing:2px;text-shadow:4px 4px 0 #e0115f;-webkit-font-smoothing:none;font-smooth:never}
.sub{position:absolute;left:28px;top:66px;color:#dbeaff;font:600 14px/1.45 Inter,system-ui,sans-serif;max-width:560px}
.hud{position:absolute;right:18px;top:18px;color:#fff;font-family:'Press Start 2P',monospace;font-size:11px;
  line-height:1.9;text-align:right;-webkit-font-smoothing:none}
.hud b{color:#ffb020;font-weight:400}
.legend{position:absolute;right:18px;bottom:10px;font:600 11px Inter,system-ui,sans-serif;color:#cfe0ff}
.legend i{display:inline-block;width:8px;height:8px;margin:0 4px 0 10px;vertical-align:middle}
@media (max-width:700px){.title{font-size:16px}.sub{font-size:11px;max-width:260px;top:50px}.hud{font-size:8px}.legend{display:none}}
</style></head><body>
<div class="hero"><canvas id="c"></canvas>
<div class="title">SEM-TWIN</div>
<div class="sub">A validated Monte Carlo digital twin for the scanning electron microscope<br>USC MASC 534 · Fall 2026</div>
<div class="hud" id="hud">SIGNAL <b>00000</b></div>
<div class="legend"><i style="background:#1aa7ec"></i>beam<i style="background:#ffb020"></i>BSE<i style="background:#46d27a"></i>SE</div></div>
<script>
{
const cv = document.getElementById('c'), ctx = cv.getContext('2d'), hud = document.getElementById('hud');
const P = 5;
let W = 0, H = 0;
function resize(){ const box = cv.parentElement.getBoundingClientRect();
  W = Math.floor(box.width / P); H = Math.floor(box.height / P);
  cv.width = W; cv.height = H; cv.style.width = (W * P) + 'px'; cv.style.height = (H * P) + 'px';
  ctx.imageSmoothingEnabled = false; }
const COL = {K:'#14213d',Y:'#ffb020',G:'#9aa3ad',L:'#d5dae0',W:'#ffffff',R:'#e0115f',B:'#1aa7ec',D:'#6b7480',C:'#d08a3a'};
// SEM-bot: electron gun, column with copper lens rings, objective, chamber with viewport eyes,
// side detector, beam aperture underneath (original character)
const BOT = [
"......KKKK......",
".....KYYYYK.....",
".....KKKKKK.....",
".....KLGGLK.....",
".....KCCCCK.....",
".....KLGGLK.....",
".....KCCCCK.....",
".....KLGGLK.....",
"....KKCCCCKK....",
".KKKKKKKKKKKKKK.",
".KLLLLLLLLLLLLK.",
"DKLWWLLLLLLWWLK.",
"DKLWKLLLLLLWKLK.",
".KLLLLLRRLLLLLK.",
".KLLLLLLLLLLLLK.",
".KGGGGGGGGGGGGK.",
".KKKKKKBBKKKKKK."];
const LEGS = [["...KK......KK...","..KKK......KKK.."],["....KK....KK....","...KKK....KKK..."],
              ["...KK......KK...","..KKK......KKK.."],["..KK........KK..",".KKK........KKK."]];
const BW = 16, BH = BOT.length + 2, BEAMX = 7;
function sprite(rows, x, y){ for(let j=0;j<rows.length;j++) for(let i=0;i<rows[j].length;i++){
  const c = rows[j][i]; if(c!=='.'){ ctx.fillStyle = COL[c]; ctx.fillRect(x+i, y+j, 1, 1);} } }
// eta: Hunger-Kuchler at 20 keV; r: interaction-volume glow radius (larger for low Z)
const TILES = [{s:'Al',eta:0.152,c:'#b9c2cc',r:5},{s:'Cu',eta:0.302,c:'#d08a3a',r:3},{s:'Au',eta:0.484,c:'#f2c230',r:2},
               {s:'Si',eta:0.164,c:'#8e9aaf',r:5},{s:'!',eta:0,c:'#6c4ce0',hazard:true}];
const TW = 14;
let tiles = [];
function layout(){ tiles = []; const n = Math.ceil(W / TW) + 1; for(let k=0;k<n;k++) tiles.push(TILES[(k*3+1)%TILES.length]); }
let bx = -BW-2, by = 0, vy = 0, frame = 0, firing = 0, target = null, signal = 0, done = new Set(), parts = [];
const ground = () => H - 11;
const etd = () => ({x: W - 10, y: Math.floor(H*0.45)});
function step(){
  frame++;
  const gy = ground() - BH;
  if(by === 0) by = gy;
  const cx = bx + BEAMX + 1, ti = Math.floor(cx / TW), t = tiles[ti];
  const ahead = tiles[Math.floor((bx + BW + 2) / TW)];
  if(ahead && ahead.hazard && by >= gy && vy === 0 && firing === 0) vy = -2.3;
  if(firing > 0){
    firing--;
    if(firing % 3 === 0 && target){
      const n = Math.random() < target.eta * 1.6 ? 1 + (Math.random() < target.eta ? 1 : 0) : 0;
      for(let k=0;k<n;k++) parts.push({x: cx, y: ground()-1, vx:(Math.random()-.5)*1.8, vy:-1.2-Math.random()*1.4, k:'bse', life:70});
      if(Math.random() < .6) parts.push({x: cx, y: ground()-1, vx:(Math.random()-.5)*.4, vy:-.3, k:'se', life:220});
      signal += n;
    }
    if(firing === 0) done.add(target.idx);
  } else {
    bx += 0.35;
    if(t && !t.hazard && !done.has(ti) && Math.abs(cx - (ti*TW + TW/2)) < 0.4 && by >= gy){
      firing = 75; target = {eta: t.eta, idx: ti, s: t.s, r: t.r};
    }
  }
  by += vy; if(vy !== 0){ vy += 0.11; if(by >= gy){ by = gy; vy = 0; } }
  if(bx > W + 4){ bx = -BW-2; done.clear(); }
  const e = etd();
  for(const p of parts){
    if(p.k === 'bse'){ p.vy += 0.05; p.x += p.vx; p.y += p.vy; }
    else { p.vx += (e.x - p.x) * 0.0009; p.vy += (e.y - p.y) * 0.0009; p.vx *= .985; p.vy *= .985; p.x += p.vx; p.y += p.vy; }
    p.life--;
  }
  parts = parts.filter(p => p.life > 0 && p.y < H && p.x > -2 && p.x < W + 2);
  if(frame % 5 === 0) hud.innerHTML = 'SIGNAL <b>' + String(signal).padStart(5,'0') + '</b>' +
     (target && firing > 0 ? '<br>' + target.s + ' &eta; <b>' + target.eta.toFixed(2) + '</b>' : '<br>&nbsp;');
}
function draw(){
  ctx.fillStyle = '#0b1f4b'; ctx.fillRect(0,0,W,H);
  ctx.fillStyle = 'rgba(255,255,255,0.045)';
  for(let x=0;x<W;x+=8) ctx.fillRect(x,0,1,H);
  for(let y=0;y<H;y+=8) ctx.fillRect(0,y,W,1);
  const e = etd();
  sprite(["..KKKKKK",".KLLLLLK","KLWBBBLK","KLBBBBLK","KLWBBBLK",".KLLLLLK","..KKKKKK","...KDK..","...KDK.."], e.x-4, e.y-3);
  const g = ground();
  tiles.forEach((t,k) => {
    const x = k*TW;
    ctx.fillStyle = t.c; ctx.fillRect(x, g, TW, H-g);
    ctx.fillStyle = 'rgba(0,0,0,.28)'; ctx.fillRect(x, g, TW, 1); ctx.fillRect(x+TW-1, g, 1, H-g);
    ctx.fillStyle = 'rgba(255,255,255,.35)';
    for(let i=2;i<TW;i+=3) for(let j=g+2;j<H;j+=3) ctx.fillRect(x+i, j, 1, 1);
    if(t.hazard && frame % 20 < 10){ ctx.fillStyle = '#ffb020'; ctx.fillRect(x+6, g-3, 2, 2); ctx.fillRect(x+5, g-5, 1, 2); ctx.fillRect(x+8,g-2,1,1); }
  });
  if(firing > 0 && target){
    const cx = Math.round(bx) + BEAMX + 1, r = target.r || 3, top = Math.round(by) + BOT.length;
    ctx.fillStyle = (frame % 4 < 2) ? '#1aa7ec' : '#8fd8ff';
    ctx.fillRect(cx-1, top, 2, g - top + 1);
    for(let dy=0; dy<=2*r; dy++){
      const half = Math.round(Math.sin(Math.PI * Math.min(dy/(1.6*r), 1)) * r);
      ctx.fillStyle = dy < 2 ? '#ffffff' : `rgba(160,225,255,${0.95 - dy/(2.6*r)})`;
      ctx.fillRect(cx - half, g + dy, 2*half || 1, 1);
    }
  }
  for(const p of parts){ ctx.fillStyle = p.k === 'bse' ? '#ffb020' : '#46d27a'; ctx.fillRect(Math.round(p.x), Math.round(p.y), 1, 1); }
  const airborne = by < ground() - BH;
  const legs = (firing > 0 || airborne) ? LEGS[0] : LEGS[Math.floor(frame/8)%4];
  sprite(BOT.concat(legs), Math.round(bx), Math.round(by));
}
function loop(){ step(); draw(); requestAnimationFrame(loop); }
resize(); layout();
const still = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
if(still){ bx = Math.floor(W*0.42); for(let i=0;i<40;i++) step(); firing = 40; target = {eta:.302, idx:-1, s:'Cu', r:3}; for(let i=0;i<30;i++) step(); draw(); }
else loop();
window.addEventListener('resize', () => { resize(); layout(); });
}
</script></body></html>"""


def hero(st):
    import streamlit.components.v1 as components
    components.html(HERO_HTML, height=270)


# ---------------------------------------------------------------- pixel icons + page sections
PIX = {"K": INK, "Y": AMBER, "G": "#9aa3ad", "L": "#d5dae0", "W": "#ffffff", "R": MAGENTA, "B": BEAM,
       "D": "#6b7480", "C": "#d08a3a", "N": NAVY, "V": VIOLET, "E": "#46d27a"}

ICONS = {
    "column": [
        "......KKKK......", ".....KYYYYK.....", ".....KKKKKK.....", ".....KLGGLK.....", ".....KCCCCK.....",
        ".....KLGGLK.....", ".....KCCCCK.....", "....KKCCCCKK....", ".KKKKKKKKKKKKKK.", "DKLWWLLLLLLWWLK.",
        "DKLWKLLLLLLWKLK.", ".KLLLLLRRLLLLLK.", ".KGGGGGGGGGGGGK.", ".KKKKKKBBKKKKKK.", "...KK......KK..."],
    "setup": [
        "....KKKKKK....", "...KLYYYYLK...", ".KKKKKKKKKKKK.", ".KWWWWWWWWWWK.", ".KWEWKKKKKKWK.",
        ".KWWWWWWWWWWK.", ".KWEWKKKKWWWK.", ".KWWWWWWWWWWK.", ".KWRWKKKKKKWK.", ".KWWWWWWWWWWK.",
        ".KWEWKKKWWWWK.", ".KWWWWWWWWWWK.", ".KKKKKKKKKKKK."],
    "image": [
        "KKKKKKKKKKKKKK", "KNNNNNNNNNNNNK", "KNLLNNNNNYYNNK", "KNLLNNNNNYYNNK", "KNNNNNWNNNNNNK",
        "KNNNNNNNNNNNNK", "KNNYYNNNNLLLNK", "KNNYYNNNNLLLNK", "KNNNNNNWNLLLNK", "KNNNNNNNNNNNNK",
        "KKKKKKKKKKKKKK", ".....KDDK.....", "...KKKKKKKK..."],
    "film": [
        "......BB......", "......BB......", "......BB......", ".....BWWB.....", "CCCCCCCCCCCCCC",
        "CCCCCCCCCCCCCC", "YYYYYYYYYYYYYY", "GGGGGGGGGGGGGG", "GGGGGGGGGGGGGG", "GGGGGGGGGGGGGG",
        "GGGGGGGGGGGGGG", "DDDDDDDDDDDDDD"],
    "chart": [
        "K.............", "K..........R..", "K.........R...", "K.....B..R....", "K....B..R.....",
        "K...B..R......", "K..B.R........", "K.BR..........", "KBR...........", "KR............",
        "KKKKKKKKKKKKKK"],
}


def pixel_svg(name, scale=4):
    rows = ICONS[name]
    w, h = max(len(r) for r in rows), len(rows)
    rects = "".join(f'<rect x="{i}" y="{j}" width="1" height="1" fill="{PIX[c]}"/>'
                    for j, r in enumerate(rows) for i, c in enumerate(r) if c != ".")
    return (f'<svg viewBox="0 0 {w} {h}" width="{w * scale}" height="{h * scale}" shape-rendering="crispEdges" '
            f'role="img" aria-label="{name} icon">{rects}</svg>')


STEPS = [
    ("column", "Learn the column", "Click any part of the SEM to see what it does, its equations and a live model."),
    ("setup", "Describe your sample", "Materials, substrate, coating, conductivity, magnetism and your research goal."),
    ("image", "Get an imaging plan", "Detector, kV, current and dwell from Monte Carlo + Rose criterion, with simulated images."),
    ("film", "Solve an unknown film", "Recover thickness and composition from BSE-vs-kV and EDS, with error bars."),
    ("chart", "Check the physics", "Benchmarks against published data and a full uncertainty budget."),
]


def welcome(st):
    cards = "".join(
        f'<div class="tw-step"><div class="tw-ico">{pixel_svg(ic)}</div><div class="tw-num">{i}</div>'
        f'<div class="tw-t">{t}</div><div class="tw-d">{d}</div></div>'
        for i, (ic, t, d) in enumerate(STEPS, 1))
    st.markdown(f"""
<style>
.tw-steps{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin:14px 0 6px}}
.tw-step{{position:relative;background:white;border:1px solid #e3e8f0;border-radius:14px;padding:14px 14px 12px;
  box-shadow:0 1px 2px rgba(20,33,61,.05);transition:transform .15s ease, box-shadow .15s ease}}
.tw-step:hover{{transform:translateY(-2px);box-shadow:0 6px 18px rgba(20,33,61,.10)}}
.tw-ico{{height:64px;display:flex;align-items:flex-end}}
.tw-num{{position:absolute;right:12px;top:12px;font-family:'Press Start 2P',monospace;font-size:12px;color:white;
  background:{NAVY};border-radius:6px;padding:6px 7px 5px;box-shadow:2px 2px 0 {MAGENTA}}}
.tw-t{{font-weight:700;color:{INK};margin-top:8px;font-size:15px}}
.tw-d{{color:#5a6478;font-size:13px;line-height:1.45;margin-top:2px}}
@media (max-width:1000px){{.tw-steps{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media (prefers-reduced-motion: reduce){{.tw-step{{transition:none}}}}
</style>
<div class="tw-steps">{cards}</div>""", unsafe_allow_html=True)


def section(st, step, title, blurb="", icon=None):
    ico = f'<div style="flex:none">{pixel_svg(icon, 3)}</div>' if icon else ""
    st.markdown(f"""
<div style="display:flex;gap:14px;align-items:center;margin:6px 0 10px">{ico}
<div><div style="font-family:'Press Start 2P',monospace;font-size:10px;color:{MAGENTA};letter-spacing:1px">STEP {step}</div>
<div style="font-size:24px;font-weight:700;color:{INK};letter-spacing:-.01em;line-height:1.2">{title}</div>
<div style="color:#5a6478;font-size:14px">{blurb}</div></div></div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- material "buddies" for tab 2
BUDDY = [
    "...KKKKKK...",
    "..KFFFFFFK..",
    ".KFHHFFFFFK.",
    ".KFHFFFFFFK.",
    ".KFWKFFWKFK.",
    ".KFWKFFWKFK.",
    ".KFFFFFFFFK.",
    ".KFFKFFKFFK.",
    ".KFFFKKFFFK.",
    "..KFFFFFFK..",
    "...KKKKKK...",
    "...KK..KK...",
]
_ELEMENT_COLOURS = {"Au": "#f2c230", "Cu": "#d08a3a", "Ag": "#dfe4ea", "Pt": "#cfd5dc", "Al": "#c3cad3",
                    "Ni": "#b7bfc8", "Fe": "#9aa3ad", "Ti": "#a7aeb8", "W": "#7d8691", "Si": "#8e9aaf",
                    "C": "#4b5260", "Zn": "#b9c3cf", "Sn": "#cdd3da", "Pb": "#8d94a3", "Mo": "#a2a9b3",
                    "Cr": "#c0c7d0", "Co": "#9fa7b2", "Ta": "#8b939f", "Ge": "#9aa6b6", "Mg": "#d6dbe1"}


def material_colour(name):
    from semtwin.materials import get_material
    m = get_material(name)
    syms = m.symbols
    if len(syms) == 1 and syms[0] in _ELEMENT_COLOURS:
        return _ELEMENT_COLOURS[syms[0]]
    if "H" in syms:                                   # polymers / organics
        return "#cfe8ff"
    if "O" in syms or "N" in syms:                    # oxides, nitrides, ceramics
        return "#f1ede4"
    if "C" in syms and len(syms) > 1:                 # carbides
        return "#5d6573"
    if "Cu" in syms and m.composition.get("Cu", 0) > 0.5:
        return "#c9963f"                              # brass / bronze
    z = m.mean_Z                                      # other metals / intermetallics: grey by mean Z
    g = int(np.clip(215 - 1.4 * z, 110, 215))
    return f"#{g:02x}{g + 6:02x}{g + 14:02x}"


def _buddy_svg(fill, hat=None, scale=5):
    rows = (["...hhhhhh...", "..hhhhhhhh.."] + BUDDY[1:]) if hat else BUDDY     # coating = cap on the head
    pal = {"K": INK, "F": fill, "H": "#ffffff", "W": "#ffffff", "h": hat or "#000"}
    rects = "".join(f'<rect x="{i}" y="{j}" width="1" height="1" fill="{pal[c]}"/>'
                    for j, r in enumerate(rows) for i, c in enumerate(r) if c != "." and c in pal)
    h = len(rows)
    return (f'<svg viewBox="0 0 12 {h}" width="{12 * scale}" height="{h * scale}" shape-rendering="crispEdges" '
            f'aria-hidden="true">{rects}</svg>')


def material_buddies(st, materials, coating_material=None, coating_label=None):
    """One small pixel character per selected material; it wears the coating as a hat."""
    from semtwin.materials import get_material
    from semtwin.analytical import eta_compound
    hat = material_colour(coating_material) if coating_material else None
    cards = []
    for k, name in enumerate(materials[:8]):
        m = get_material(name)
        cards.append(
            f'<div class="tw-buddy" style="animation-delay:{k * 0.25:.2f}s">{_buddy_svg(material_colour(name), hat)}'
            f'<div class="tw-bn">{name}</div><div class="tw-bs">Z̄ {m.mean_Z:.0f} · ρ {m.density:g} · '
            f'η {eta_compound(m, 20):.2f}</div></div>')
    note = f'<div class="tw-bnote">wearing {coating_label}</div>' if coating_label else ""
    st.markdown(f"""
<style>
.tw-buddies{{display:flex;gap:14px;flex-wrap:wrap;align-items:flex-end;margin:4px 0 8px}}
.tw-buddy{{text-align:center;min-width:92px;animation:twbob 2.4s ease-in-out infinite}}
.tw-buddy svg{{display:block;margin:0 auto 4px}}
.tw-bn{{font-weight:700;color:{INK};font-size:13px}}
.tw-bs{{color:#5a6478;font-size:11px}}
.tw-bnote{{color:#5a6478;font-size:12px;align-self:center}}
@keyframes twbob{{0%,100%{{transform:translateY(0)}}50%{{transform:translateY(-3px)}}}}
@media (prefers-reduced-motion: reduce){{.tw-buddy{{animation:none}}}}
</style>
<div class="tw-buddies">{''.join(cards)}{note}</div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- big step cards = the tab bar
NAV_CSS = f"""
.tw-nav{{display:grid;grid-template-columns:repeat(5,minmax(150px,1fr));gap:12px;padding:4px 2px 8px;overflow-x:auto}}
.tw-card{{all:unset;box-sizing:border-box;cursor:pointer;position:relative;display:flex;flex-direction:column;
  justify-content:flex-end;min-height:168px;padding:14px 14px 12px;border-radius:16px;background:white;
  border:1px solid #e3e8f0;box-shadow:0 1px 2px rgba(20,33,61,.06);transition:transform .15s ease,box-shadow .15s ease;
  font-family:Inter,system-ui,sans-serif}}
.tw-card:hover{{transform:translateY(-3px);box-shadow:0 8px 20px rgba(20,33,61,.12)}}
.tw-card:focus-visible{{outline:3px solid {AMBER};outline-offset:2px}}
.tw-card .ico{{position:absolute;left:14px;top:14px}}
.tw-card .num{{position:absolute;right:12px;top:12px;font-family:'Press Start 2P',monospace;font-size:12px;color:white;
  background:{NAVY};border-radius:6px;padding:6px 7px 5px;box-shadow:2px 2px 0 {MAGENTA}}}
.tw-card .t{{font-weight:700;color:{INK};font-size:16px;line-height:1.2}}
.tw-card .d{{color:#5a6478;font-size:12.5px;line-height:1.4;margin-top:3px}}
.tw-card.on{{background:linear-gradient(140deg,{NAVY},#17357a);border-color:{NAVY};box-shadow:0 8px 22px rgba(11,31,75,.28)}}
.tw-card.on .t{{color:white}} .tw-card.on .d{{color:#cfe0ff}}
.tw-card.on .num{{background:{AMBER};color:{NAVY}}}
@media (max-width:900px){{.tw-nav{{grid-template-columns:repeat(5,170px)}}}}
@media (prefers-reduced-motion: reduce){{.tw-card{{transition:none}}}}
"""


def nav_cards_inner(onclick_js="go"):
    return "".join(
        f'<button class="tw-card{" on" if i == 0 else ""}" data-i="{i}" onclick="{onclick_js}({i})">'
        f'<span class="ico">{pixel_svg(ic, 4)}</span><span class="num">{i + 1}</span>'
        f'<span class="t">{t}</span><span class="d">{d}</span></button>'
        for i, (ic, t, d) in enumerate(STEPS))




def _icon_uri(name):
    import base64
    return "data:image/svg+xml;base64," + base64.b64encode(pixel_svg(name, 4).encode()).decode()


def nav_buttons(st):
    """The five big step cards ARE the navigation (no tab bar). Each is a real Streamlit button styled as a
    card; the chosen page index lives in st.session_state['page']. Returns the active index."""
    page = st.session_state.get("page", 0)
    cols = st.columns(len(STEPS), gap="small")
    for i, (col, (ic, t, d)) in enumerate(zip(cols, STEPS)):
        with col:
            if st.button(t, key=f"nav_{i}", **FW):
                page = i
    st.session_state["page"] = page
    rules = []
    for i, (ic, t, d) in enumerate(STEPS):
        on = i == page
        rules.append(f"""
.st-key-nav_{i} button {{
  position: relative; height: 172px; width: 100%; border-radius: 16px !important; text-align: left;
  display: flex; flex-direction: column; align-items: flex-start; justify-content: flex-end;
  padding: 14px 14px 12px !important;
  background: {'linear-gradient(140deg,' + NAVY + ',#17357a)' if on else 'white'} !important;
  border: 1px solid {NAVY if on else '#e3e8f0'} !important;
  box-shadow: {'0 8px 22px rgba(11,31,75,.28)' if on else '0 1px 2px rgba(20,33,61,.06)'} !important;
  transition: transform .15s ease, box-shadow .15s ease;
}}
.st-key-nav_{i} button::before {{
  content: ""; position: absolute; left: 14px; top: 14px; width: 64px; height: 64px;
  background: url("{_icon_uri(ic)}") no-repeat left bottom / contain;
}}
.st-key-nav_{i} button::after {{
  content: "{i + 1}"; position: absolute; right: 12px; top: 12px; font-family: 'Press Start 2P', monospace;
  font-size: 12px; color: {NAVY if on else 'white'}; background: {AMBER if on else NAVY}; border-radius: 6px;
  padding: 6px 7px 5px; box-shadow: 2px 2px 0 {MAGENTA};
}}
.st-key-nav_{i} button p {{ font-weight: 700 !important; font-size: 16px !important; line-height: 1.2;
  color: {'white' if on else INK} !important; margin: 0; }}
.st-key-nav_{i} button [data-testid="stMarkdownContainer"]::after {{
  content: "{d}"; display: block; font-size: 12.5px; line-height: 1.4; margin-top: 3px; font-weight: 400;
  color: {'#cfe0ff' if on else '#5a6478'};
}}
.st-key-nav_{i} button:hover {{ transform: translateY(-3px); box-shadow: 0 8px 20px rgba(20,33,61,.14) !important;
  border-color: {BEAM} !important; }}
.st-key-nav_{i} button:focus-visible {{ outline: 3px solid {AMBER} !important; outline-offset: 2px; }}
""")
    # show only the active page; the others still run (so every input keeps its value) but are hidden
    hidden = ", ".join(f'[class*="st-key-page_{j}"]' for j in range(len(STEPS)) if j != page)
    rules.append(f"{hidden} {{ display: none !important; }}")
    rules.append("@media (prefers-reduced-motion: reduce) { [class*='st-key-nav_'] button { transition: none !important; } }")
    st.markdown("<style>" + "".join(rules) + "</style>", unsafe_allow_html=True)
    return page


def next_step(st, target, label, key):
    """Big call-to-action at the bottom of a page that moves the user to page `target`."""
    st.write("")
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        if st.button(f"{label}  →", key=key, type="primary", **FW):
            st.session_state["page"] = target
            st.session_state["_scroll_top"] = True
            st.rerun()
    st.markdown(f"<style>.st-key-{key} button {{ min-height: 56px; font-size: 1.05rem !important; "
                f"border-radius: 14px !important; box-shadow: 0 6px 18px rgba(224,17,95,.25); }}</style>",
                unsafe_allow_html=True)


def scroll_to_top_if_requested(st):
    """After a 'next step' click, scroll back to the top (best effort; harmless if the browser blocks it)."""
    if st.session_state.pop("_scroll_top", False):
        import streamlit.components.v1 as components
        components.html("<script>try{const d=window.parent.document;"
                        "(d.querySelector('[data-testid=\"stMain\"]')||d.querySelector('section.main')||{}).scrollTo?.(0,0);"
                        "window.parent.scrollTo(0,0);}catch(e){}</script>", height=0)
