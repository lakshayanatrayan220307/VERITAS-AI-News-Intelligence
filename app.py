import html
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path
import joblib
from PIL import Image
import pytesseract
import streamlit as st
import streamlit.components.v1 as components
from news_investigator import search_news

# =====================================================
# VERITAS CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "fake_news_model.pkl"

DATABASE_PATH = BASE_DIR / "veritas_history.db"

# Cross-platform Tesseract configuration
if os.name == "nt":
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
else:
    pytesseract.pytesseract.tesseract_cmd = "tesseract"

# =====================================================
# LOAD TRAINED MACHINE LEARNING MODEL
# =====================================================


@st.cache_resource
def load_veritas_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


model_data = load_veritas_model()

# =====================================================
# VERITAS LABEL MAPPING
# =====================================================

def get_label_name(class_id):

    if model_data is None:
        return "UNKNOWN"

    label_mapping = model_data.get("label_mapping", {})

    return label_mapping.get(
        int(class_id),
        "UNKNOWN"
    )


# =====================================================
# SCAN HISTORY DATABASE
# =====================================================

def init_history_db():

    connection = sqlite3.connect(DATABASE_PATH)

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scanned_at TEXT NOT NULL,
            input_method TEXT NOT NULL,
            news_text TEXT NOT NULL,
            nb_prediction INTEGER NOT NULL,
            svm_prediction INTEGER NOT NULL
        )
    """)

    connection.commit()
    connection.close()


# Initialize the database when VERITAS starts.
init_history_db()

def save_scan_to_history(news_text, input_method, nb_prediction, svm_prediction):

    connection = sqlite3.connect(DATABASE_PATH)
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO scan_history
        (scanned_at, input_method, news_text, nb_prediction, svm_prediction)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            input_method,
            news_text,
            nb_prediction,
            svm_prediction,
        ),
    )

    connection.commit()
    connection.close()


def get_scan_history():

    connection = sqlite3.connect(DATABASE_PATH)
    cursor = connection.cursor()

    cursor.execute("""
        SELECT id, scanned_at, input_method, news_text,
               nb_prediction, svm_prediction
        FROM scan_history
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records

def delete_scan_from_history(scan_id):

    connection = sqlite3.connect(DATABASE_PATH)
    cursor = connection.cursor()

    cursor.execute(
        "DELETE FROM scan_history WHERE id = ?",
        (scan_id,)
    )

    connection.commit()
    connection.close()

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="VERITAS | AI News Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown(
    """
<style>

@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded');
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #050909;
    --panel: #0a1212;
    --green: #00ff88;
    --cyan: #00e5ff;
    --muted: #78918a;
    --border: rgba(0,255,136,0.17);
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg);
    color: #e6fff5;
    font-family: 'Space Grotesk', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background-color: #070e0e;
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    font-family: 'Space Grotesk', sans-serif;
}

[data-testid="stAppDeployButton"] {
    display: none;
}

[data-testid="stSidebar"] {
    visibility: visible !important;
}

/* FIX SIDEBAR TOGGLE ICON */

[data-testid="stSidebarCollapsedControl"] span,
[data-testid="stSidebarCollapsedControl"] i {
    font-family: "Material Symbols Rounded" !important;
    font-feature-settings: "liga";
    font-size: 24px !important;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* SIDEBAR BRAND */

.brand {
    font-family: 'Share Tech Mono', monospace;
    font-size: 30px;
    font-weight: bold;
    color: var(--green);
    letter-spacing: 5px;
}

.brand-sub {
    font-size: 10px;
    color: var(--muted);
    letter-spacing: 3px;
    margin-top: -5px;
}

.side-label {
    color: var(--muted);
    font-family: 'Share Tech Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: 32px;
    margin-bottom: 12px;
}

/* NAVIGATION */

div[data-testid="stRadio"] label {
    color: #a9c4ba !important;
    font-size: 13px;
}

div[data-testid="stRadio"] label:hover {
    color: var(--green) !important;
}

/* HOME PAGE */

.hero-tag {
    color: var(--cyan);
    font-family: 'Share Tech Mono', monospace;
    letter-spacing: 4px;
    font-size: 11px;
}

.hero-title {
    color: #eafff6;
    font-size: clamp(30px, 4vw, 48px);
    font-weight: 700;
    line-height: 1.2;
}

.hero-highlight {
    color: var(--green);
    font-size: clamp(21px, 3vw, 28px);
    font-weight: 600;
}

.hero-description {
    color: #9bb5aa;
    font-size: 15px;
    line-height: 1.9;
}

/* BUTTON */

.stButton > button {
    background: rgba(0,255,136,0.08);
    color: var(--green);
    border: 1px solid var(--green);
    border-radius: 6px;
    min-height: 48px;
    font-family: 'Share Tech Mono', monospace;
    letter-spacing: 1px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: var(--green);
    color: #00130b;
    border-color: var(--green);
}

/* OTHER PAGE HEADINGS */

.page-heading {
    color: var(--cyan);
    font-family: 'Share Tech Mono', monospace;
    letter-spacing: 2px;
    font-size: 12px;
}

div[data-testid="stAlert"] {
    background: #0a1713;
}


/* FIX STREAMLIT SIDEBAR COLLAPSE ICON */

[data-testid="stSidebarCollapseButton"] span,
[data-testid="stSidebarCollapsedControl"] span,
[data-testid="stIconMaterial"] {
    font-family: 'Material Symbols Rounded' !important;
    font-weight: normal !important;
    font-style: normal !important;
    font-size: 24px !important;
    line-height: 1 !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    white-space: nowrap !important;
    direction: ltr !important;
    font-feature-settings: 'liga' !important;
    -webkit-font-feature-settings: 'liga' !important;
}

[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapsedControl"] {
    color: #00ff88 !important;
}


/* =========================================
   VERITAS CINEMATIC GLITCH TRANSITION
========================================= */

.veritas-glitch-overlay {
    position: fixed;
    inset: 0;
    z-index: 999999;
    pointer-events: none;
    overflow: hidden;
    background: rgba(0, 8, 7, 0.92);
    animation: glitchScreen 0.75s ease-out forwards;
}

.veritas-glitch-overlay::before {
    content: "";
    position: absolute;
    inset: 0;
    background:
        repeating-linear-gradient(
            to bottom,
            transparent 0px,
            transparent 3px,
            rgba(0, 255, 136, 0.16) 4px,
            transparent 5px
        );
    animation: glitchScan 0.75s steps(5) forwards;
}

.veritas-glitch-overlay::after {
    content: "";
    position: absolute;
    inset: 0;
    background:
        linear-gradient(
            90deg,
            transparent 0%,
            rgba(0, 255, 136, 0.35) 48%,
            rgba(0, 229, 255, 0.35) 52%,
            transparent 100%
        );
    mix-blend-mode: screen;
    animation: glitchFlash 0.75s steps(4) forwards;
}

@keyframes glitchScreen {
    0% {
        opacity: 0;
        transform: translateX(0);
    }
    12% {
        opacity: 1;
        transform: translateX(-8px);
    }
    25% {
        transform: translateX(7px);
    }
    40% {
        transform: translateX(-4px);
    }
    60% {
        opacity: 0.9;
        transform: translateX(3px);
    }
    100% {
        opacity: 0;
        transform: translateX(0);
        visibility: hidden;
    }
}

@keyframes glitchScan {
    0% { transform: translateY(-100%); }
    35% { transform: translateY(10%); }
    65% { transform: translateY(-5%); }
    100% { transform: translateY(100%); }
}

@keyframes glitchFlash {
    0%, 100% { opacity: 0; }
    15%, 35% { opacity: 1; }
    50% { opacity: 0.25; }
    70% { opacity: 0.8; }
}

.stApp{background:
  linear-gradient(rgba(0,255,136,.035) 1px,transparent 1px) 0 0/44px 44px,
  linear-gradient(90deg,rgba(0,255,136,.035) 1px,transparent 1px) 0 0/44px 44px,
  var(--bg);color:var(--text)}
header[data-testid="stHeader"]{background:transparent}
section[data-testid="stSidebar"]{background:#07100f;border-right:1px solid var(--line)}
section[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:8px 12px;border-radius:8px;border:1px solid transparent;transition:.25s}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover{border-color:var(--line);background:rgba(0,255,136,.07);transform:translateX(5px)}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){border-color:var(--green);background:rgba(0,255,136,.12);box-shadow:0 0 14px rgba(0,255,136,.2)}

section[data-testid="stSidebar"] p{color:var(--text)!important}
.stButton>button{min-height:52px;background:#061a12;color:var(--green);border:1px solid var(--green);border-radius:10px;letter-spacing:2px;transition:.25s}
.stButton>button:hover{background:var(--green);color:#03110a;border-color:var(--green);box-shadow:0 0 28px rgba(0,255,136,.55);transform:translateY(-2px)}

:root{--teal:#00ffd0;--text:#e6fff6;--line:rgba(0,255,136,.22)}
.eyebrow{font-family:'Share Tech Mono',monospace;color:var(--cyan);letter-spacing:6px;font-size:14px;margin:8px 0}
.hero-title{font:700 clamp(34px,4vw,58px)/1.12 'Space Grotesk',sans-serif;color:var(--text);margin:14px 0}
.hero-title span{background:linear-gradient(90deg,var(--green),var(--cyan),var(--green));background-size:200%;-webkit-background-clip:text;background-clip:text;color:transparent;animation:shine 4s linear infinite}
@keyframes shine{to{background-position:200%}}
.lead{color:#8ca8a0;font-size:17px;line-height:1.8}

.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:12px 0}
.card{position:relative;overflow:hidden;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:20px;min-height:120px;transition:.3s}
.card:hover{transform:translateY(-6px);border-color:var(--green);box-shadow:0 10px 30px rgba(0,255,136,.18)}
.card::after{content:"";position:absolute;top:0;left:-100%;width:60%;height:2px;background:linear-gradient(90deg,transparent,var(--cyan),transparent);transition:.6s}
.card:hover::after{left:130%}
.card b{display:block;font:700 17px 'Space Grotesk',sans-serif;color:var(--teal);margin-bottom:8px}
.card p{color:#8ca8a0;font-size:14px;margin:0}
.note{border-left:3px solid var(--cyan);padding:10px 16px;color:#8ca8a0;font-size:14px;margin-top:24px;background:rgba(0,229,255,.05)}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}

[class*="st-key-scan_card_"]{background:#09110f;border:1px solid var(--line);border-radius:14px;padding:18px;margin-bottom:6px;transition:.3s}
[class*="st-key-scan_card_"]:hover{border-color:var(--green);box-shadow:0 8px 26px rgba(0,255,136,.16);transform:translateY(-3px)}
[data-testid="stExpander"] details{border-color:var(--line);transition:.25s}
[data-testid="stExpander"] details:hover{border-color:var(--cyan)}
[data-testid="stFileUploaderDropzone"]{background:#09110f;border:1px dashed var(--green);transition:.25s}
[data-testid="stFileUploaderDropzone"]:hover{box-shadow:0 0 22px rgba(0,255,136,.25)}
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label{padding:6px 14px;border:1px solid var(--line);border-radius:20px;transition:.25s}
[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked){border-color:var(--green);background:rgba(0,255,136,.12)}
[data-testid="stWidgetLabel"] p,[data-testid="stMain"] [role="radiogroup"] p{color:#e6fff6!important}
[data-testid="stTextInput"] [data-baseweb="input"],[data-testid="stTextInput"] [data-baseweb="base-input"],[data-testid="stTextInput"] input{background:#09110f!important;color:#e6fff6!important}
[data-testid="stProgress"] [role="progressbar"] div div div{background:linear-gradient(90deg,#00ff88,#00e5ff)!important}
.steps{display:flex;gap:10px;margin:18px 0 4px}
.step{flex:1;display:flex;gap:10px;align-items:center;padding:10px 14px;border-bottom:3px solid var(--line);font:13px 'Share Tech Mono',monospace;letter-spacing:3px;color:#8ca8a0}
.step em{font-style:normal;width:26px;height:26px;border-radius:50%;border:1px solid currentColor;display:grid;place-items:center;letter-spacing:0}
.step.done{color:#00ff88;border-color:#00ff88}
.step.now{color:#00e5ff;border-color:#00e5ff;--c:#00e5ff}
.step.now em{animation:pulse 1.4s infinite}
.st-key-scanner_method_selector button{position:relative;overflow:hidden;min-height:150px!important;border-radius:4px 22px!important}
.st-key-scanner_method_selector button p{font-size:16px;letter-spacing:2px}
.st-key-scanner_method_selector button::before{content:"";position:absolute;left:0;right:0;top:-4px;height:2px;background:#00e5ff;box-shadow:0 0 14px #00e5ff;opacity:0}
.st-key-scanner_method_selector button:hover::before,.st-key-scanner_method_selector button[data-testid="stBaseButton-primary"]::before{opacity:1;animation:scanline 1.8s linear infinite}
@keyframes scanline{from{top:0}to{top:100%}}
.console{border:1px solid var(--line);border-radius:14px;padding:16px 20px;background:#09110f;animation:rise .4s ease-out}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:10px 0 16px}
.tile{border-left:2px solid #00ff88;padding:4px 12px;transition:.25s}
.tile:hover{background:rgba(0,255,136,.09);transform:translateY(-3px)}
.tile b{display:block;font-size:26px;color:#00ffd0}
.tile span,.hint{font:11px 'Share Tech Mono',monospace;color:#8ca8a0;letter-spacing:2px}
.meter{height:10px;border-radius:8px;background:rgba(0,255,136,.1);overflow:hidden;margin-bottom:8px}
.meter i{display:block;height:100%;background:repeating-linear-gradient(115deg,#00ff88 0 10px,#00e5ff 10px 20px);background-size:200% 100%;animation:flow 6s linear infinite}
@keyframes flow{to{background-position:-200% 0}}
.chips{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:8px 0}
.chip{border:1px solid;border-radius:30px;padding:6px 16px;cursor:help;transition:.2s;color:#e6fff6}
.chip:hover{transform:scale(1.15) rotate(-2deg);box-shadow:0 0 18px rgba(0,229,255,.45)}
.verdict{display:flex;gap:22px;align-items:center;border:1px solid var(--c);border-radius:16px;padding:26px;background:#09110f;box-shadow:0 0 28px color-mix(in srgb,var(--c) 30%,transparent);animation:rise .6s ease-out}
.verdict .ring{flex:none;width:82px;height:82px;border-radius:50%;border:2px solid var(--c);display:grid;place-items:center;font-size:34px;color:var(--c);animation:pulse 1.6s ease-out infinite}
.verdict b{display:block;font:700 30px 'Space Grotesk',sans-serif;color:var(--c);letter-spacing:2px}
.verdict span{color:#8ca8a0}
.card.model b{font-size:28px;color:var(--c)}
@keyframes pulse{0%{box-shadow:0 0 0 0 color-mix(in srgb,var(--c) 60%,transparent)}100%{box-shadow:0 0 0 18px transparent}}
@keyframes rise{from{opacity:0;transform:translateY(18px)}}

</style>
""",
    unsafe_allow_html=True,
)


# =====================================================
# INTERACTIVE UI HELPERS
# =====================================================

def embed(html, height):
    if hasattr(st, "iframe"):          # newer Streamlit
        st.iframe(html, height=height)
    else:                              # older Streamlit
        components.html(html, height=height)


BASE = """<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Space+Grotesk:wght@400;700&display=swap');
body{margin:0;background:transparent;color:#e6fff6;font-family:'Space Grotesk',sans-serif;overflow:hidden}
</style>"""

RADAR = BASE + """
<canvas id="c" style="display:block;margin:auto;cursor:crosshair"></canvas>
<div id="info" style="text-align:center;font:14px 'Share Tech Mono',monospace;color:#00e5ff;height:22px">HOVER A SIGNAL</div>
<script>
const c=document.getElementById('c'),x=c.getContext('2d'),info=document.getElementById('info');
const S=Math.min(360,innerWidth||360),m=S/2,R=m-14,d=devicePixelRatio||1;
c.width=c.height=S*d;c.style.width=c.style.height=S+'px';x.scale(d,d);
const blips=[[.55,.6,'INPUT: news text enters'],[.7,2.2,'TF-IDF: words become weights'],
             [.45,3.9,'NAIVE BAYES: first opinion'],[.75,5.4,'LINEAR SVM: second opinion']]
  .map(b=>({x:m+Math.cos(b[1])*R*b[0],y:m+Math.sin(b[1])*R*b[0],a:b[1],t:b[2],g:0}));
let ang=0,hover=null,last=0;
c.onmousemove=e=>{const r=c.getBoundingClientRect();
  hover=blips.find(b=>Math.hypot(b.x-(e.clientX-r.left),b.y-(e.clientY-r.top))<18)||null;
  info.textContent=hover?hover.t:'HOVER A SIGNAL';};
c.onmouseleave=()=>{hover=null;info.textContent='HOVER A SIGNAL'};
function frame(now){
  ang=(ang+Math.min(now-last,50)*.0015)%(Math.PI*2);last=now;
  x.clearRect(0,0,S,S);x.strokeStyle='rgba(0,255,136,.3)';x.lineWidth=1;
  for(let i=1;i<=4;i++){x.beginPath();x.arc(m,m,R*i/4,0,7);x.stroke()}
  x.beginPath();x.moveTo(m-R,m);x.lineTo(m+R,m);x.moveTo(m,m-R);x.lineTo(m,m+R);x.stroke();
  for(let i=0;i<30;i++){x.fillStyle=`rgba(0,255,136,${.22*(1-i/30)})`;
    x.beginPath();x.moveTo(m,m);x.arc(m,m,R,ang-(i+1)*.03,ang-i*.03);x.fill()}
  blips.forEach(b=>{
    const behind=(ang-b.a+Math.PI*2)%(Math.PI*2);
    b.g=b===hover?1:Math.max(0,1-behind/4);
    x.shadowColor='#00ff88';x.shadowBlur=22*b.g;
    x.fillStyle=b===hover?'#00e5ff':`rgba(230,255,246,${.25+.75*b.g})`;
    const k=b===hover?1.3:1;x.fillRect(b.x-10*k,b.y-13*k,20*k,26*k);
    x.shadowBlur=0;x.fillStyle='#07100f';
    for(let i=0;i<4;i++)x.fillRect(b.x-6*k,b.y+(-7+i*5)*k,12*k,2*k);
  });
  x.fillStyle='#00ff88';x.beginPath();x.arc(m,m,6,0,7);x.fill();
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
</script>"""

STATS = BASE + """<style>
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px}
.s{background:#09110f;border:1px solid rgba(0,255,136,.22);border-radius:12px;padding:16px}
.s b{display:block;font-size:30px;color:#00ffd0}
.s span{font:12px 'Share Tech Mono',monospace;color:#8ca8a0;letter-spacing:2px}
</style>
<div class="g">
<div class="s"><b data-v="63678">0</b><span>CLEANED ARTICLES</span></div>
<div class="s"><b data-v="50" data-s="K">0</b><span>TF-IDF FEATURES</span></div>
<div class="s"><b data-v="96.22" data-s="%" data-d="2">0</b><span>SVM · WELFAKE TEST</span></div>
<div class="s"><b data-v="65.73" data-s="%" data-d="2">0</b><span>SVM · BUZZFEED EXTERNAL</span></div>
</div>
<script>
document.querySelectorAll('b').forEach(e=>{const v=+e.dataset.v,d=+(e.dataset.d||0);let t0;
function f(t){t0??=t;const p=Math.min((t-t0)/1400,1);
e.textContent=(v*(1-(1-p)**3)).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d})+(e.dataset.s||'');
if(p<1)requestAnimationFrame(f)}requestAnimationFrame(f)});
</script>"""

PIPE = BASE + """<style>
.r{display:flex;gap:8px;align-items:center}
button{flex:1;padding:14px 6px;background:#09110f;color:#8ca8a0;border:1px solid rgba(0,255,136,.22);border-radius:10px;font:13px 'Share Tech Mono',monospace;cursor:pointer;transition:.25s}
button:hover,button.on{color:#00ff88;border-color:#00ff88;box-shadow:0 0 16px rgba(0,255,136,.35)}
i{color:#00e5ff;font-style:normal}
#d{display:flex;gap:22px;align-items:center;margin-top:16px;padding:22px 24px;position:relative;overflow:hidden;
 background:linear-gradient(100deg,rgba(0,255,136,.13),rgba(0,229,255,.03) 60%,#09110f);
 clip-path:polygon(0 0,calc(100% - 28px) 0,100% 28px,100% 100%,28px 100%,0 calc(100% - 28px));min-height:92px;box-sizing:border-box}
#d.in{animation:in .45s ease-out}
@keyframes in{from{opacity:0;transform:translateX(30px)}}
#num{font:700 58px 'Share Tech Mono',monospace;color:transparent;-webkit-text-stroke:1.5px #00ff88;text-shadow:0 0 22px rgba(0,255,136,.45)}
#body{border-left:2px solid #00e5ff;padding-left:22px;flex:1}
#head{font:14px 'Share Tech Mono',monospace;color:#00e5ff;letter-spacing:4px;margin-bottom:8px}
#txt{font-size:17px;line-height:1.5}
#txt::after{content:"▌";color:#00ff88;animation:blink .8s steps(2) infinite}
@keyframes blink{50%{opacity:0}}
#bar{position:absolute;left:0;top:0;height:3px;background:linear-gradient(90deg,#00ff88,#00e5ff)}
</style>
<div class="r" id="r"></div>
<div id="d"><div id="bar"></div><div id="num"></div><div id="body"><div id="head"></div><div id="txt"></div></div></div>
<script>
const s=[['INPUT','Submit news by pasting text, uploading a TXT file or image, or using the camera.'],
['EXTRACT','The text is pulled out of your input and prepared for the models.'],
['TF-IDF','Each word is weighted: frequent in this article but rare overall scores higher.'],
['CLASSIFY','Multinomial Naive Bayes and Linear SVM each predict REAL or FAKE.'],
['VERDICT','You see the result, and the scan is saved to Scan History.']];
const $=id=>document.getElementById(id),r=$('r'),WAIT=5000;let i=0,typer,timer,auto=true;
s.forEach((v,n)=>{if(n)r.insertAdjacentHTML('beforeend','<i>›</i>');
const b=document.createElement('button');b.textContent=v[0];b.onclick=()=>{auto=false;show(n)};r.appendChild(b)});
function show(n){i=n;clearInterval(typer);clearTimeout(timer);
 r.querySelectorAll('button').forEach((b,k)=>b.classList.toggle('on',k===n));
 const d=$('d');d.classList.remove('in');void d.offsetWidth;d.classList.add('in');
 $('num').textContent='0'+(n+1);$('head').textContent='STAGE // '+s[n][0];
 let c=0;$('txt').textContent='';typer=setInterval(()=>{$('txt').textContent=s[n][1].slice(0,++c);if(c>=s[n][1].length)clearInterval(typer)},18);
 const bar=$('bar');bar.style.transition='none';bar.style.width='0';void bar.offsetWidth;
 if(auto){bar.style.transition='width '+WAIT+'ms linear';bar.style.width='100%';timer=setTimeout(()=>show((i+1)%s.length),WAIT)}}
show(0);
</script>"""


def show_verdict(label, detail):
    color, icon = {
        "REAL": ("#00ff88", "✓"),
        "FAKE": ("#ff5470", "✕"),
    }.get(label, ("#ffb347", "!"))
    st.markdown(
        f'<div class="verdict" style="--c:{color}"><div class="ring">{icon}</div>'
        f'<div><b>{label}</b><span>{detail}</span></div></div>',
        unsafe_allow_html=True,
    )


# =====================================================
# NAVIGATION CALLBACKS
# =====================================================

if "show_glitch" not in st.session_state:
    st.session_state["show_glitch"] = False

if "glitch_nonce" not in st.session_state:
    st.session_state["glitch_nonce"] = 0


def handle_navigation_change():
    st.session_state["show_glitch"] = True
    st.session_state["glitch_nonce"] += 1


def open_news_scanner():
    st.session_state["navigation"] = "⌕  News Scanner"
    st.session_state["show_glitch"] = True
    st.session_state["glitch_nonce"] += 1


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown('<div class="brand">◈ VERITAS</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="brand-sub">AI NEWS INTELLIGENCE</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="side-label">NAVIGATION SYSTEM</div>',
        unsafe_allow_html=True,
    )

    pages = [
        "◈  Dashboard",
        "⌕  News Scanner",
        "◷  Scan History",
        "▤  Model Analytics",
    ]

    selected = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed",
        key="navigation",
        on_change=handle_navigation_change,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.caption("VERITAS v1.0.0 | BUILD 2026")


# =====================================================
# CINEMATIC PAGE TRANSITION
# =====================================================

if st.session_state.get("show_glitch", False):
    glitch_id = st.session_state["glitch_nonce"]

    st.html(f"""
        <div
            id="veritas-glitch-{glitch_id}"
            class="veritas-glitch-overlay">
        </div>
    """)

    st.session_state["show_glitch"] = False

# =====================================================
# DASHBOARD / HOME PAGE
# =====================================================

if selected == "◈  Dashboard":
    left, right = st.columns([1.5, 1], vertical_alignment="center")
    with left:
        st.markdown(
            '<div class="eyebrow">INTELLIGENCE · ANALYSIS · DETECTION</div>'
            '<div class="hero-title">See Beyond<br><span>the Headlines.</span></div>'
            '<p class="lead">VERITAS uses Natural Language Processing and Machine Learning to spot '
            'language patterns linked to misleading or unreliable news.</p>',
            unsafe_allow_html=True)
        st.button("⌕  START NEWS ANALYSIS", on_click=open_news_scanner, use_container_width=True)
    with right:
        embed(RADAR, 395)

    embed(STATS, 110)

    st.markdown('<div class="eyebrow">HOW IT WORKS · CLICK A STAGE</div>', unsafe_allow_html=True)
    embed(PIPE, 200)

    st.markdown(
        '<div class="eyebrow">TECHNOLOGY STACK</div><div class="cards">'
        '<div class="card"><b>Python</b><p>Core language for training and the app.</p></div>'
        '<div class="card"><b>Streamlit</b><p>Turns the models into a web app.</p></div>'
        '<div class="card"><b>NLP / TF-IDF</b><p>Converts text into numeric features.</p></div>'
        '<div class="card"><b>Naive Bayes</b><p>Fast probabilistic classifier.</p></div>'
        '<div class="card"><b>Linear SVM</b><p>Finds the boundary between real and fake.</p></div>'
        '</div><div class="note">VERITAS identifies patterns learned from its training dataset. '
        'It does not independently verify news against external sources.</div>',
        unsafe_allow_html=True)



# =====================================================
# NEWS SCANNER
# =====================================================

elif selected == "⌕  News Scanner":

    st.markdown(
        '<p class="page-heading">INTELLIGENCE / NEWS SCANNER</p>',
        unsafe_allow_html=True,
    )

    st.title("News Scanner")
    st.markdown(
        "Choose an input method to submit news for intelligence analysis."
    )

    # -------------------------------------------------
    # SESSION STATES
    # -------------------------------------------------

    if "scanner_input_method" not in st.session_state:
        st.session_state.scanner_input_method = "⌨️ Paste Text"

    if "scanner_animation_nonce" not in st.session_state:
        st.session_state.scanner_animation_nonce = 0

    if "scanner_animated_method" not in st.session_state:
        st.session_state.scanner_animated_method = None

    # -------------------------------------------------
    # INPUT METHODS
    # -------------------------------------------------

    input_options = [
        ("⌨️  PASTE TEXT", "⌨️ Paste Text", "Enter news manually", "scanner_btn_paste"),
        ("📄  TXT UPLOAD", "📄 TXT Upload", "Import a text document", "scanner_btn_txt"),
        ("📷  CAMERA", "📷 Camera", "Capture news directly", "scanner_btn_camera"),
        ("▧  IMAGE UPLOAD", "🖼️ Image Upload", "Upload a news image", "scanner_btn_image"),
    ]

    button_key_map = {
        "⌨️ Paste Text": "scanner_btn_paste",
        "📄 TXT Upload": "scanner_btn_txt",
        "📷 Camera": "scanner_btn_camera",
        "🖼️ Image Upload": "scanner_btn_image",
    }

    # -------------------------------------------------
    # SCANNER INPUT STYLING
    # -------------------------------------------------

    st.markdown("""
    <style>

    .st-key-scanner_method_selector button {
        min-height: 100px;
        width: 100%;
        background: #091211;
        border: 1px solid rgba(0,255,136,0.25);
        border-radius: 12px;
        color: #b8d4cc;
        font-family: 'Share Tech Mono', monospace;
        font-size: 13px;
        transition: all 0.25s ease;
    }

    .st-key-scanner_method_selector button:hover {
        background: rgba(0,255,136,0.09);
        border: 1px solid #00ff88;
        color: #00ff88;
        box-shadow: 0 0 12px rgba(0,255,136,0.3);
        transform: translateY(-3px);
    }

    .st-key-scanner_method_selector
    button[data-testid="stBaseButton-primary"] {
        background: rgba(0,255,136,0.12);
        border: 1px solid #00ff88;
        color: #00ff88;
        box-shadow: 0 0 12px rgba(0,255,136,0.22);
    }

    .st-key-scanner_method_selector button:active {
        transform: scale(0.96);
    }

    /* Text box styling */

    div[data-testid="stTextArea"] textarea {
        background: #091211 !important;
        color: #e6fff5 !important;
        border: 1px solid rgba(0,255,136,0.35) !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }

    div[data-testid="stTextArea"] textarea:focus {
        border: 1px solid #00ff88 !important;
        box-shadow: 0 0 12px rgba(0,255,136,0.18) !important;
    }

    /* Main scan button */

    .st-key-veritas_scan_button button {
        min-height: 58px;
        width: 100%;
        background: linear-gradient(
            90deg,
            rgba(0,255,136,0.13),
            rgba(0,229,255,0.10)
        );
        border: 1px solid #00ff88;
        border-radius: 9px;
        color: #00ff88;
        font-family: 'Share Tech Mono', monospace;
        font-size: 16px;
        font-weight: bold;
        letter-spacing: 3px;
        box-shadow: 0 0 12px rgba(0,255,136,0.12);
        transition: all 0.25s ease;
    }

    .st-key-veritas_scan_button button:hover {
        background: rgba(0,255,136,0.20);
        border: 1px solid #00e5ff;
        color: #00e5ff;
        box-shadow:
            0 0 15px rgba(0,255,136,0.45),
            0 0 30px rgba(0,229,255,0.18);
        transform: translateY(-2px);
    }

    .st-key-veritas_scan_button button:active {
        transform: scale(0.98);
    }

    </style>
    """, unsafe_allow_html=True)

    # -------------------------------------------------
    # CLICKED BUTTON ANIMATION
    # -------------------------------------------------

    animation_id = st.session_state.scanner_animation_nonce
    animated_method = st.session_state.scanner_animated_method

    if animated_method is not None:

        animated_button_key = button_key_map[animated_method]

        st.markdown(f"""
        <style>

        @keyframes veritasPulse{animation_id} {{
            0% {{
                filter: brightness(1);
                box-shadow: 0 0 0 rgba(0,255,136,0);
            }}
            30% {{
                filter: brightness(1.8);
                box-shadow:
                    0 0 15px rgba(0,255,136,0.8),
                    0 0 35px rgba(0,255,136,0.4),
                    inset 0 0 25px rgba(0,255,136,0.3);
            }}
            65% {{
                filter: brightness(1.4);
                box-shadow:
                    0 0 20px rgba(0,229,255,0.6),
                    inset 0 0 20px rgba(0,229,255,0.15);
            }}
            100% {{
                filter: brightness(1);
            }}
        }}

        @keyframes veritasSweep{animation_id} {{
            0% {{
                left: -100%;
                opacity: 0;
            }}
            20% {{
                opacity: 1;
            }}
            100% {{
                left: 150%;
                opacity: 0;
            }}
        }}

        .st-key-{animated_button_key} button {{
            position: relative;
            overflow: hidden;
            animation: veritasPulse{animation_id} 750ms ease-out both;
        }}

        .st-key-{animated_button_key} button::after {{
            content: "";
            position: absolute;
            top: -30%;
            left: -100%;
            width: 45%;
            height: 160%;
            background: linear-gradient(
                90deg,
                transparent,
                rgba(0,229,255,0.45),
                rgba(0,255,136,0.7),
                transparent
            );
            transform: skewX(-25deg);
            pointer-events: none;
            animation: veritasSweep{animation_id} 700ms ease-out both;
        }}

        </style>
        """, unsafe_allow_html=True)

    # -------------------------------------------------
    # FOUR INPUT METHOD BUTTONS
    # -------------------------------------------------

    with st.container(key="scanner_method_selector"):

        st.markdown("### SELECT INPUT METHOD")

        columns = st.columns(4, gap="small")

        for column, option in zip(columns, input_options):

            button_label, method_value, description, button_key = option

            with column:

                is_selected = (
                    st.session_state.scanner_input_method == method_value
                )

                if st.button(
                    button_label,
                    key=button_key,
                    use_container_width=True,
                    type="primary" if is_selected else "secondary",
                ):
                    st.session_state.scanner_input_method = method_value
                    st.session_state.scanner_animated_method = method_value
                    st.session_state.scanner_animation_nonce += 1

                    st.session_state.pop("last_scan_result", None)
                    st.session_state["investigation_requested"] = False

                    st.rerun()

                st.caption(description)

    step_tracker = st.empty()

    # -------------------------------------------------
    # SELECTED INPUT
    # -------------------------------------------------

    input_method = st.session_state.scanner_input_method

    news_text = ""
    camera_image = None
    uploaded_image = None

    st.markdown("---")

    if input_method == "⌨️ Paste Text":

        st.subheader("Paste News Content")

        def set_news(value):
            st.session_state["pasted_news"] = value
            st.session_state.pop("last_scan_result", None)
            st.session_state["investigation_requested"] = False

        chip1, chip2, chip3 = st.columns(3)
        chip1.button(
            "⚡ Try a sensational sample", on_click=set_news, use_container_width=True,
            args=("SHOCKING!!! Secret miracle fruit cures every disease overnight and "
                  "they do NOT want you to know. Share this before it gets deleted!",),
        )
        chip2.button(
            "📰 Try a formal sample", on_click=set_news, use_container_width=True,
            args=("The city council said on Tuesday that repair work on the main bridge "
                  "will begin next month. Officials expect the project to take six weeks, "
                  "according to a statement released after the meeting.",),
        )
        chip3.button("✕ Clear", on_click=set_news, args=("",), use_container_width=True)

        news_text = st.text_area(
            "Enter the news article or headline",
            height=220,
            placeholder="Paste your news content here...",
            key="pasted_news",
        )

    elif input_method == "📄 TXT Upload":

        st.subheader("Upload a Text File")

        uploaded_txt = st.file_uploader(
            "Choose a TXT file",
            type=["txt"],
            key="txt_news_upload",
        )

        if uploaded_txt is not None:

            try:
                news_text = uploaded_txt.getvalue().decode("utf-8")

                st.success("Text file uploaded successfully.")

                st.text_area(
                    "Uploaded News Content",
                    value=news_text,
                    height=220,
                    disabled=True,
                    key="txt_preview",
                )

            except UnicodeDecodeError:
                st.error(
                    "Unable to read this file. "
                    "Please upload a UTF-8 encoded TXT file."
                )

    elif input_method == "📷 Camera":

        st.subheader("Capture News Using Camera")

        camera_image = st.camera_input(
            "Capture a newspaper or news screenshot",
            key="camera_news",
        )

        if camera_image is not None:
            st.image(
                camera_image,
                caption="Captured News Image",
                use_container_width=True,
            )

    elif input_method == "🖼️ Image Upload":

        st.subheader("Upload a News Image")

        uploaded_image = st.file_uploader(
            "Choose a news image",
            type=["png", "jpg", "jpeg"],
            key="image_news_upload",
        )

        if uploaded_image is not None:
            st.image(
                uploaded_image,
                caption="Uploaded News Image",
                use_container_width=True,
            )

    if news_text.strip():
        words = news_text.split()
        known = (
            model_data["vectorizer"].transform([news_text]).nnz
            if model_data is not None else 0
        )
        readouts = "".join(
            f'<div class="tile"><b>{value}</b><span>{name}</span></div>'
            for name, value in (
                ("WORDS", len(words)),
                ("CHARACTERS", len(news_text)),
                ("KNOWN TO MODEL", known),
                ("EXCLAMATIONS", news_text.count("!")),
                ("ALL-CAPS WORDS", sum(w.isupper() and len(w) > 2 for w in words)),
            )
        )
        strength = min(len(words) / 80, 1.0)
        level = "STRONG" if strength >= 1 else "FAIR" if strength >= 0.5 else "WEAK · ADD MORE TEXT"
        st.markdown(
            f'<div class="console"><div class="eyebrow">LIVE SIGNAL READOUT</div>'
            f'<div class="tiles">{readouts}</div>'
            f'<div class="meter"><i style="width:{strength * 100:.0f}%"></i></div>'
            f'<span class="hint">INPUT LENGTH: {level}</span></div>',
            unsafe_allow_html=True,
        )

    # Progress tracker (drawn above the input once we know its state)
    loaded = bool(news_text.strip()) or camera_image is not None or uploaded_image is not None
    done = "last_scan_result" in st.session_state
    current = 3 if done else 2 if loaded else 1
    steps = "".join(
        f'<div class="step {"done" if n < current else "now" if n == current else ""}">'
        f'<em>{"✓" if n < current else n + 1}</em>{name}</div>'
        for n, name in enumerate(["SOURCE", "LOAD", "SCAN", "VERDICT"])
    )
    step_tracker.markdown(f'<div class="steps">{steps}</div>', unsafe_allow_html=True)

    # -------------------------------------------------
    # SCAN BUTTON
    # -------------------------------------------------

    st.markdown("---")
    st.write("")

    with st.container(key="veritas_scan_button"):

        scan_clicked = st.button(
            "◈   INITIATE NEWS SCAN",
            key="veritas_scan_action",
            use_container_width=True,
        )

    # -------------------------------------------------
    # SCAN PROCESSING
    # -------------------------------------------------

    if scan_clicked:

        # Clear the previous result before starting a new scan.
        st.session_state.pop("last_scan_result", None)
        st.session_state["investigation_requested"] = False

        # Validate the selected input.
        input_is_valid = True

        if input_method in ["⌨️ Paste Text", "📄 TXT Upload"]:
            if not news_text.strip():
                st.warning("Please enter or upload news content first.")
                input_is_valid = False

        elif input_method in ["📷 Camera", "🖼️ Image Upload"]:

            image_to_read = (
                camera_image
                if input_method == "📷 Camera"
                else uploaded_image
            )

            if image_to_read is None:
                st.warning("Please capture or upload an image first.")
                input_is_valid = False

        if input_is_valid and model_data is None:
            st.error(
                "Trained model not found. "
                "Please check models/fake_news_model.pkl."
            )
            input_is_valid = False

        # -------------------------------------------------
        # START ANIMATED SCANNING
        # -------------------------------------------------

        if input_is_valid:

            loader = st.empty()
            scan_start_time = time.perf_counter()

            
            
            loader.html("""
                <style>
                .veritas-loader-panel {
                    background: linear-gradient(
                        120deg,
                        rgba(0,255,136,0.07),
                        rgba(0,229,255,0.05)
                    );
                    border: 1px solid rgba(0,255,136,0.35);
                    border-radius: 12px;
                    padding: 30px;
                    text-align: center;
                    margin: 20px 0;
                    box-shadow: 0 0 25px rgba(0,255,136,0.08);
                }

                .veritas-loader-ring {
                    width: 65px;
                    height: 65px;
                    border-radius: 50%;
                    border: 4px solid rgba(0,255,136,0.12);
                    border-top: 4px solid #00ff88;
                    border-right: 4px solid #00e5ff;
                    margin: 0 auto 20px auto;
                    animation: veritasLoaderSpin 0.8s linear infinite;
                    box-shadow: 0 0 18px rgba(0,255,136,0.25);
                }

                .veritas-loader-title {
                    color: #00ff88;
                    font-family: 'Share Tech Mono', monospace;
                    font-size: 17px;
                    letter-spacing: 4px;
                    margin-bottom: 9px;
                    animation: veritasTextPulse 1s ease-in-out infinite alternate;
                }

                .veritas-loader-subtitle {
                    color: #8ba99d;
                    font-family: 'Share Tech Mono', monospace;
                    font-size: 11px;
                    letter-spacing: 2px;
                }

                .veritas-loader-track {
                    width: 70%;
                    height: 4px;
                    margin: 22px auto 0 auto;
                    background: rgba(0,255,136,0.12);
                    border-radius: 10px;
                    overflow: hidden;
                }

                .veritas-loader-progress {
                    width: 0%;
                    height: 100%;
                    background: linear-gradient(
                        90deg,
                        #00ff88,
                        #00e5ff
                    );
                    box-shadow: 0 0 12px #00ff88;
                    animation: veritasProgress 3s linear forwards;
                }

                @keyframes veritasLoaderSpin {
                    to { transform: rotate(360deg); }
                }

                @keyframes veritasTextPulse {
                    from { opacity: 0.55; }
                    to { opacity: 1; }
                }

                @keyframes veritasProgress {
                    from { width: 0%; }
                    to { width: 100%; }
                }
                </style>

                <div class="veritas-loader-panel">

                    <div class="veritas-loader-ring"></div>

                    <div class="veritas-loader-title">
                        ANALYSING NEWS SIGNALS
                    </div>

                    <div class="veritas-loader-subtitle">
                        EXTRACTING • PROCESSING • CLASSIFYING
                    </div>

                    <div class="veritas-loader-track">
                        <div class="veritas-loader-progress"></div>
                    </div>

                </div>
            """)

            try:

                # -------------------------------------------------
                # OCR PROCESSING FOR CAMERA AND IMAGE INPUTS
                # -------------------------------------------------

                if input_method in ["📷 Camera", "🖼️ Image Upload"]:

                    image_to_read = (
                        camera_image
                        if input_method == "📷 Camera"
                        else uploaded_image
                    )

                    image = Image.open(image_to_read)

                    news_text = pytesseract.image_to_string(
                        image
                    ).strip()

                # -------------------------------------------------
                # CHECK EXTRACTED / ENTERED TEXT
                # -------------------------------------------------

                if not news_text.strip():

                    st.warning(
                        "No readable news text was found. "
                        "Please try again with clearer content."
                    )

                else:

                    # -------------------------------------------------
                    # MACHINE LEARNING PREDICTION
                    # -------------------------------------------------

                    vectorizer = model_data["vectorizer"]
                    nb_model = model_data["nb_model"]
                    svm_model = model_data["svm_model"]

                    transformed_text = vectorizer.transform(
                        [news_text]
                    )

                    print("\n========== VERITAS INPUT DIAGNOSTICS ==========")

                    print("Original text length:", len(news_text))
                    print("Recognized vocabulary words:", transformed_text.nnz)

                    print("Naive Bayes prediction:", nb_model.predict(transformed_text))
                    print("SVM prediction:", svm_model.predict(transformed_text))

                    print("SVM decision score:", svm_model.decision_function(transformed_text))

                    print("===============================================")

                    print("\n========== SVM INPUT CHECK ==========")

                    print("Original text length:", len(news_text))

                    print(
                        "Recognized vocabulary words:",
                        transformed_text.nnz
                    )

                    print(
                        "SVM decision score:",
                        svm_model.decision_function(transformed_text)
                    )

                    print(
                        "SVM prediction:",
                        svm_model.predict(transformed_text)
                    )

                    print("=====================================")

                    nb_prediction = int(
                        nb_model.predict(transformed_text)[0]
                    )

                    svm_prediction = int(
                        svm_model.predict(transformed_text)[0]
                    )

                    print("\n========== VERITAS MODEL DEBUG ==========")

                    print("Naive Bayes classes:", nb_model.classes_)
                    print("Linear SVM classes:", svm_model.classes_)

                    print("Naive Bayes prediction:", nb_prediction)
                    print("Linear SVM prediction:", svm_prediction)

                    print("SVM decision score:", svm_model.decision_function(transformed_text))

                    print("=========================================")

                    # Store the result so it survives Streamlit reruns.
                    st.session_state["last_scan_result"] = {
                        "text": news_text,
                        "nb": nb_prediction,
                        "svm": svm_prediction,
                        "input_method": input_method,
                    }

                    save_scan_to_history(
                        news_text,
                        input_method,
                        nb_prediction,
                        svm_prediction
                    )


            except Exception as error:

                st.error(
                    "The scan could not be completed. "
                    "Please check the input and try again."
                )

                st.caption(str(error))

            finally:

                # Keep the animation visible for at least 3 seconds.
                elapsed_time = time.perf_counter() - scan_start_time
                remaining_time = max(0, 3 - elapsed_time)

                if remaining_time > 0:
                    time.sleep(remaining_time)

                loader.empty()

    
    # -------------------------------------------------
    # DISPLAY ANALYSIS RESULT
    # -------------------------------------------------

    result = st.session_state.get("last_scan_result")

    if result is not None:

        st.markdown("---")

        st.markdown(
            '<p class="page-heading">INTELLIGENCE / SCAN COMPLETE</p>',
            unsafe_allow_html=True,
        )

        st.subheader("VERITAS ANALYSIS RESULT")

        # Convert numeric predictions into readable labels.
        nb_label = get_label_name(result["nb"])
        svm_label = get_label_name(result["svm"])

        model_cards = "".join(
            f'<div class="card model" style="--c:{ {"REAL": "#00ff88", "FAKE": "#ff5470"}.get(label, "#ffb347") }">'
            f'<p>{name}</p><b>{label}</b></div>'
            for name, label in (("NAIVE BAYES", nb_label), ("LINEAR SVM", svm_label))
        )
        st.markdown(f'<div class="cards">{model_cards}</div>', unsafe_allow_html=True)

        # -------------------------------------------------
        # COMBINED VERITAS VERDICT
        # -------------------------------------------------

        st.markdown(
            '<p class="page-heading">VERITAS / FINAL VERDICT</p>',
            unsafe_allow_html=True,
        )

        if nb_label == "UNKNOWN" or svm_label == "UNKNOWN":
            show_verdict("UNKNOWN", "Label mapping unavailable.")
        elif nb_label == svm_label:
            show_verdict(nb_label, f"Both models classify this news as {nb_label}.")
        else:
            show_verdict(
                "CONFLICT",
                "The models disagree. Verify further before drawing a conclusion.",
            )

        st.caption(
            "VERITAS predictions are based on learned linguistic "
            "patterns. They do not independently establish whether "
            "a news article is factually true."
        )

        st.caption(
            "Dataset label mapping is based on inspected CSV samples; "
            "the original dataset documentation has a conflicting "
            "label convention."
        )

        # Show the submitted text.
        with st.expander("VIEW SCANNED NEWS CONTENT"):

            st.text_area(
                "Scanned content",
                value=result["text"],
                height=180,
                disabled=True,
                key="last_scan_text_preview",
            )

        st.markdown("---")

        # -------------------------------------------------
        # WORD INFLUENCE EXPLORER
        # -------------------------------------------------

        svm_model = model_data["svm_model"] if model_data else None

        if svm_model is not None and hasattr(svm_model, "coef_"):
            st.markdown("### ◈ WHICH WORDS SWAYED THE SVM?")
            vector = model_data["vectorizer"].transform([result["text"]]).tocoo()
            names = model_data["vectorizer"].get_feature_names_out()
            positive = get_label_name(svm_model.classes_[1])
            negative = get_label_name(svm_model.classes_[0])
            weights = [
                (names[col], float(value * svm_model.coef_[0][col]))
                for col, value in zip(vector.col, vector.data)
            ]
            weights.sort(key=lambda item: abs(item[1]), reverse=True)

            if weights:
                top = st.slider("Words to show", 5, 40, 15, key="influence_count")
                largest = abs(weights[0][1]) or 1
                chips = ""
                for word, weight in weights[:top]:
                    side = positive if weight > 0 else negative
                    rgb = "0,255,136" if side == "REAL" else "255,84,112"
                    share = abs(weight) / largest
                    chips += (
                        f'<span class="chip" title="Pushes towards {side} · weight {weight:+.3f}" '
                        f'style="background:rgba({rgb},{0.08 + 0.35 * share:.2f});'
                        f'border-color:rgb({rgb});font-size:{13 + 11 * share:.0f}px">'
                        f'{html.escape(word)}</span>'
                    )
                st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
                st.caption(
                    "Green pushes towards REAL, red towards FAKE. Bigger means stronger. "
                    "Hover a word for its weight. This explains the model, not the facts."
                )
            else:
                st.info("None of these words are in the model's vocabulary.")

        # -------------------------------------------------
        # INVESTIGATION BUTTON
        # -------------------------------------------------

        st.markdown("### WANT TO INVESTIGATE THIS NEWS?")

        st.write(
            "Go beyond the model prediction. Investigate the news "
            "using external sources, related reports and official "
            "announcements."
        )

        if st.button(
            "⌕   INVESTIGATE THIS NEWS",
            key="veritas_investigate_button",
            use_container_width=True,
        ):

            st.session_state["investigation_requested"] = True
            st.session_state.pop("investigation_results", None)

        
    if st.session_state.get("investigation_requested", False):

        # Reuse previous results during Streamlit reruns.
        if "investigation_results" not in st.session_state:

            with st.spinner("SEARCHING EXTERNAL NEWS SOURCES..."):

                try:
                    api_key = st.secrets.get("NEWS_API_KEY", "")

                    scanned_text = result["text"].strip()

                    # Use the first 12 words as the search query.
                    query = " ".join(scanned_text.split()[:12])

                    search_result = search_news(query, api_key)

                    st.session_state["investigation_results"] = search_result
                    st.session_state["investigation_query"] = query

                except Exception as error:
                    st.session_state["investigation_results"] = {
                        "success": False,
                        "articles": [],
                        "error": str(error)
                    }

        search_result = st.session_state["investigation_results"]

        st.markdown("---")
        st.markdown("### ◈ EXTERNAL NEWS INVESTIGATION")

        st.caption(
            "Search query: "
            + st.session_state.get("investigation_query", "")
        )

        if search_result["success"]:

            articles = search_result["articles"]

            if articles:
                st.success(f"{len(articles)} related articles found.")

                for index, article in enumerate(articles, start=1):

                    with st.container(border=True):

                        st.markdown(f"**{index}. {article['title']}**")

                        st.caption(
                            f"Source: {article['source'] or 'Unknown'}"
                            f" | Published: {article['published_at'] or 'Unknown'}"
                        )

                        if article["description"]:
                            st.write(article["description"])

                        if article["url"]:
                            st.markdown(
                                f"[READ ORIGINAL ARTICLE]({article['url']})"
                            )

            else:
                st.warning(
                    "No related articles were found. "
                    "This does not automatically mean the news is fake."
                )

        else:
            st.error(search_result["error"])

        st.markdown("---")
        st.caption("VERITAS INTELLIGENCE SYSTEM | INPUT MODULE")


# =====================================================
# SCAN HISTORY
# =====================================================


elif selected == "◷  Scan History":

    st.markdown(
        '<p class="page-heading">INTELLIGENCE / SCAN HISTORY</p>',
        unsafe_allow_html=True,
    )

    st.title("Scan History")

    # Retrieve saved scans
    records = get_scan_history()

    # Track the scan awaiting deletion confirmation
    if "confirm_delete_scan" not in st.session_state:
        st.session_state["confirm_delete_scan"] = None

    def verdict_of(record):
        nb, svm = get_label_name(record[4]), get_label_name(record[5])
        return nb if nb == svm else "CONFLICT"

    verdicts = [verdict_of(record) for record in records]
    summary = "".join(
        f'<div class="card"><p>{title}</p><b style="font-size:32px;color:{color}">{count}</b></div>'
        for title, count, color in (
            ("TOTAL SCANS", len(records), "#00ffd0"),
            ("REAL", verdicts.count("REAL"), "#00ff88"),
            ("FAKE", verdicts.count("FAKE"), "#ff5470"),
            ("CONFLICT", verdicts.count("CONFLICT"), "#ffb347"),
        )
    )
    st.markdown(f'<div class="cards">{summary}</div>', unsafe_allow_html=True)

    verdict_filter = st.radio(
        "Filter by verdict", ["ALL", "REAL", "FAKE", "CONFLICT"], horizontal=True
    )
    search_term = st.text_input("Search scanned text", placeholder="Type a keyword...")

    st.markdown("---")

    if not records:

        st.info("No scan records found. Start scanning news to build your history.")

    else:

        st.markdown("### PREVIOUS INTELLIGENCE SCANS")

        shown = [
            record for record in records
            if verdict_filter in ("ALL", verdict_of(record))
            and search_term.lower() in record[3].lower()
        ]

        if not shown:
            st.info("No scans match this filter.")

        for record in shown:

            scan_id, scanned_at, input_method, news_text, nb_prediction, svm_prediction = record

            nb_label = get_label_name(nb_prediction)
            svm_label = get_label_name(svm_prediction)

            # Determine whether both models agree
            if nb_label == svm_label:
                verdict = nb_label
            else:
                verdict = "CONFLICT"

            with st.container(key=f"scan_card_{scan_id}"):

                col1, col2 = st.columns([3, 1])

                with col1:
                    st.markdown(f"**SCAN #{scan_id}**")
                    st.caption(f"{scanned_at}  |  Input: {input_method}")

                with col2:
                    if verdict == "REAL":
                        st.success("REAL")
                    elif verdict == "FAKE":
                        st.error("FAKE")
                    else:
                        st.warning("CONFLICT")
                    if st.button("🗑 DELETE", key=f"delete_scan_{scan_id}"):
                        st.session_state["confirm_delete_scan"] = scan_id
                
                # Individual scan deletion confirmation
                if st.session_state["confirm_delete_scan"] == scan_id:

                    st.warning(
                        f"⚠️ WARNING: You are about to permanently delete SCAN #{scan_id}. "
                        "This action cannot be undone."
                    )

                    confirm_col, cancel_col = st.columns(2)

                    with confirm_col:

                        if st.button("CONFIRM PURGE", key=f"confirm_{scan_id}"):

                            # DIGITAL PARTICLE DISINTEGRATION

                            particle_positions = [
                                (8, 15, -65, -45),
                                (18, 30, 55, -70),
                                (28, 65, -80, 35),
                                (38, 20, 70, -55),
                                (48, 75, -45, 65),
                                (58, 35, 85, 40),
                                (68, 15, -70, -65),
                                (78, 60, 65, 75),
                                (88, 25, 90, -35),
                                (12, 80, -55, 70),
                                (23, 45, 45, 85),
                                (35, 85, -90, -30),
                                (45, 12, 75, 55),
                                (55, 55, -65, -75),
                                (65, 85, 50, -80),
                                (75, 35, -85, 45),
                                (85, 75, 70, -60),
                                (95, 45, -50, 80),
                                (15, 55, 95, 20),
                                (30, 10, -75, 65),
                                (42, 45, 60, -90),
                                (52, 25, -95, 35),
                                (62, 65, 80, -50),
                                (72, 90, -60, -70),
                                (82, 12, 45, 90),
                                (92, 60, -90, -45),
                                (5, 40, 70, 55),
                                (25, 90, -45, -85),
                                (40, 60, 90, 65),
                                (60, 10, -80, 45),
                                (80, 45, 55, -90),
                                (95, 85, -70, 60),
                            ]

                            
                            particles_html = "".join(
                                
                                f"""
                                <span class="veritas-particle"
                                    style="
                                        --dx:{dx}px;
                                        --dy:{dy}px;
                                        animation-delay:{index * 12}ms;
                                    ">
                                </span>
                                """
                                for index, (x, y, dx, dy)
                                in enumerate(particle_positions)
                            )


                            st.html(f"""
                                <style>

                                .st-key-scan_card_{scan_id} {{
                                    position: relative;
                                    overflow: hidden;
                                    animation: veritasCardDisintegrate 1.8s ease-out forwards !important;
                                }}

                                /* Full-screen particle layer */
                                .veritas-particle-layer {{
                                    position: absolute;
                                    inset: 0;
                                    width: 100vw;
                                    height: 100vh;
                                    z-index: 999999;
                                    pointer-events: none;
                                    overflow: hidden;
                                }}

                                /* Central energy burst */
                                .veritas-particle-layer::before {{
                                    content: "";
                                    position: absolute;
                                    left: 50%;
                                    top: 50%;
                                    width: 15px;
                                    height: 15px;
                                    border-radius: 50%;
                                    background: #ffffff;
                                    box-shadow:
                                        0 0 20px #00ffd1,
                                        0 0 50px #00bfff,
                                        0 0 90px #00ffd1;
                                    transform: translate(-50%, -50%);
                                    animation: veritasCoreBurst 0.8s ease-out forwards;
                                }}

                                /* Individual particles */
                                .veritas-particle {{
                                    position: absolute;
                                    left: 50%;
                                    top: 50%;
                                    width: 4px;
                                    height: 4px;
                                    border-radius: 50%;
                                    opacity: 0;
                                    background: #00ffd1;
                                    box-shadow: 0 0 8px #00ffd1;
                                    animation: veritasParticleScatter 1.5s ease-out forwards;
                                }}

                                .veritas-particle:nth-child(3n) {{
                                    background: #00bfff;
                                    box-shadow: 0 0 9px #00bfff;
                                }}

                                .veritas-particle:nth-child(3n + 1) {{
                                    background: #ffffff;
                                    box-shadow: 0 0 8px #ffffff;
                                    width: 3px;
                                    height: 3px;
                                }}

                                @keyframes veritasParticleScatter {{
                                    0% {{
                                        opacity: 0;
                                        transform: translate(-50%, -50%) scale(0.3);
                                    }}

                                    12% {{
                                        opacity: 1;
                                        transform: translate(-50%, -50%) scale(1.5);
                                    }}

                                    100% {{
                                        opacity: 0;
                                        transform:
                                            translate(
                                                calc(-50% + var(--dx)),
                                                calc(-50% + var(--dy))
                                            )
                                            scale(0.1);
                                    }}
                                }}

                                @keyframes veritasCoreBurst {{
                                    0% {{
                                        opacity: 1;
                                        transform: translate(-50%, -50%) scale(0.2);
                                    }}

                                    100% {{
                                        opacity: 0;
                                        transform: translate(-50%, -50%) scale(12);
                                    }}
                                }}

                                @keyframes veritasCardDisintegrate {{
                                    0% {{
                                        opacity: 1;
                                        filter: brightness(1);
                                        transform: scale(1);
                                    }}

                                    20% {{
                                        filter: brightness(2.5);
                                        transform: translateX(-3px);
                                    }}

                                    40% {{
                                        filter: brightness(1.8);
                                        transform: translateX(3px);
                                    }}

                                    70% {{
                                        opacity: 0.6;
                                        filter: brightness(2);
                                        transform: scale(0.98);
                                    }}

                                    100% {{
                                        opacity: 0;
                                        filter: brightness(3);
                                        transform: scale(0.92);
                                    }}
                                }}

                                </style>

                                <div class="veritas-particle-layer">
                                    {particles_html}
                                </div>
                            """)

                            # Allow the disintegration animation to finish
                            time.sleep(1.8)

                            # Permanently delete the selected record
                            delete_scan_from_history(scan_id)

                            st.session_state["confirm_delete_scan"] = None

                            st.rerun()

                    with cancel_col:
                        if st.button("CANCEL", key=f"cancel_{scan_id}"):
                            st.session_state["confirm_delete_scan"] = None

                            st.rerun()

                model_col1, model_col2 = st.columns(2)

                with model_col1:
                    st.write("**Naive Bayes**")
                    st.write(nb_label)

                with model_col2:
                    st.write("**Linear SVM**")
                    st.write(svm_label)

                with st.expander("VIEW SCANNED ARTICLE"):
                    st.write(news_text)

        st.markdown("---")


# =====================================================
# MODEL ANALYTICS
# =====================================================

elif selected == "▤  Model Analytics":

    st.markdown(
        '<p class="page-heading">INTELLIGENCE / MODEL ANALYTICS</p>',
        unsafe_allow_html=True,
    )

    st.title("MODEL PERFORMANCE CENTER")

    st.markdown(
        """
        <p style="color:#8FA8A8; margin-top:-12px;">
            VERITAS // AI MODEL INTELLIGENCE & PERFORMANCE MONITORING
        </p>

        <style>

        .analytics-card {
            background: linear-gradient(145deg, #101c20, #091113);
            border: 1px solid rgba(0, 255, 209, 0.25);
            border-radius: 12px;
            padding: 22px 18px;
            min-height: 145px;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
            margin-bottom: 15px;
        }

        .analytics-card:hover {
            transform: translateY(-7px);
            border-color: #00ffd1;
            box-shadow:
                0 10px 25px rgba(0, 255, 209, 0.15),
                0 0 12px rgba(0, 255, 209, 0.12);
        }

        .analytics-label {
            color: #8FA8A8;
            font-size: 12px;
            letter-spacing: 2px;
            font-weight: 600;
        }

        .analytics-value {
            color: #00ffd1;
            font-size: 32px;
            font-weight: 700;
            margin-top: 12px;
        }

        .analytics-description {
            color: #8FA8A8;
            font-size: 12px;
            margin-top: 8px;
            opacity: 0;
            transform: translateY(8px);
            transition: all 0.3s ease;
        }

        .analytics-card:hover .analytics-description {
            opacity: 1;
            transform: translateY(0);
        }

        .analytics-section-title {
            color: #00ffd1;
            font-size: 18px;
            font-weight: 700;
            letter-spacing: 1px;
            margin-top: 25px;
            margin-bottom: 15px;
        }

        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="analytics-section-title">'
        '◈ INTELLIGENCE OVERVIEW</div>',
        unsafe_allow_html=True,
    )

    embed(BASE + """<style>
    .g{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;padding-top:8px}
    .s{background:#09110f;border:1px solid rgba(0,255,136,.22);border-radius:12px;padding:20px;transition:.3s}
    .s:hover{transform:translateY(-6px);border-color:#00ff88}
    .s b{display:block;font-size:32px;color:#00ffd0}
    .s span{font:12px 'Share Tech Mono',monospace;color:#8ca8a0;letter-spacing:2px}
    </style><div class="g">
    <div class="s" title="Accuracy on the WELFake held-out test set"><b data-v="88.25" data-s="%" data-d="2">0</b><span>NAIVE BAYES</span></div>
    <div class="s" title="Accuracy on the WELFake held-out test set"><b data-v="96.22" data-s="%" data-d="2">0</b><span>LINEAR SVM</span></div>
    <div class="s" title="Articles in the held-out test set"><b data-v="12736">0</b><span>TEST SAMPLES</span></div>
    <div class="s" title="Maximum vocabulary features"><b data-v="50" data-s="K">0</b><span>TF-IDF FEATURES</span></div>
    </div>""" + STATS[STATS.index("<script>"):], 140)


    # =====================================================
    # INTERACTIVE MODEL ANALYTICS VISUALS
    # =====================================================

    st.markdown(
        '<div class="analytics-section-title">◈ MODEL ARENA</div>',
        unsafe_allow_html=True,
    )
    embed(BASE + """<style>
    body{overflow:auto}
    .tabs{display:flex;gap:10px;margin-bottom:14px}
    button{flex:1;padding:12px;background:#09110f;color:#8ca8a0;border:1px solid rgba(0,255,136,.22);border-radius:30px;font:13px 'Share Tech Mono',monospace;letter-spacing:2px;cursor:pointer;transition:.25s}
    button:hover,button.on{color:#03110a;background:#00ff88;box-shadow:0 0 18px rgba(0,255,136,.45)}
    .stage{display:flex;flex-wrap:wrap;gap:24px;justify-content:center;align-items:center;border:1px solid rgba(0,255,136,.22);border-radius:18px;padding:20px;background:radial-gradient(circle at 25% 50%,#0a2018,#080f0e 70%)}
    svg{width:300px;height:300px}
    circle{fill:none;stroke-linecap:round;transition:stroke-dasharray 1s cubic-bezier(.2,.8,.2,1),stroke-width .25s,opacity .25s;cursor:pointer}
    .side{flex:1;min-width:280px}
    .row{border:1px solid rgba(0,255,136,.18);border-radius:12px;padding:14px 16px;margin-bottom:12px;cursor:pointer;transition:.25s}
    .row:hover{transform:translateX(8px);border-color:var(--c);box-shadow:0 0 18px rgba(0,229,255,.18)}
    .row b{float:right;font-size:24px;color:var(--c)}
    .row span{font:14px 'Share Tech Mono',monospace;letter-spacing:2px}
    .row small{display:block;color:#8ca8a0;margin-top:8px}
    </style>
    <div class="tabs"><button>WELFAKE TEST</button><button>BUZZFEED EXTERNAL</button><button>ACCURACY DROP</button></div>
    <div class="stage">
    <svg viewBox="0 0 300 300">
      <g transform="rotate(-90 150 150)" id="g"></g>
      <text id="big" x="150" y="152" text-anchor="middle" fill="#e6fff6" font-size="34" font-weight="700"></text>
      <text id="cap" x="150" y="178" text-anchor="middle" fill="#8ca8a0" font-size="11" letter-spacing="2"></text>
    </svg>
    <div class="side" id="side"></div></div>
    <script>
    const M=[{n:'LINEAR SVM',c:'#00ffd0',v:[96.22,65.73],r:125},{n:'NAIVE BAYES',c:'#ffb347',v:[88.25,52.25],r:92}];
    const g=document.getElementById('g'),side=document.getElementById('side'),btn=[...document.querySelectorAll('button')];
    let view=0,pick=0;
    function ring(r,c,o){const e=document.createElementNS('http://www.w3.org/2000/svg','circle');
      e.setAttribute('cx',150);e.setAttribute('cy',150);e.setAttribute('r',r);e.style.stroke=c;e.style.strokeWidth=20;e.style.opacity=o;g.appendChild(e);return e}
    function arc(e,r,p){const L=2*Math.PI*r;e.style.strokeDasharray=(L*p/100)+' '+L}
    M.forEach((m,k)=>{ring(m.r,m.c,.1);m.ghost=ring(m.r,m.c,.3);m.arc=ring(m.r,m.c,1);arc(m.ghost,m.r,0);arc(m.arc,m.r,0);
      m.row=document.createElement('div');m.row.className='row';m.row.style.setProperty('--c',m.c);side.appendChild(m.row);
      m.row.onmouseenter=m.arc.onmouseenter=()=>{pick=k;draw()}});
    function draw(){btn.forEach((b,k)=>b.classList.toggle('on',k===view));
      M.forEach((m,k)=>{const [a,b]=m.v,now=view===1?b:a;
        arc(m.arc,m.r,view===2?b:now);arc(m.ghost,m.r,view===2?a:0);
        m.arc.style.strokeWidth=k===pick?26:18;m.arc.style.opacity=k===pick?1:.55;
        m.row.innerHTML='<b>'+(view===2?'−'+(a-b).toFixed(2)+' pts':now.toFixed(2)+'%')+'</b><span>'+m.n+'</span><small>'+
          (view===2?a+'% on WELFake → '+b+'% on BuzzFeed':'About '+Math.round(now)+' of every 100 articles classified correctly')+'</small>'});
      const m=M[pick];document.getElementById('big').textContent=view===2?'−'+(m.v[0]-m.v[1]).toFixed(1):m.v[view].toFixed(2)+'%';
      document.getElementById('cap').textContent=m.n}
    btn.forEach((b,k)=>b.onclick=()=>{view=k;draw()});
    requestAnimationFrame(()=>requestAnimationFrame(draw));
    </script>""", 420)
    st.markdown(
        '<div class="note">Accuracy falls on news from a different source, '
        'so treat verdicts as a signal, not proof.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="analytics-section-title">◈ DATASET MATRIX</div>',
        unsafe_allow_html=True,
    )
    embed(BASE + """<style>
    body{overflow:auto}
    .box{border:1px solid rgba(0,255,136,.22);border-radius:18px;padding:20px;background:#09110f}
    .keys{display:flex;gap:12px;margin-bottom:18px}
    .k{flex:1;border:1px solid var(--c);border-radius:12px;padding:12px 16px;cursor:pointer;transition:.25s}
    .k:hover,.k.on{box-shadow:0 0 20px var(--c);transform:translateY(-3px)}
    .k b{display:block;font-size:28px;color:var(--c)}
    .k span{font:12px 'Share Tech Mono',monospace;color:#8ca8a0;letter-spacing:2px}
    .grid{display:grid;grid-template-columns:repeat(25,1fr);gap:5px}
    .c{aspect-ratio:1;border-radius:4px;transition:.3s;animation:pop .4s both}
    .c:hover{transform:scale(1.5)}
    @keyframes pop{from{opacity:0;transform:scale(0)}}
    </style>
    <div class="box"><div class="keys">
    <div class="k on" style="--c:#00e5ff"><b>63,678</b><span>ALL CLEANED ARTICLES</span></div>
    <div class="k" style="--c:#00ffd0"><b>34,791</b><span>REAL · 54.6%</span></div>
    <div class="k" style="--c:#ff5470"><b>28,887</b><span>FAKE · 45.4%</span></div>
    </div><div class="grid" id="g"></div>
    <div style="font:11px 'Share Tech Mono',monospace;color:#8ca8a0;margin-top:14px">EACH SQUARE = 0.5% OF THE DATASET · CLICK A CARD TO ISOLATE</div></div>
    <script>
    const g=document.getElementById('g'),k=[...document.querySelectorAll('.k')];
    for(let i=0;i<200;i++){const d=document.createElement('div');d.className='c';d.style.background=i<109?'#00ffd0':'#ff5470';
      d.title=i<109?'REAL':'FAKE';d.style.animationDelay=i*5+'ms';g.appendChild(d)}
    k.forEach((b,n)=>b.onclick=()=>{k.forEach(x=>x.classList.toggle('on',x===b));
      [...g.children].forEach((d,i)=>{const on=!n||(n===1)===(i<109);d.style.opacity=on?1:.12;d.style.animation='none'})});
    </script>""", 520)