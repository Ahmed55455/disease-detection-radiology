"""Visual style of the Streamlit app (screen only, no logic).

Idea: a radiology reading room. The room is dim; the X-ray films are the light.
- apply_theme(): fonts, colors and small details (CSS).
- scan_hero(): the one animated element, a 3D chest drawn as points (ribs, lungs, spine)
  that turns slowly while a scan line passes over it. Pure canvas, no library, so it also
  works offline. It stands still for people who ask their system for reduced motion.
"""
import streamlit as st
import streamlit.components.v1 as components

INK = "#0E1621"        # room
PANEL = "#16212E"      # panels, sidebar
LINE = "#26364A"       # hairlines
FILM = "#D7DEE6"       # text
MUTED = "#8A97A6"      # secondary text
PHOSPHOR = "#7FD4E6"   # accent (monitor light)
ALERT = "#E5484D"      # COVID / critical

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&display=swap');

/* text only: icons keep their own icon font */
p, li, label, td, th, input, textarea, .stMarkdown {{
  font-family: 'Archivo', system-ui, sans-serif;
}}
/* Headings: condensed and heavy, like the annotations printed on a film */
h1, h2, h3, [data-testid="stHeading"] * {{
  font-family: 'Archivo', system-ui, sans-serif !important;
  font-stretch: 72% !important;
  letter-spacing: 0.005em;
}}
h1 {{ font-weight: 780 !important; font-size: 2.9rem !important; line-height: 1.02 !important; }}
h2, h3 {{ font-weight: 680 !important; }}

/* Sidebar: the darker side of the room */
[data-testid="stSidebar"] {{
  background: #0A111A;
  border-right: 1px solid {LINE};
}}
[data-testid="stSidebar"] h2 {{ font-size: 1.55rem !important; }}

/* Metrics read like measurements on a film: thin phosphor rule on the left */
[data-testid="stMetric"] {{
  border-left: 2px solid {PHOSPHOR};
  padding: 2px 0 2px 14px;
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.86rem; }}
[data-testid="stMetricValue"] {{
  font-stretch: 80%;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}}

/* X-ray images glow like films on a lightbox */
[data-testid="stImage"] img {{
  border-radius: 3px;
  box-shadow: 0 0 0 1px {LINE}, 0 0 46px rgba(170, 220, 235, 0.10);
}}

/* Tables and panels: quiet hairlines, no heavy shadows */
[data-testid="stDataFrame"], [data-testid="stExpander"], [data-testid="stForm"] {{
  border-color: {LINE} !important;
}}
[data-testid="stTabs"] [role="tab"] p {{ font-size: 0.98rem; }}

/* Buttons: confirm what was pressed with a short, small movement */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 4px;
  font-weight: 620;
  transition: transform 120ms ease, box-shadow 160ms ease;
}}
.stButton > button:active, [data-testid="stFormSubmitButton"] > button:active {{
  transform: translateY(1px);
}}
button:focus-visible, input:focus-visible, textarea:focus-visible {{
  outline: 2px solid {PHOSPHOR} !important;
  outline-offset: 2px;
}}

.xr-sub {{ color: {MUTED}; font-size: 1.02rem; line-height: 1.55; max-width: 34em; }}
.xr-brand {{ display: flex; gap: 10px; align-items: baseline; }}

@media (prefers-reduced-motion: reduce) {{
  * {{ transition: none !important; animation: none !important; }}
}}
</style>
"""


def apply_theme():
    st.markdown(_CSS, unsafe_allow_html=True)


_HERO = """
<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:transparent;overflow:hidden}
canvas{width:100%;height:100%;display:block}
</style></head><body><canvas id="c" aria-label="3D chest scan animation" role="img"></canvas>
<script>
(() => {
  const cv = document.getElementById('c'), g = cv.getContext('2d');
  const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let W = 0, H = 0, DPR = Math.min(window.devicePixelRatio || 1, 2);
  function size() { W = cv.clientWidth; H = cv.clientHeight;
    cv.width = W * DPR; cv.height = H * DPR; g.setTransform(DPR, 0, 0, DPR, 0, 0); }
  size(); window.addEventListener('resize', size);

  // ---- build the chest as points: [x, y, z, kind]  (y up, units ~ 1)
  const P = [], R = Math.random;
  // lungs: two half-ellipsoids, flat on the inside, dome-shaped diaphragm at the bottom
  for (const side of [-1, 1]) {
    for (let i = 0; i < 1500; i++) {
      const u = R() * 2 * Math.PI, v = Math.acos(2 * R() - 1);
      let x = 0.40 * Math.sin(v) * Math.cos(u), y = 0.78 * Math.cos(v), z = 0.34 * Math.sin(v) * Math.sin(u);
      if (side * x < -0.22) x = -side * 0.22;              // inner wall near the heart
      if (y < -0.45) y = -0.45 - 0.08 * (x * x) * 4;        // diaphragm
      P.push([side * 0.50 + x, y + 0.02, z, 0]);
    }
  }
  // ribs: 11 pairs of arcs from the spine around to the front
  // (each rib leaves the spine at the back, goes round the side and slopes down to the
  //  front, stopping short of the breastbone, so the cage reads as ribs and not a coil)
  for (let k = 0; k < 11; k++) {
    const y0 = 0.86 - k * 0.15, rx = 0.70 + 0.42 * Math.sin(Math.min(1, (k + 2) / 7) * Math.PI / 2), rz = 0.50;
    for (const side of [-1, 1]) for (let i = 0; i < 60; i++) {
      const t = 0.12 + (i / 59) * Math.PI * 0.74;           // back -> side -> front
      const x = side * rx * Math.sin(t), z = -rz * Math.cos(t), y = y0 - 0.34 * (t / Math.PI);
      P.push([x, y, z, 1]);
    }
  }
  // breastbone
  for (let i = 0; i < 70; i++) P.push([(R() - .5) * .06, 0.78 - 0.85 * (i / 69), 0.50, 1]);
  // spine and trachea
  for (let i = 0; i < 260; i++) { const y = -1.05 + 2.05 * (i / 259);
    P.push([(R() - .5) * .07, y, -0.50 + (R() - .5) * .07, 2]); }
  for (let i = 0; i < 120; i++) { const a = R() * 2 * Math.PI, y = 0.72 + 0.42 * R();
    P.push([0.06 * Math.cos(a), y, -0.05 + 0.06 * Math.sin(a), 2]); }
  // clavicles
  for (const side of [-1, 1]) for (let i = 0; i < 60; i++) { const t = i / 59;
    P.push([side * (0.08 + 0.62 * t), 0.98 - 0.07 * Math.sin(t * Math.PI), 0.22 - 0.25 * t, 1]); }

  const base = [[95, 125, 146], [150, 176, 192], [120, 150, 168]];
  function frame(ms) {
    const t = ms / 1000, a = still ? 0.55 : 0.6 * Math.sin(t * 0.25), ca = Math.cos(a), sa = Math.sin(a);
    const tilt = 0.16, ct = Math.cos(tilt), st = Math.sin(tilt);   // look slightly from above
    const scan = still ? 0.15 : Math.sin(t * 0.9) * 1.05;   // scan plane height
    const s = Math.min(W, H) * 0.36, cx = W / 2, cy = H / 2 + H * 0.02;
    g.clearRect(0, 0, W, H);
    // scan band
    const sy = cy - scan * s;
    const band = g.createLinearGradient(0, sy - 26, 0, sy + 26);
    band.addColorStop(0, 'rgba(127,212,230,0)'); band.addColorStop(.5, 'rgba(127,212,230,.16)');
    band.addColorStop(1, 'rgba(127,212,230,0)');
    g.fillStyle = band; g.fillRect(0, sy - 26, W, 52);
    g.fillStyle = 'rgba(160,230,242,.55)'; g.fillRect(W * .06, sy, W * .88, 1);
    // points, far to near
    const pts = P.map(([x, y, z, k]) => { const X = x * ca + z * sa, Z0 = -x * sa + z * ca;
      const Y = y * ct - Z0 * st, Z = y * st + Z0 * ct;
      const f = 3.2 / (3.2 + Z); return [cx + X * s * f, cy - Y * s * f, Z, y, k, f]; });
    pts.sort((p, q) => q[2] - p[2]);
    for (const [px, py, Z, y, k, f] of pts) {
      const near = Math.max(0, 1 - Math.abs(y - scan) / 0.14);   // lit by the scan line
      const depth = (k === 0 ? 0.22 : 0.40) + 0.45 * (1 - (Z + 1) / 2);
      const c = base[k];
      const r = c[0] + (200 - c[0]) * near, gg = c[1] + (245 - c[1]) * near, b = c[2] + (252 - c[2]) * near;
      g.fillStyle = `rgba(${r|0},${gg|0},${b|0},${Math.min(1, depth + near * .6)})`;
      const d = (k === 0 ? 1.15 : 1.6) * f + near * 1.2;
      g.fillRect(px, py, d, d);
    }
    if (!still) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
})();
</script></body></html>
"""


def scan_hero(height=470):
    """The 3D chest scan (login page)."""
    components.html(_HERO, height=height)
