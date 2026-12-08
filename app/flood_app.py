"""Flood Map Predictor: interactive app for the OELP flood prediction project (v4 fill-order models).

Two pages:
  Predict a Flood     upload a hydrograph, choose Classical or U-Net, run, see summary, animation, map, downloads
  Results Dashboard   precomputed leave-one-event-out validation of the two final models

Run from the project folder:
    pip install -r app/requirements_app.txt
    streamlit run app/flood_app.py
"""
from __future__ import annotations

import base64, hashlib, io, json, sys, tempfile, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forward_v4.common import WET, YEARS  # noqa: E402
from src.forward_v4.engine import Engine, STATIONS, features_from_df, load_workbook, torch_available  # noqa: E402

TAB = ROOT / "results" / "forward_v4" / "tables"

# ------------------------------------------------------------------ design constants
TEAL, NAVY, INK, MUTED, SOFT = "#0E7490", "#0B3954", "#0F172A", "#64748B", "#F1F6F9"
CLASSICAL_C, UNET_C = "#0E7490", "#7DB9C7"
DEPTH_EDGES = [0.5, 1.0, 2.0, 3.0]
DEPTH_COLORS = ["#1E5B1E", "#6B9B2B", "#E8E800", "#F08020", "#E81010"]   # the project's ArcMap depth classes
DEPTH_LABELS = ["0.05 – 0.5 m", "0.5 – 1 m", "1 – 2 m", "2 – 3 m", "> 3 m"]
HIST_GREY = "#E4E9EF"
N_FRAMES = 24
MODELS = {
    "classical": dict(name="Classical Fill-Order Model", short="Classical Fill-Order", csi="0.934", badge="Best model",
                      text="Rule-based flood cell selection that follows the nested flood pattern of the historical maps."),
    "unet": dict(name="U-Net Fill-Order Model", short="U-Net Fill-Order", csi="0.919", badge="Deep learning",
                 text="A U-Net predicts a flooding probability for every cell; cells fill from most to least likely."),
}

st.set_page_config(page_title="Flood Map Predictor", page_icon="🌊", layout="wide")
st.markdown(f"""
<style>
.block-container {{padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1320px;}}
h1, h2, h3 {{color: {NAVY}; letter-spacing: -0.01em;}}
.hero {{background: linear-gradient(120deg, {NAVY} 0%, #0E5E73 100%); border-radius: 16px; padding: 22px 28px; margin-bottom: 18px;}}
.hero h1 {{color: #FFFFFF; margin: 0; font-size: 2.0rem;}}
.hero p {{color: #CFE3EA; margin: 6px 0 0 0; font-size: 1.02rem;}}
.step {{display:flex; align-items:center; gap:10px; margin: 18px 0 8px 0;}}
.step .num {{background:{TEAL}; color:#fff; width:30px; height:30px; border-radius:50%; display:flex; align-items:center;
            justify-content:center; font-weight:700; font-size:0.95rem;}}
.step .ttl {{font-size:1.25rem; font-weight:700; color:{NAVY};}}
.section {{font-size:1.45rem; font-weight:700; color:{NAVY}; margin: 26px 0 2px 0;}}
.sub {{color:{MUTED}; font-size:0.95rem; margin-bottom: 10px;}}
.cards {{display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:14px; margin: 6px 0 4px 0;}}
.card {{background:{SOFT}; border:1px solid #DCE6EC; border-radius:14px; padding:14px 18px;}}
.card .lbl {{color:{MUTED}; font-size:0.85rem; margin-bottom:4px;}}
.card .val {{color:{NAVY}; font-size:1.75rem; font-weight:700; line-height:1.15;}}
.card .val.small {{font-size:1.2rem; padding-top:6px;}}
.card .unit {{color:{MUTED}; font-size:1rem; font-weight:500; margin-left:4px;}}
.mcard {{border-radius:14px; padding:16px 18px; border:1.5px solid #DCE6EC; background:#fff; min-height:150px;}}
.mcard.sel {{border:2px solid {TEAL}; background:#F0F9FB; box-shadow: 0 2px 10px rgba(14,116,144,0.10);}}
.mcard .top {{display:flex; justify-content:space-between; align-items:center;}}
.mcard .nm {{font-weight:700; font-size:1.08rem; color:{NAVY};}}
.badge {{background:{TEAL}; color:#fff; border-radius:999px; padding:2px 10px; font-size:0.78rem; font-weight:600;}}
.badge.alt {{background:#E2EEF2; color:{NAVY};}}
.mcard .csi {{font-size:1.6rem; font-weight:700; color:{TEAL}; margin:6px 0 2px 0;}}
.mcard .csi span {{font-size:0.9rem; color:{MUTED}; font-weight:500;}}
.mcard .tx {{color:#334155; font-size:0.92rem;}}
.obs {{background:{SOFT}; border-radius:14px; padding:16px 20px; border:1px solid #DCE6EC;}}
.obs p {{margin: 0 0 8px 0; color:#1E293B;}}
.cmp {{border-radius:14px; padding:18px 20px; color:#fff;}}
.cmp .nm {{font-weight:700; font-size:1.05rem; opacity:0.95;}}
.cmp .big {{font-size:2.6rem; font-weight:800; line-height:1.1; margin-top:4px;}}
.cmp .row {{display:flex; gap:22px; margin-top:8px; font-size:0.92rem; opacity:0.95;}}
.st-key-run_btn button {{min-height:3.3rem; border-radius:12px;}}
.st-key-run_btn button p {{font-size:1.2rem; font-weight:700;}}
div[data-testid="stExpander"] details {{border-radius:12px;}}
section[data-testid="stSidebar"] {{background: {SOFT};}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Loading the 8 historical flood maps ...")
def get_engine() -> Engine:
    return Engine()


@st.cache_resource(show_spinner="Recomputing the saved validation predictions for this year ...")
def loeo_maps(year: int) -> dict:
    """Leave-one-event-out predictions of both models for one historical year (model fitted without it).
    Classical: deterministic; U-Net: the saved fold scores. Identical to the published LOEO results."""
    E = get_engine(); feats = E.feat_tab.loc[year].to_dict()
    out = {}
    for m in ("classical", "unet"):
        r = E.predict(feats, model=m, holdout=year)
        out[m] = dict(depth=r["depth"], metrics=r["metrics"])
    out["observed"] = r["observed"]; out["train"] = r["train"]
    return out


# ------------------------------------------------------------------ helpers: rasters and figures
def train_union(E: Engine, train) -> np.ndarray:
    return np.any([E.W[j] for j in train], axis=0)


def crop_box(E: Engine, extra=None, margin: int = 24):
    m = E.hist_union if extra is None else (E.hist_union | extra)
    r = np.where(m.any(1))[0]; c = np.where(m.any(0))[0]
    return (max(r[0] - margin, 0), min(r[-1] + margin, m.shape[0]), max(c[0] - margin, 0), min(c[-1] + margin, m.shape[1]))


def pool(a, box, ds, how="max"):
    r0, r1, c0, c1 = box; sub = a[r0:r1, c0:c1]
    h, w = (sub.shape[0] // ds) * ds, (sub.shape[1] // ds) * ds
    b = sub[:h, :w].reshape(h // ds, ds, w // ds, ds)
    return b.max(axis=(1, 3)) if how == "max" else b.mean(axis=(1, 3))


def depth_classes(d):
    c = np.digitize(d, DEPTH_EDGES).astype(float); c[d <= WET] = np.nan
    return c


def hexrgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def depth_rgb(d_ds, hist_ds):
    img = np.full(d_ds.shape + (3,), 255, np.uint8); img[hist_ds] = hexrgb(HIST_GREY)
    cls = depth_classes(d_ds)
    for k, col in enumerate(DEPTH_COLORS):
        img[cls == k] = hexrgb(col)
    return img


def png_b64(rgb):
    buf = io.BytesIO()
    Image.fromarray(rgb).quantize(colors=16, method=Image.Quantize.MEDIANCUT).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def _axes(fig, height, legend=True):
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1, visible=False, constrain="domain")
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=8, b=0), plot_bgcolor="white", paper_bgcolor="white",
                      showlegend=legend)


def depth_map_figure(depth, E, box, hist_mask, ds=3, height=600, colorbar=True):
    d = pool(depth, box, ds); hist = pool(hist_mask.astype(np.uint8), box, ds) > 0
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=np.where(hist & (d <= WET), 1.0, np.nan), colorscale=[[0, HIST_GREY], [1, HIST_GREY]],
                             showscale=False, hoverinfo="skip"))
    scale = []
    for k, col in enumerate(DEPTH_COLORS):
        scale += [[k / 5, col], [(k + 1) / 5, col]]
    fig.add_trace(go.Heatmap(z=depth_classes(d), customdata=d, colorscale=scale, zmin=-0.5, zmax=4.5, showscale=colorbar,
                             colorbar=dict(title=dict(text="Water depth", side="top"), tickvals=[0, 1, 2, 3, 4],
                                           ticktext=DEPTH_LABELS, len=0.75, thickness=18, outlinewidth=0),
                             hovertemplate="depth %{customdata:.2f} m<extra></extra>"))
    _axes(fig, height, legend=False)
    return fig


def diff_map_figure(pred, obs, box, ds=4, height=260):
    union = (pred > WET) | (obs > WET)
    diff = np.where(union, np.where(pred > WET, pred, 0) - np.where(obs > WET, obs, 0), 0.0)
    hi = pool(diff, box, ds, "max"); lo = -pool(-diff, box, ds, "max"); n = pool(union.astype(np.uint8), box, ds, "max")
    z = np.where(n > 0, np.where(np.abs(hi) >= np.abs(lo), hi, lo), np.nan)
    fig = go.Figure(go.Heatmap(z=np.clip(z, -1.0, 1.0), zmin=-1.0, zmax=1.0, colorscale="RdBu_r", zmid=0,
                               colorbar=dict(title=dict(text="Predicted − observed (m)", side="top"), len=0.75, thickness=14,
                                             outlinewidth=0), hovertemplate="%{z:.2f} m<extra></extra>"))
    _axes(fig, height, legend=False)
    return fig


def hydrograph_figure(df, height=260):
    fig = go.Figure(); t0 = df["datetime"].min(); hours = (df["datetime"] - t0).dt.total_seconds() / 3600
    for name, col in zip(STATIONS, [NAVY, "#22A6C6", "#94A3B8"]):
        if name in df:
            fig.add_trace(go.Scatter(x=hours, y=df[name], name=name, mode="lines", line=dict(color=col, width=2)))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Hours from start",
                      yaxis_title="Discharge (cumec)", legend=dict(orientation="h", y=1.15), plot_bgcolor="white")
    fig.update_xaxes(gridcolor="#EEF2F6"); fig.update_yaxes(gridcolor="#EEF2F6")
    return fig


def metric_cards(items):
    html = '<div class="cards">'
    for lbl, val, unit, small in items:
        html += (f'<div class="card"><div class="lbl">{lbl}</div><div class="val{" small" if small else ""}">{val}'
                 f'{f"<span class=unit>{unit}</span>" if unit else ""}</div></div>')
    st.markdown(html + "</div>", unsafe_allow_html=True)


def animation_component(frames_b64, areas, aspect):
    """Self-contained player: plays the 24 frames once and stops on the final map; the area chart follows the frame."""
    n = len(frames_b64); amax = max(areas)
    W, Hc, padl, padb = 300, 190, 40, 28
    pts = [(padl + i * (W - padl - 10) / (n - 1), 10 + (Hc - 10 - padb) * (1 - a / (amax * 1.05))) for i, a in enumerate(areas)]
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    ticks = "".join(f'<text x="{padl - 6}" y="{10 + (Hc - 10 - padb) * (1 - v / (amax * 1.05)) + 4:.1f}" text-anchor="end">{v:.0f}</text>'
                    f'<line x1="{padl}" x2="{W - 10}" y1="{10 + (Hc - 10 - padb) * (1 - v / (amax * 1.05)):.1f}" '
                    f'y2="{10 + (Hc - 10 - padb) * (1 - v / (amax * 1.05)):.1f}" stroke="#E5EBF0"/>'
                    for v in np.linspace(0, amax, 4)[1:])
    legend = "".join(f'<span class="lg"><i style="background:{c}"></i>{l}</span>' for c, l in zip(DEPTH_COLORS, DEPTH_LABELS))
    legend += f'<span class="lg"><i style="background:{HIST_GREY}"></i>flooded in a historical event</span>'
    html = f"""
<style>
body{{margin:0;font-family:"Source Sans Pro",-apple-system,Segoe UI,Roboto,sans-serif;color:{INK};}}
.wrap{{display:flex;gap:18px;align-items:flex-start;}}
.map{{flex:1 1 72%;min-width:0;}} .map img{{width:100%;max-height:calc(100vh - 48px);object-fit:contain;display:block;border-radius:10px;border:1px solid #E2E8F0;image-rendering:pixelated;}}
.side{{flex:0 0 300px;background:{SOFT};border:1px solid #DCE6EC;border-radius:12px;padding:14px;}}
.k{{color:{MUTED};font-size:12.5px;}} .v{{font-size:26px;font-weight:700;color:{NAVY};}} .v small{{font-size:14px;color:{MUTED};font-weight:500;}}
svg text{{font-size:11px;fill:{MUTED};}}
.ctrl{{display:flex;gap:10px;align-items:center;margin-top:10px;}}
button{{background:{TEAL};color:#fff;border:0;border-radius:8px;padding:7px 14px;font-weight:600;cursor:pointer;}}
input[type=range]{{flex:1;accent-color:{TEAL};}}
.legend{{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:8px;font-size:12.5px;color:#334155;}}
.lg i{{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px;}}
</style>
<div class="wrap">
  <div class="map"><img id="fr" src="data:image/png;base64,{frames_b64[0]}"/><div class="legend">{legend}</div></div>
  <div class="side">
    <div class="k">Frame</div><div class="v" id="fno">1 <small>/ {n}</small></div>
    <div class="k" style="margin-top:8px">Flooded area</div><div class="v" id="ar">{areas[0]:.1f} <small>km²</small></div>
    <svg viewBox="0 0 {W} {Hc}" width="100%" style="margin-top:8px">
      {ticks}
      <line x1="{padl}" x2="{W - 10}" y1="{Hc - padb}" y2="{Hc - padb}" stroke="#94A3B8"/>
      <text x="{padl}" y="{Hc - 8}">frame 1</text><text x="{W - 10}" y="{Hc - 8}" text-anchor="end">frame {n}</text>
      <polyline points="{poly}" fill="none" stroke="#B6D6DE" stroke-width="2"/>
      <polyline id="done" points="{pts[0][0]:.1f},{pts[0][1]:.1f}" fill="none" stroke="{TEAL}" stroke-width="3"/>
      <circle id="dot" cx="{pts[0][0]:.1f}" cy="{pts[0][1]:.1f}" r="5.5" fill="{TEAL}"/>
      <text x="{padl - 34}" y="12">km²</text>
    </svg>
    <div class="ctrl"><button id="rp">↻ Replay</button><input id="sc" type="range" min="1" max="{n}" value="1"/></div>
  </div>
</div>
<script>
const F={json.dumps(frames_b64)}, A={json.dumps([round(a, 2) for a in areas])}, P={json.dumps([[round(x, 1), round(y, 1)] for x, y in pts])};
const imgs=F.map(b=>{{const i=new Image(); i.src='data:image/png;base64,'+b; return i;}});
let k=0, timer=null;
function show(i){{k=i; document.getElementById('fr').src=imgs[i].src;
  document.getElementById('fno').innerHTML=(i+1)+' <small>/ {n}</small>';
  document.getElementById('ar').innerHTML=A[i].toFixed(1)+' <small>km²</small>';
  document.getElementById('dot').setAttribute('cx',P[i][0]); document.getElementById('dot').setAttribute('cy',P[i][1]);
  document.getElementById('done').setAttribute('points',P.slice(0,i+1).map(p=>p.join(',')).join(' '));
  document.getElementById('sc').value=i+1;}}
function play(){{clearInterval(timer); show(0); timer=setInterval(()=>{{ if(k>=F.length-1){{clearInterval(timer);return;}} show(k+1); }}, 280);}}
document.getElementById('rp').onclick=play;
document.getElementById('sc').oninput=e=>{{clearInterval(timer); show(parseInt(e.target.value)-1);}};
window.onload=play; setTimeout(()=>{{ if(!timer) play(); }}, 400);
</script>"""
    components.html(html, height=max(330, int(740 * aspect) + 64), scrolling=False)


# ------------------------------------------------------------------ upload validation
def validate_upload(up):
    """Returns (df, meta, errors, warnings)."""
    errors, warns = [], []
    if not up.name.lower().endswith((".xlsx", ".xls")):
        return None, None, ["The file must be an Excel workbook (.xlsx or .xls)."], warns
    with tempfile.NamedTemporaryFile(suffix=Path(up.name).suffix, delete=False) as tmp:
        tmp.write(up.getvalue()); path = tmp.name
    try:
        df, meta = load_workbook(path)
    except Exception as e:  # noqa: BLE001
        return None, None, ["This workbook is not in the expected hydrograph format. It needs a sheet 'Thiruneermalai' with "
                            "date/time, Thiruneermalai and Adhanur discharge columns, and a sheet 'Chembarambakam Inflow' with "
                            f"the reservoir release, like the files in Hydrographs_excel_sheets. (Details: {type(e).__name__})"], warns
    if df is None or len(df) == 0:
        return None, None, ["No hydrograph rows were found in the workbook."], warns
    if "datetime" not in df.columns or df["datetime"].isna().all():
        errors.append("No date/time column was found. Each row must have a timestamp.")
    present = [s for s in STATIONS if s in df.columns and pd.to_numeric(df[s], errors="coerce").notna().sum() > 0]
    missing = [s for s in STATIONS if s not in present]
    if not present:
        errors.append("None of the required discharge columns were found: " + ", ".join(STATIONS) + ".")
    elif missing:
        warns.append("Missing discharge series: " + ", ".join(missing) + ". The size formula will use the features that are available.")
    if "Adhanur" in missing:
        warns.append("Adhanur is missing. The best size formula uses Adhanur features, so the prediction may be less accurate.")
    if len(df) < 12:
        errors.append(f"Only {len(df)} time steps were found; at least 12 hourly values are needed.")
    return df, meta, errors, warns


# ------------------------------------------------------------------ page: predict
def page_predict():
    E = get_engine()
    st.markdown('<div class="hero"><h1>🌊 Flood Map Predictor</h1><p>Upload a river hydrograph, choose a model, and predict '
                'which areas flood and how deep, on a 10 m grid of the Adyar basin.</p></div>', unsafe_allow_html=True)

    # ---------- Step 1: upload
    st.markdown('<div class="step"><div class="num">1</div><div class="ttl">Upload hydrograph</div></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        up = st.file_uploader("Excel workbook in the project format (e.g. 2015_RR.xlsx)", type=["xlsx", "xls"])
        st.caption("Sheet **Thiruneermalai** with Thiruneermalai and Adhanur discharge, and sheet **Chembarambakam Inflow** "
                   "with the reservoir release, hourly, in cumec.")
    df = feats = None; file_key = None
    if up is not None:
        df, meta, errors, warns = validate_upload(up)
        with c1:
            for e in errors: st.error(e)
            for w in warns: st.warning(w)
        if not errors:
            feats = features_from_df(df); file_key = hashlib.md5(up.getvalue()).hexdigest()
            hrs = (df["datetime"].max() - df["datetime"].min()).total_seconds() / 3600
            with c1:
                st.success(f"**{up.name}** loaded: {len(df)} time steps over {hrs:.0f} hours, "
                           f"stations: {', '.join(s for s in STATIONS if s in df.columns)}.")
            with c2:
                st.plotly_chart(hydrograph_figure(df, 250), width="stretch")
        else:
            df = None
    if up is None:
        st.session_state.pop("res", None)

    # ---------- Step 2: model
    st.markdown('<div class="step"><div class="num">2</div><div class="ttl">Select prediction model</div></div>', unsafe_allow_html=True)
    if "model" not in st.session_state:
        st.session_state["model"] = "classical"
    unet_ok, unet_why = E.unet_ready(None)
    cols = st.columns(2, gap="medium")
    for col, key in zip(cols, MODELS):
        m = MODELS[key]; sel = st.session_state["model"] == key
        with col:
            st.markdown(f'<div class="mcard{" sel" if sel else ""}"><div class="top"><div class="nm">{m["name"]}</div>'
                        f'<span class="badge{"" if key == "classical" else " alt"}">{m["badge"]}</span></div>'
                        f'<div class="csi">{m["csi"]} <span>mean CSI (leave one event out)</span></div>'
                        f'<div class="tx">{m["text"]}</div></div>', unsafe_allow_html=True)
            disabled = sel or (key == "unet" and not unet_ok)
            label = "✓ Selected" if sel else ("Unavailable" if key == "unet" and not unet_ok else "Select this model")
            if st.button(label, key=f"pick_{key}", disabled=disabled, width="stretch"):
                st.session_state["model"] = key; st.rerun()
            if key == "unet" and not unet_ok:
                st.caption(unet_why)
    model = st.session_state["model"]

    # ---------- Step 3: run
    st.markdown('<div class="step"><div class="num">3</div><div class="ttl">Run prediction</div></div>', unsafe_allow_html=True)
    run = st.button("▶  Run Prediction", type="primary", key="run_btn", width="stretch", disabled=feats is None)
    if feats is None:
        st.caption("Upload a valid hydrograph workbook to enable the prediction.")

    if run:
        with st.status("Running the prediction ...", expanded=True) as status:
            st.write(f"Predicting the flood size and filling cells with the {MODELS[model]['name']} ...")
            bar = st.progress(0.0) if model == "unet" else None
            res = E.predict(feats, model=model, holdout=None, progress=(lambda f: bar.progress(min(f, 1.0))) if bar else None)
            st.write(f"Building the {N_FRAMES}-frame flood filling animation from the model's fill ranking ...")
            frames = E.model_fill_frames(res, n=N_FRAMES)
            hm = train_union(E, res["train"]); box = crop_box(E, res["depth"] > WET)
            hist = pool(hm.astype(np.uint8), box, 3) > 0
            b64 = [png_b64(depth_rgb(pool(d, box, 3), hist)) for _, d in frames]
            status.update(label="Prediction complete", state="complete", expanded=False)
        st.session_state.update(res=res, res_key=(file_key, model), res_file=up.name, frames_b64=b64,
                                frames_km2=[a for a, _ in frames], box=box, zip=None,
                                aspect=(box[1] - box[0]) / (box[3] - box[2]))

    res = st.session_state.get("res")
    if res is None:
        return
    if st.session_state.get("res_key") != (file_key, model):
        st.info("The hydrograph or the model has changed. Press **Run Prediction** to update the results.")
        return

    # ---------- A. summary
    m = MODELS[res["model"]]
    st.markdown(f'<div class="section">Prediction summary</div><div class="sub">{st.session_state["res_file"]} · {m["name"]}</div>',
                unsafe_allow_html=True)
    metric_cards([("Predicted flooded area", f"{res['wet_km2']:.1f}", "km²", False),
                  ("Predicted flood volume", f"{res['volume_mcm']:.1f}", "Mm³", False),
                  ("Maximum water depth", f"{res['max_depth']:.1f}", "m", False),
                  ("Selected model", m["short"], "", True)])
    if not res["regime"].startswith("inside"):
        st.warning(f"This flood is {res['regime']}. The outer edge of the map is less certain.")

    # ---------- B. animation (first visualisation)
    st.markdown('<div class="section">Flood Filling Animation</div><div class="sub">Watch how the flood expands from the river '
                'channel towards the surrounding floodplain as water levels increase.</div>', unsafe_allow_html=True)
    animation_component(st.session_state["frames_b64"], st.session_state["frames_km2"], st.session_state["aspect"])

    # ---------- C. final map (second visualisation)
    E = get_engine(); box = st.session_state["box"]; hm = train_union(E, res["train"])
    st.markdown(f'<div class="section">Predicted Flood Depth Map</div><div class="sub">{m["name"]} · predicted flooded area '
                f'{res["wet_km2"]:.1f} km² · hover to read the depth</div>', unsafe_allow_html=True)
    st.plotly_chart(depth_map_figure(res["depth"], E, box, hm, ds=3, height=max(380, int(900 * st.session_state["aspect"]) + 20)), width="stretch")
    st.caption("Grey: land flooded in at least one historical event. The display groups 3 × 3 cells; the downloaded rasters keep the full 10 m grid.")

    d1, d2 = st.columns([1, 1])
    with d1:
        if st.button("Prepare ESRI ASCII rasters for download", width="stretch"):
            with st.spinner("Writing 10 m rasters (this takes a few seconds) ..."):
                with tempfile.TemporaryDirectory() as tdir:
                    files = E.write_outputs(res, Path(tdir))
                    zb = io.BytesIO()
                    with zipfile.ZipFile(zb, "w", zipfile.ZIP_DEFLATED) as z:
                        for fpath in files: z.write(fpath, fpath.name)
                        meta = {"input": st.session_state["res_file"], "model": m["name"], "predicted_area_km2": round(res["wet_km2"], 3),
                                "wet_cells": res["wet_cells"], "volume_mcm": round(res["volume_mcm"], 3),
                                "max_depth_m": round(res["max_depth"], 3), "regime": res["regime"],
                                "area_model": res["area_model"], "grid": {k: float(v) for k, v in E.header.items()},
                                "wet_threshold_m": WET}
                        z.writestr("predict_meta.json", json.dumps(meta, indent=2))
                st.session_state["zip"] = zb.getvalue()
    with d2:
        if st.session_state.get("zip"):
            st.download_button("⬇  Download predicted rasters (zip)", st.session_state["zip"], type="primary",
                               file_name="predicted_flood_rasters.zip", mime="application/zip", width="stretch")

    # ---------- D. details
    with st.expander("Prediction details"):
        a, b = st.columns([1, 1], gap="large")
        with a:
            st.markdown("**Prediction**")
            st.table(pd.DataFrame({"value": [
                m["name"], f"{res['wet_km2']:.2f} km²", f"{res['wet_cells']:,}", f"{res['max_depth']:.2f} m",
                f"{res['volume_mcm']:.2f} Mm³", res["regime"],
                f"{res['lower'] or 'none'} and {res['upper'] or 'none'}",
                "log(area) = a + b·log(" + ") + c·log(".join(res["area_model"]) + ")" if len(res["area_model"]) == 2 else " + ".join(res["area_model"])]},
                index=["Model used", "Predicted flooded area", "Wet cells (10 m)", "Maximum depth", "Flood volume",
                       "Regime", "Between historical floods", "Size formula"]))
            st.markdown("**Output files**")
            h = E.header
            st.table(pd.DataFrame({"value": [
                "predicted_composite.txt, predicted_fluvial.txt, predicted_chem.txt, predicted_adhanur.txt, predict_meta.json",
                "ESRI ASCII grid (same header as IMG_ASCII_format)", f"{int(h['ncols'])} × {int(h['nrows'])} cells, {h['cellsize']:.0f} m",
                f"x {h['xllcorner']:.2f}, y {h['yllcorner']:.2f}", f"{h['NODATA_value']:.0f} (dry or outside the domain)"]},
                index=["Files", "Format", "Grid", "Lower left corner", "NODATA"]))
        with b:
            st.markdown("**Extracted hydrograph features**")
            f = features_from_df(df) if df is not None else {}
            keys = ["Adhanur_rollmax_vol_6h_mcm", "Adhanur_dur_above_50pct_h", "Adhanur_peak", "Thiruneermalai_peak",
                    "Chembarambakkam_peak", "Thiruneermalai_volume_mcm", "Adhanur_volume_mcm", "sum_peak"]
            st.table(pd.DataFrame({"value": [f"{f[k]:.2f}" if k in f and np.isfinite(f[k]) else "n/a" for k in keys]}, index=keys))
            with st.expander("All features"):
                st.dataframe(pd.Series({k: v for k, v in f.items() if isinstance(v, (int, float))}, name="value").to_frame(),
                             width="stretch")


# ------------------------------------------------------------------ page: dashboard
def page_dashboard():
    st.markdown('<div class="hero"><h1>📊 Results Dashboard</h1><p>Leave one event out validation of the two final models: each of '
                'the eight historical floods is predicted by a model that never saw it. These results are precomputed and do not '
                'depend on any uploaded hydrograph.</p></div>', unsafe_allow_html=True)
    summ = pd.read_csv(TAB / "v4_summary.csv", index_col=0)
    csi = pd.read_csv(TAB / "v4_csi_by_event.csv", index_col=0)
    c, u = summ.loc["FillOrder_classical"], summ.loc["FillOrder_UNet"]

    # A. summary
    st.markdown('<div class="section">Model performance summary</div><div class="sub">Means over the eight held out years; '
                'a cell is wet when its depth exceeds 0.05 m</div>', unsafe_allow_html=True)
    a, b, t = st.columns([1, 1, 1.35], gap="medium")
    for col, row, nm, bg in ((a, c, "Classical Fill-Order · best model", f"linear-gradient(135deg,{NAVY},{TEAL})"),
                             (b, u, "U-Net Fill-Order · deep learning", "linear-gradient(135deg,#21566E,#4E9DB0)")):
        col.markdown(f'<div class="cmp" style="background:{bg}"><div class="nm">{nm}</div><div class="big">{row["CSI"]:.3f}</div>'
                     f'<div style="opacity:.85;font-size:.9rem">mean CSI</div><div class="row"><div>Precision<br><b>{row["precision"]:.3f}</b></div>'
                     f'<div>Recall<br><b>{row["recall"]:.3f}</b></div><div>Depth MAE<br><b>{row["MAE_union"]:.3f} m</b></div></div></div>',
                     unsafe_allow_html=True)
    tbl = pd.DataFrame({
        "Classical Fill-Order": [f"{c['CSI']:.3f}", f"{c['precision']:.3f}", f"{c['recall']:.3f}", f"{c['MAE_union']:.3f} m",
                                 f"{c['RMSE_union']:.3f} m", f"{c['abs_vol_err']:.1f}%"],
        "U-Net Fill-Order": [f"{u['CSI']:.3f}", f"{u['precision']:.3f}", f"{u['recall']:.3f}", f"{u['MAE_union']:.3f} m",
                             f"{u['RMSE_union']:.3f} m", f"{u['abs_vol_err']:.1f}%"]},
        index=["Mean CSI", "Precision", "Recall", "Depth MAE", "Depth RMSE", "Volume error"])
    t.table(tbl)

    # B + C charts
    l, r = st.columns([1, 2.1], gap="large")
    with l:
        st.markdown('<div class="section">Mean CSI</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Bar(x=["Classical", "U-Net"], y=[c["CSI"], u["CSI"]], marker_color=[CLASSICAL_C, UNET_C],
                               text=[f"{c['CSI']:.3f}", f"{u['CSI']:.3f}"], textposition="outside", width=0.55,
                               hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
        fig.add_hline(y=0.9, line_dash="dash", line_color="#94A3B8")
        fig.update_layout(height=380, yaxis=dict(range=[0, 1.05], title="Mean CSI", gridcolor="#EEF2F6"), plot_bgcolor="white",
                          margin=dict(l=10, r=10, t=10, b=10), font=dict(size=13))
        st.plotly_chart(fig, width="stretch")
        st.caption("Dashed line: 0.90 target.")
    with r:
        st.markdown('<div class="section">CSI for each held out year</div>', unsafe_allow_html=True)
        yrs = [str(y) for y in csi.index]
        fig = go.Figure()
        for key, nm, colr in (("FillOrder_classical", "Classical Fill-Order", CLASSICAL_C), ("FillOrder_UNet", "U-Net Fill-Order", UNET_C)):
            fig.add_trace(go.Bar(x=yrs, y=csi[key], name=nm, marker_color=colr, text=[f"{v:.2f}" for v in csi[key]],
                                 textposition="inside", insidetextanchor="end", textfont=dict(size=11, color="white"), hovertemplate="%{x}: %{y:.3f}<extra>" + nm + "</extra>"))
        fig.add_hline(y=0.9, line_dash="dash", line_color="#94A3B8")
        fig.update_layout(barmode="group", height=380, bargap=0.25, xaxis=dict(type="category", title="Held out year"),
                          yaxis=dict(range=[0, 1.08], title="CSI", gridcolor="#EEF2F6"), legend=dict(orientation="h", y=1.12),
                          plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10), font=dict(size=13))
        st.plotly_chart(fig, width="stretch")

    # D. prediction comparison
    st.markdown('<div class="section">Prediction comparison</div><div class="sub">Observed map and the two models\' predictions '
                'for a held out year (each model fitted without that year)</div>', unsafe_allow_html=True)
    year = st.segmented_control("Held out year", YEARS, default=2005, key="dash_year") or 2005
    E = get_engine(); L = loeo_maps(int(year))
    hm = train_union(E, L["train"]); box = crop_box(E, L["observed"] > WET); asp = (box[1] - box[0]) / (box[3] - box[2])
    m1, m2, m3 = st.columns(3, gap="small")
    for col, title, dmap, show_cb in ((m1, "Observed", L["observed"], False),
                                      (m2, f"Classical prediction · CSI {L['classical']['metrics']['CSI']:.3f}", L["classical"]["depth"], False),
                                      (m3, f"U-Net prediction · CSI {L['unet']['metrics']['CSI']:.3f}", L["unet"]["depth"], False)):
        col.markdown(f"**{title}**")
        col.plotly_chart(depth_map_figure(dmap, E, box, hm, ds=4, height=int(340 * asp) + 12, colorbar=show_cb), width="stretch")
    st.markdown(" ".join(f'<span style="display:inline-block;margin-right:14px;font-size:.88rem;color:#334155">'
                         f'<i style="display:inline-block;width:12px;height:12px;border-radius:3px;background:{cc};margin-right:5px;vertical-align:-1px"></i>{ll}</span>'
                         for cc, ll in zip(DEPTH_COLORS + [HIST_GREY], DEPTH_LABELS + ["flooded in a training event"])), unsafe_allow_html=True)
    n1, n2 = st.columns(2, gap="medium")
    n1.markdown("**Difference: Classical − observed**")
    n1.plotly_chart(diff_map_figure(L["classical"]["depth"], L["observed"], box, height=int(400 * asp) + 30), width="stretch")
    n2.markdown("**Difference: U-Net − observed**")
    n2.plotly_chart(diff_map_figure(L["unet"]["depth"], L["observed"], box, height=int(400 * asp) + 30), width="stretch")
    st.caption("Each block shows its largest depth error. Red: predicted deeper than observed or a false alarm. Blue: predicted "
               "shallower or a miss. Pale: close to the observed depth.")

    # E. observations
    st.markdown('<div class="section">Key observations</div>', unsafe_allow_html=True)
    st.markdown(f"""<div class="obs">
<p><b>Classical Fill-Order</b> achieved the highest mean CSI of <b>{c['CSI']:.3f}</b>, and <b>U-Net Fill-Order</b> reached <b>{u['CSI']:.3f}</b>; both clear the 0.90 target.</p>
<p>The <b>nested flood pattern</b> was the key discovery: a cell wet in a smaller flood is wet in every larger flood, so a map is its flood size plus a fill order.</p>
<p>The classical method performs slightly better because it uses the observed historical fill order directly; the U-Net must learn that order from only seven training floods.</p>
<p style="margin:0">Both models predict water depth with similar accuracy (MAE {c['MAE_union']:.3f} m and {u['MAE_union']:.3f} m), since they share the same depth rule.</p>
</div>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ navigation
PAGES = {"Predict a Flood": page_predict, "Results Dashboard": page_dashboard}
with st.sidebar:
    st.markdown(f"<h2 style='margin-bottom:0'>🌊 Flood Map Predictor</h2><div style='color:{MUTED};font-size:.9rem;margin-bottom:14px'>"
                "Adyar basin, Chennai · OELP</div>", unsafe_allow_html=True)
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.markdown(f"<div style='color:{MUTED};font-size:.85rem'>Two final models, validated by leave one event out on eight "
                "historical floods (1976 to 2023).<br><br><b>Classical Fill-Order</b> mean CSI 0.934<br><b>U-Net Fill-Order</b> "
                "mean CSI 0.919</div>", unsafe_allow_html=True)
PAGES[page]()
