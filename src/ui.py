"""Shared UI/theme helpers for Glo dashboard — light "Glo green" design system.

Adapted from the bank-churn visual system: warm paper canvas, serif display
type (Fraunces), mono telemetry labels, and a deep-green hero card.
"""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# --- Palette: Glo light theme ---
GLO_GREEN = "#00A651"
GLO_GREEN_BRIGHT = "#00C853"
GLO_GREEN_DARK = "#006B3C"
GLO_GREEN_DEEP = "#0A3D2C"
GLO_GREEN_SOFT = "#DDF3E6"
GLO_MINT = "#A7F3D0"
WHITE = "#FFFFFF"
BG = "#F4F9F6"
SURFACE = "#FFFFFF"
SURFACE_ALT = "#F2F8F4"
BORDER = "#E0EBE4"
BORDER_SOFT = "#EAF1EC"
TEXT = "#14201A"
INK = "#0A2E20"
TITLE = "#0A2E20"
SUBTITLE = "#3E4F46"
MUTED = "#61756A"
FAINT = "#93A298"
DANGER = "#C0392B"
WARN = "#B45309"
INFO = "#2563EB"
TEAL = "#0E7C86"
VIOLET = "#7C3AED"
ORANGE = "#EA580C"

COLOR_SEQ = [GLO_GREEN, GLO_GREEN_DARK, "#34A853", "#C8A24A", TEAL, "#16A34A", "#7A9E7E", "#B45309"]
CHURN_COLOR_SEQ = ["#006B3C", "#00A651", "#34D399", "#6EE7B7", "#A7F3D0"]

# Plotly template registered globally so every figure defaults to the theme.
PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, sans-serif", size=12, color="#4B5B52"),
        colorway=COLOR_SEQ,
        xaxis=dict(
            showgrid=False,
            linecolor="#E3EDE7",
            zeroline=False,
            automargin=True,
            tickfont=dict(color="#61756A", size=11),
        ),
        yaxis=dict(
            showgrid=False,
            linecolor="#E3EDE7",
            zeroline=False,
            automargin=True,
            tickfont=dict(color="#61756A", size=11),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="right",
            x=1,
            title_text="",
            font=dict(size=11, color="#4B5B52"),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=GLO_GREEN,
            font=dict(color="#17211B", size=12, family="Inter, sans-serif"),
        ),
        title=dict(font=dict(size=12.5, family="Inter, sans-serif", color="#17211B"), x=0, xanchor="left"),
    )
)
pio.templates["glo_ops"] = PLOTLY_TEMPLATE
pio.templates.default = "glo_ops"

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

# Inline SVG icons for hero headers (stroke style, 24x24 viewBox)
_HERO_ICON_SVGS = {
    "monitoring": '<rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/>',
    "person_off": '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/>',
    "payments": '<rect x="2" y="5" width="20" height="14" rx="2"/><line x1="2" y1="10" x2="22" y2="10"/>',
    "cell_tower": '<line x1="2" y1="20" x2="2" y2="20"/><line x1="7" y1="20" x2="7" y2="16"/><line x1="12" y1="20" x2="12" y2="12"/><line x1="17" y1="20" x2="17" y2="8"/><line x1="22" y1="20" x2="22" y2="4"/>',
    "router": '<path d="M5 13a10 10 0 0 1 14 0"/><path d="M8.5 16.5a5 5 0 0 1 7 0"/><path d="M2 8.82a15 15 0 0 1 20 0"/><line x1="12" y1="20" x2="12.01" y2="20"/>',
    "model_training": '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "insights": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
}


def _hero_icon_svg(name: str) -> str:
    from urllib.parse import quote
    inner = _HERO_ICON_SVGS.get(name, _HERO_ICON_SVGS["insights"])
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="#CFF3DF" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{inner}</svg>'
    )
    return f'<img src="data:image/svg+xml;utf8,{quote(svg)}" width="22" height="22" style="display:block" alt="">'


def fmt_naira(value: float, compact: bool = True) -> str:
    if pd.isna(value):
        return "₦0"
    sign = "-" if value < 0 else ""
    v = abs(float(value))
    if compact:
        if v >= 1_000_000_000:
            return f"{sign}₦{v/1_000_000_000:.2f}B"
        if v >= 1_000_000:
            return f"{sign}₦{v/1_000_000:.1f}M"
        if v >= 1_000:
            return f"{sign}₦{v/1_000:.1f}K"
    return f"{sign}₦{v:,.0f}"


def fmt_pct(value: float, digits: int = 1) -> str:
    if pd.isna(value):
        return "0%"
    return f"{value * 100:.{digits}f}%"


def fmt_num(value: float) -> str:
    if pd.isna(value):
        return "0"
    return f"{int(round(value)):,}"


def inject_css():
    st.html(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

    :root {{
      --bg:{BG}; --surface:{SURFACE}; --surface-alt:{SURFACE_ALT};
      --border:{BORDER}; --border-soft:{BORDER_SOFT};
      --ink:{TEXT}; --title:{TITLE}; --subtitle:{SUBTITLE};
      --muted:{MUTED}; --faint:{FAINT};
      --glo:{GLO_GREEN}; --glo-dark:{GLO_GREEN_DARK}; --glo-deep:{GLO_GREEN_DEEP};
      --glo-bright:{GLO_GREEN_BRIGHT}; --glo-soft:{GLO_GREEN_SOFT}; --glo-mint:{GLO_MINT};
      --danger:{DANGER}; --warn:{WARN}; --info:{INFO};
      --serif:'Fraunces',Georgia,'Times New Roman',serif;
      --sans:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
      --mono:'IBM Plex Mono','SFMono-Regular',Menlo,monospace;
    }}

    html, body, .stApp, [data-testid="stAppViewContainer"] {{
      background-color:var(--bg) !important; color:var(--ink);
    }}
    .stApp {{
      background-image:
        radial-gradient(900px 420px at 0% -8%, rgba(0,107,60,.06), transparent 62%),
        radial-gradient(760px 440px at 100% -6%, rgba(0,166,81,.07), transparent 60%);
      background-attachment:fixed;
    }}
    [data-testid="stHeader"] {{ background:transparent !important; }}
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{
      visibility:hidden !important; height:0 !important;
    }}
    [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {{ display:none !important; }}
    .block-container {{ padding-top:.9rem; padding-bottom:1.8rem; max-width:1440px; }}

    h1,h2,h3,h4 {{ font-family:var(--serif) !important; color:var(--title); }}
    p,li,label,span,div,input,button,textarea,td,th {{ font-family:var(--sans); }}
    a {{ color:var(--glo-dark); }}

    /* ------------------------------------------------------------- sidebar --- */
    [data-testid="stSidebar"] {{
      background:#FBFDFB !important;
      border-right:1px solid var(--border);
      font-size:13px;
    }}
    [data-testid="stSidebarHeader"] {{ padding-top:.4rem !important; }}
    [data-testid="stSidebarHeader"] img {{ height:88px !important; width:auto !important; }}
    [data-testid="stSidebar"] .block-container {{ padding-top:.7rem; padding-bottom:1rem; }}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap:.5rem !important; }}
    [data-testid="stSidebar"] hr {{ border-color:var(--border-soft); margin:.8rem 0; }}
    [data-testid="stSidebarNav"] a {{
      border-radius:9px !important; padding:7px 10px !important;
      font-family:var(--sans) !important; font-size:12.5px !important; font-weight:600;
      letter-spacing:.04em; text-transform:uppercase; color:#3E4F46 !important;
      transition:background .15s ease;
    }}
    [data-testid="stSidebarNav"] a:hover {{ background:var(--surface-alt) !important; }}
    [data-testid="stSidebarNav"] a[aria-current="page"] {{
      background:linear-gradient(90deg, rgba(0,107,60,.10), rgba(0,107,60,.02)) !important;
      box-shadow:inset 3px 0 0 var(--glo);
    }}
    [data-testid="stSidebarNav"] a[aria-current="page"] span {{ color:var(--glo-deep) !important; }}
    [data-testid="stSidebarNav"] span {{ font-size:12.5px !important; }}

    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4 {{
      font-family:var(--mono) !important; font-size:10.5px !important; font-weight:600 !important;
      letter-spacing:.14em; text-transform:uppercase; color:var(--muted) !important;
      margin:.7rem 0 .3rem !important;
    }}
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] li, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{
      font-family:var(--sans) !important; font-size:12.5px !important; color:#4E5F56 !important;
    }}
    [data-testid="stSidebar"] [data-testid="stSelectbox"] label,
    [data-testid="stSidebar"] [data-testid="stSlider"] label,
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label,
    [data-testid="stSidebar"] [data-testid="stRadio"] label,
    [data-testid="stSidebar"] [data-testid="stMultiSelect"] label {{
      font-family:var(--sans) !important; font-size:12px !important; font-weight:500 !important;
      letter-spacing:0 !important; text-transform:none !important; color:var(--subtitle) !important;
      margin-bottom:.2rem !important;
    }}
    [data-testid="stSidebar"] [data-testid="stSelectbox"],
    [data-testid="stSidebar"] [data-testid="stCheckbox"],
    [data-testid="stSidebar"] [data-testid="stRadio"],
    [data-testid="stSidebar"] [data-testid="stMultiSelect"],
    [data-testid="stSidebar"] [data-testid="stSlider"] {{ font-size:13px !important; }}
    [data-testid="stSidebar"] [data-testid="stSelectbox"] div {{ font-size:13px; }}
    [data-testid="stSidebar"] button {{ font-size:12.5px !important; }}

    /* ----------------------------------------------------------------- hero --- */
    .tx-hero {{
      position:relative; overflow:hidden; border-radius:16px;
      background:linear-gradient(118deg,{GLO_GREEN_DEEP} 0%,{GLO_GREEN_DARK} 52%,#0E7C54 100%);
      color:#F2FBF6; padding:1.5rem 1.7rem 1.35rem;
      box-shadow:0 18px 40px -26px rgba(10,61,44,.6);
      margin:0 0 1rem;
    }}
    .tx-hero::after {{
      content:""; position:absolute; right:-90px; top:-110px; width:340px; height:340px;
      border-radius:50%;
      background:radial-gradient(circle, rgba(167,243,208,.20), transparent 65%);
      pointer-events:none;
    }}
    .tx-hero-top {{
      display:flex; justify-content:space-between; align-items:center;
      gap:12px; margin-bottom:14px; position:relative; z-index:1;
    }}
    .tx-eyebrow {{
      display:inline-flex; align-items:center; gap:8px;
      font-family:var(--mono); font-size:10px; letter-spacing:.18em;
      text-transform:uppercase; color:#D9F7E6;
      background:rgba(167,243,208,.13); border:1px solid rgba(167,243,208,.30);
      padding:5px 11px; border-radius:999px;
    }}
    .tx-eyebrow .dot {{
      width:6px; height:6px; border-radius:50%; background:var(--glo-mint);
      box-shadow:0 0 10px var(--glo-mint); animation:pulse 2.2s ease-in-out infinite;
    }}
    @keyframes pulse {{ 0%,100% {{ opacity:1; }} 50% {{ opacity:.35; }} }}
    .tx-hero-meta {{
      font-family:var(--mono); font-size:10px; letter-spacing:.1em;
      color:#BFE6CF; text-transform:uppercase; white-space:nowrap;
    }}
    .tx-hero-icon {{
      width:46px; height:46px; border-radius:13px; flex-shrink:0; color:#CFF3DF;
      background:rgba(255,255,255,.07); border:1px solid rgba(167,243,208,.30);
      display:inline-flex; align-items:center; justify-content:center;
      box-shadow:inset 0 1px 0 rgba(255,255,255,.08);
    }}
    .tx-hero-main {{ position:relative; z-index:1; }}
    .tx-title {{
      font-family:var(--sans) !important; font-weight:700;
      font-size:clamp(1.45rem,2.1vw,1.8rem); line-height:1.15;
      letter-spacing:-.02em; margin:0 0 7px; color:#FBFDF9;
    }}
    .tx-title em {{ font-style:normal; color:#BFF0D2; }}
    .tx-lede {{
      margin:0; max-width:900px; color:#CBE7D6; font-size:13.5px; line-height:1.65;
    }}
    .tx-hero-pills {{
      display:flex; flex-wrap:wrap; gap:7px; margin-top:13px; position:relative; z-index:1;
    }}
    .tx-hero-pill {{
      font-family:var(--mono); font-size:10px; letter-spacing:.05em;
      color:#DCEFE3; background:rgba(255,255,255,.07);
      border:1px solid rgba(255,255,255,.15); border-radius:999px; padding:4px 10px;
    }}
    .tx-hero-pill b {{ color:#BFF0D2; font-weight:600; }}
    .tx-hero.compact {{ padding:1.05rem 1.4rem .95rem; margin-bottom:.7rem; }}
    .tx-hero.compact .tx-hero-top {{ margin-bottom:9px; }}
    .tx-hero.compact .tx-eyebrow {{ font-size:9px; padding:4px 9px; }}
    .tx-hero.compact .tx-title {{ font-size:clamp(1.25rem,1.8vw,1.5rem); margin-bottom:5px; }}
    .tx-hero.compact .tx-lede {{ font-size:12.5px; line-height:1.5; }}
    .tx-hero.compact .tx-hero-pills {{ margin-top:9px; }}
    .tx-hero.compact .tx-hero-pill {{ font-size:9.5px; padding:3px 9px; }}
    .tx-hero.compact .tx-hero-icon {{ width:38px; height:38px; border-radius:10px; }}
    .tx-hero.compact .tx-hero-icon img {{ width:18px; height:18px; }}

    /* ----------------------------------------------------------------- kpis --- */
    .tx-kpis {{
      display:grid; grid-template-columns:repeat(var(--cols,5),minmax(0,1fr));
      gap:10px; margin:6px 0 4px;
    }}
    @media (max-width:1200px){{ .tx-kpis {{ grid-template-columns:repeat(3,minmax(0,1fr)) !important; }} }}
    @media (max-width:700px){{ .tx-kpis {{ grid-template-columns:repeat(2,minmax(0,1fr)) !important; }} }}
    .tx-kpi {{
      background:var(--surface); border:1px solid var(--border);
      border-radius:13px; padding:12px 14px 11px; position:relative; overflow:hidden;
      box-shadow:0 1px 2px rgba(10,61,44,.04), 0 14px 26px -26px rgba(10,61,44,.4);
      transition:border-color .18s ease, transform .18s ease;
    }}
    .tx-kpi:hover {{ border-color:rgba(0,166,81,.45); transform:translateY(-1px); }}
    .tx-kpi::before {{
      content:""; position:absolute; left:0; top:0; bottom:0; width:3px;
      background:var(--accent,var(--glo));
    }}
    .tx-kpi-label {{
      font-family:var(--mono); font-size:9px; letter-spacing:.13em;
      text-transform:uppercase; color:var(--muted); font-weight:600; margin-bottom:6px;
    }}
    .tx-kpi-value {{
      font-family:var(--sans); font-size:22px; font-weight:700;
      color:var(--glo-deep); line-height:1.1; letter-spacing:-.02em;
      font-variant-numeric:tabular-nums;
    }}
    .tx-kpi-sub {{ font-size:10.5px; color:var(--muted); margin-top:6px; line-height:1.45; }}
    .tx-kpis.dense {{ gap:8px; margin:4px 0 2px; }}
    .tx-kpis.dense .tx-kpi {{ padding:9px 12px 8px; border-radius:11px; }}
    .tx-kpis.dense .tx-kpi-label {{ font-size:8.5px; margin-bottom:4px; }}
    .tx-kpis.dense .tx-kpi-value {{ font-size:19px; }}
    .tx-kpis.dense .tx-kpi-sub {{ font-size:10px; margin-top:4px; }}

    /* --------------------------------------------------------------- section --- */
    .tx-section {{ margin:22px 0 8px; }}
    .tx-kicker {{
      font-family:var(--mono); font-size:9.5px; letter-spacing:.18em;
      text-transform:uppercase; color:var(--glo); font-weight:600; margin-bottom:4px;
    }}
    .tx-kicker::before {{ content:"// "; color:var(--faint); }}
    .tx-section h3 {{
      font-family:var(--serif) !important; font-size:20px; font-weight:600;
      margin:0 0 4px; color:var(--title); letter-spacing:-.01em;
    }}
    .tx-section p {{ font-size:12.5px; color:var(--subtitle); margin:0; max-width:940px; line-height:1.6; }}

    /* ---------------------------------------------------------------- charts --- */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
      background:var(--surface); border:1px solid var(--border); border-radius:14px;
      box-shadow:0 2px 4px rgba(10,61,44,.05), 0 16px 32px -22px rgba(10,61,44,.35);
      padding:10px 14px 6px;
    }}
    div[data-testid="stPlotlyChart"] {{ margin-bottom:-.2rem; }}
    .js-plotly-plot .gtitle, .js-plotly-plot .g-xtitle, .js-plotly-plot .g-ytitle {{
      font-weight:700 !important;
    }}

    /* --------------------------------------------------------------- tables --- */
    [data-testid="stDataFrame"] {{
      border:1px solid var(--border); border-radius:12px; overflow:hidden;
      font-family:var(--sans) !important;
    }}
    [data-testid="stDataFrame"] * {{ font-family:var(--sans) !important; font-size:12px !important; }}
    table {{ font-size:12.5px; }}

    /* -------------------------------------------------------------- controls --- */
    [data-testid="stExpander"] {{
      background:var(--surface); border:1px solid var(--border) !important;
      border-radius:12px !important;
    }}
    .stAlert {{ border-radius:12px; border:1px solid var(--border) !important; }}

    [data-testid="stSegmentedControl"] button {{
      font-family:var(--sans) !important; font-size:11.5px !important; font-weight:600;
      border-radius:8px !important;
    }}
    div[role="radiogroup"] label {{
      font-family:var(--sans) !important; font-size:11.5px !important;
    }}

    [data-testid="stSelectbox"] label, [data-testid="stSlider"] label,
    [data-testid="stCheckbox"] label, [data-testid="stRadio"] label,
    [data-testid="stMultiSelect"] label {{
      font-family:var(--sans) !important; font-size:12px !important; font-weight:500 !important;
      letter-spacing:0 !important; text-transform:none !important; color:var(--subtitle) !important;
    }}

    .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{
      border-radius:10px !important; font-weight:600 !important;
      border:1px solid var(--border) !important;
    }}
    .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {{
      background:linear-gradient(100deg,{GLO_GREEN_DEEP},{GLO_GREEN_DARK}) !important;
      border:1px solid {GLO_GREEN_DARK} !important; color:#EAFBF1 !important;
      box-shadow:0 8px 18px -12px rgba(10,61,44,.7);
    }}
    .stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {{
      border-color:var(--glo) !important; color:#fff !important;
    }}
    [data-baseweb="tab-list"] {{
      gap:4px; background:var(--surface-alt); padding:4px; border-radius:11px;
      border:1px solid var(--border);
    }}
    [data-baseweb="tab"] {{
      border-radius:8px !important; padding:7px 15px !important;
      font-size:12px !important; color:var(--muted) !important;
    }}
    [data-baseweb="tab"][aria-selected="true"] {{
      background:var(--surface) !important; color:var(--glo-deep) !important;
      box-shadow:0 1px 3px rgba(10,61,44,.10);
    }}
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{ display:none; }}

    /* -------------------------------------------------------- legacy support --- */
    .page-header {{ margin-bottom:1rem; }}
    .page-title {{
      font-family:var(--serif) !important; font-size:1.9rem; font-weight:600;
      color:var(--glo-deep); margin-bottom:.15rem; letter-spacing:-.01em;
    }}
    .page-sub {{ color:var(--muted); margin-bottom:0; font-size:.9rem; max-width:820px; line-height:1.6; }}
    .kpi-card {{
      background:var(--surface); border:1px solid var(--border); border-radius:13px;
      padding:12px 14px 11px; position:relative; overflow:hidden;
      box-shadow:0 1px 2px rgba(10,61,44,.04);
    }}
    .kpi-card::before {{
      content:""; position:absolute; left:0; top:0; bottom:0; width:3px;
      background:var(--glo);
    }}
    .kpi-label {{
      font-family:var(--mono); font-size:9px; letter-spacing:.13em; text-transform:uppercase;
      color:var(--muted); font-weight:600;
    }}
    .kpi-value {{
      font-family:var(--serif) !important; font-size:1.55rem; font-weight:600;
      color:var(--glo-deep); margin-top:.35rem; line-height:1.05;
      letter-spacing:-.02em; font-variant-numeric:tabular-nums;
    }}
    .kpi-delta {{ font-size:.7rem; color:var(--faint); margin-top:.45rem; font-family:var(--mono); }}
    .small-note {{ color:var(--muted); font-size:.8rem; }}

    /* ----------------------------------------------------------------- note --- */
    .tx-note {{
      background:#EFF8F1; border:1px solid #CDE8D5; border-left:3px solid var(--glo);
      border-radius:11px; padding:.7rem .95rem; font-size:12.5px; color:var(--subtitle);
      line-height:1.6; margin:.6rem 0;
    }}
    .tx-note b {{ color:var(--glo-deep); }}

    /* ------------------------------------------------------------- insight --- */
    .insight-box {{
      background:#FDF6EC;
      border:1px solid #EBD9B8; border-left:3px solid {WARN};
      border-radius:12px; padding:1rem 1.15rem; font-size:.88rem; color:var(--subtitle); line-height:1.7;
    }}
    .insight-box ul {{ margin:.4rem 0 .2rem; padding-left:1.2rem; }}
    .insight-box li {{ margin:.25rem 0; }}
    </style>
    """)


def page_header(title: str, subtitle: str):
    st.html(
        f'<div class="page-header">'
        f'<div class="page-title">{html.escape(title)}</div>'
        f'<div class="page-sub">{html.escape(subtitle)}</div>'
        f'</div>'
    )


def executive_header(title: str, lede: str, pills: list[str] | None = None, eyebrow: str = "GLO NIGERIA · CUSTOMER INTELLIGENCE", meta: str = "", icon: str = "insights", compact: bool = False):
    pill_html = "".join(f'<span class="tx-hero-pill">{p}</span>' for p in (pills or []))
    meta_html = f'<span class="tx-hero-meta">{html.escape(meta)}</span>' if meta else ""
    icon_html = f'<span class="tx-hero-icon">{_hero_icon_svg(icon)}</span>' if icon else ""
    hero_cls = "tx-hero compact" if compact else "tx-hero"
    st.html(
        f'<div class="{hero_cls}">'
        f'<div class="tx-hero-top">'
        f'<span class="tx-eyebrow"><span class="dot"></span>{html.escape(eyebrow)}</span>'
        + meta_html + icon_html +
        f'</div>'
        f'<div class="tx-hero-main">'
        f'<h1 class="tx-title">{title}</h1>'
        f'<p class="tx-lede">{html.escape(lede)}</p>'
        f'</div>'
        f'<div class="tx-hero-pills">{pill_html}</div>'
        f'</div>'
    )


def section(title: str, description: str = "", kicker: str = ""):
    st.html(
        f'<div class="tx-section">'
        f'<div class="tx-kicker">{html.escape(kicker or "SECTION")}</div>'
        f'<h3>{html.escape(title)}</h3>'
        + (f'<p>{html.escape(description)}</p>' if description else "") +
        f'</div>'
    )


def kpi_row(items: list[dict], cols: int = 4):
    rows = [items[i:i+cols] for i in range(0, len(items), cols)]
    for row in rows:
        c = st.columns(len(row))
        for col, item in zip(c, row):
            with col:
                delta = f"<div class='kpi-delta'>{html.escape(item.get('delta',''))}</div>" if item.get('delta') else ""
                st.html(f"""
                <div class="kpi-card">
                  <div class="kpi-label">{html.escape(item['label'])}</div>
                  <div class="kpi-value">{html.escape(str(item['value']))}</div>
                  {delta}
                </div>
                """)


def kpi_strip(items: list[dict], dense: bool = False):
    cards = []
    for item in items:
        accent = item.get("accent", GLO_GREEN)
        cards.append(
            f'<div class="tx-kpi" style="--accent:{accent};">'
            f'<div class="tx-kpi-label" title="{html.escape(item["label"])}">{html.escape(item["label"])}</div>'
            f'<div class="tx-kpi-value">{html.escape(str(item["value"]))}</div>'
            f'<div class="tx-kpi-sub" title="{html.escape(item.get("delta",""))}">{html.escape(item.get("delta",""))}</div>'
            f'</div>'
        )
    cls = "tx-kpis dense" if dense else "tx-kpis"
    st.html(f'<div class="{cls}" style="--cols:{len(items)};">{"".join(cards)}</div>')


def style_fig(fig, height: int = 320, showlegend: bool | None = None, legend: str = "top"):
    bottom_legend = legend == "bottom"
    has_legend = showlegend if showlegend is not None else (len(fig.data) > 1 or fig.layout.showlegend)
    layout_kwargs = dict(
        template=PLOTLY_TEMPLATE,
        height=height,
        margin=dict(l=4, r=4, t=54 if has_legend else 30, b=64 if bottom_legend else 8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#4B5B52", size=12, family="Inter, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="top" if bottom_legend else "bottom",
            y=-0.38 if bottom_legend else 1.03,
            xanchor="center" if bottom_legend else "right",
            x=0.5 if bottom_legend else 1,
            title_text="",
            font=dict(size=11, color="#4B5B52"),
        ),
        title=dict(font=dict(size=12.5, family="Inter, sans-serif", color="#17211B"), x=0, xanchor="left"),
    )
    if showlegend is not None:
        layout_kwargs["showlegend"] = showlegend
    fig.update_layout(**layout_kwargs)
    # automargin keeps tick labels inside the SVG; without it the tiny fixed
    # margins clip axis numbers (the chart container hides overflow).
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#E3EDE7", title_text="", automargin=True, tickfont=dict(size=11, color="#61756A"))
    fig.update_yaxes(showgrid=False, zeroline=False, linecolor="#E3EDE7", title_text="", automargin=True, tickfont=dict(size=11, color="#61756A"))
    for tr in fig.data:
        if tr.type == "bar" and tr.marker is not None and tr.marker.line.width is None:
            tr.marker.line.width = 1
            tr.marker.line.color = "#FFFFFF"
    return fig


def chart_panel(fig, height: int = 210, config: dict | None = None, legend: str = "top"):
    with st.container(border=True):
        st.plotly_chart(
            style_fig(fig, height=height, legend=legend),
            width="stretch",
            config=config or PLOTLY_CONFIG,
            theme=None,
        )


def empty_guard(filtered_df: pd.DataFrame, message: str = "No data matches the selected filters. Try widening your filter selection."):
    if filtered_df is None or len(filtered_df) == 0:
        st.warning(message)
        return True
    return False
