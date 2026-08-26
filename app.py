"""
app.py – Supply Chain Decision Intelligence Dashboard
Entry point: streamlit run app.py
"""
from __future__ import annotations
import sys
from pathlib import Path

# Ensure project root is on sys.path so dashboard.* imports work
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

# ─── Page configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Supply Chain Decision Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Global CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  /* Brand accent — muted graphite teal, used sparingly */
  --cognify-blue: #4F958F;
  --cognify-blue-light: #86BDB6;
  --cognify-blue-dim: rgba(79, 149, 143, 0.14);

  /* Surfaces — deep neutral graphite, not blue-black */
  --surface-0: #0A0A0C;    /* page background */
  --surface-1: #131417;    /* cards */
  --surface-2: #1A1C20;    /* elevated cards, modals */
  --surface-3: #232529;    /* hover states, selected */

  /* Semantic Status — desaturated, no LED brightness */
  --red-alert:   #C4645C;  /* stockout risk, critical */
  --red-dim:     rgba(196, 100, 92, 0.13);
  --amber-warn:  #C99A52;  /* medium risk, warning */
  --amber-dim:   rgba(201, 154, 82, 0.13);
  --green-safe:  #5FA888;  /* healthy stock, safe */
  --green-dim:   rgba(95, 168, 136, 0.13);

  /* Text hierarchy */
  --text-primary:   #EBECEE;
  --text-secondary: #999CA6;
  --text-muted:     #64666F;

  /* Borders */
  --border:        rgba(255,255,255,0.06);
  --border-strong: rgba(255,255,255,0.13);
  --border-accent: rgba(79, 149, 143, 0.35);
}

html, body, [class*="css"] {
  font-family: 'Inter', sans-serif !important;
  font-feature-settings: "cv11", "ss01";
}

* {
  scrollbar-color: var(--surface-3) transparent;
}

/* Page title — used once per page */
.cog-title {
  font-size: 26px;
  font-weight: 600;
  color: var(--text-primary);
  letter-spacing: -0.3px;
  line-height: 1.2;
  margin-bottom: 4px;
}

/* Section header */
.cog-section {
  font-size: 12px;
  font-weight: 500;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 1.4px;
  margin: 28px 0 12px 0;
}

/* KPI number — the big hero stat */
.cog-kpi-value {
  font-size: 32px;
  font-weight: 600;
  color: var(--text-primary);
  line-height: 1;
  letter-spacing: -0.3px;
  font-variant-numeric: tabular-nums;
}

/* KPI label */
.cog-kpi-label {
  font-size: 12px;
  font-weight: 500;
  color: var(--text-secondary);
  margin-top: 6px;
}

/* Delta — positive/negative change indicator */
.cog-delta-up   { color: var(--green-safe); font-size: 12.5px; margin-top: 8px; font-weight: 500; }
.cog-delta-down { color: var(--red-alert);  font-size: 12.5px; margin-top: 8px; font-weight: 500; }

/* Monospace for numbers in tables */
.cog-mono {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 13px;
}

/* Body insight text — the plain-English translation */
.cog-insight {
  font-size: 14px;
  color: var(--text-secondary);
  line-height: 1.65;
  border-left: 2px solid var(--cognify-blue);
  padding-left: 14px;
  margin: 12px 0;
}

/* ── Hide Sidebar Completely ── */
[data-testid="stSidebar"], section[data-testid="stSidebar"] {
  display: none !important;
}
[data-testid="collapsedControl"] {
  display: none !important;
}

.cog-logo {
  padding: 24px 20px 20px 20px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 8px;
}
.cog-logo-text {
  font-size: 16px;
  font-weight: 600;
  color: var(--text-primary);
  letter-spacing: -0.3px;
}
.cog-logo-sub {
  font-size: 11px;
  color: var(--text-muted);
  margin-top: 2px;
}

/* Radio buttons repurposed as top nav — underline tab style, no LED pill */
div[role="radiogroup"] {
  gap: 4px !important;
  border-bottom: 1px solid var(--border);
}
div[role="radiogroup"] label {
  display: flex !important;
  align-items: center !important;
  gap: 8px !important;
  padding: 9px 16px 11px 16px !important;
  border-radius: 0 !important;
  margin: 0 !important;
  font-size: 13.5px !important;
  font-weight: 500 !important;
  color: var(--text-muted) !important;
  cursor: pointer !important;
  border-bottom: 2px solid transparent !important;
  transition: color 0.15s ease, border-color 0.15s ease !important;
}
div[role="radiogroup"] label:hover {
  color: var(--text-primary) !important;
}
div[role="radiogroup"] label[data-checked="true"] {
  color: var(--text-primary) !important;
  border-bottom: 2px solid var(--cognify-blue) !important;
}
/* Hide the native radio dot — the underline carries the selected state */
div[role="radiogroup"] label > div:first-child {
  display: none !important;
}

/* Status pill at bottom of sidebar */
.cog-sidebar-status {
  margin: 20px 12px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 16px;
  font-size: 12px;
  color: var(--text-muted);
}

/* ── Main Content Area ── */
.main .block-container {
  padding-top: 1.5rem !important;
  padding-left: 2.5rem !important;
  padding-right: 2.5rem !important;
  max-width: 1200px !important;
}

.main .block-container > div:first-child {
  margin-top: 0rem !important;
  padding-top: 0rem !important;
}

/* Every st.dataframe gets dark themed */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  overflow: hidden !important;
}

/* Streamlit selectbox / multiselect / number & text input / date input surfaces */
[data-testid="stSelectbox"] > div > div,
[data-testid="stMultiSelect"] > div > div,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stDateInput"] input {
  background: var(--surface-1) !important;
  border-color: var(--border) !important;
  border-radius: 8px !important;
  color: var(--text-primary) !important;
}
[data-testid="stSelectbox"] > div > div:focus-within,
[data-testid="stMultiSelect"] > div > div:focus-within,
[data-testid="stTextInput"]:focus-within input,
[data-baseweb="select"]:focus-within {
  border-color: var(--cognify-blue) !important;
  box-shadow: 0 0 0 1px var(--cognify-blue-dim) !important;
}
label[data-testid="stWidgetLabel"] p {
  color: var(--text-secondary) !important;
  font-size: 13px !important;
  font-weight: 500 !important;
}

/* Sliders — thin track, restrained accent, no glow */
[data-testid="stSlider"] div[role="slider"] {
  background-color: var(--cognify-blue) !important;
  box-shadow: none !important;
  border: 2px solid var(--surface-0) !important;
}
[data-testid="stSlider"] > div > div > div > div {
  background: var(--cognify-blue) !important;
}
[data-testid="stTickBar"] { display: none !important; }

/* Toggle switch — muted accent, not bright green */
[data-testid="stCheckbox"] label[data-baseweb="checkbox"] div:first-child,
div[data-testid="stWidgetLabel"] + div [role="switch"] { transition: background 0.15s ease !important; }
div[data-baseweb="toggle"] { transition: background 0.15s ease !important; }
div[aria-checked="true"][role="switch"],
div[data-baseweb="toggle"][aria-checked="true"] {
  background: var(--cognify-blue) !important;
}

/* Tabs — clean underline style, no filled pill bar */
[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: 4px !important;
  border-bottom: 1px solid var(--border) !important;
}
[data-testid="stTabs"] button[role="tab"] {
  height: auto !important;
  padding: 8px 16px 12px 16px !important;
  font-size: 13.5px !important;
  font-weight: 500 !important;
  color: var(--text-muted) !important;
  background: transparent !important;
  border-bottom: 2px solid transparent !important;
}
[data-testid="stTabs"] button[role="tab"]:hover {
  color: var(--text-primary) !important;
  background: transparent !important;
}
[data-testid="stTabs"] button[aria-selected="true"] {
  color: var(--text-primary) !important;
  border-bottom: 2px solid var(--cognify-blue) !important;
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { display: none !important; }
[data-testid="stTabs"] [data-baseweb="tab-border"] { background: transparent !important; }

/* Expander — flat surface, quiet hover */
[data-testid="stExpander"] {
  background: var(--surface-1) !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
}
[data-testid="stExpander"] summary {
  font-size: 13.5px !important;
  font-weight: 500 !important;
  color: var(--text-secondary) !important;
}

/* Alerts (st.success / st.warning / st.info / st.error) — desaturated, flat */
[data-testid="stAlertContentSuccess"], div[data-baseweb="notification"]:has([data-testid="stAlertContentSuccess"]) {
  background: var(--green-dim) !important; color: var(--text-primary) !important;
}
[data-testid="stAlertContentInfo"] { background: var(--cognify-blue-dim) !important; color: var(--text-primary) !important; }
[data-testid="stAlertContentWarning"] { background: var(--amber-dim) !important; color: var(--text-primary) !important; }
[data-testid="stAlertContentError"] { background: var(--red-dim) !important; color: var(--text-primary) !important; }
[data-testid^="stAlertContent"] { border-radius: 10px !important; border: 1px solid var(--border) !important; }

/* Buttons — quiet bordered default; filled accent reserved for primary actions */
.stButton > button, .stDownloadButton > button {
  background: var(--surface-1) !important;
  color: var(--text-secondary) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 8px !important;
  font-weight: 500 !important;
  padding: 9px 18px !important;
  font-size: 13.5px !important;
  transition: all 0.15s !important;
  box-shadow: none !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  color: var(--text-primary) !important;
  border-color: var(--text-muted) !important;
  background: var(--surface-2) !important;
  transform: none !important;
}
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"],
[data-testid="stBaseButton-primary"] {
  background: var(--cognify-blue) !important;
  color: var(--surface-0) !important;
  border: 1px solid var(--cognify-blue) !important;
  font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {
  background: var(--cognify-blue-light) !important;
  border-color: var(--cognify-blue-light) !important;
}

/* ── Landing page ── */
.cog-land-topbar {
  font-size: 14px;
  font-weight: 600;
  letter-spacing: 2px;
  color: var(--text-secondary);
  margin: 8px 0 56px 0;
}
.cog-land-hero {
  max-width: 700px;
  margin: 0 auto;
  text-align: center;
  padding-top: 8px;
}
.cog-land-eyebrow {
  font-size: 12px;
  font-weight: 600;
  color: var(--cognify-blue-light);
  text-transform: uppercase;
  letter-spacing: 1.8px;
  margin-bottom: 18px;
}
.cog-land-headline {
  font-size: 46px;
  font-weight: 600;
  color: var(--text-primary);
  line-height: 1.15;
  letter-spacing: -1px;
  margin: 0 0 22px 0;
}
.cog-land-sub {
  font-size: 16px;
  color: var(--text-secondary);
  line-height: 1.7;
  max-width: 560px;
  margin: 0 auto;
}
.cog-land-techline {
  text-align: center;
  font-size: 11.5px;
  color: var(--text-muted);
  letter-spacing: 0.6px;
  margin: 14px 0 64px 0;
}
.cog-land-contrast {
  display: flex;
  align-items: stretch;
  gap: 40px;
  max-width: 920px;
  margin: 0 auto 64px auto;
  padding: 28px 0;
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
}
.cog-land-contrast-col { flex: 1; }
.cog-land-contrast-divider { width: 1px; background: var(--border); }
.cog-land-contrast-label {
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 1.2px;
  margin-bottom: 10px;
}
.cog-land-contrast-body {
  font-size: 14px;
  color: var(--text-secondary);
  line-height: 1.7;
}
.cog-land-stats {
  display: flex;
  justify-content: center;
  gap: 0;
  max-width: 980px;
  margin: 0 auto 76px auto;
}
.cog-land-stat {
  flex: 1;
  text-align: center;
  padding: 0 24px;
  border-left: 1px solid var(--border);
}
.cog-land-stat:first-child { border-left: none; }
.cog-land-stat-value {
  font-size: 30px;
  font-weight: 600;
  color: var(--text-primary);
  letter-spacing: -0.3px;
  font-variant-numeric: tabular-nums;
}
.cog-land-stat-label {
  font-size: 12px;
  color: var(--text-muted);
  margin-top: 8px;
  line-height: 1.4;
}
.cog-land-section-label {
  text-align: center;
  font-size: 11px;
  font-weight: 600;
  color: var(--text-muted);
  text-transform: uppercase;
  letter-spacing: 1.6px;
  margin-bottom: 24px;
}
.cog-land-card {
  background: var(--surface-1);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 22px 20px;
  min-height: 168px;
  margin-bottom: 10px;
}
.cog-land-card-icon {
  width: 34px;
  height: 34px;
  border-radius: 8px;
  background: var(--cognify-blue-dim);
  display: flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 14px;
}
.cog-land-card-title {
  font-size: 14.5px;
  font-weight: 600;
  color: var(--text-primary);
  margin-bottom: 8px;
}
.cog-land-card-desc {
  font-size: 12.5px;
  color: var(--text-secondary);
  line-height: 1.55;
}

/* ── Hide Streamlit branding ── */
#MainMenu, footer { display: none !important; visibility: hidden !important; }
header[data-testid="stHeader"] { display: none !important; }
[data-testid="stToolbar"] { display: none !important; visibility: hidden !important; }
[data-testid="manage-app-button"] { display: none !important; }
[data-testid="stAppDeployButton"] { display: none !important; }
.stDeployButton { display: none !important; }
[class^="viewerBadge"] { display: none !important; }
</style>
""", unsafe_allow_html=True)


# ─── Sidebar Navigation ───────────────────────────────────────────────────────
PAGES = {
    "Executive Overview": "p1_executive_overview",
    "Risk & Operations":  "p2_risk_operations",
    "Scenario Simulator": "p3_scenario_simulator",
    "Technical Engine":   "p4_technical_engine",
}

# ─── Landing gate ──────────────────────────────────────────────────────────────
# Show the landing page first; entering the platform reveals the nav + dashboard below.
if "entered_app" not in st.session_state:
    st.session_state["entered_app"] = False

if not st.session_state["entered_app"]:
    def _enter_platform(page_key: str | None = None):
        st.session_state["entered_app"] = True
        if page_key:
            st.session_state["selected_page"] = page_key
            st.session_state["topnav_nav"] = page_key
        st.rerun()

    from dashboard.landing import render as render_landing
    render_landing(_enter_platform)
    st.stop()

# Initialize session state for demo and navigation
if "demo_active" not in st.session_state:
    st.session_state["demo_active"] = False
if "demo_toggle_widget" not in st.session_state:
    st.session_state["demo_toggle_widget"] = False
if "demo_step" not in st.session_state:
    st.session_state["demo_step"] = 0
if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = list(PAGES.keys())[0]
if "topnav_nav" not in st.session_state:
    st.session_state["topnav_nav"] = list(PAGES.keys())[0]
if "show_nav" not in st.session_state:
    st.session_state["show_nav"] = True

# Callbacks to sync topnav
def on_topnav_change():
    page = st.session_state["topnav_nav"]
    st.session_state["selected_page"] = page
    if st.session_state["demo_active"]:
        st.session_state["demo_step"] = list(PAGES.keys()).index(page)

def on_demo_toggle():
    active = st.session_state["demo_toggle_widget"]
    st.session_state["demo_active"] = active
    if active:
        st.session_state["demo_step"] = 0
        first_page = list(PAGES.keys())[0]
        st.session_state["selected_page"] = first_page
        st.session_state["topnav_nav"] = first_page

def on_next_step():
    st.session_state["demo_step"] += 1
    next_page = list(PAGES.keys())[st.session_state["demo_step"]]
    st.session_state["selected_page"] = next_page
    st.session_state["topnav_nav"] = next_page

def on_finish_demo():
    st.session_state["demo_step"] = 0
    st.session_state["demo_active"] = False
    first_page = list(PAGES.keys())[0]
    st.session_state["selected_page"] = first_page
    st.session_state["topnav_nav"] = first_page




# ─── Top Navigation Bar ───────────────────────────────────────────────────────
# Sync topnav toggle widget state
st.session_state["demo_toggle_widget"] = st.session_state["demo_active"]

# We adjust columns to include the Demo Mode toggle on the right
col_logo, col_nav, col_demo = st.columns([1.5, 3.5, 1.2])

with col_logo:
    if st.button("COGNIFY", key="logo_toggle", use_container_width=True):
        st.session_state["show_nav"] = not st.session_state["show_nav"]
        st.rerun()

if st.session_state["show_nav"]:
    with col_nav:
        st.radio(
            "Top Navigation",
            list(PAGES.keys()),
            key="topnav_nav",
            on_change=on_topnav_change,
            horizontal=True,
            label_visibility="collapsed"
        )

with col_demo:
    # Render the Demo Mode toggle switch on the right side of the navbar
    st.toggle(
        "Guided demo",
        key="demo_toggle_widget",
        on_change=on_demo_toggle
    )

st.markdown("---")


# ─── Dynamic page loading ─────────────────────────────────────────────────────
# If demo is active, show the Guided Demo banner at the top of the main area
if st.session_state["demo_active"]:
    steps = list(PAGES.keys())
    current_step = st.session_state["demo_step"]
    
    demo_tips = [
        "<b>Executive View:</b> Understand our business impact. We show a 15.6% cost reduction and an 8.9% increase in service levels.",
        "<b>Risk &amp; Operations:</b> See the core Decision tool. We isolate High-Risk SKUs and offer one-click automated ordering workflows.",
        "<b>Scenario Simulator:</b> Drag sliders (Holding cost, Volatility) to see how safety stock requirements dynamically adapt to costs.",
        "<b>Technical Engine:</b> For technical judges. Inspect our Tweedie XGBoost residuals, conformal coverage, and feature gains."
    ]
    
    col_banner, col_btn = st.columns([4, 1])
    with col_banner:
        st.markdown(
            f"""<div style="background:var(--surface-1);border:1px solid var(--border);
            border-left:2px solid var(--cognify-blue);border-radius:8px;padding:12px 16px;
            color:var(--text-secondary);font-size:0.9rem;line-height:1.5">
            <span style="color:var(--cognify-blue-light);font-weight:600">Guided demo — step {current_step+1} of 4.</span> {demo_tips[current_step]}
            </div>""",
            unsafe_allow_html=True,
        )
    with col_btn:
        if current_step < len(steps) - 1:
            st.button("Next step", use_container_width=True, on_click=on_next_step, icon=":material/arrow_forward:")
        else:
            st.button("Restart demo", use_container_width=True, on_click=on_finish_demo, icon=":material/restart_alt:")

selected = st.session_state["selected_page"]
module_name = PAGES[selected]
import importlib
page_module = importlib.import_module(f"dashboard.pages.{module_name}")
page_module.render()
