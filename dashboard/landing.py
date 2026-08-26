"""
dashboard/landing.py
Landing page — introduces CognifyAI before the operator enters the platform.
"""
from __future__ import annotations
import streamlit as st
from dashboard.components.ui import icon
from dashboard.data_loader import load_financial_summary, load_classification_report

PILLARS = [
    {
        "page_key": "Executive Overview",
        "icon": "grid",
        "desc": "Portfolio-wide risk exposure and the financial case for a risk-aware inventory policy, in one view.",
    },
    {
        "page_key": "Risk & Operations",
        "icon": "shield",
        "desc": "Triage high-risk SKUs, inspect individual products, and push purchase-order recommendations to ERP.",
    },
    {
        "page_key": "Scenario Simulator",
        "icon": "sliders",
        "desc": "Stress-test holding costs, lead times, and demand volatility before committing to a policy change.",
    },
    {
        "page_key": "Technical Engine",
        "icon": "cpu",
        "desc": "Full statistical validation — residuals, conformal coverage, calibration curves, feature importance.",
    },
]


def render(on_enter):
    """Renders the landing page. `on_enter(page_key=None)` transitions into the platform."""
    fin = load_financial_summary()
    clf = load_classification_report()
    total_scored = sum(clf["risk_level_counts"].values())
    net_savings = fin["Impact"]["Net_Savings"]
    cost_reduction = fin["Impact"]["Cost_Reduction_Pct"] * 100
    svc_delta = (fin["Proposed"]["Service_Level"] - fin["Baseline"]["Service_Level"]) * 100

    st.markdown('<div class="cog-land-topbar">COGNIFY</div>', unsafe_allow_html=True)

    # ─── Hero ──────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="cog-land-hero">
      <div class="cog-land-eyebrow">Supply Chain Decision Intelligence</div>
      <h1 class="cog-land-headline">Forecasts that know<br>when they don't know.</h1>
      <p class="cog-land-sub">
        Most demand forecasting tools output a single number and hope it's right. Cognify pairs a
        Tweedie XGBoost forecaster with <strong style="color:var(--text-primary)">conformal prediction</strong> —
        a mathematical guarantee on uncertainty — so every purchase-order recommendation carries a
        calibrated, trustworthy confidence interval instead of a guess.
      </p>
    </div>
    """, unsafe_allow_html=True)

    _, col_cta, _ = st.columns([1, 1, 1])
    with col_cta:
        if st.button("Enter the platform", use_container_width=True, type="primary", icon=":material/arrow_forward:", key="land_cta_hero"):
            on_enter()

    st.markdown(
        '<div class="cog-land-techline">Tweedie XGBoost &middot; Split Conformal Prediction &middot; Quantile Regression</div>',
        unsafe_allow_html=True,
    )

    # ─── Problem / approach contrast ──────────────────────────────────────
    st.markdown(f"""
    <div class="cog-land-contrast">
      <div class="cog-land-contrast-col">
        <div class="cog-land-contrast-label" style="color:var(--red-alert)">The problem</div>
        <div class="cog-land-contrast-body">
          Stockouts cost sales and reputation. Overstock ties up capital and margin. Both are driven
          by the same root cause: point forecasts with no honest sense of their own uncertainty —
          most tools claim 90% confidence but are only right roughly 68% of the time.
        </div>
      </div>
      <div class="cog-land-contrast-divider"></div>
      <div class="cog-land-contrast-col">
        <div class="cog-land-contrast-label" style="color:var(--green-safe)">The approach</div>
        <div class="cog-land-contrast-body">
          Cognify classifies every SKU by risk, sizes safety stock to a statistically valid interval,
          and translates the math into a plain-English recommendation — so planners can act on it with
          confidence, not caveats.
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ─── Proof strip ───────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="cog-land-stats">
      <div class="cog-land-stat">
        <div class="cog-land-stat-value">{total_scored:,}</div>
        <div class="cog-land-stat-label">SKU-store forecasts under active risk scoring</div>
      </div>
      <div class="cog-land-stat">
        <div class="cog-land-stat-value" style="color:var(--green-safe)">${net_savings:,.0f}</div>
        <div class="cog-land-stat-label">Projected net savings vs baseline</div>
      </div>
      <div class="cog-land-stat">
        <div class="cog-land-stat-value" style="color:var(--cognify-blue-light)">{cost_reduction:.1f}%</div>
        <div class="cog-land-stat-label">Total inventory cost reduction</div>
      </div>
      <div class="cog-land-stat">
        <div class="cog-land-stat-value" style="color:var(--amber-warn)">+{svc_delta:.1f}pt</div>
        <div class="cog-land-stat-label">Service level improvement</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ─── Platform pillars ──────────────────────────────────────────────────
    st.markdown('<div class="cog-land-section-label">Inside the platform</div>', unsafe_allow_html=True)

    cols = st.columns(4)
    for col, pillar in zip(cols, PILLARS):
        with col:
            st.markdown(f"""
            <div class="cog-land-card">
              <div class="cog-land-card-icon">{icon(pillar["icon"], color="var(--cognify-blue-light)", size=20)}</div>
              <div class="cog-land-card-title">{pillar["page_key"]}</div>
              <div class="cog-land-card-desc">{pillar["desc"]}</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Open", key=f"land_pillar_{pillar['page_key']}", use_container_width=True, icon=":material/arrow_forward:"):
                on_enter(pillar["page_key"])
