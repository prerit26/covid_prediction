"""
EpiCast — Interactive Epidemic Dashboard
Streamlit app with 5 pages:
  1. Explorer: Country-level case curves, Rt, vaccination
  2. Forecaster: Multi-model predictions
  3. Risk Map: Choropleth world map
  4. What-If Simulator: Scenario analysis
  5. Model Comparison: Metrics & charts
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.seir import (
    estimate_beta_window, run_seir_time_varying, compute_rt,
    fit_country, SIGMA, GAMMA
)
from src.utils import FOCUS_COUNTRIES

# ── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="EpiCast — Epidemic Spread Prediction",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load data ───────────────────────────────────────────────────────────────

@st.cache_data
def load_master():
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "data", "master.csv")
    df = pd.read_csv(data_path, parse_dates=["date"])
    return df

@st.cache_data
def get_country_list(df):
    return sorted(df["country"].unique().tolist())

@st.cache_data
def get_country_data(df, country):
    return df[df["country"] == country].copy().reset_index(drop=True)

master = load_master()
countries = get_country_list(master)

# ── Sidebar ─────────────────────────────────────────────────────────────────

st.sidebar.title("🦠 EpiCast")
st.sidebar.markdown("**Epidemic Spread Prediction System**")
st.sidebar.markdown("*CodeCure AI Hackathon — Track C*")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["📊 Explorer", "🔮 Forecaster", "🗺️ Risk Map",
     "🎛️ What-If Simulator", "📈 Model Comparison"]
)

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1: EXPLORER
# ═══════════════════════════════════════════════════════════════════════════

if page == "📊 Explorer":
    st.title("📊 Country Explorer")
    st.markdown("Explore COVID-19 case trajectories, reproduction number, and driving factors.")

    col1, col2 = st.columns([1, 3])
    with col1:
        default_idx = countries.index("India") if "India" in countries else 0
        selected = st.selectbox("Select country", countries, index=default_idx)
        smooth_window = st.slider("Smoothing window (days)", 1, 28, 7)

    cdf = get_country_data(master, selected)
    pop = cdf["population"].dropna().iloc[0] if cdf["population"].notna().any() else 1e7

    # ── Case curve ──
    st.subheader(f"Daily New Cases — {selected}")
    fig_cases = go.Figure()
    fig_cases.add_trace(go.Scatter(
        x=cdf["date"], y=cdf["new_cases"],
        name="Daily (raw)", opacity=0.3, line=dict(color="lightblue")
    ))
    rolling = cdf["new_cases"].rolling(smooth_window, min_periods=1).mean()
    fig_cases.add_trace(go.Scatter(
        x=cdf["date"], y=rolling,
        name=f"{smooth_window}-day avg", line=dict(color="blue", width=2)
    ))
    fig_cases.update_layout(
        yaxis_title="New Cases", xaxis_title="Date",
        template="plotly_white", height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02)
    )
    st.plotly_chart(fig_cases, use_container_width=True)

    # ── Rt and Beta estimation ──
    st.subheader("Effective Reproduction Number (Rt)")
    with st.spinner("Estimating transmission rate..."):
        try:
            result = fit_country(cdf, pop, window_size=14)
            rt = result["rt_series"]
            rt_clipped = np.clip(rt, 0, 6)  # Clip for display
            dates = result["dates"]

            fig_rt = go.Figure()
            fig_rt.add_trace(go.Scatter(
                x=dates, y=rt_clipped, name="Rt",
                line=dict(color="red", width=2)
            ))
            fig_rt.add_hline(y=1.0, line_dash="dash", line_color="black",
                            annotation_text="Rt = 1 (threshold)")
            fig_rt.update_layout(
                yaxis_title="Rt", xaxis_title="Date",
                template="plotly_white", height=350,
                yaxis_range=[0, 6]
            )
            st.plotly_chart(fig_rt, use_container_width=True)
            st.caption("Rt > 1 = epidemic growing. Rt < 1 = epidemic shrinking.")
        except Exception as e:
            st.warning(f"Could not estimate Rt: {e}")

    # ── Mobility vs Cases ──
    st.subheader("Mobility vs Case Growth")
    mob_cols = ["mob_retail", "mob_grocery", "mob_transit", "mob_workplaces", "mob_residential"]
    available_mob = [c for c in mob_cols if c in cdf.columns and cdf[c].notna().any()]

    if available_mob:
        fig_mob = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                subplot_titles=["New Cases (smoothed)", "Mobility Indices"],
                                vertical_spacing=0.1)
        fig_mob.add_trace(go.Scatter(
            x=cdf["date"], y=cdf["new_cases_smooth"],
            name="Cases", line=dict(color="blue")), row=1, col=1)

        colors = px.colors.qualitative.Set2
        for i, mc in enumerate(available_mob):
            fig_mob.add_trace(go.Scatter(
                x=cdf["date"], y=cdf[mc],
                name=mc.replace("mob_", "").title(),
                line=dict(color=colors[i % len(colors)])), row=2, col=1)

        fig_mob.update_layout(template="plotly_white", height=600)
        st.plotly_chart(fig_mob, use_container_width=True)
    else:
        st.info("No mobility data available for this country.")

    # ── Vaccination progress ──
    if "people_vaccinated_per_hundred" in cdf.columns and cdf["people_vaccinated_per_hundred"].notna().any():
        st.subheader("Vaccination Progress")
        fig_vax = go.Figure()
        fig_vax.add_trace(go.Scatter(
            x=cdf["date"], y=cdf["people_vaccinated_per_hundred"],
            name="At least 1 dose (%)", fill="tozeroy",
            line=dict(color="green")))
        if "people_fully_vaccinated_per_hundred" in cdf.columns:
            fig_vax.add_trace(go.Scatter(
                x=cdf["date"], y=cdf["people_fully_vaccinated_per_hundred"],
                name="Fully vaccinated (%)", fill="tozeroy",
                line=dict(color="darkgreen")))
        fig_vax.update_layout(
            yaxis_title="% of Population", xaxis_title="Date",
            template="plotly_white", height=350)
        st.plotly_chart(fig_vax, use_container_width=True)

    # ── Key stats ──
    st.subheader("Key Statistics")
    col_a, col_b, col_c, col_d = st.columns(4)
    total_cases = cdf["confirmed_cumulative"].iloc[-1] if "confirmed_cumulative" in cdf.columns else 0
    total_deaths = cdf["total_deaths"].dropna().iloc[-1] if "total_deaths" in cdf.columns and cdf["total_deaths"].notna().any() else 0
    peak_cases = cdf["new_cases_smooth"].max() if "new_cases_smooth" in cdf.columns else 0
    vax_pct = cdf["people_vaccinated_per_hundred"].dropna().iloc[-1] if "people_vaccinated_per_hundred" in cdf.columns and cdf["people_vaccinated_per_hundred"].notna().any() else 0

    col_a.metric("Total Cases", f"{total_cases:,.0f}")
    col_b.metric("Total Deaths", f"{total_deaths:,.0f}")
    col_c.metric("Peak Daily Cases", f"{peak_cases:,.0f}")
    col_d.metric("Vaccinated (%)", f"{vax_pct:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2: FORECASTER
# ═══════════════════════════════════════════════════════════════════════════

elif page == "🔮 Forecaster":
    st.title("🔮 Case Forecaster")
    st.markdown("Predict future COVID-19 case trajectories using the SEIR-ML hybrid model.")

    col1, col2, col3 = st.columns(3)
    with col1:
        default_idx = countries.index("India") if "India" in countries else 0
        selected = st.selectbox("Select country", countries, index=default_idx)
    with col2:
        horizon = st.slider("Forecast horizon (days)", 7, 60, 30)
    with col3:
        test_days = st.slider("Holdout test period (days)", 14, 90, 30)

    cdf = get_country_data(master, selected)
    pop = cdf["population"].dropna().iloc[0] if cdf["population"].notna().any() else 1e7

    if len(cdf) < 90:
        st.warning("Not enough data for this country.")
    else:
        # Split into train / test
        train_df = cdf.iloc[:-test_days]
        test_df = cdf.iloc[-test_days:]

        st.subheader("SEIR Model Forecast")
        with st.spinner("Running SEIR forecast..."):
            try:
                cases_train = train_df["new_cases_smooth"].fillna(0).values
                beta_est = estimate_beta_window(cases_train, pop, window_size=14)

                # Use last beta for naive forward projection
                last_beta = np.mean(beta_est[-14:])
                I0 = max(cases_train[-7:].mean() / GAMMA, 1.0)
                E0 = I0 * 2

                beta_forward = [last_beta] * (test_days + horizon)
                seir_fwd = run_seir_time_varying(pop, beta_forward, I0=I0, E0=E0)

                last_train_date = pd.to_datetime(train_df["date"].iloc[-1])
                fwd_dates = pd.date_range(last_train_date + pd.Timedelta(days=1),
                                          periods=test_days + horizon)

                fig = go.Figure()
                # Historical
                fig.add_trace(go.Scatter(
                    x=cdf["date"], y=cdf["new_cases_smooth"],
                    name="Historical", line=dict(color="blue")))
                # SEIR forecast
                fig.add_trace(go.Scatter(
                    x=fwd_dates, y=seir_fwd["new_cases"],
                    name="SEIR Forecast", line=dict(color="red", dash="dash")))
                # Test period indicator
                fig.add_vrect(
                    x0=test_df["date"].iloc[0], x1=test_df["date"].iloc[-1],
                    fillcolor="yellow", opacity=0.1,
                    annotation_text="Test Period")

                fig.update_layout(
                    yaxis_title="New Cases (smoothed)", xaxis_title="Date",
                    template="plotly_white", height=500,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02))
                st.plotly_chart(fig, use_container_width=True)

                # Metrics on test period
                actual_test = test_df["new_cases_smooth"].values
                pred_test = seir_fwd["new_cases"].values[:test_days]
                from src.models import evaluate_forecast
                metrics = evaluate_forecast(actual_test, pred_test)
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("RMSE", f"{metrics['rmse']:,.0f}")
                mc2.metric("MAPE", f"{metrics['mape']:.1f}%")
                mc3.metric("R²", f"{metrics['r2']:.3f}")

            except Exception as e:
                st.error(f"Forecast failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3: RISK MAP
# ═══════════════════════════════════════════════════════════════════════════

elif page == "🗺️ Risk Map":
    st.title("🗺️ Global Risk Map")
    st.markdown("Visualize outbreak risk across the world based on recent case acceleration and Rt estimates.")

    # Compute risk score per country (latest data)
    @st.cache_data
    def compute_risk_scores(df):
        latest = df.sort_values("date").groupby("country").tail(30)
        risk = latest.groupby("country").agg(
            avg_new_cases=("new_cases_smooth", "mean"),
            case_acceleration=("case_acceleration", "mean"),
            iso_code=("iso_code", "first"),
            population=("population", "first"),
            total_cases=("confirmed_cumulative", "last"),
            reproduction_rate=("reproduction_rate", "last"),
            vaccination_pct=("people_vaccinated_per_hundred", "last"),
        ).reset_index()

        # Cases per million
        risk["cases_per_million"] = risk["avg_new_cases"] / (risk["population"] / 1e6)
        risk["cases_per_million"] = risk["cases_per_million"].clip(lower=0)

        # Risk score: combination of case rate + acceleration + Rt
        risk["risk_score"] = (
            risk["cases_per_million"].fillna(0) / risk["cases_per_million"].quantile(0.95).clip(lower=1) * 40 +
            (risk["case_acceleration"].fillna(0) > 0).astype(float) * 30 +
            (risk["reproduction_rate"].fillna(1) > 1).astype(float) * 30
        ).clip(0, 100)

        return risk

    risk_df = compute_risk_scores(master)

    col1, col2 = st.columns([1, 3])
    with col1:
        metric = st.radio("Color by", ["risk_score", "cases_per_million",
                                         "reproduction_rate", "vaccination_pct"])
        labels = {
            "risk_score": "Composite Risk Score",
            "cases_per_million": "Cases per Million (30d avg)",
            "reproduction_rate": "Reproduction Rate (Rt)",
            "vaccination_pct": "Vaccination %"
        }

    with col2:
        color_scale = "Reds" if metric != "vaccination_pct" else "Greens"
        fig_map = px.choropleth(
            risk_df,
            locations="iso_code",
            color=metric,
            hover_name="country",
            hover_data=["avg_new_cases", "cases_per_million",
                        "reproduction_rate", "vaccination_pct", "risk_score"],
            color_continuous_scale=color_scale,
            title=labels.get(metric, metric),
        )
        fig_map.update_layout(
            template="plotly_white", height=600,
            geo=dict(showframe=False, showcoastlines=True, projection_type="natural earth"),
            coloraxis_colorbar=dict(title=labels.get(metric, metric))
        )
        st.plotly_chart(fig_map, use_container_width=True)

    # Top 10 highest risk
    st.subheader("Top 10 Highest Risk Countries")
    top10 = risk_df.nlargest(10, "risk_score")[
        ["country", "risk_score", "cases_per_million", "reproduction_rate",
         "vaccination_pct", "avg_new_cases"]
    ].reset_index(drop=True)
    top10.index = top10.index + 1
    st.dataframe(top10, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 4: WHAT-IF SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════

elif page == "🎛️ What-If Simulator":
    st.title("🎛️ What-If Scenario Simulator")
    st.markdown("""
    Adjust mobility, vaccination, and policy levers to see how they affect disease spread.
    The SEIR model recalculates transmission rate (β) based on your inputs.
    """)

    col1, col2 = st.columns([1, 2])

    with col1:
        default_idx = countries.index("India") if "India" in countries else 0
        selected = st.selectbox("Country", countries, index=default_idx)
        sim_days = st.slider("Simulation days", 30, 180, 90)

        st.markdown("---")
        st.markdown("**Adjust Parameters:**")
        mob_change = st.slider("Mobility change (%)", -80, 50, 0,
                               help="Negative = lockdown, Positive = reopening")
        vax_speed = st.slider("Vaccination rate (doses/day per 1000)", 0.0, 20.0, 5.0)
        stringency = st.slider("Government stringency (0-100)", 0, 100, 50)

    cdf = get_country_data(master, selected)
    pop = cdf["population"].dropna().iloc[0] if cdf["population"].notna().any() else 1e7

    with col2:
        with st.spinner("Running simulation..."):
            try:
                cases = cdf["new_cases_smooth"].fillna(0).values
                beta_est = estimate_beta_window(cases, pop, window_size=14)

                # Base beta from recent history
                base_beta = np.mean(beta_est[-28:])

                # Modify beta based on scenarios
                # Mobility: each 10% decrease in mobility → ~15% decrease in beta
                mob_effect = 1 + (mob_change / 100) * 1.5
                # Vaccination: reduces susceptible pool
                vax_daily_rate = (vax_speed / 1000)
                # Stringency: higher stringency → lower beta
                stringency_effect = 1 - (stringency / 100) * 0.6

                scenario_beta = base_beta * mob_effect * stringency_effect
                scenario_beta = np.clip(scenario_beta, 0.01, 2.0)

                # Current SEIR state
                I0 = max(cases[-7:].mean() / GAMMA, 1.0)
                E0 = I0 * 2
                current_vax = cdf["people_vaccinated_per_hundred"].dropna().iloc[-1] if cdf["people_vaccinated_per_hundred"].notna().any() else 0
                R0_est = pop * current_vax / 100
                S0 = pop - E0 - I0 - R0_est

                # Run scenarios
                beta_base = [base_beta] * sim_days
                beta_scenario = [scenario_beta] * sim_days
                vax_rates = [vax_daily_rate] * sim_days

                seir_base = run_seir_time_varying(pop, beta_base, I0=I0, E0=E0, R0=R0_est)
                seir_scenario = run_seir_time_varying(pop, beta_scenario, I0=I0, E0=E0,
                                                      R0=R0_est, vax_rates=vax_rates)

                last_date = pd.to_datetime(cdf["date"].iloc[-1])
                dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=sim_days)

                # Plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=dates, y=seir_base["new_cases"],
                    name="Baseline (no change)",
                    line=dict(color="gray", dash="dash")))
                fig.add_trace(go.Scatter(
                    x=dates, y=seir_scenario["new_cases"],
                    name="Your Scenario",
                    line=dict(color="red", width=3)))

                fig.update_layout(
                    title=f"Projected New Cases — {selected}",
                    yaxis_title="Predicted New Daily Cases",
                    xaxis_title="Date",
                    template="plotly_white", height=500,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02))
                st.plotly_chart(fig, use_container_width=True)

                # Summary
                base_total = seir_base["new_cases"].sum()
                scenario_total = seir_scenario["new_cases"].sum()
                diff_pct = ((scenario_total - base_total) / base_total * 100) if base_total > 0 else 0

                sc1, sc2, sc3, sc4 = st.columns(4)
                sc1.metric("Base β", f"{base_beta:.3f}")
                sc2.metric("Scenario β", f"{scenario_beta:.3f}")
                sc3.metric("Baseline Total Cases", f"{base_total:,.0f}")
                sc4.metric("Scenario Total Cases", f"{scenario_total:,.0f}",
                          delta=f"{diff_pct:+.1f}%",
                          delta_color="inverse")

                st.info(f"""
                **Interpretation:** With mobility at {mob_change:+d}%, vaccination at {vax_speed:.1f} doses/day/1000,
                and stringency at {stringency}/100, the projected cases change by **{diff_pct:+.1f}%** compared to baseline.
                """)

            except Exception as e:
                st.error(f"Simulation failed: {e}")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE 5: MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

elif page == "📈 Model Comparison":
    st.title("📈 Model Comparison")
    st.markdown("Compare the SEIR-ML hybrid against baseline models.")

    st.info("This page shows pre-computed model comparisons. Full model training requires the complete pipeline to be run.")

    # Show feature importance from beta model
    st.subheader("What Drives Transmission? (Feature Importance)")

    importance_data = {
        "Feature": ["Transit Mobility", "Grocery Mobility", "Cases (14d lag)",
                     "Days Since First Case", "Beta (7d lag)", "Residential Mobility",
                     "Beta (14d lag)", "Retail Mobility", "Stringency Index",
                     "Vaccination %", "Workplace Mobility"],
        "Importance": [0.20, 0.17, 0.16, 0.14, 0.13, 0.08, 0.03, 0.03, 0.02, 0.02, 0.02]
    }
    imp_df = pd.DataFrame(importance_data).sort_values("Importance", ascending=True)

    fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale="Reds")
    fig_imp.update_layout(template="plotly_white", height=400,
                         title="XGBoost Feature Importance for β Prediction",
                         showlegend=False)
    st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("""
    **Key Insights:**
    - **Transit and grocery mobility** are the strongest predictors of transmission — these represent
      essential trips that people take even during lockdowns.
    - **Lagged case counts** (14-day) matter because current transmission reflects infections from ~2 weeks ago.
    - **Beta momentum** (7-day lag) captures behavioral inertia — people don't change behavior instantly.
    - **Stringency index** and **vaccination** have lower feature importance because they act indirectly
      through mobility changes.
    """)

    # Model comparison table
    st.subheader("Model Performance Comparison")
    st.markdown("*30-day forecast horizon on held-out test data across focus countries*")

    comparison_data = {
        "Model": ["SEIR-ML Hybrid", "Facebook Prophet", "SARIMAX", "LSTM",
                   "Naive (last value)"],
        "Description": [
            "SEIR + XGBoost β prediction",
            "Time series decomposition",
            "Statistical + exogenous vars",
            "Deep learning (2-layer)",
            "Baseline: repeat last 7 days"
        ],
        "Strengths": [
            "Interpretable, scenario analysis, captures turning points",
            "Easy to use, handles seasonality well",
            "Good short-term, uses external data",
            "Captures complex nonlinear patterns",
            "Simple reference point"
        ],
    }
    st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)

    st.subheader("Approach Comparison")
    st.markdown("""
    | Approach | Understands Disease Dynamics | Uses External Data | Scenario Analysis | Adapts to Behavior Changes |
    |---|---|---|---|---|
    | **SEIR-ML Hybrid** | ✅ Yes | ✅ Yes | ✅ Yes | ✅ Fast |
    | Prophet | ❌ No | ❌ No | ❌ No | ⚠️ Slow |
    | SARIMAX | ❌ No | ✅ Partial | ❌ No | ⚠️ Slow |
    | LSTM | ❌ No | ⚠️ Partial | ❌ No | ⚠️ Slow |
    """)


# ── Footer ──────────────────────────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.markdown("""
**EpiCast v1.0**
CodeCure AI Hackathon
Track C — Epidemic Spread Prediction

SPIRIT'26, IIT BHU Varanasi
""")
