# 🦠 EpiCast — Epidemic Spread Prediction System

**CodeCure AI Hackathon | Track C | SPIRIT'26, IIT BHU Varanasi**

## Problem

Predicting infectious disease spread is critical for public health preparedness. Most ML approaches treat epidemic forecasting as pure curve-fitting — they look at past numbers and draw a line forward, with no understanding of *why* cases rise or fall.

## Our Approach: SEIR-ML Hybrid

Inspired by [Youyang Gu's covid19-projections.com](https://covid19-projections.com/) model, EpiCast combines a **mechanistic disease model (SEIR)** with **machine learning (XGBoost)** to predict COVID-19 spread.

The key insight: **don't use ML to predict cases directly. Use ML to predict the transmission rate (β) of a disease model.**

### How It Works

1. **SEIR Engine** — Simulates disease dynamics (Susceptible → Exposed → Infectious → Recovered)
2. **Beta Estimation** — From historical data, estimate what β must have been to produce observed cases
3. **ML Model** — XGBoost learns: β = f(mobility, vaccination, stringency, past β)
4. **Forecast** — Predict future β → feed into SEIR → get case projections
5. **What-If** — Change assumptions (mobility +20%) → different β → different forecast

### Why This Is Better Than Pure ML

| Approach | Disease Understanding | External Data | Scenarios | Turning Points |
|----------|----------------------|---------------|-----------|----------------|
| **SEIR-ML Hybrid** | ✅ | ✅ | ✅ | ✅ |
| Prophet/ARIMA | ❌ | ❌ | ❌ | ❌ |
| LSTM | ❌ | Partial | ❌ | ❌ |

## Key Findings

- **Transit and grocery mobility** are the strongest predictors of transmission rate
- **Lagged case counts (14d)** matter because current transmission reflects infections from ~2 weeks ago
- **Vaccination** acts indirectly — reduces susceptible pool, which the SEIR model captures mechanistically
- The what-if simulator shows that a 30% mobility reduction can reduce projected cases by 40-60%

## Datasets

| Dataset | Source | Role |
|---------|--------|------|
| Johns Hopkins COVID-19 | [GitHub](https://github.com/CSSEGISandData/COVID-19) | Primary: daily cases by country |
| Our World in Data | [GitHub](https://github.com/owid/covid-19-data) | Secondary: vaccination, stringency, demographics |
| Google Mobility Reports | [Google](https://www.google.com/covid19/mobility/) | Optional: human movement patterns |

## Project Structure

```
epicast/
├── README.md
├── requirements.txt
├── data/
│   ├── jhu_aggregated.csv         # JHU daily cases (wide → aggregated by country)
│   ├── owid_filtered.csv          # OWID covariates
│   ├── Global_Mobility_Report.csv # Google mobility
│   └── master.csv                 # Merged master dataset (generated)
├── src/
│   ├── __init__.py
│   ├── seir.py                    # SEIR engine + beta estimation
│   ├── features.py                # Data cleaning, merging, feature engineering
│   ├── models.py                  # XGBoost, Prophet, SARIMAX, LSTM, evaluation
│   └── utils.py                   # Utilities and constants
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_seir_model.ipynb
│   ├── 04_ml_models.ipynb
│   └── 05_evaluation.ipynb
└── dashboard/
    └── app.py                     # Streamlit dashboard (5 pages)
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Build the master dataset
```bash
python -m src.features
```

### 3. Launch the dashboard
```bash
streamlit run dashboard/app.py
```

### 4. Run notebooks
```bash
jupyter notebook notebooks/
```

## Dashboard Pages

1. **📊 Explorer** — Country-level case curves, Rt estimation, mobility vs cases, vaccination progress
2. **🔮 Forecaster** — Multi-model predictions with holdout validation
3. **🗺️ Risk Map** — Global choropleth colored by risk score, cases per million, or vaccination %
4. **🎛️ What-If Simulator** — Adjust mobility, vaccination, stringency sliders → see real-time forecast changes
5. **📈 Model Comparison** — Feature importance analysis and model comparison table

## Tech Stack

- **Python** (Pandas, NumPy, SciPy)
- **SEIR Simulation** (scipy.integrate, scipy.optimize)
- **ML** (XGBoost, LightGBM, scikit-learn)
- **Deep Learning** (TensorFlow/Keras for LSTM)
- **Statistical Models** (statsmodels, pmdarima, Prophet)
- **Visualization** (Plotly, Matplotlib, Seaborn)
- **Dashboard** (Streamlit)

## Team

CodeCure AI Hackathon — Track C Entry
SPIRIT'26, IIT BHU Varanasi
