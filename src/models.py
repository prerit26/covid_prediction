"""
EpiCast — ML Models

Implements:
  1. XGBoost/LightGBM model to predict beta from covariates
  2. Prophet baseline
  3. SARIMAX baseline
  4. LSTM baseline
  5. SEIR-ML hybrid forecaster
  6. Model evaluation utilities
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")

from src.seir import (
    estimate_beta_window, run_seir_time_varying, compute_rt,
    SIGMA, GAMMA
)


# ── Feature columns for beta prediction ────────────────────────────────────

# Window-level features (aggregated per 14-day window, no leaky day-level lags)
BETA_FEATURES = [
    "mob_retail", "mob_grocery", "mob_transit", "mob_workplaces",
    "mob_residential", "mob_composite",
    "stringency_index",
    "people_vaccinated_per_hundred", "people_fully_vaccinated_per_hundred",
    "positive_rate",
    "prev_beta",               # beta from PREVIOUS window (no leakage)
    "prev_beta_2",             # beta from 2 windows ago
    "cases_per_million",       # normalized case rate
    "case_growth_rate",        # % change in cases vs previous window
    "days_since_first_case",
    "mob_change",              # change in mobility vs previous window
    "stringency_change",       # change in stringency vs previous window
    "susceptible_fraction",    # estimated S/N (how much fuel left)
    "population_density",
    "median_age",
    "hospital_beds_per_thousand",
]


# ── 1. Prepare beta training data (WINDOW-LEVEL) ──────────────────────────

def prepare_beta_dataset(master_df, countries=None, window_size=14):
    """
    For each country: estimate beta from cases, then aggregate into
    WINDOW-level rows (one row per 14-day window) with averaged features.

    This avoids data leakage from day-level beta lags (which were ~1.0 corr).

    Returns
    -------
    DataFrame with one row per (country, window), features and target 'beta'
    """
    if countries is None:
        countries = master_df.groupby("country").apply(
            lambda g: g["mob_composite"].notna().sum()
        )
        countries = countries[countries > 100].index.tolist()

    all_windows = []

    for country in countries:
        cdf = master_df[master_df["country"] == country].copy().reset_index(drop=True)
        if len(cdf) < 60:
            continue

        pop = cdf["population"].dropna().iloc[0] if cdf["population"].notna().any() else 1e7
        cases = cdf["new_cases_smooth"].fillna(0).values

        if cases.max() < 10:
            continue

        try:
            beta_daily = estimate_beta_window(cases, pop, window_size=window_size)
        except Exception:
            continue

        cdf["beta"] = beta_daily

        # ── Aggregate to window level ──
        n_windows = len(cdf) // window_size
        for w in range(n_windows):
            start = w * window_size
            end = start + window_size
            window_df = cdf.iloc[start:end]

            row = {"country": country, "window": w}

            # Target: beta for this window (constant within window)
            row["beta"] = window_df["beta"].iloc[0]

            # Average features over the window
            for col in ["mob_retail", "mob_grocery", "mob_transit", "mob_workplaces",
                        "mob_residential", "mob_composite", "stringency_index",
                        "people_vaccinated_per_hundred", "people_fully_vaccinated_per_hundred",
                        "positive_rate", "population_density", "median_age",
                        "hospital_beds_per_thousand"]:
                if col in window_df.columns:
                    row[col] = window_df[col].mean()

            # Days since first case (midpoint of window)
            if "days_since_first_case" in window_df.columns:
                row["days_since_first_case"] = window_df["days_since_first_case"].mean()

            # Cases per million
            avg_cases = window_df["new_cases_smooth"].mean()
            row["cases_per_million"] = avg_cases / (pop / 1e6)

            # Previous window's beta (PROPER lag — no leakage)
            if w >= 1:
                prev_start = (w - 1) * window_size
                row["prev_beta"] = cdf.iloc[prev_start]["beta"]
            else:
                row["prev_beta"] = np.nan

            if w >= 2:
                prev2_start = (w - 2) * window_size
                row["prev_beta_2"] = cdf.iloc[prev2_start]["beta"]
            else:
                row["prev_beta_2"] = np.nan

            # Case growth rate (vs previous window)
            if w >= 1:
                prev_window = cdf.iloc[(w-1)*window_size : w*window_size]
                prev_cases = prev_window["new_cases_smooth"].mean()
                if prev_cases > 1:
                    row["case_growth_rate"] = (avg_cases - prev_cases) / prev_cases
                else:
                    row["case_growth_rate"] = 0
            else:
                row["case_growth_rate"] = np.nan

            # Mobility change (vs previous window)
            if w >= 1 and "mob_composite" in window_df.columns:
                prev_mob = cdf.iloc[(w-1)*window_size : w*window_size]["mob_composite"].mean()
                curr_mob = window_df["mob_composite"].mean()
                row["mob_change"] = curr_mob - prev_mob if not (np.isnan(curr_mob) or np.isnan(prev_mob)) else np.nan
            else:
                row["mob_change"] = np.nan

            # Stringency change
            if w >= 1 and "stringency_index" in window_df.columns:
                prev_str = cdf.iloc[(w-1)*window_size : w*window_size]["stringency_index"].mean()
                curr_str = window_df["stringency_index"].mean()
                row["stringency_change"] = curr_str - prev_str
            else:
                row["stringency_change"] = np.nan

            # Susceptible fraction estimate
            cumulative = window_df["confirmed_cumulative"].iloc[-1] if "confirmed_cumulative" in window_df.columns else 0
            vax_pct = row.get("people_vaccinated_per_hundred", 0) or 0
            recovered_est = cumulative * 3  # rough undercount factor
            vaccinated_est = pop * vax_pct / 100
            immune_est = min(recovered_est + vaccinated_est, pop * 0.95)
            row["susceptible_fraction"] = (pop - immune_est) / pop

            all_windows.append(row)

    if not all_windows:
        return pd.DataFrame()

    result = pd.DataFrame(all_windows)
    return result


# ── 2. Train XGBoost beta predictor ───────────────────────────────────────

def train_beta_model(beta_df, model_type="xgboost"):
    """
    Train ML model to predict beta from window-level features.

    Returns
    -------
    model, feature_importances (dict), metrics (dict)
    """
    features = [f for f in BETA_FEATURES if f in beta_df.columns]
    df = beta_df.dropna(subset=features + ["beta"]).copy()

    # Remove extreme beta values (outliers from estimation noise)
    q01 = df["beta"].quantile(0.01)
    q99 = df["beta"].quantile(0.99)
    df = df[(df["beta"] >= q01) & (df["beta"] <= q99)]

    if len(df) < 100:
        raise ValueError(f"Not enough data: {len(df)} rows")

    X = df[features].values
    y = df["beta"].values

    # Per-country time-based split: use last 20% of each country's windows for test
    df["_split"] = "train"
    for country in df["country"].unique():
        mask = df["country"] == country
        idxs = df.index[mask]
        split_point = int(len(idxs) * 0.8)
        df.loc[idxs[split_point:], "_split"] = "test"

    train_mask = df["_split"] == "train"
    test_mask = df["_split"] == "test"

    X_train = df.loc[train_mask, features].values
    y_train = df.loc[train_mask, "beta"].values
    X_test = df.loc[test_mask, features].values
    y_test = df.loc[test_mask, "beta"].values

    if model_type == "xgboost":
        import xgboost as xgb
        model = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            min_child_weight=10,
            random_state=42,
            verbosity=0
        )
    elif model_type == "lightgbm":
        import lightgbm as lgb
        model = lgb.LGBMRegressor(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.5,
            reg_lambda=2.0,
            min_child_weight=10,
            random_state=42,
            verbose=-1
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

    # Predictions & metrics
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    metrics = {
        "train_rmse": np.sqrt(mean_squared_error(y_train, y_pred_train)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, y_pred_test)),
        "test_r2": r2_score(y_test, y_pred_test),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    # Feature importance
    importances = dict(zip(features, model.feature_importances_))

    return model, importances, metrics, features


# ── 3. SEIR-ML Hybrid Forecaster ──────────────────────────────────────────

def hybrid_forecast(model, features, country_df, population,
                    forecast_days=30, scenario=None):
    """
    SEIR-ML hybrid forecast:
    1. Use ML model to predict future beta values
    2. Feed predicted beta into SEIR engine
    3. Return predicted case trajectory

    Parameters
    ----------
    model : trained ML model for beta prediction
    features : list of feature names
    country_df : DataFrame for the country (with all features)
    population : country population
    forecast_days : number of days to forecast
    scenario : dict of overrides, e.g. {"mob_composite": -30, "people_vaccinated_per_hundred": 60}

    Returns
    -------
    dict with forecast_df, beta_forecast, dates
    """
    cdf = country_df.copy()

    # Get last known state
    last_row = cdf.iloc[-1]
    cases = cdf["new_cases_smooth"].fillna(0).values

    # Estimate current SEIR state
    beta_hist = estimate_beta_window(cases, population, window_size=14)
    I_current = max(cases[-7:].mean() / GAMMA, 1.0)
    E_current = I_current * 2
    R_current = float(last_row.get("total_deaths", 0) or 0) * 10 + \
                population * float(last_row.get("people_fully_vaccinated_per_hundred", 0) or 0) / 100
    R_current = min(R_current, population * 0.95)
    S_current = population - E_current - I_current - R_current

    # Predict future beta values
    beta_forecast = []
    last_features = {}
    for f in features:
        if f in cdf.columns:
            val = cdf[f].dropna()
            last_features[f] = val.iloc[-1] if len(val) > 0 else 0
        else:
            last_features[f] = 0

    for d in range(forecast_days):
        # Apply scenario overrides
        feat_row = last_features.copy()
        if scenario:
            for k, v in scenario.items():
                if k in feat_row:
                    feat_row[k] = v

        # Update lag features
        if d >= 7 and len(beta_forecast) >= 7:
            feat_row["beta_lag_7"] = beta_forecast[-7]
        if d >= 14 and len(beta_forecast) >= 14:
            feat_row["beta_lag_14"] = beta_forecast[-14]

        X = np.array([[feat_row.get(f, 0) for f in features]])
        pred_beta = float(model.predict(X)[0])
        pred_beta = np.clip(pred_beta, 0.01, 2.0)
        beta_forecast.append(pred_beta)

    # Run SEIR forward
    vax_rate = float(last_row.get("people_vaccinated_per_hundred", 0) or 0) / 100 / 365
    seir_result = run_seir_time_varying(
        population, beta_forecast,
        I0=I_current, E0=E_current, R0=R_current,
        vax_rates=[vax_rate] * forecast_days
    )

    # Build date range
    last_date = pd.to_datetime(cdf["date"].iloc[-1])
    forecast_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_days)

    seir_result["date"] = forecast_dates
    seir_result["beta"] = beta_forecast

    return {
        "forecast_df": seir_result,
        "beta_forecast": beta_forecast,
        "dates": forecast_dates,
        "S_current": S_current,
        "I_current": I_current,
    }


# ── 4. Evaluation utilities ───────────────────────────────────────────────

def evaluate_forecast(actual, predicted):
    """Compute RMSE, MAPE, R² between actual and predicted."""
    actual = np.array(actual, dtype=float)
    predicted = np.array(predicted, dtype=float)

    # Remove NaN
    mask = ~(np.isnan(actual) | np.isnan(predicted))
    actual = actual[mask]
    predicted = predicted[mask]

    if len(actual) == 0:
        return {"rmse": np.nan, "mape": np.nan, "r2": np.nan}

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    # MAPE: avoid division by zero
    nonzero = actual != 0
    if nonzero.sum() > 0:
        mape = np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100
    else:
        mape = np.nan

    r2 = r2_score(actual, predicted) if len(actual) > 1 else np.nan

    return {"rmse": rmse, "mape": mape, "r2": r2}


# ── 5. Prophet baseline ──────────────────────────────────────────────────

def train_prophet(country_df, forecast_days=30):
    """
    Facebook Prophet baseline.
    Input: dates + case counts.
    Returns: forecast DataFrame
    """
    try:
        from prophet import Prophet
    except ImportError:
        print("Prophet not installed. Skipping.")
        return None

    df = country_df[["date", "new_cases_smooth"]].dropna().copy()
    df.columns = ["ds", "y"]
    df["y"] = df["y"].clip(lower=0)

    m = Prophet(
        changepoint_prior_scale=0.05,
        seasonality_mode="multiplicative",
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
    )
    m.fit(df)

    future = m.make_future_dataframe(periods=forecast_days)
    forecast = m.predict(future)

    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]


# ── 6. SARIMAX baseline ─────────────────────────────────────────────────

def train_sarimax(country_df, forecast_days=30, exog_cols=None):
    """
    SARIMAX baseline with optional exogenous variables.
    """
    try:
        from pmdarima import auto_arima
    except ImportError:
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
        except ImportError:
            print("Neither pmdarima nor statsmodels available. Skipping SARIMAX.")
            return None

    cases = country_df["new_cases_smooth"].fillna(0).values
    cases = np.clip(cases, 0, None)

    # Use log1p for stability
    log_cases = np.log1p(cases)

    try:
        from pmdarima import auto_arima
        model = auto_arima(
            log_cases,
            seasonal=True, m=7,
            max_p=3, max_q=3, max_d=2,
            max_P=2, max_Q=2, max_D=1,
            stepwise=True, suppress_warnings=True,
            error_action="ignore"
        )
        forecast_log = model.predict(n_periods=forecast_days)
        forecast_values = np.expm1(forecast_log)

        last_date = pd.to_datetime(country_df["date"].iloc[-1])
        forecast_dates = pd.date_range(last_date + pd.Timedelta(days=1),
                                       periods=forecast_days)

        return pd.DataFrame({
            "date": forecast_dates,
            "predicted": np.clip(forecast_values, 0, None)
        })
    except Exception as e:
        print(f"SARIMAX failed: {e}")
        return None


# ── 7. Simple LSTM baseline ─────────────────────────────────────────────

def train_lstm(country_df, forecast_days=30, lookback=30):
    """
    Simple LSTM baseline for case prediction.
    """
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        tf.get_logger().setLevel("ERROR")
    except ImportError:
        print("TensorFlow not installed. Skipping LSTM.")
        return None

    cases = country_df["new_cases_smooth"].fillna(0).values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(cases)

    # Create sequences
    X, y = [], []
    for i in range(lookback, len(scaled)):
        X.append(scaled[i - lookback:i, 0])
        y.append(scaled[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Train/test split
    split = int(len(X) * 0.9)
    X_train, y_train = X[:split], y[:split]

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(lookback, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    model.fit(X_train, y_train, epochs=30, batch_size=32, verbose=0)

    # Forecast
    last_seq = scaled[-lookback:].reshape(1, lookback, 1)
    predictions = []
    for _ in range(forecast_days):
        pred = model.predict(last_seq, verbose=0)[0, 0]
        predictions.append(pred)
        last_seq = np.roll(last_seq, -1, axis=1)
        last_seq[0, -1, 0] = pred

    forecast_values = scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    ).flatten()

    last_date = pd.to_datetime(country_df["date"].iloc[-1])
    forecast_dates = pd.date_range(last_date + pd.Timedelta(days=1),
                                   periods=forecast_days)

    return pd.DataFrame({
        "date": forecast_dates,
        "predicted": np.clip(forecast_values, 0, None)
    })


if __name__ == "__main__":
    print("Models module loaded OK.")
    print("Available: train_beta_model, hybrid_forecast, train_prophet, train_sarimax, train_lstm")
