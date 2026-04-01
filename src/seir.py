"""
EpiCast — SEIR Engine

Implements:
  1. Basic SEIR forward simulation
  2. Beta estimation from observed case data (windowed optimization)
  3. Rt calculation
  4. Vaccination-aware SEIR variant
"""

import numpy as np
import pandas as pd
from scipy.integrate import odeint
from scipy.optimize import minimize_scalar, minimize


# ── Default epidemiological parameters ──────────────────────────────────────
SIGMA = 1 / 5.0   # Incubation rate (1 / incubation period in days)
GAMMA = 1 / 10.0   # Recovery rate (1 / infectious period in days)


# ── 1. Basic SEIR ODE ───────────────────────────────────────────────────────

def seir_ode(y, t, N, beta, sigma, gamma, vax_rate=0.0):
    """
    SEIR differential equations with optional vaccination.

    Parameters
    ----------
    y : tuple (S, E, I, R)
    t : time (not used explicitly, required by odeint)
    N : total population
    beta : transmission rate
    sigma : incubation rate (1/incubation_period)
    gamma : recovery rate (1/infectious_period)
    vax_rate : daily vaccination rate (fraction of S moved to R per day)
    """
    S, E, I, R = y

    # Force of infection
    infection = beta * S * I / N
    # Vaccination: move fraction of susceptibles to recovered
    vaccination = vax_rate * S

    dSdt = -infection - vaccination
    dEdt = infection - sigma * E
    dIdt = sigma * E - gamma * I
    dRdt = gamma * I + vaccination

    return [dSdt, dEdt, dIdt, dRdt]


def run_seir(N, beta, days, I0=1, E0=0, R0=0, sigma=SIGMA, gamma=GAMMA,
             vax_rate=0.0):
    """
    Run SEIR simulation forward for `days` days.

    Returns
    -------
    DataFrame with columns [day, S, E, I, R, new_cases]
    """
    S0 = N - I0 - E0 - R0
    y0 = [S0, E0, I0, R0]
    t = np.arange(0, days)

    solution = odeint(seir_ode, y0, t, args=(N, beta, sigma, gamma, vax_rate))
    df = pd.DataFrame(solution, columns=["S", "E", "I", "R"])
    df["day"] = t

    # New daily cases ≈ sigma * E (people moving from E to I)
    df["new_cases"] = sigma * df["E"]

    return df


# ── 2. Time-varying beta SEIR ──────────────────────────────────────────────

def run_seir_time_varying(N, beta_series, sigma=SIGMA, gamma=GAMMA,
                          I0=1, E0=0, R0=0, vax_rates=None):
    """
    Run SEIR with a different beta for each day.

    Parameters
    ----------
    N : population
    beta_series : array-like of beta values, one per day
    vax_rates : array-like of daily vax rates (fraction), or None

    Returns
    -------
    DataFrame with [day, S, E, I, R, new_cases]
    """
    days = len(beta_series)
    if vax_rates is None:
        vax_rates = np.zeros(days)

    S, E, I, R = N - I0 - E0 - R0, float(E0), float(I0), float(R0)
    records = []

    for d in range(days):
        records.append({"day": d, "S": S, "E": E, "I": I, "R": R,
                        "new_cases": SIGMA * E})

        beta = beta_series[d]
        vax = vax_rates[d]

        infection = beta * S * I / N
        vaccination = vax * S

        dS = -infection - vaccination
        dE = infection - SIGMA * E
        dI = SIGMA * E - GAMMA * I
        dR = GAMMA * I + vaccination

        S += dS
        E += dE
        I += dI
        R += dR

        # Clamp to valid ranges
        S = max(S, 0)
        E = max(E, 0)
        I = max(I, 0)

    return pd.DataFrame(records)


# ── 3. Beta estimation from observed data ──────────────────────────────────

def estimate_beta_window(observed_new_cases, N, window_size=14,
                         sigma=SIGMA, gamma=GAMMA):
    """
    Estimate time-varying beta from observed new case data.

    Splits the timeline into windows of `window_size` days.
    For each window, finds the beta that minimizes MSE between
    simulated and observed new cases.

    Returns
    -------
    beta_daily : np.array of beta values (one per day, constant within windows)
    """
    total_days = len(observed_new_cases)
    observed = np.array(observed_new_cases, dtype=float)
    observed = np.nan_to_num(observed, nan=0.0)

    # Initialize SEIR state
    # Estimate initial I from first few days of cases
    I0 = max(observed[:7].mean() / gamma, 1.0)
    E0 = I0 * 2  # Rough estimate
    R0_init = max(observed[:1].sum() * 10, 0)  # Rough prior recoveries
    S0 = N - I0 - E0 - R0_init

    S, E, I, R = S0, E0, I0, R0_init
    beta_daily = np.zeros(total_days)

    n_windows = max(1, total_days // window_size)

    for w in range(n_windows):
        start = w * window_size
        end = min(start + window_size, total_days)
        obs_window = observed[start:end]
        window_len = end - start

        if obs_window.sum() == 0:
            # No cases in window, set beta to a small value
            beta_daily[start:end] = 0.01
            # Advance SEIR state with low beta
            for d in range(window_len):
                inf = 0.01 * S * I / N
                dS = -inf
                dE = inf - sigma * E
                dI = sigma * E - gamma * I
                dR = gamma * I
                S += dS; E += dE; I += dI; R += dR
                S = max(S, 0); E = max(E, 0); I = max(I, 0)
            continue

        # Capture current state for optimization
        S_w, E_w, I_w, R_w = S, E, I, R

        def objective(beta_val):
            s, e, i, r = S_w, E_w, I_w, R_w
            mse = 0.0
            for d in range(window_len):
                pred_new = sigma * e
                mse += (pred_new - obs_window[d]) ** 2

                inf = beta_val * s * i / N
                ds = -inf
                de = inf - sigma * e
                di = sigma * e - gamma * i
                dr = gamma * i
                s += ds; e += de; i += di; r += dr
                s = max(s, 0); e = max(e, 0); i = max(i, 0)
            return mse / window_len

        # Optimize beta in [0.01, 2.0]
        result = minimize_scalar(objective, bounds=(0.01, 2.0), method="bounded")
        best_beta = result.x
        beta_daily[start:end] = best_beta

        # Advance SEIR state with optimized beta
        for d in range(window_len):
            inf = best_beta * S * I / N
            dS = -inf
            dE = inf - sigma * E
            dI = sigma * E - gamma * I
            dR = gamma * I
            S += dS; E += dE; I += dI; R += dR
            S = max(S, 0); E = max(E, 0); I = max(I, 0)

    # Handle remaining days beyond last full window
    remaining_start = n_windows * window_size
    if remaining_start < total_days:
        beta_daily[remaining_start:] = beta_daily[remaining_start - 1]

    return beta_daily


# ── 4. Compute Rt ──────────────────────────────────────────────────────────

def compute_rt(beta_series, S_series, N, gamma=GAMMA):
    """
    Compute effective reproduction number Rt = beta * S / (gamma * N).
    """
    beta = np.array(beta_series)
    S = np.array(S_series)
    rt = beta * S / (gamma * N)
    return rt


def compute_rt_simple(beta_series, gamma=GAMMA):
    """
    Compute basic reproduction number R0 = beta / gamma.
    Assumes S ≈ N (early epidemic or for simplicity).
    """
    return np.array(beta_series) / gamma


# ── 5. Convenience: full pipeline for one country ──────────────────────────

def fit_country(country_df, population, window_size=14):
    """
    Given a country's time series, estimate beta and run SEIR.

    Parameters
    ----------
    country_df : DataFrame with 'date' and 'new_cases_smooth' columns
    population : country population
    window_size : days per beta estimation window

    Returns
    -------
    dict with keys: beta_daily, seir_df, rt_series, dates
    """
    cases = country_df["new_cases_smooth"].fillna(0).values
    dates = country_df["date"].values

    # Estimate beta
    beta_daily = estimate_beta_window(cases, population, window_size=window_size)

    # Run SEIR with estimated beta
    I0 = max(cases[:7].mean() / GAMMA, 1.0)
    E0 = I0 * 2
    seir_df = run_seir_time_varying(population, beta_daily, I0=I0, E0=E0)

    # Compute Rt
    rt = compute_rt(beta_daily, seir_df["S"].values, population)

    return {
        "beta_daily": beta_daily,
        "seir_df": seir_df,
        "rt_series": rt,
        "dates": dates,
        "population": population
    }


if __name__ == "__main__":
    # Quick test with synthetic data
    print("Running SEIR test with beta=0.3, N=1M, 200 days...")
    result = run_seir(N=1_000_000, beta=0.3, days=200, I0=100, E0=50)
    print(result[["day", "S", "E", "I", "R", "new_cases"]].iloc[::20].to_string())
    print(f"\nPeak new cases: {result['new_cases'].max():.0f} on day {result['new_cases'].idxmax()}")
    print("SEIR engine OK.")
