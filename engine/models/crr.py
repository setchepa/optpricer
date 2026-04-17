"""Cox-Ross-Rubinstein (1979) binomial tree for American option pricing.

Prices American options by backward induction with early exercise
checking at every node. No discontinuities, handles puts correctly.
"""

import numpy as np

from ..utils import check_finite, greeks_degenerate_response
from .black_scholes import bs_price


def crr_price(S: float, K: float, T: float, r: float,
              sigma: float, q: float = 0.0,
              option_type: str = "call",
              N: int = 150) -> float:
    """CRR binomial tree for American option pricing.

    Args:
        S: Spot price.
        K: Strike price.
        T: Time to expiry (years).
        r: Risk-free rate (continuously compounded).
        sigma: Volatility (annualized).
        q: Continuous dividend yield.
        option_type: "call" or "put".
        N: Number of time steps.

    Returns:
        American option price.
    """
    if T < 1e-10 or sigma < 1e-6:
        return max(0.0, (S - K) if option_type == "call" else (K - S))

    dt = T / N
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-r * dt)
    growth = np.exp((r - q) * dt)
    p = float(np.clip((growth - d) / (u - d), 0.0, 1.0))
    q_prob = 1.0 - p

    # Terminal stock prices
    j = np.arange(N + 1, dtype=np.float64)
    S_T = S * (u ** (N - j)) * (d ** j)

    # Terminal payoffs
    if option_type == "call":
        V = np.maximum(S_T - K, 0.0)
    else:
        V = np.maximum(K - S_T, 0.0)

    # Backward induction with early exercise
    for i in range(N - 1, -1, -1):
        j_i = np.arange(i + 1, dtype=np.float64)
        S_i = S * (u ** (i - j_i)) * (d ** j_i)

        V = disc * (p * V[:i + 1] + q_prob * V[1:i + 2])

        if option_type == "call":
            intrinsic = np.maximum(S_i - K, 0.0)
        else:
            intrinsic = np.maximum(K - S_i, 0.0)

        V = np.maximum(V, intrinsic)

    return float(V[0])


def crr_price_safe(S: float, K: float, T: float, r: float,
                   sigma: float, q: float = 0.0,
                   option_type: str = "call",
                   N: int = 150) -> dict:
    """Safe wrapper for crr_price with validation.

    Returns dict with price, european_price, early_exercise_premium,
    intrinsic, time_value, model, N, degenerate.
    """
    for name, val in [("S", S), ("K", K), ("T", T), ("r", r),
                      ("sigma", sigma), ("q", q)]:
        check_finite(val, name)
    if S <= 0:
        raise ValueError("S must be positive")
    if K <= 0:
        raise ValueError("K must be positive")
    if T < 0:
        raise ValueError("T must be >= 0")
    if sigma > 20.0:
        raise ValueError("sigma > 20 is likely a units error")
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put'")

    if T < 1e-10 or sigma < 1e-6:
        intrinsic = max(0.0, (S - K) if option_type == "call" else (K - S))
        return {"price": intrinsic, "european_price": intrinsic,
                "early_exercise_premium": 0.0,
                "intrinsic": intrinsic, "time_value": 0.0,
                "model": "crr_american", "N": N, "degenerate": True}

    price = crr_price(S, K, T, r, sigma, q, option_type, N)
    euro = bs_price(S, K, T, r, sigma, q, option_type)

    if option_type == "call":
        intrinsic = max(0.0, S * np.exp(-q * T) - K * np.exp(-r * T))
    else:
        intrinsic = max(0.0, K * np.exp(-r * T) - S * np.exp(-q * T))

    eep = max(0.0, price - euro)

    return {
        "price": round(price, 8),
        "european_price": round(euro, 8),
        "early_exercise_premium": round(eep, 8),
        "intrinsic": round(max(0.0, intrinsic), 8),
        "time_value": round(max(0.0, price - intrinsic), 8),
        "model": "crr_american",
        "N": N,
        "degenerate": False,
    }


def crr_greeks(S: float, K: float, T: float, r: float,
               sigma: float, q: float = 0.0,
               option_type: str = "call",
               N: int = 150) -> dict:
    """Greeks for CRR American options via central finite differences.

    Args:
        Same as crr_price.

    Returns:
        Dict with price, delta, gamma, theta, vega, rho, model, degenerate.
    """
    for name, val in [("S", S), ("K", K), ("T", T), ("r", r),
                      ("sigma", sigma), ("q", q)]:
        check_finite(val, name)

    if T < 1e-10 or sigma < 1e-6:
        intrinsic = max(0.0, (S - K) if option_type == "call" else (K - S))
        resp = greeks_degenerate_response(
            price=intrinsic, intrinsic=intrinsic, option_type=option_type)
        resp["model"] = "crr_american"
        return resp

    price = crr_price(S, K, T, r, sigma, q, option_type, N)

    h_S = S * 0.001
    h_sigma = 0.0001
    h_r = 0.0001
    h_T = 1 / 365

    def p(S_=S, sigma_=sigma, T_=T, r_=r):
        return crr_price(S=S_, K=K, T=max(T_, 1e-10), r=r_,
                         sigma=sigma_, q=q, option_type=option_type, N=N)

    delta = (p(S_=S + h_S) - p(S_=S - h_S)) / (2 * h_S)
    gamma = (p(S_=S + h_S) - 2 * price + p(S_=S - h_S)) / (h_S ** 2)
    vega = (p(sigma_=sigma + h_sigma) - p(sigma_=sigma - h_sigma)) \
           / (2 * h_sigma) / 100

    if T > h_T * 2:
        theta = (p(T_=T + h_T) - p(T_=T - h_T)) / (2 * h_T) * (-1 / 365)
    else:
        theta = (p(T_=T + h_T) - price) / h_T * (-1 / 365)

    rho = (p(r_=r + h_r) - p(r_=r - h_r)) / (2 * h_r) / 100

    return {
        "price": round(price, 8),
        "delta": round(float(delta), 8),
        "gamma": round(float(gamma), 8),
        "theta": round(float(theta), 8),
        "vega": round(float(vega), 8),
        "rho": round(float(rho), 8),
        "model": "crr_american",
        "degenerate": False,
    }
