"""Monotonicity property tests for all pricing models.

These are mathematical theorems about option pricing. A violation
indicates a formula error or numerical instability.
"""

import numpy as np
import pytest

from engine.models.black_scholes import bs_price
from engine.models.black76 import b76_price
from engine.models.bachelier import bachelier_price


class TestMonotonicityBS:
    """Classical monotonicity properties of European options under BSM."""

    BASE = {"K": 100, "T": 1.0, "r": 0.05, "sigma": 0.20, "q": 0.0}

    def test_call_increases_with_spot(self):
        """dC/dS > 0: higher spot -> more valuable call."""
        spots = np.linspace(50, 200, 50)
        prices = [bs_price(S=float(s), option_type="call", **self.BASE)
                  for s in spots]
        for i in range(len(prices) - 1):
            assert prices[i] <= prices[i + 1] + 1e-10, \
                f"Call not monotone at S={spots[i]:.1f}: " \
                f"{prices[i]:.6f} > {prices[i + 1]:.6f}"

    def test_put_decreases_with_spot(self):
        """dP/dS < 0: higher spot -> less valuable put."""
        spots = np.linspace(50, 200, 50)
        prices = [bs_price(S=float(s), option_type="put", **self.BASE)
                  for s in spots]
        for i in range(len(prices) - 1):
            assert prices[i] >= prices[i + 1] - 1e-10, \
                f"Put not monotone at S={spots[i]:.1f}"

    def test_call_decreases_with_strike(self):
        """dC/dK < 0: higher strike -> less valuable call."""
        strikes = np.linspace(50, 200, 50)
        prices = [bs_price(S=100, K=float(k), option_type="call",
                           T=1.0, r=0.05, sigma=0.20)
                  for k in strikes]
        for i in range(len(prices) - 1):
            assert prices[i] >= prices[i + 1] - 1e-10, \
                f"Call not monotone in K at K={strikes[i]:.1f}"

    def test_put_increases_with_strike(self):
        """dP/dK > 0: higher strike -> more valuable put."""
        strikes = np.linspace(50, 200, 50)
        prices = [bs_price(S=100, K=float(k), option_type="put",
                           T=1.0, r=0.05, sigma=0.20)
                  for k in strikes]
        for i in range(len(prices) - 1):
            assert prices[i] <= prices[i + 1] + 1e-10, \
                f"Put not monotone in K at K={strikes[i]:.1f}"

    def test_both_increase_with_vol(self):
        """dC/dsigma > 0 and dP/dsigma > 0: higher vol -> more valuable."""
        vols = np.linspace(0.05, 2.0, 50)
        for option_type in ["call", "put"]:
            prices = [bs_price(S=100, K=100, T=1.0, r=0.05,
                               sigma=float(v), option_type=option_type)
                      for v in vols]
            for i in range(len(prices) - 1):
                assert prices[i] <= prices[i + 1] + 1e-10, \
                    f"{option_type} not monotone in vol at " \
                    f"sigma={vols[i]:.3f}"

    def test_both_increase_with_time(self):
        """dC/dT > 0 and dP/dT > 0: more time -> more valuable (ATM)."""
        times = np.linspace(0.02, 3.0, 50)
        for option_type in ["call", "put"]:
            prices = [bs_price(S=100, K=100, T=float(t), r=0.05,
                               sigma=0.20, option_type=option_type)
                      for t in times]
            for i in range(len(prices) - 1):
                assert prices[i] <= prices[i + 1] + 1e-6, \
                    f"{option_type} not monotone in T at " \
                    f"T={times[i]:.3f}: {prices[i]:.6f} > {prices[i + 1]:.6f}"

    def test_call_increases_with_rate(self):
        """dC/dr > 0: higher rates -> higher call value."""
        rates = np.linspace(-0.02, 0.15, 30)
        prices = [bs_price(S=100, K=100, T=1.0, r=float(r_),
                           sigma=0.20, option_type="call")
                  for r_ in rates]
        for i in range(len(prices) - 1):
            assert prices[i] <= prices[i + 1] + 1e-10, \
                f"Call not monotone in r at r={rates[i]:.4f}"

    def test_put_decreases_with_rate(self):
        """dP/dr < 0: higher rates -> lower put value."""
        rates = np.linspace(-0.02, 0.15, 30)
        prices = [bs_price(S=100, K=100, T=1.0, r=float(r_),
                           sigma=0.20, option_type="put")
                  for r_ in rates]
        for i in range(len(prices) - 1):
            assert prices[i] >= prices[i + 1] - 1e-10, \
                f"Put not monotone in r at r={rates[i]:.4f}"

    def test_call_decreases_with_dividend(self):
        """dC/dq < 0: higher dividend yield -> lower call."""
        divs = np.linspace(0.0, 0.10, 20)
        prices = [bs_price(S=100, K=100, T=1.0, r=0.05,
                           sigma=0.20, q=float(d), option_type="call")
                  for d in divs]
        for i in range(len(prices) - 1):
            assert prices[i] >= prices[i + 1] - 1e-10, \
                f"Call not monotone in q at q={divs[i]:.4f}"


class TestMonotonicityB76:
    """Monotonicity for Black 76."""

    def test_b76_call_increases_with_forward(self):
        forwards = np.linspace(50, 200, 50)
        prices = [b76_price(F=float(f), K=100, T=1.0, r=0.05, sigma=0.20,
                            option_type="call")
                  for f in forwards]
        for i in range(len(prices) - 1):
            assert prices[i] <= prices[i + 1] + 1e-10

    def test_b76_both_increase_with_vol(self):
        vols = np.linspace(0.05, 2.0, 50)
        for option_type in ["call", "put"]:
            prices = [b76_price(F=100, K=100, T=1.0, r=0.05,
                                sigma=float(v), option_type=option_type)
                      for v in vols]
            for i in range(len(prices) - 1):
                assert prices[i] <= prices[i + 1] + 1e-10


class TestMonotonicityBachelier:
    """Monotonicity for Bachelier (normal) model."""

    def test_bachelier_call_increases_with_forward(self):
        forwards = np.linspace(-50, 150, 50)
        prices = [bachelier_price(F=float(f), K=0, T=1.0, r=0.0,
                                  sigma_n=20.0, option_type="call")
                  for f in forwards]
        for i in range(len(prices) - 1):
            assert prices[i] <= prices[i + 1] + 1e-10, \
                f"Bachelier call not monotone in F at F={forwards[i]:.1f}"

    def test_bachelier_both_increase_with_vol(self):
        vols = np.linspace(1.0, 100.0, 50)
        for option_type in ["call", "put"]:
            prices = [bachelier_price(F=100, K=100, T=1.0, r=0.0,
                                      sigma_n=float(v), option_type=option_type)
                      for v in vols]
            for i in range(len(prices) - 1):
                assert prices[i] <= prices[i + 1] + 1e-10
