"""Analytics layer for the options pricing engine.

Provides volatility surface fitting, multi-leg strategy P&L,
and scenario shock analysis.
"""

CRR_SINGLE_N = 150   # for single-contract /price, /greeks, /iv
CRR_BATCH_N = 50     # for any endpoint that calls pricing in a loop
