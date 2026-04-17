"""Identify and classify insufficient_quotes surface slices."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

surface_files = sorted(Path("results").glob("surface_*.csv"))
if not surface_files:
    print("No surface CSV found. Run validation --save first.")
    sys.exit(1)

surface_df = pd.read_csv(surface_files[-1])
print(f"Loaded {len(surface_df)} slices from {surface_files[-1].name}")

thin = surface_df[surface_df["skip_category"] == "insufficient_quotes"].copy()
print(f"\nInsufficient quotes slices: {len(thin)}")

if thin.empty:
    print("No thin market slices found.")
    sys.exit(0)

print(f"{'Symbol':<8} {'Expiry':<12} {'T':>6} {'N':>4} {'Class':<12} {'Sector'}")
print("-" * 55)
for _, r in thin.sort_values("n_quotes").iterrows():
    print(f"{r['symbol']:<8} {r.get('expiry',''):<12} "
          f"{r.get('T',0):>6.3f} {r['n_quotes']:>4} "
          f"{r.get('asset_class',''):<12} {r.get('sector','')}")

# Classification
contracts_files = sorted(Path("results").glob("all_contracts_*.csv"))
if contracts_files:
    all_c = pd.read_csv(contracts_files[-1])
    symbols = thin["symbol"].unique()
    print(f"\nClassification:")
    for sym in symbols:
        tc = all_c[all_c["symbol"] == sym]
        wv = tc[tc["volume"].fillna(0) > 0]
        n_total = len(tc)
        vol_pct = len(wv) / n_total if n_total else 0

        if n_total < 20:
            cat = "STRUCTURAL"
        elif vol_pct < 0.20:
            cat = "TEMPORARY"
        else:
            cat = "FILTER ARTIFACT"
        print(f"  {sym}: {cat} (total={n_total}, with_vol={len(wv)}, "
              f"vol_pct={vol_pct:.1%})")

    print(f"\nWider filter test (0.70-1.30):")
    for sym in symbols:
        tc = all_c[all_c["symbol"] == sym]
        wv = tc[tc["volume"].fillna(0) > 0]
        narrow = wv[wv["moneyness"].between(0.80, 1.20)]
        wide = wv[wv["moneyness"].between(0.70, 1.30)]
        rescued = len(wide) >= 5 and len(narrow) < 5
        print(f"  {sym}: narrow={len(narrow)}, wide={len(wide)} "
              f"{'RESCUED' if rescued else ''}")
