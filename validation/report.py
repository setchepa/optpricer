"""Generate human-readable validation report."""

from tabulate import tabulate
import pandas as pd
from datetime import datetime


def print_report(snapshot, iv_chain, iv_summary,
                 parity_df, parity_summary, surface) -> None:
    """Print a structured validation report to stdout."""

    print("\n" + "=" * 68)
    print(" OPTIONS ENGINE — REAL DATA VALIDATION REPORT")
    print("=" * 68)
    print(f" Ticker:      {snapshot.ticker}")
    print(f" Fetch time:  {snapshot.fetch_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f" Spot:        {snapshot.spot:.4f}")
    print(f" Risk-free r: {snapshot.risk_free_rate:.4f} "
          f"({snapshot.risk_free_rate * 100:.2f}%)")
    print(f" Div yield q: {snapshot.dividend_yield:.4f} "
          f"({snapshot.dividend_yield * 100:.2f}%)")
    print(f" Expiries:    {', '.join(snapshot.expiries_used)}")

    # IV Solver
    print("\n-- IV SOLVER RESULTS " + "-" * 48)
    print(f" Total contracts:    {iv_summary['total_contracts']}")
    print(f" Converged:          {iv_summary['converged']} "
          f"({iv_summary['convergence_rate'] * 100:.1f}%)")
    print(f" Failed:             {iv_summary['failed']}")
    print(f" Method -- Newton:   {iv_summary['newton_count']}")
    print(f" Method -- Brent:    {iv_summary['brent_count']}")

    if iv_summary["failure_breakdown"]:
        print("\n Failure reasons:")
        for reason, count in iv_summary["failure_breakdown"].items():
            print(f"   {reason}: {count}")

    yf = iv_summary["iv_vs_yf_stats"]
    if yf["count"]:
        print(f"\n IV vs Yahoo Finance (n={yf['count']}):")
        print(f"   Mean |diff|:           "
              f"{yf['mean'] * 100:.3f} vol points")
        print(f"   Max  |diff|:           "
              f"{yf['max'] * 100:.3f} vol points")
        print(f"   Within 1 vol point:    "
              f"{yf['pct_within_1pt'] * 100:.1f}%")
        print(f"   Within 3 vol points:   "
              f"{yf['pct_within_3pt'] * 100:.1f}%")

    print("\n Convergence by moneyness:")
    mono_rows = [(k, f"{v * 100:.1f}%")
                 for k, v in iv_summary["by_moneyness"].items()]
    print(tabulate(mono_rows, headers=["Moneyness", "Conv. rate"],
                   tablefmt="simple", colalign=("left", "right")))

    if not iv_summary["suspicious"].empty:
        print(f"\n Suspicious contracts "
              f"(|engine IV - YF IV| > 3 vol pts): "
              f"{len(iv_summary['suspicious'])}")
        print(tabulate(
            iv_summary["suspicious"].head(5).values.tolist(),
            headers=iv_summary["suspicious"].columns.tolist(),
            tablefmt="simple", floatfmt=".4f"
        ))

    # Put-Call Parity
    print("\n-- PUT-CALL PARITY " + "-" * 50)
    print(f" Pairs checked:        "
          f"{parity_summary.get('pairs_checked', 0)}")
    print(f" Mean violation:       "
          f"{parity_summary.get('mean_violation', 0):.5f}")
    print(f" Max violation:        "
          f"{parity_summary.get('max_violation', 0):.5f}")
    print(f" Within bid-ask:       "
          f"{parity_summary.get('pct_within_spread', 0) * 100:.1f}%")
    print(f" Arbitrage flags:      "
          f"{parity_summary.get('arbitrage_flags', 0)}")

    worst = parity_summary.get("worst_violations", [])
    if worst:
        print("\n Worst PCP violations:")
        wrows = [[w["expiry"], w["strike"], w["moneyness"],
                  w["violation"], w["spread_tolerance"],
                  "YES" if w["exceeds_spread"] else "no"]
                 for w in worst[:5]]
        print(tabulate(wrows,
                       headers=["Expiry", "Strike", "Moneyness",
                                "Violation", "Spread tol", "Arb?"],
                       tablefmt="simple", floatfmt=".5f"))

    # Vol Surface
    print("\n-- VOL SURFACE ANALYSIS " + "-" * 44)

    print("\n ATM term structure:")
    ts_rows = [(e, d["T"], f"{d['atm_iv'] * 100:.2f}%",
                f"{d['total_variance']:.5f}")
               for e, d in surface["atm_term_structure"].items()]
    print(tabulate(ts_rows,
                   headers=["Expiry", "T (yrs)", "ATM IV", "Total var"],
                   tablefmt="simple", floatfmt=".4f"))

    print("\n Put skew by expiry:")
    sk_rows = []
    for e, d in surface["skew_by_expiry"].items():
        atm = f"{d['atm_iv'] * 100:.2f}%" if d.get("atm_iv") else "--"
        otp = f"{d['otm_put_iv'] * 100:.2f}%" if d.get("otm_put_iv") else "--"
        skw = (f"{d['put_skew'] * 100:.2f} pts"
               if d.get("put_skew") is not None else "--")
        dr = d.get("skew_direction", "--")
        sk_rows.append((e, atm, otp, skw, dr))
    print(tabulate(sk_rows,
                   headers=["Expiry", "ATM IV", "OTM Put IV",
                            "Put skew", "Direction"],
                   tablefmt="simple"))

    ncal = surface["n_calendar_violations"]
    nbut = surface["n_butterfly_violations"]
    print(f"\n Calendar spread violations: {ncal} "
          f"({'PASS' if ncal == 0 else 'CHECK DATA'})")
    print(f" Butterfly violations:       {nbut} "
          f"({'PASS' if nbut == 0 else 'likely illiquid strikes'})")

    # Engine Health Summary
    print("\n-- ENGINE HEALTH SUMMARY " + "-" * 43)
    conv_rate = iv_summary["convergence_rate"]
    yf_agree = yf["pct_within_3pt"] if yf["pct_within_3pt"] else 0
    pcp_ok = parity_summary.get("pct_within_spread", 0)

    def status(val, good, warn):
        if val >= good:
            return "PASS"
        if val >= warn:
            return "WARN"
        return "FAIL"

    rows = [
        ["IV convergence rate", f"{conv_rate * 100:.1f}%",
         status(conv_rate, 0.90, 0.80)],
        ["IV agrees with YF (3pt)", f"{yf_agree * 100:.1f}%",
         status(yf_agree, 0.90, 0.80)],
        ["PCP within bid-ask", f"{pcp_ok * 100:.1f}%",
         status(pcp_ok, 0.80, 0.65)],
        ["Calendar violations", str(ncal),
         "PASS" if ncal == 0 else "WARN"],
        ["Butterfly violations", str(nbut),
         "PASS" if nbut <= 5 else "WARN"],
    ]
    print(tabulate(rows, headers=["Check", "Value", "Status"],
                   tablefmt="simple"))

    print("\n" + "=" * 68 + "\n")
