"""Pre-flight check: verify proposed tickers have active options on Yahoo."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yfinance as yf
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PROPOSED = [
    # FX ETFs
    {"symbol":"FXE","name":"Euro ETF","class":"fx","sector":"fx_eur"},
    {"symbol":"FXB","name":"British Pound ETF","class":"fx","sector":"fx_gbp"},
    {"symbol":"FXY","name":"Japanese Yen ETF","class":"fx","sector":"fx_jpy"},
    {"symbol":"FXC","name":"Canadian Dollar ETF","class":"fx","sector":"fx_cad"},
    {"symbol":"FXA","name":"Australian Dollar ETF","class":"fx","sector":"fx_aud"},
    {"symbol":"FXF","name":"Swiss Franc ETF","class":"fx","sector":"fx_chf"},
    {"symbol":"UUP","name":"USD Bull ETF","class":"fx","sector":"fx_usd"},
    {"symbol":"UDN","name":"USD Bear ETF","class":"fx","sector":"fx_usd"},
    {"symbol":"CEW","name":"EM Currency ETF","class":"fx","sector":"fx_em"},
    {"symbol":"CYB","name":"Chinese Yuan ETF","class":"fx","sector":"fx_cny"},
    # Commodities - Energy
    {"symbol":"XOP","name":"Oil & Gas E&P ETF","class":"commodity","sector":"energy"},
    {"symbol":"OIH","name":"Oil Services ETF","class":"commodity","sector":"energy"},
    {"symbol":"BNO","name":"Brent Crude ETF","class":"commodity","sector":"energy"},
    {"symbol":"UCO","name":"2x Crude Oil ETF","class":"commodity","sector":"energy"},
    {"symbol":"SCO","name":"Short Crude ETF","class":"commodity","sector":"energy"},
    {"symbol":"BOIL","name":"2x Nat Gas ETF","class":"commodity","sector":"natgas"},
    {"symbol":"KOLD","name":"Short Nat Gas ETF","class":"commodity","sector":"natgas"},
    {"symbol":"GUSH","name":"3x Long Energy ETF","class":"commodity","sector":"energy"},
    {"symbol":"DRIP","name":"3x Short Energy ETF","class":"commodity","sector":"energy"},
    {"symbol":"ERX","name":"2x Energy ETF","class":"commodity","sector":"energy"},
    # Commodities - Metals
    {"symbol":"IAU","name":"iShares Gold ETF","class":"commodity","sector":"gold"},
    {"symbol":"SGOL","name":"Aberdeen Gold ETF","class":"commodity","sector":"gold"},
    {"symbol":"GDXJ","name":"Junior Gold Miners","class":"commodity","sector":"gold_miners"},
    {"symbol":"PPLT","name":"Platinum ETF","class":"commodity","sector":"platinum"},
    {"symbol":"PALL","name":"Palladium ETF","class":"commodity","sector":"palladium"},
    {"symbol":"CPER","name":"Copper ETF","class":"commodity","sector":"copper"},
    {"symbol":"DBB","name":"Base Metals ETF","class":"commodity","sector":"metals"},
    {"symbol":"RING","name":"Global Gold Miners","class":"commodity","sector":"gold_miners"},
    {"symbol":"PSLV","name":"Silver Trust","class":"commodity","sector":"silver"},
    {"symbol":"SIL","name":"Silver Miners ETF","class":"commodity","sector":"silver"},
    # Commodities - Agriculture
    {"symbol":"SOYB","name":"Soybean ETF","class":"commodity","sector":"agriculture"},
    {"symbol":"DBA","name":"Agriculture ETF","class":"commodity","sector":"agriculture"},
    {"symbol":"MOO","name":"Agribusiness ETF","class":"commodity","sector":"agriculture"},
    {"symbol":"JO","name":"Coffee ETF","class":"commodity","sector":"agriculture"},
    {"symbol":"NIB","name":"Cocoa ETF","class":"commodity","sector":"agriculture"},
    {"symbol":"CANE","name":"Sugar ETF","class":"commodity","sector":"agriculture"},
    {"symbol":"BAL","name":"Cotton ETF","class":"commodity","sector":"agriculture"},
    {"symbol":"WOOD","name":"Timber ETF","class":"commodity","sector":"agriculture"},
    {"symbol":"TAGS","name":"Grain ETF","class":"commodity","sector":"agriculture"},
    {"symbol":"VEGI","name":"Agriculture Stocks","class":"commodity","sector":"agriculture"},
    # Rates
    {"symbol":"TBT","name":"Short 20yr Treasury","class":"rates","sector":"rates_short"},
    {"symbol":"TMF","name":"3x Long 30yr Treasury","class":"rates","sector":"rates_long"},
    {"symbol":"TMV","name":"3x Short 30yr Treasury","class":"rates","sector":"rates_short"},
    {"symbol":"TBF","name":"Short 20yr Treasury","class":"rates","sector":"rates_short"},
    {"symbol":"SPTL","name":"Long-Term Treasury","class":"rates","sector":"rates_long"},
    {"symbol":"VGLT","name":"Vanguard LT Treasury","class":"rates","sector":"rates_long"},
    {"symbol":"SHY","name":"1-3yr Treasury ETF","class":"rates","sector":"rates_short"},
    {"symbol":"BIL","name":"T-Bill ETF","class":"rates","sector":"rates_tbill"},
    {"symbol":"TIPS","name":"TIPS ETF","class":"rates","sector":"rates_inflation"},
    {"symbol":"EMB","name":"EM Bond ETF","class":"rates","sector":"rates_em"},
    # Leveraged
    {"symbol":"TQQQ","name":"3x Nasdaq ETF","class":"leveraged","sector":"tech"},
    {"symbol":"SQQQ","name":"3x Short Nasdaq","class":"leveraged","sector":"tech"},
    {"symbol":"SPXL","name":"3x S&P 500 ETF","class":"leveraged","sector":"broad"},
    {"symbol":"SPXS","name":"3x Short S&P 500","class":"leveraged","sector":"broad"},
    {"symbol":"UPRO","name":"3x S&P 500 ETF","class":"leveraged","sector":"broad"},
    {"symbol":"LABU","name":"3x Biotech ETF","class":"leveraged","sector":"biotech"},
    {"symbol":"LABD","name":"3x Short Biotech","class":"leveraged","sector":"biotech"},
    {"symbol":"FNGU","name":"3x FANG ETF","class":"leveraged","sector":"tech"},
    {"symbol":"TECL","name":"3x Tech ETF","class":"leveraged","sector":"tech"},
    {"symbol":"SOXL","name":"3x Semiconductor ETF","class":"leveraged","sector":"semis"},
    # Crypto
    {"symbol":"IBIT","name":"iShares Bitcoin ETF","class":"crypto","sector":"bitcoin"},
    {"symbol":"FBTC","name":"Fidelity Bitcoin ETF","class":"crypto","sector":"bitcoin"},
    {"symbol":"BITB","name":"Bitwise Bitcoin ETF","class":"crypto","sector":"bitcoin"},
    {"symbol":"ETHA","name":"iShares Ethereum ETF","class":"crypto","sector":"ethereum"},
    {"symbol":"GBTC","name":"Grayscale Bitcoin Trust","class":"crypto","sector":"bitcoin"},
    {"symbol":"RIOT","name":"Riot Platforms","class":"crypto","sector":"bitcoin_miner"},
    {"symbol":"MARA","name":"Marathon Digital","class":"crypto","sector":"bitcoin_miner"},
    {"symbol":"CLSK","name":"CleanSpark","class":"crypto","sector":"bitcoin_miner"},
    {"symbol":"HUT","name":"Hut 8 Mining","class":"crypto","sector":"bitcoin_miner"},
    {"symbol":"CIFR","name":"Cipher Mining","class":"crypto","sector":"bitcoin_miner"},
    # International ETFs
    {"symbol":"EWG","name":"Germany ETF","class":"intl_etf","sector":"europe"},
    {"symbol":"EWU","name":"UK ETF","class":"intl_etf","sector":"europe"},
    {"symbol":"EWL","name":"Switzerland ETF","class":"intl_etf","sector":"europe"},
    {"symbol":"EWQ","name":"France ETF","class":"intl_etf","sector":"europe"},
    {"symbol":"EWI","name":"Italy ETF","class":"intl_etf","sector":"europe"},
    {"symbol":"EWP","name":"Spain ETF","class":"intl_etf","sector":"europe"},
    {"symbol":"EWC","name":"Canada ETF","class":"intl_etf","sector":"americas"},
    {"symbol":"EWA","name":"Australia ETF","class":"intl_etf","sector":"apac"},
    {"symbol":"EWH","name":"Hong Kong ETF","class":"intl_etf","sector":"apac"},
    {"symbol":"EWY","name":"South Korea ETF","class":"intl_etf","sector":"apac"},
    {"symbol":"EWT","name":"Taiwan ETF","class":"intl_etf","sector":"apac"},
    {"symbol":"EWS","name":"Singapore ETF","class":"intl_etf","sector":"apac"},
    {"symbol":"INDA","name":"India ETF","class":"intl_etf","sector":"apac"},
    {"symbol":"EWW","name":"Mexico ETF","class":"intl_etf","sector":"americas"},
    {"symbol":"EWM","name":"Malaysia ETF","class":"intl_etf","sector":"apac"},
    # Mid-cap equities
    {"symbol":"SNAP","name":"Snap","class":"equity","sector":"tech"},
    {"symbol":"UBER","name":"Uber","class":"equity","sector":"tech"},
    {"symbol":"LYFT","name":"Lyft","class":"equity","sector":"tech"},
    {"symbol":"DASH","name":"DoorDash","class":"equity","sector":"tech"},
    {"symbol":"RBLX","name":"Roblox","class":"equity","sector":"gaming"},
    {"symbol":"DKNG","name":"DraftKings","class":"equity","sector":"gaming"},
    {"symbol":"ABNB","name":"Airbnb","class":"equity","sector":"travel"},
    {"symbol":"BKNG","name":"Booking Holdings","class":"equity","sector":"travel"},
    {"symbol":"CCL","name":"Carnival","class":"equity","sector":"travel"},
    {"symbol":"RCL","name":"Royal Caribbean","class":"equity","sector":"travel"},
    {"symbol":"CRM","name":"Salesforce","class":"equity","sector":"saas"},
    {"symbol":"NOW","name":"ServiceNow","class":"equity","sector":"saas"},
    {"symbol":"SNOW","name":"Snowflake","class":"equity","sector":"saas"},
    {"symbol":"CRWD","name":"CrowdStrike","class":"equity","sector":"cybersecurity"},
    {"symbol":"PANW","name":"Palo Alto Networks","class":"equity","sector":"cybersecurity"},
]

def check_one(meta):
    symbol = meta["symbol"]
    try:
        t = yf.Ticker(symbol)
        spot = float(t.fast_info.last_price)
        if spot <= 0:
            return symbol, False, "non-positive spot", meta
        exps = t.options
        if not exps:
            return symbol, False, "no options chain", meta
        chain = t.option_chain(exps[0])
        n = len(chain.calls) + len(chain.puts)
        if n < 10:
            return symbol, False, f"thin: {n} contracts", meta
        return symbol, True, f"OK spot={spot:.2f} exp={len(exps)} n={n}", meta
    except Exception as e:
        return symbol, False, str(e)[:60], meta

print(f"Checking {len(PROPOSED)} proposed tickers...")
print(f"{'Symbol':<8} {'OK?':<6} {'Detail'}")
print("-" * 70)

passed, failed = [], []
with ThreadPoolExecutor(max_workers=8) as ex:
    futures = {ex.submit(check_one, m): m for m in PROPOSED}
    for fut in as_completed(futures):
        sym, ok, detail, meta = fut.result()
        print(f"{sym:<8} {'PASS' if ok else 'FAIL':<6} {detail}")
        if ok:
            passed.append(meta)
        else:
            failed.append((sym, detail))
        time.sleep(0.1)

print(f"\n{'='*70}")
print(f"PASS: {len(passed)}/{len(PROPOSED)}")
print(f"FAIL: {len(failed)}/{len(PROPOSED)}")
if failed:
    print(f"\nFailed tickers:")
    for s, r in sorted(failed):
        print(f"  {s}: {r}")

# Check overlap with existing universe
from validation.universe import UNIVERSE
existing = {u["symbol"] for u in UNIVERSE}
overlap = existing & {m["symbol"] for m in passed}
if overlap:
    print(f"\nOVERLAP with existing universe: {overlap}")
else:
    print(f"\nNo overlap. Safe to add {len(passed)} tickers.")

# Class breakdown
by_class = {}
for m in passed:
    by_class.setdefault(m["class"], []).append(m["symbol"])
print(f"\nBy class:")
for cls, syms in sorted(by_class.items()):
    print(f"  {cls}: {len(syms)}")
