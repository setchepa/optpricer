"""100-ticker universe for bulk validation with metadata."""

# Structurally thin options markets — always return raw interpolation
# from /surface regardless of market conditions.
THIN_MARKET_TICKERS = {
    # Confirmed across multiple validation runs (v3 and v4)
    "XLRE": "structural — real estate ETF, few listed strikes",
    "IONQ": "structural — quantum computing, illiquid options",
    "AMC": "structural — sparse chain, penny-stock-adjacent",
    "DRIP": "structural — 3x short energy ETF, ~16 contracts",
    "DBB": "structural — base metals ETF, ~17 contracts",
    "BIL": "structural — T-bill ETF, near-zero vol, ~14 contracts",
    "EWS": "structural — Singapore ETF, ~10 contracts",
    "UDN": "structural — USD bear ETF, ~10 contracts",
    "FXC": "structural — Canadian dollar ETF, ~10 contracts",
}

# Temporarily thin on near-expiry fetches — normal, not a limitation.
TEMPORARILY_THIN_TICKERS = [
    "SCHW", "SLB", "XLI", "LOW", "MMM", "AGG", "AMGN", "BIIB"
]

UNIVERSE = [
    # Large-cap equities
    {"symbol":"AAPL","name":"Apple","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"MSFT","name":"Microsoft","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"NVDA","name":"NVIDIA","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"GOOGL","name":"Alphabet","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"META","name":"Meta","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"AMZN","name":"Amazon","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"TSLA","name":"Tesla","class":"equity","sector":"auto","model":"crr"},
    {"symbol":"NFLX","name":"Netflix","class":"equity","sector":"media","model":"crr"},
    {"symbol":"AMD","name":"AMD","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"INTC","name":"Intel","class":"equity","sector":"tech","model":"crr"},
    # Financials
    {"symbol":"JPM","name":"JPMorgan","class":"equity","sector":"financials","model":"crr"},
    {"symbol":"GS","name":"Goldman Sachs","class":"equity","sector":"financials","model":"crr"},
    {"symbol":"MS","name":"Morgan Stanley","class":"equity","sector":"financials","model":"crr"},
    {"symbol":"BAC","name":"Bank of America","class":"equity","sector":"financials","model":"crr"},
    {"symbol":"BRK-B","name":"Berkshire B","class":"equity","sector":"financials","model":"crr"},
    {"symbol":"V","name":"Visa","class":"equity","sector":"financials","model":"crr"},
    {"symbol":"MA","name":"Mastercard","class":"equity","sector":"financials","model":"crr"},
    {"symbol":"BLK","name":"BlackRock","class":"equity","sector":"financials","model":"crr"},
    {"symbol":"SCHW","name":"Schwab","class":"equity","sector":"financials","model":"crr"},
    {"symbol":"C","name":"Citigroup","class":"equity","sector":"financials","model":"crr"},
    # Healthcare / Pharma
    {"symbol":"JNJ","name":"J&J","class":"equity","sector":"healthcare","model":"crr"},
    {"symbol":"LLY","name":"Eli Lilly","class":"equity","sector":"pharma","model":"crr"},
    {"symbol":"PFE","name":"Pfizer","class":"equity","sector":"pharma","model":"crr"},
    {"symbol":"ABBV","name":"AbbVie","class":"equity","sector":"pharma","model":"crr"},
    {"symbol":"MRK","name":"Merck","class":"equity","sector":"pharma","model":"crr"},
    {"symbol":"AMGN","name":"Amgen","class":"equity","sector":"biotech","model":"crr"},
    {"symbol":"GILD","name":"Gilead","class":"equity","sector":"biotech","model":"crr"},
    {"symbol":"MRNA","name":"Moderna","class":"equity","sector":"biotech","model":"crr"},
    {"symbol":"BIIB","name":"Biogen","class":"equity","sector":"biotech","model":"crr"},
    {"symbol":"BMY","name":"BMS","class":"equity","sector":"pharma","model":"crr"},
    # Energy
    {"symbol":"XOM","name":"ExxonMobil","class":"equity","sector":"energy","model":"crr"},
    {"symbol":"CVX","name":"Chevron","class":"equity","sector":"energy","model":"crr"},
    {"symbol":"COP","name":"ConocoPhillips","class":"equity","sector":"energy","model":"crr"},
    {"symbol":"SLB","name":"Schlumberger","class":"equity","sector":"energy","model":"crr"},
    {"symbol":"OXY","name":"Occidental","class":"equity","sector":"energy","model":"crr"},
    # Consumer / Retail
    {"symbol":"WMT","name":"Walmart","class":"equity","sector":"consumer","model":"crr"},
    {"symbol":"HD","name":"Home Depot","class":"equity","sector":"consumer","model":"crr"},
    {"symbol":"COST","name":"Costco","class":"equity","sector":"consumer","model":"crr"},
    {"symbol":"MCD","name":"McDonald's","class":"equity","sector":"consumer","model":"crr"},
    {"symbol":"SBUX","name":"Starbucks","class":"equity","sector":"consumer","model":"crr"},
    {"symbol":"NKE","name":"Nike","class":"equity","sector":"consumer","model":"crr"},
    {"symbol":"TGT","name":"Target","class":"equity","sector":"consumer","model":"crr"},
    {"symbol":"LOW","name":"Lowe's","class":"equity","sector":"consumer","model":"crr"},
    {"symbol":"F","name":"Ford","class":"equity","sector":"auto","model":"crr"},
    # Industrials / Defense
    {"symbol":"BA","name":"Boeing","class":"equity","sector":"industrial","model":"crr"},
    {"symbol":"CAT","name":"Caterpillar","class":"equity","sector":"industrial","model":"crr"},
    {"symbol":"RTX","name":"RTX","class":"equity","sector":"defense","model":"crr"},
    {"symbol":"LMT","name":"Lockheed","class":"equity","sector":"defense","model":"crr"},
    {"symbol":"GE","name":"GE","class":"equity","sector":"industrial","model":"crr"},
    # Broad index ETFs
    {"symbol":"SPY","name":"S&P 500 ETF","class":"etf","sector":"broad","model":"crr"},
    {"symbol":"QQQ","name":"Nasdaq 100 ETF","class":"etf","sector":"tech","model":"crr"},
    {"symbol":"IWM","name":"Russell 2000 ETF","class":"etf","sector":"broad","model":"crr"},
    {"symbol":"DIA","name":"DJIA ETF","class":"etf","sector":"broad","model":"crr"},
    {"symbol":"VTI","name":"Total Market ETF","class":"etf","sector":"broad","model":"crr"},
    # Sector ETFs
    {"symbol":"XLF","name":"Financials ETF","class":"etf","sector":"financials","model":"crr"},
    {"symbol":"XLK","name":"Tech ETF","class":"etf","sector":"tech","model":"crr"},
    {"symbol":"XLE","name":"Energy ETF","class":"etf","sector":"energy","model":"crr"},
    {"symbol":"XLV","name":"Healthcare ETF","class":"etf","sector":"healthcare","model":"crr"},
    {"symbol":"XLI","name":"Industrials ETF","class":"etf","sector":"industrial","model":"crr"},
    {"symbol":"XLB","name":"Materials ETF","class":"etf","sector":"materials","model":"crr"},
    {"symbol":"XLU","name":"Utilities ETF","class":"etf","sector":"utilities","model":"crr"},
    {"symbol":"XLRE","name":"Real Estate ETF","class":"etf","sector":"realestate","model":"crr"},
    {"symbol":"XLP","name":"Staples ETF","class":"etf","sector":"staples","model":"crr"},
    {"symbol":"XLY","name":"Discretionary ETF","class":"etf","sector":"consumer","model":"crr"},
    # Volatility
    {"symbol":"UVXY","name":"2x VIX ETF","class":"etf","sector":"volatility","model":"crr"},
    {"symbol":"SVXY","name":"Short VIX ETF","class":"etf","sector":"volatility","model":"crr"},
    # Fixed income ETFs
    {"symbol":"TLT","name":"20yr Treasury ETF","class":"etf","sector":"rates","model":"crr",},
    {"symbol":"HYG","name":"High Yield ETF","class":"etf","sector":"credit","model":"crr",},
    {"symbol":"LQD","name":"Corp Bond ETF","class":"etf","sector":"credit","model":"crr",},
    {"symbol":"IEF","name":"7-10yr Treasury","class":"etf","sector":"rates","model":"crr",},
    {"symbol":"AGG","name":"Aggregate Bond","class":"etf","sector":"rates","model":"crr",},
    # Commodity ETFs
    {"symbol":"GLD","name":"Gold ETF","class":"commodity","sector":"metals","model":"crr"},
    {"symbol":"SLV","name":"Silver ETF","class":"commodity","sector":"metals","model":"crr"},
    {"symbol":"USO","name":"Crude Oil ETF","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"UNG","name":"Nat Gas ETF","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"CORN","name":"Corn ETF","class":"commodity","sector":"agriculture","model":"crr"},
    {"symbol":"WEAT","name":"Wheat ETF","class":"commodity","sector":"agriculture","model":"crr"},
    {"symbol":"DBO","name":"Oil Fund","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"PDBC","name":"Commodity ETF","class":"commodity","sector":"broad","model":"crr"},
    {"symbol":"COPX","name":"Copper Miners","class":"commodity","sector":"metals","model":"crr"},
    {"symbol":"GDX","name":"Gold Miners ETF","class":"commodity","sector":"metals","model":"crr"},
    # International ETFs
    {"symbol":"EEM","name":"Emerging Markets","class":"etf","sector":"intl","model":"crr"},
    {"symbol":"EFA","name":"Developed Markets","class":"etf","sector":"intl","model":"crr"},
    {"symbol":"FXI","name":"China ETF","class":"etf","sector":"intl","model":"crr"},
    {"symbol":"EWJ","name":"Japan ETF","class":"etf","sector":"intl","model":"crr"},
    {"symbol":"EWZ","name":"Brazil ETF","class":"etf","sector":"intl","model":"crr"},
    # High-vol / Meme / Options-active
    {"symbol":"GME","name":"GameStop","class":"equity","sector":"retail","model":"crr"},
    {"symbol":"AMC","name":"AMC","class":"equity","sector":"media","model":"crr"},
    {"symbol":"PLTR","name":"Palantir","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"RIVN","name":"Rivian","class":"equity","sector":"auto","model":"crr"},
    {"symbol":"COIN","name":"Coinbase","class":"equity","sector":"crypto","model":"crr"},
    {"symbol":"HOOD","name":"Robinhood","class":"equity","sector":"fintech","model":"crr"},
    {"symbol":"SOFI","name":"SoFi","class":"equity","sector":"fintech","model":"crr"},
    {"symbol":"MSTR","name":"MicroStrategy","class":"equity","sector":"crypto","model":"crr"},
    {"symbol":"SMCI","name":"Super Micro","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"IONQ","name":"IonQ","class":"equity","sector":"tech","model":"crr"},
    # Dividend / Low-vol
    {"symbol":"KO","name":"Coca-Cola","class":"equity","sector":"staples","model":"crr"},
    {"symbol":"PG","name":"Procter & Gamble","class":"equity","sector":"staples","model":"crr"},
    {"symbol":"PEP","name":"PepsiCo","class":"equity","sector":"staples","model":"crr"},
    {"symbol":"MMM","name":"3M","class":"equity","sector":"industrial","model":"crr"},
    {"symbol":"T","name":"AT&T","class":"equity","sector":"telecom","model":"crr"},
    # ═══════════════════════════════════════════════════════════════
    # EXTENDED UNIVERSE — added in v2.0 (April 2026)
    # 84 additional tickers: FX, commodities, leveraged, crypto,
    # international single-country, rates, mid-cap equities
    # ═══════════════════════════════════════════════════════════════
    # FX ETFs
    {"symbol":"FXE","name":"Euro ETF","class":"fx","sector":"fx_eur","model":"crr"},
    {"symbol":"FXY","name":"Japanese Yen ETF","class":"fx","sector":"fx_jpy","model":"crr"},
    {"symbol":"FXC","name":"Canadian Dollar ETF","class":"fx","sector":"fx_cad","model":"crr"},
    {"symbol":"FXF","name":"Swiss Franc ETF","class":"fx","sector":"fx_chf","model":"crr"},
    {"symbol":"UUP","name":"USD Bull ETF","class":"fx","sector":"fx_usd","model":"crr"},
    {"symbol":"UDN","name":"USD Bear ETF","class":"fx","sector":"fx_usd","model":"crr"},
    # Commodities - Energy
    {"symbol":"XOP","name":"Oil & Gas E&P ETF","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"OIH","name":"Oil Services ETF","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"BNO","name":"Brent Crude ETF","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"UCO","name":"2x Crude Oil ETF","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"SCO","name":"Short Crude ETF","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"BOIL","name":"2x Nat Gas ETF","class":"commodity","sector":"natgas","model":"crr"},
    {"symbol":"KOLD","name":"Short Nat Gas ETF","class":"commodity","sector":"natgas","model":"crr"},
    {"symbol":"GUSH","name":"3x Long Energy ETF","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"DRIP","name":"3x Short Energy ETF","class":"commodity","sector":"energy","model":"crr"},
    {"symbol":"ERX","name":"2x Energy ETF","class":"commodity","sector":"energy","model":"crr"},
    # Commodities - Metals
    {"symbol":"IAU","name":"iShares Gold ETF","class":"commodity","sector":"gold","model":"crr"},
    {"symbol":"SGOL","name":"Aberdeen Gold ETF","class":"commodity","sector":"gold","model":"crr"},
    {"symbol":"GDXJ","name":"Junior Gold Miners","class":"commodity","sector":"gold_miners","model":"crr"},
    {"symbol":"PPLT","name":"Platinum ETF","class":"commodity","sector":"platinum","model":"crr"},
    {"symbol":"PALL","name":"Palladium ETF","class":"commodity","sector":"palladium","model":"crr"},
    {"symbol":"CPER","name":"Copper ETF","class":"commodity","sector":"copper","model":"crr"},
    {"symbol":"DBB","name":"Base Metals ETF","class":"commodity","sector":"metals","model":"crr"},
    {"symbol":"RING","name":"Global Gold Miners","class":"commodity","sector":"gold_miners","model":"crr"},
    {"symbol":"SIL","name":"Silver Miners ETF","class":"commodity","sector":"silver","model":"crr"},
    # Commodities - Agriculture
    {"symbol":"SOYB","name":"Soybean ETF","class":"commodity","sector":"agriculture","model":"crr"},
    {"symbol":"DBA","name":"Agriculture ETF","class":"commodity","sector":"agriculture","model":"crr"},
    {"symbol":"MOO","name":"Agribusiness ETF","class":"commodity","sector":"agriculture","model":"crr"},
    {"symbol":"CANE","name":"Sugar ETF","class":"commodity","sector":"agriculture","model":"crr"},
    # Rates
    {"symbol":"TBT","name":"Short 20yr Treasury","class":"rates","sector":"rates_short","model":"crr"},
    {"symbol":"TMF","name":"3x Long 30yr Treasury","class":"rates","sector":"rates_long","model":"crr"},
    {"symbol":"TMV","name":"3x Short 30yr Treasury","class":"rates","sector":"rates_short","model":"crr"},
    {"symbol":"VGLT","name":"Vanguard LT Treasury","class":"rates","sector":"rates_long","model":"crr"},
    {"symbol":"BIL","name":"T-Bill ETF","class":"rates","sector":"rates_tbill","model":"crr"},
    {"symbol":"EMB","name":"EM Bond ETF","class":"rates","sector":"rates_em","model":"crr"},
    # Leveraged equity ETFs
    {"symbol":"TQQQ","name":"3x Nasdaq ETF","class":"leveraged","sector":"tech","model":"crr"},
    {"symbol":"SQQQ","name":"3x Short Nasdaq","class":"leveraged","sector":"tech","model":"crr"},
    {"symbol":"SPXL","name":"3x S&P 500 ETF","class":"leveraged","sector":"broad","model":"crr"},
    {"symbol":"SPXS","name":"3x Short S&P 500","class":"leveraged","sector":"broad","model":"crr"},
    {"symbol":"UPRO","name":"3x S&P 500 ETF","class":"leveraged","sector":"broad","model":"crr"},
    {"symbol":"LABU","name":"3x Biotech ETF","class":"leveraged","sector":"biotech","model":"crr"},
    {"symbol":"LABD","name":"3x Short Biotech","class":"leveraged","sector":"biotech","model":"crr"},
    {"symbol":"TECL","name":"3x Tech ETF","class":"leveraged","sector":"tech","model":"crr"},
    {"symbol":"SOXL","name":"3x Semiconductor ETF","class":"leveraged","sector":"semis","model":"crr"},
    # Crypto proxies
    {"symbol":"IBIT","name":"iShares Bitcoin ETF","class":"crypto","sector":"bitcoin","model":"crr"},
    {"symbol":"FBTC","name":"Fidelity Bitcoin ETF","class":"crypto","sector":"bitcoin","model":"crr"},
    {"symbol":"BITB","name":"Bitwise Bitcoin ETF","class":"crypto","sector":"bitcoin","model":"crr"},
    {"symbol":"ETHA","name":"iShares Ethereum ETF","class":"crypto","sector":"ethereum","model":"crr"},
    {"symbol":"GBTC","name":"Grayscale Bitcoin Trust","class":"crypto","sector":"bitcoin","model":"crr"},
    {"symbol":"RIOT","name":"Riot Platforms","class":"crypto","sector":"bitcoin_miner","model":"crr"},
    {"symbol":"MARA","name":"Marathon Digital","class":"crypto","sector":"bitcoin_miner","model":"crr"},
    {"symbol":"CLSK","name":"CleanSpark","class":"crypto","sector":"bitcoin_miner","model":"crr"},
    {"symbol":"HUT","name":"Hut 8 Mining","class":"crypto","sector":"bitcoin_miner","model":"crr"},
    {"symbol":"CIFR","name":"Cipher Mining","class":"crypto","sector":"bitcoin_miner","model":"crr"},
    # International single-country ETFs
    {"symbol":"EWG","name":"Germany ETF","class":"intl_etf","sector":"europe","model":"crr"},
    {"symbol":"EWU","name":"UK ETF","class":"intl_etf","sector":"europe","model":"crr"},
    {"symbol":"EWL","name":"Switzerland ETF","class":"intl_etf","sector":"europe","model":"crr"},
    {"symbol":"EWQ","name":"France ETF","class":"intl_etf","sector":"europe","model":"crr"},
    {"symbol":"EWI","name":"Italy ETF","class":"intl_etf","sector":"europe","model":"crr"},
    {"symbol":"EWP","name":"Spain ETF","class":"intl_etf","sector":"europe","model":"crr"},
    {"symbol":"EWC","name":"Canada ETF","class":"intl_etf","sector":"americas","model":"crr"},
    {"symbol":"EWA","name":"Australia ETF","class":"intl_etf","sector":"apac","model":"crr"},
    {"symbol":"EWH","name":"Hong Kong ETF","class":"intl_etf","sector":"apac","model":"crr"},
    {"symbol":"EWY","name":"South Korea ETF","class":"intl_etf","sector":"apac","model":"crr"},
    {"symbol":"EWT","name":"Taiwan ETF","class":"intl_etf","sector":"apac","model":"crr"},
    {"symbol":"EWS","name":"Singapore ETF","class":"intl_etf","sector":"apac","model":"crr"},
    {"symbol":"INDA","name":"India ETF","class":"intl_etf","sector":"apac","model":"crr"},
    {"symbol":"EWW","name":"Mexico ETF","class":"intl_etf","sector":"americas","model":"crr"},
    {"symbol":"EWM","name":"Malaysia ETF","class":"intl_etf","sector":"apac","model":"crr"},
    # Options-active mid-caps
    {"symbol":"SNAP","name":"Snap","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"UBER","name":"Uber","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"LYFT","name":"Lyft","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"DASH","name":"DoorDash","class":"equity","sector":"tech","model":"crr"},
    {"symbol":"RBLX","name":"Roblox","class":"equity","sector":"gaming","model":"crr"},
    {"symbol":"DKNG","name":"DraftKings","class":"equity","sector":"gaming","model":"crr"},
    {"symbol":"ABNB","name":"Airbnb","class":"equity","sector":"travel","model":"crr"},
    {"symbol":"BKNG","name":"Booking Holdings","class":"equity","sector":"travel","model":"crr"},
    {"symbol":"CCL","name":"Carnival","class":"equity","sector":"travel","model":"crr"},
    {"symbol":"RCL","name":"Royal Caribbean","class":"equity","sector":"travel","model":"crr"},
    {"symbol":"CRM","name":"Salesforce","class":"equity","sector":"saas","model":"crr"},
    {"symbol":"NOW","name":"ServiceNow","class":"equity","sector":"saas","model":"crr"},
    {"symbol":"SNOW","name":"Snowflake","class":"equity","sector":"saas","model":"crr"},
    {"symbol":"CRWD","name":"CrowdStrike","class":"equity","sector":"cybersecurity","model":"crr"},
    {"symbol":"PANW","name":"Palo Alto Networks","class":"equity","sector":"cybersecurity","model":"crr"},
]

UNIVERSE_VERSION = "2.0"
UNIVERSE_DATE = "2026-04-03"
UNIVERSE_COUNT = 185

# De-duplicate by symbol
_seen = set()
_clean = []
for u in UNIVERSE:
    if u["symbol"] not in _seen:
        _seen.add(u["symbol"])
        _clean.append(u)
UNIVERSE = _clean
