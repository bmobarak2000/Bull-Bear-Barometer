"""
Market sentiment calculator (CNN Fear & Greed style).
Install:  pip install pandas yfinance requests
Run:      python sentiment.py
Each indicator is scored 0 (extreme fear) to 100 (extreme greed) as its
percentile rank over the last year, inverted where high = fear.
"""
import io
import pandas as pd
import requests
import yfinance as yf

LOOKBACK = 252  # trading days used for percentile scoring
import os
def read_aaii(default=8.0):
    """Reads the weekly bull-bear spread from aaii.txt (edit that file each week)."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "aaii.txt")) as f:
            return float(f.read().strip())
    except Exception:
        return default

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
CBOE_PC = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv"


def pct_rank(series: pd.Series) -> float:
    """Percentile (0-100) of the latest value within the last LOOKBACK values."""
    s = series.dropna().tail(LOOKBACK)
    return float((s <= s.iloc[-1]).mean() * 100)


def fred(series_id: str) -> pd.Series:
    r = requests.get(FRED.format(series_id), timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
                  index=pd.to_datetime(df.iloc[:, 0]))
    return s.dropna()


def yahoo_close(ticker: str) -> pd.Series:
    df = yf.download(ticker, period="2y", auto_adjust=True, progress=False)
    close = df["Close"]
    return close.squeeze().dropna()


def vix():
    v = yahoo_close("^VIX")
    ma50 = v.rolling(50).mean()
    gap = v - ma50
    return {"vix": v.iloc[-1], "ma50": ma50.iloc[-1],
            "score": 100 - pct_rank(gap)}  # higher than average = fear


def momentum():
    sp = yahoo_close("^GSPC")
    ma125 = sp.rolling(125).mean()
    dev = (sp / ma125 - 1) * 100
    return {"spx": sp.iloc[-1], "ma125": ma125.iloc[-1], "pct_above": dev.iloc[-1],
            "score": pct_rank(dev)}


def put_call():
    r = requests.get(CBOE_PC, timeout=30)
    r.raise_for_status()
    lines = r.text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.upper().startswith("DATE"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [c.strip().upper() for c in df.columns]
    df["DATE"] = pd.to_datetime(df["DATE"])
    ratio = df.set_index("DATE")["P/C RATIO"].astype(float).dropna()
    avg5 = ratio.rolling(5).mean()
    return {"pc_5d": avg5.iloc[-1], "score": 100 - pct_rank(avg5)}  # high = fear


def junk_spread():
    hy = fred("BAMLH0A0HYM2")   # ICE BofA US High Yield OAS
    ig = fred("BAMLC0A0CM")     # ICE BofA US Corporate (IG) OAS
    spread = (hy - ig).dropna()
    return {"hy_minus_ig": spread.iloc[-1], "score": 100 - pct_rank(spread)}  # wide = fear


def aaii(spread: float):
    # Only one weekly number, so map linearly: -40 -> 0, +40 -> 100.
    # Better: keep a CSV of weekly history and use pct_rank instead.
    score = max(0.0, min(100.0, (spread + 40) / 80 * 100))
    return {"bull_bear": spread, "score": score}


def label(x):
    return ("Extreme Fear" if x < 25 else "Fear" if x < 45 else "Neutral" if x < 55
            else "Greed" if x < 75 else "Extreme Greed")


if __name__ == "__main__":
    import json, datetime, sys
    jobs = {"VIX vs 50-day average": vix, "S&P 500 vs 125-day average": momentum,
            "Put/Call ratio, 5-day average": put_call, "Junk bond spread": junk_spread,
            "AAII bull-bear spread": lambda: aaii(read_aaii())}
    parts, errors = {}, []
    for name, fn in jobs.items():
        try:
            parts[name] = fn()
        except Exception as e:  # one broken source should not kill the page
            errors.append(f"{name}: {e}")
    if not parts:
        sys.exit("No indicators could be fetched: " + "; ".join(errors))
    avg = sum(d["score"] for d in parts.values()) / len(parts)
    out = {"updated": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "composite": {"score": round(avg, 1), "label": label(avg)},
           "indicators": [{"name": n, "score": round(float(d["score"]), 1), "label": label(d["score"]),
                           "detail": {k: round(float(v), 2) for k, v in d.items() if k != "score"}}
                          for n, d in parts.items()],
           "errors": errors}
    path = sys.argv[1] if len(sys.argv) > 1 else "sentiment.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
