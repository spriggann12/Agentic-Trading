#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gemini-powered Multi-Agent Crypto Paper Trader + Backtester (Binance USDT-M Perpetuals)
Key features
- Data: Binance Futures klines (/fapi/v1/klines + continuousKlines fallback)
- Symbol auto-discovery (USDT-M PERPETUAL) + optional liquidity filter
- Indicators: RSI, MACD, Bollinger, ATR, ADX, Ichimoku (Kijun), VWAP, patterns, simple breakout & fib
- Ensemble rules -> Gemini AI refiner -> final signal/conf
- Paper trading: multiple concurrent positions, portfolio risk cap, trailing stop, TP/SL, loss-streak pause
- Backtest: walk-forward, no lookahead, TP/SL/Trail intrabar, fees+slippage, equity curve & metrics
- State: JSON persistence (equity, trades, history, bt results, AI logs)
NOTES
- This is educational code. No real orders are sent.
- Keep API keys private. Use .env. Never hardcode secrets.
"""
import os, json, math, argparse, asyncio, difflib
from datetime import datetime, timezone
from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import pandas as pd
import aiohttp
from dotenv import load_dotenv
# ---------------- Load ENV ----------------
load_dotenv()
# --- Binance config ---
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
BINANCE_BASE = "https://fapi.binance.com"
# Symbols & timeframes (comma-separated envs)
SYMBOLS = [s.strip().upper() for s in os.getenv(
    "SYMBOLS",
    # You can override at runtime; discovery can replace this list
    "SOLUSDT,BNBUSDT,ETHUSDT,SUIUSDT,ATOMUSDT"
).split(",") if s.strip()]
TIMEFRAMES = [t.strip() for t in os.getenv(
    "TIMEFRAMES",
    "5m,15m,1h,4h,1d"
).split(",") if t.strip()]
SUPPORTED_TF = {"1m","3m","5m","15m","30m","1h","2h","4h","6h","8h","12h","1d","3d","1w","1M"}
TIMEFRAMES = [t for t in TIMEFRAMES if t in SUPPORTED_TF] or ["15m"]
# Trading config (paper loop)
STATE_FILE = os.getenv("STATE_FILE", "trading_state.json")
PAPER_BALANCE = float(os.getenv("PAPER_BALANCE", "1000"))
RISK_PCT = float(os.getenv("RISK_PCT", "0.02")) # 2% risk / trade
TRAIL_ATR_MULT = float(os.getenv("TRAIL_ATR_MULT", "0.5"))
TP_ATR_MULT = float(os.getenv("TP_ATR_MULT", "3.0"))
SL_ATR_MULT = float(os.getenv("SL_ATR_MULT", "1.0"))
MAX_LOSS_STREAK = int(os.getenv("MAX_LOSS_STREAK", "3"))
ENSEMBLE_THRESHOLD = float(os.getenv("ENSEMBLE_THRESHOLD", "0.55"))
MIN_CANDLES = int(os.getenv("MIN_CANDLES", "200"))
# Paper portfolio limits
MAX_OPEN_TRADES = int(os.getenv("MAX_OPEN_TRADES", "1"))
MAX_TOTAL_RISK_PCT = float(os.getenv("MAX_TOTAL_RISK_PCT", "0.04")) # e.g. 4% cap
# Optional margin sim (paper)
USE_MARGIN = os.getenv("USE_MARGIN", "0") in {"1","true","TRUE","yes","on"}
MAX_MARGIN_PCT = float(os.getenv("MAX_MARGIN_PCT", "0.30")) # max 30% equity used as margin
# Concurrency
MAX_CONCURRENCY = int(os.getenv("MAX_CONCURRENCY", "12"))
# Symbol auto-discovery + liquidity filter
AUTO_DISCOVER_SYMBOLS = os.getenv("AUTO_DISCOVER_SYMBOLS", "1") in {"1","true","TRUE","yes","on"}
MIN_QUOTE_VOL_24H = float(os.getenv("MIN_QUOTE_VOL_24H", "0")) # e.g., 5000000
EXCLUDE_PREFIXES = [p.strip().upper() for p in os.getenv("EXCLUDE_PREFIXES", "").split(",") if p.strip()]
# Gemini AI
USE_GEMINI = os.getenv("USE_GEMINI", "0") in {"1","true","TRUE","yes","on"}
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
# ---------------- Backtest defaults (override by CLI)
DEFAULT_BT_BASE_TF = "15m"
DEFAULT_BT_HOLD_BARS = 96 # max hold bars on trade TF
DEFAULT_BT_FEE_BPS = 4 # 0.04% per side
DEFAULT_BT_SLIPPAGE_BPS = 0
DEFAULT_BT_EXPORT_CSV = ""
BT_USE_MARGIN = os.getenv("BT_USE_MARGIN", "0") in {"1","true","TRUE","yes","on"}
# Interval mapping (ms/bar)
INTERVAL_MAP = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
    "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000, "8h": 28_800_000, "12h": 43_200_000,
    "1d": 86_400_000, "3d": 259_200_000, "1w": 604_800_000, "1M": 2_592_000_000,
}
# Default config for ensemble
DEFAULT_CONFIG = {
    "rules": {
        "rsi": {"period": 14, "low": 30, "high": 70, "weight": 1.0},
        "macd": {"fast": 12, "slow": 26, "signal": 9, "weight": 1.0},
        "vwap": {"weight": 0.75},
        "ichimoku_kijun": {"period": 26, "weight": 0.75},
        "bollinger": {"period": 20, "n_std": 2.0, "extreme_pct": 0.1, "weight": 0.75},
        "patterns": {"weight": 1.0},
        "fib": {"lookback": 100, "long_level": 0.618, "short_level": 0.382, "weight": 0.5},
        "breakout": {"lookback": 20, "weight": 1.25},
    },
    "ensemble_threshold": ENSEMBLE_THRESHOLD,
    "use_trend_factor": True,
    "adx_period": 14,
    "atr_period": 14,
}
# ---------------- Logging & State ----------------
def log(msg: str, level: str = "INFO"):
    ts = datetime.now(timezone.utc).isoformat()
    print(f"{ts} | {level:<5} | {msg}", flush=True)
def save_state(state: Dict[str, Any]) -> None:
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)
def load_state() -> Dict[str, Any]:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            state = json.load(f)
    else:
        state = {}
    state.setdefault("bt_equity", [])
    state.setdefault("bt_trades", [])
    state.setdefault("per_tf", {})
    for tf in TIMEFRAMES:
        if tf not in state["per_tf"]:
            state["per_tf"][tf] = {}
        sub = state["per_tf"][tf]
        sub.setdefault("history", [])
        sub.setdefault("trades", [])
        sub.setdefault("market", {})
        sub.setdefault("risk", {})
        sub.setdefault("equity", PAPER_BALANCE)
        sub.setdefault("loss_streak", 0)
        sub.setdefault("locked_margin", 0.0)
        sub.setdefault("ai_log", [])
        sub.setdefault("config", DEFAULT_CONFIG)
        sub.setdefault("config_history", [])  # List of {"config": dict, "performance": dict}
    return state
# ---------------- Indicators ----------------
def rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    delta = prices.diff()
    gain = (delta.clip(lower=0)).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / (loss.replace(0, np.nan))
    return (100 - (100 / (1 + rs))).fillna(50)
def macd(prices: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = prices.ewm(span=fast, adjust=False).mean()
    ema_slow = prices.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist
def bollinger(prices: pd.Series, period=20, n_std=2.0):
    ma = prices.rolling(period).mean()
    sd = prices.rolling(period).std()
    upper = ma + n_std * sd
    lower = ma - n_std * sd
    return upper, ma, lower
def atr(high, low, close, period=14):
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    out = tr.ewm(alpha=1/period, adjust=False).mean()
    return out.clip(lower=1e-6)
def adx(high, low, close, period=14):
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    atr_ = tr.ewm(alpha=1/period, adjust=False).mean().clip(lower=1e-6)
    plus_di = 100 * pd.Series(plus_dm, index=high.index).ewm(alpha=1/period, adjust=False).mean() / atr_
    minus_di = 100 * pd.Series(minus_dm, index=high.index).ewm(alpha=1/period, adjust=False).mean() / atr_
    denom = (plus_di + minus_di).replace(0, np.nan)
    dx = ((plus_di - minus_di).abs() / denom) * 100
    return dx.ewm(alpha=1/period, adjust=False).mean().fillna(0.0)
def ichimoku_kijun(high, low, period=26):
    return (high.rolling(period).max() + low.rolling(period).min()) / 2
def vwap(prices: pd.Series) -> pd.Series:
    return prices.cumsum() / np.arange(1, len(prices) + 1)
def fib_levels_from_window(prices: pd.Series, lookback: int = 100) -> Dict[str, float]:
    window = prices.tail(lookback)
    if len(window) == 0:
        return {"0.0": float("nan"), "0.236": float("nan"), "0.382": float("nan"),
                "0.5": float("nan"), "0.618": float("nan"), "0.786": float("nan"), "1.0": float("nan")}
    hi = float(window.max()); lo = float(window.min()); diff = hi - lo
    if diff <= 0: diff = 1e-9
    return {"0.0": hi, "0.236": hi - 0.236*diff, "0.382": hi - 0.382*diff,
            "0.5": hi - 0.5*diff, "0.618": hi - 0.618*diff, "0.786": hi - 0.786*diff, "1.0": lo}
def detect_patterns(o,h,l,c) -> str:
    i = len(c) - 1
    if i < 1: return "none"
    body_now = abs(c.iloc[i] - o.iloc[i])
    range_now = max(1e-9, h.iloc[i] - l.iloc[i])
    # Engulfing
    if (c.iloc[i] > o.iloc[i]) and (c.iloc[i-1] < o.iloc[i-1]) and (o.iloc[i] <= c.iloc[i-1]) and (c.iloc[i] >= o.iloc[i-1]):
        return "bullish_engulfing"
    if (c.iloc[i] < o.iloc[i]) and (c.iloc[i-1] > o.iloc[i-1]) and (o.iloc[i] >= c.iloc[i-1]) and (c.iloc[i] <= o.iloc[i-1]):
        return "bearish_engulfing"
    lower_shadow = min(o.iloc[i], c.iloc[i]) - l.iloc[i]
    upper_shadow = h.iloc[i] - max(o.iloc[i], c.iloc[i])
    if body_now <= 0.3 * range_now and lower_shadow >= 2 * body_now and c.iloc[i] > o.iloc[i]:
        return "hammer"
    if body_now <= 0.3 * range_now and upper_shadow >= 2 * body_now and c.iloc[i] < o.iloc[i]:
        return "shooting_star"
    if range_now > 0 and body_now <= 0.05 * range_now:
        return "doji"
    return "none"
# ---------------- Binance helpers ----------------
def binance_interval(tf: str) -> str:
    return tf if tf in SUPPORTED_TF else "15m"
async def fetch_binance_perp_symbols(session: aiohttp.ClientSession) -> List[str]:
    url = f"{BINANCE_BASE}/fapi/v1/exchangeInfo"
    async with session.get(url, timeout=30) as resp:
        if resp.status != 200:
            txt = await resp.text()
            log(f"exchangeInfo {resp.status}: {txt[:160]}", "WARN")
            return []
        data = await resp.json()
    syms = []
    for s in data.get("symbols", []):
        if s.get("contractType") == "PERPETUAL" and s.get("status") == "TRADING" and s.get("quoteAsset") == "USDT":
            syms.append(s.get("symbol"))
    return sorted(set(syms))
async def fetch_24h_tickers(session: aiohttp.ClientSession) -> List[dict]:
    url = f"{BINANCE_BASE}/fapi/v1/ticker/24hr"
    async with session.get(url, timeout=20) as resp:
        if resp.status != 200:
            return []
        return await resp.json()
def apply_liquidity_filter(candidates: List[str], tickers: List[dict]) -> List[str]:
    if not candidates:
        return []
    tmap = {t.get("symbol"): float(t.get("quoteVolume", 0.0) or 0.0) for t in tickers if "symbol" in t}
    out = []
    for s in candidates:
        if EXCLUDE_PREFIXES and any(s.startswith(p) for p in EXCLUDE_PREFIXES):
            continue
        if MIN_QUOTE_VOL_24H > 0 and tmap.get(s, 0.0) < MIN_QUOTE_VOL_24H:
            continue
        out.append(s)
    return out
def resolve_requested_symbols(requested: List[str], valid: List[str]) -> Tuple[List[str], Dict[str, str]]:
    valid_set = set(valid)
    resolved, suggestions = [], {}
    for r in requested:
        r_clean = r.strip().upper()
        if r_clean in valid_set:
            resolved.append(r_clean)
        else:
            matches = difflib.get_close_matches(r_clean, valid, n=3, cutoff=0.6)
            suggestions[r_clean] = ", ".join(matches) if matches else "(no close matches)"
    if not resolved:
        core = [s for s in ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT") if s in valid_set]
        resolved = core or list(valid)[:5]
    return resolved, suggestions
async def fetch_binance_ohlcv(session, sem, symbol, tf, limit=300, start_ms=None, end_ms=None) -> Optional[pd.DataFrame]:
    """
    Primary: /fapi/v1/klines (USDT-M Perp symbol)
    Fallback: /fapi/v1/continuousKlines (pair-based) for rare edge cases.
    """
    interval = binance_interval(tf)
    _limit = min(int(limit), 1500)
    async def _get(url, params):
        async with sem:
            async with session.get(url, params=params, timeout=30) as resp:
                if resp.status != 200:
                    return None, f"{resp.status}: {(await resp.text())[:160]}"
                return await resp.json(), None
    # Primary
    url1 = f"{BINANCE_BASE}/fapi/v1/klines"
    rows = []
    start = start_ms
    while True:
        params1 = {"symbol": symbol, "interval": interval, "limit": _limit}
        if start is not None: params1["startTime"] = int(start)
        if end_ms is not None: params1["endTime"] = int(end_ms)
        data, err = await _get(url1, params1)
        if data is None:
            log(f"klines {symbol}-{tf} {err}", "WARN")
            rows = []
            break
        if not data:
            break
        for k in data:
            rows.append({
                "ts": pd.to_datetime(k[0], unit="ms", utc=True),
                "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
            })
        if start is None or len(data) < _limit:
            break
        last_open = int(data[-1][0])
        incr = INTERVAL_MAP.get(interval, 900_000)
        start = last_open + incr
        if end_ms is not None and start > end_ms:
            break
    if rows:
        return pd.DataFrame(rows).dropna().sort_values("ts").reset_index(drop=True)
    # Fallback
    url2 = f"{BINANCE_BASE}/fapi/v1/continuousKlines"
    rows = []
    start = start_ms
    while True:
        params2 = {"pair": symbol, "contractType": "PERPETUAL", "interval": interval, "limit": _limit}
        if start is not None: params2["startTime"] = int(start)
        if end_ms is not None: params2["endTime"] = int(end_ms)
        data, err = await _get(url2, params2)
        if data is None:
            log(f"continuousKlines {symbol}-{tf} {err}", "WARN")
            break
        if not data:
            break
        for k in data:
            rows.append({
                "ts": pd.to_datetime(k[0], unit="ms", utc=True),
                "open": float(k[1]), "high": float(k[2]), "low": float(k[3]), "close": float(k[4]),
            })
        if start is None or len(data) < _limit:
            break
        last_open = int(data[-1][0])
        incr = INTERVAL_MAP.get(interval, 900_000)
        start = last_open + incr
        if end_ms is not None and start > end_ms:
            break
    if not rows:
        return None
    return pd.DataFrame(rows).dropna().sort_values("ts").reset_index(drop=True)
async def fetch_last_price_binance(session, symbol) -> float:
    url = f"{BINANCE_BASE}/fapi/v1/ticker/price"
    params = {"symbol": symbol}
    async with session.get(url, params=params, timeout=15) as resp:
        data = await resp.json()
    return float(data["price"])
# ---------------- Rule ensemble ----------------
def ensemble_signal(df: pd.DataFrame, config: Dict[str, Any]) -> Tuple[str, float, Dict[str, float]]:
    o,h,l,c = [df[x].astype(float) for x in ("open","high","low","close")]
    i = len(c) - 1
    if i < 100:
        return "hold", 0.0, {"reason": "insufficient_history"}
    price = c.iloc[i]
    rules = config.get("rules", {})
    atr_period = config.get("atr_period", 14)
    adx_period = config.get("adx_period", 14)
    ensemble_threshold = config.get("ensemble_threshold", 0.55)
    use_trend_factor = config.get("use_trend_factor", True)
    atr_v = atr(h, l, c, atr_period)
    adx_v = adx(h, l, c, adx_period)
    votes_long = 0.0
    votes_short = 0.0
    weight_sum = 0.0
    def vote(direction: str, weight: float):
        nonlocal votes_long, votes_short, weight_sum
        weight_sum += weight
        if direction == "long": votes_long += weight
        elif direction == "short": votes_short += weight
    # RSI
    if "rsi" in rules:
        r = rules["rsi"]
        rsi_v = rsi(c, r["period"])
        rsi_now = float(rsi_v.iloc[i])
        if rsi_now < r["low"]: vote("long", r["weight"])
        elif rsi_now > r["high"]: vote("short", r["weight"])
    # MACD
    if "macd" in rules:
        r = rules["macd"]
        macd_line, macd_sig, _ = macd(c, r["fast"], r["slow"], r["signal"])
        if macd_line.iloc[i] > macd_sig.iloc[i]: vote("long", r["weight"])
        elif macd_line.iloc[i] < macd_sig.iloc[i]: vote("short", r["weight"])
    # VWAP
    if "vwap" in rules:
        vw = vwap(c)
        if price > vw.iloc[i]: vote("long", rules["vwap"]["weight"])
        else: vote("short", rules["vwap"]["weight"])
    # Ichimoku Kijun
    if "ichimoku_kijun" in rules:
        kijun = ichimoku_kijun(h, l, rules["ichimoku_kijun"]["period"])
        if not np.isnan(kijun.iloc[i]):
            if price > kijun.iloc[i]: vote("long", rules["ichimoku_kijun"]["weight"])
            else: vote("short", rules["ichimoku_kijun"]["weight"])
    # Bollinger
    if "bollinger" in rules:
        r = rules["bollinger"]
        bb_u, _, bb_l = bollinger(c, r["period"], r["n_std"])
        span = (bb_u.iloc[i] - bb_l.iloc[i])
        if span > 0:
            if price <= (bb_l.iloc[i] + r["extreme_pct"] * span): vote("long", r["weight"])
            if price >= (bb_u.iloc[i] - r["extreme_pct"] * span): vote("short", r["weight"])
    # Patterns
    if "patterns" in rules:
        pat = detect_patterns(o, h, l, c)
        if pat in {"hammer", "bullish_engulfing"}: vote("long", rules["patterns"]["weight"])
        if pat in {"shooting_star", "bearish_engulfing"}: vote("short", rules["patterns"]["weight"])
    # Fibonacci
    if "fib" in rules:
        r = rules["fib"]
        fibs = fib_levels_from_window(c, r["lookback"])
        long_level_str = str(r["long_level"])
        short_level_str = str(r["short_level"])
        if math.isfinite(fibs.get(long_level_str, float("nan"))) and price <= fibs[long_level_str]: vote("long", r["weight"])
        if math.isfinite(fibs.get(short_level_str, float("nan"))) and price >= fibs[short_level_str]: vote("short", r["weight"])
    # Breakout
    if "breakout" in rules:
        r = rules["breakout"]
        hh = h.rolling(r["lookback"]).max().iloc[i-1]
        ll = l.rolling(r["lookback"]).min().iloc[i-1]
        if math.isfinite(hh) and math.isfinite(ll):
            if price > hh: vote("long", r["weight"])
            if price < ll: vote("short", r["weight"])
    if weight_sum == 0:
        return "hold", 0.0, {"reason": "no_votes"}
    net = votes_long - votes_short
    conf = abs(net) / weight_sum
    adx_now = float(adx_v.iloc[i])
    trend_factor = min(1.0, max(0.5, adx_now / 50.0)) if use_trend_factor else 1.0
    eff_conf = conf * trend_factor
    if eff_conf >= ensemble_threshold:
        sig = "buy" if net > 0 else "sell"
    else:
        sig = "hold"
    details = {
        "rsi": rsi_now if "rsi" in rules else float("nan"),
        "macd": float(macd_line.iloc[i]) if "macd" in rules else float("nan"),
        "macd_sig": float(macd_sig.iloc[i]) if "macd" in rules else float("nan"),
        "atr": float(atr_v.iloc[i]),
        "adx": adx_now,
        "kijun": float(kijun.iloc[i]) if "ichimoku_kijun" in rules and not np.isnan(kijun.iloc[i]) else float("nan"),
        "vwap": float(vw.iloc[i]) if "vwap" in rules else float("nan"),
        "bb_upper": float(bb_u.iloc[i]) if "bollinger" in rules else float("nan"),
        "bb_lower": float(bb_l.iloc[i]) if "bollinger" in rules else float("nan"),
        "pattern": pat if "patterns" in rules else "none",
        "eff_conf": eff_conf
    }
    return sig, eff_conf, details
# ---------------- Gemini AI ----------------
class GeminiClient:
    def __init__(self, api_key: str, model: str = None):
        self.key = api_key
        self.model = model or "gemini-1.5-flash"
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
    async def ask_json(self, session: aiohttp.ClientSession, prompt: str, timeout: int = 30) -> Optional[dict]:
        if not self.key:
            return None
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        params = {"key": self.key}
        headers = {"Content-Type": "application/json"}
        try:
            async with session.post(self.url, params=params, json=payload, headers=headers, timeout=timeout) as r:
                if r.status != 200:
                    txt = await r.text()
                    log(f"Gemini HTTP {r.status}: {txt[:200]}", "WARN")
                    return None
                data = await r.json()
        except Exception as e:
            log(f"Gemini error: {e}", "WARN")
            return None
        try:
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            return None
        try:
            return json.loads(text)
        except Exception:
            import re
            m = re.search(r"\{.*\}", text, re.S)
            if not m:
                return None
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
class AISignalRefiner:
    def __init__(self, state: Dict[str, Any], client: Optional[GeminiClient]):
        self.state = state
        self.client = client
        self.use_ai = USE_GEMINI and (client is not None) and bool(client.key)
    async def refine(self, session: aiohttp.ClientSession, symbol: str, tf: str, price: float,
                     rule_sig: str, rule_conf: float, indicators: Dict[str, float]) -> Optional[dict]:
        if not self.use_ai:
            return None
        prompt = (
            "You are a cautious quant trading assistant. Decide a crypto perpetual trade.\n"
            "Constraints:\n"
            "- Prefer high win-rate; avoid overtrading.\n"
            "- Only output JSON with keys: signal(buy|sell|hold), conf(0..1), reason(short), weights(optional dict of indicator weights).\n"
            "- No extra text.\n\n"
            f"Symbol: {symbol}\nTF: {tf}\nLast: {price}\n"
            f"RuleEnsemble: signal={rule_sig}, conf={round(rule_conf,3)}\n"
            f"Indicators:\n{json.dumps(indicators, ensure_ascii=False)}\n\n"
            "Return JSON now."
        )
        res = await self.client.ask_json(session, prompt)
        if not isinstance(res, dict):
            return None
        sig = str(res.get("signal", "hold")).lower()
        if sig not in {"buy","sell","hold"}:
            return None
        try:
            conf = float(res.get("conf", 0.0))
        except Exception:
            conf = 0.0
        reason = str(res.get("reason", "")).strip()[:500]
        weights = res.get("weights", {})
        out = {"signal": sig, "conf": max(0.0, min(1.0, conf)), "reason": reason, "weights": weights}
        self.state.setdefault("ai_log", [])
        self.state["ai_log"].append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol, "tf": tf,
            "rule_sig": rule_sig, "rule_conf": rule_conf,
            "ai": out
        })
        if len(self.state["ai_log"]) > 200:
            self.state["ai_log"] = self.state["ai_log"][-200:]
        return out
# ---------------- Agents (paper loop) ----------------
def current_open_risk_pct(state: Dict[str, Any]) -> float:
    # Each position targets ~RISK_PCT risk at entry
    open_trades = [t for t in state.get("trades", []) if t.get("status") == "open"]
    return len(open_trades) * RISK_PCT
class BaseAgent:
    def __init__(self, state: Dict[str, Any], session: aiohttp.ClientSession, sem: asyncio.Semaphore, args: argparse.Namespace):
        self.state = state
        self.session = session
        self.sem = sem
        self.args = args
class MultiMarketAnalysisAgent(BaseAgent):
    def __init__(self, state, session, sem, args, ai_refiner: Optional[AISignalRefiner] = None, tf: str = None):
        super().__init__(state, session, sem, args)
        self.ai_refiner = ai_refiner
        self.tf = tf
    async def _analyze_one(self, symbol: str) -> Optional[Dict[str, Any]]:
        df = await fetch_binance_ohlcv(self.session, self.sem, symbol, self.tf, limit=max(MIN_CANDLES, 300))
        if df is None or df.empty or len(df) < MIN_CANDLES:
            return None
        sig, conf, details = ensemble_signal(df, self.state["config"])
        if sig == "hold":
            return None
        price = float(df["close"].iloc[-1])
        rng_high = df["high"].rolling(20).max().iloc[-2]
        rng_low = df["low"].rolling(20).min().iloc[-2]
        if not math.isfinite(rng_high) or not math.isfinite(rng_low) or rng_high <= rng_low:
            breakout_factor = 1.0
        else:
            mid = (rng_high + rng_low) / 2.0
            breakout_factor = min(1.5, 1.0 + abs(price - mid) / max(1e-6, (rng_high - rng_low)))
        # stash range internals
        details["__rng_high"] = float(rng_high) if math.isfinite(rng_high) else None
        details["__rng_low"] = float(rng_low) if math.isfinite(rng_low) else None
        return {
            "symbol": symbol, "tf": self.tf, "signal": sig, "conf": float(conf),
            "score": float(conf * breakout_factor), "price": price,
            "indicators": details, "timestamp": pd.to_datetime(df["ts"].iloc[-1]).isoformat()
        }
    async def run(self) -> Dict[str, Any]:
        if float(self.state.get("equity", PAPER_BALANCE)) <= 0:
            return {"status": "skipped", "reason": "equity_depleted"}
        open_trades = [t for t in self.state.get("trades", []) if t.get("status") == "open"]
        if len(open_trades) >= MAX_OPEN_TRADES:
            return {"status": "skipped", "reason": f"max_open_trades({MAX_OPEN_TRADES})"}
        if int(self.state.get("loss_streak", 0)) >= MAX_LOSS_STREAK:
            return {"status": "skipped", "reason": "paused_on_loss_streak"}
        tasks = [self._analyze_one(sym) for sym in SYMBOLS]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        best = None
        for res in results:
            if isinstance(res, Exception) or res is None:
                continue
            # Ask AI to refine this candidate
            if self.ai_refiner and "indicators" in res:
                ai = await self.ai_refiner.refine(
                    self.session,
                    res["symbol"], res["tf"], res["price"],
                    res["signal"], res["conf"], res["indicators"]
                )
                if ai:
                    # AI veto with confidence
                    if ai["signal"] == "hold" and ai["conf"] >= 0.6:
                        continue
                    # Blend rule & AI
                    if ai["signal"] == res["signal"]:
                        res["conf"] = float(min(1.0, 0.6*res["conf"] + 0.6*ai["conf"]))
                    else:
                        res["conf"] = float(max(0.0, (res["conf"] + ai["conf"])/2.5))
                    res["ai"] = ai
                    rng_high = res.get("indicators",{}).get("__rng_high")
                    rng_low = res.get("indicators",{}).get("__rng_low")
                    if rng_high is not None and rng_low is not None and rng_high > rng_low:
                        mid = (rng_high + rng_low) / 2.0
                        breakout_factor = min(1.5, 1.0 + abs(res["price"] - mid) / max(1e-6, (rng_high - rng_low)))
                    else:
                        breakout_factor = 1.0
                    res["score"] = float(res["conf"] * breakout_factor)
            if (best is None) or (res["score"] > best["score"]):
                best = res
        self.state["market"] = best if best else {"signal":"hold"}
        return self.state["market"]
class AdaptiveRiskAgent(BaseAgent):
    async def run(self) -> Dict[str, Any]:
        m = self.state.get("market", {})
        if not m or m.get("signal") in (None, "hold"):
            return {}
        # portfolio risk cap
        if current_open_risk_pct(self.state) + RISK_PCT > MAX_TOTAL_RISK_PCT:
            return {"skipped": "portfolio_risk_cap", "current": current_open_risk_pct(self.state), "max": MAX_TOTAL_RISK_PCT}
        equity = float(self.state.get("equity", PAPER_BALANCE))
        atr_val = float(max(m["indicators"]["atr"], 1e-6))
        adx_val = float(m["indicators"]["adx"])
        conf = float(m.get("conf", 0.5))
        price = float(m["price"])
        stop_dist = SL_ATR_MULT * atr_val
        risk_usdt = equity * RISK_PCT
        units = max(0.0, risk_usdt / max(stop_dist, 1e-9)) # qty sized to risk
        base_lev = min(20.0, max(1.0, (adx_val / 50.0) * 10.0 * conf))
        tp_mult = TP_ATR_MULT; sl_mult = SL_ATR_MULT
        trail_step = TRAIL_ATR_MULT * atr_val
        margin_needed = abs(units * price) / max(base_lev, 1e-9) if USE_MARGIN else 0.0
        if USE_MARGIN:
            available = equity * MAX_MARGIN_PCT - float(self.state.get("locked_margin", 0.0))
            if margin_needed > max(0.0, available):
                return {"skipped": "insufficient_margin", "need": margin_needed, "available": available}
        risk = {"symbol": m["symbol"], "tf": m["tf"], "units": units, "leverage": base_lev,
                "tp_mult": tp_mult, "sl_mult": sl_mult, "trail_step": trail_step,
                "margin_needed": margin_needed, "risk_pct": RISK_PCT}
        self.state["risk"] = risk
        return risk
class ExecutionAgent(BaseAgent):
    async def run(self) -> Any:
        m = self.state.get("market", {})
        r = self.state.get("risk", {})
        if not m or not r or m.get("signal") in (None, "hold"):
            return "No trade"
        # respect max open trades
        open_trades = [t for t in self.state.get("trades", []) if t.get("status") == "open"]
        if len(open_trades) >= MAX_OPEN_TRADES:
            return f"Skipped: max_open_trades({MAX_OPEN_TRADES})"
        if "skipped" in r:
            return f"Skipped: {r['skipped']}"
        px = await fetch_last_price_binance(self.session, m["symbol"])
        direction = 1 if m["signal"] == "buy" else -1
        atr_val = max(float(m["indicators"]["atr"]), 1e-6)
        entry = float(px)
        tp = entry * (1 + direction * (r["tp_mult"] * atr_val / max(entry, 1e-9)))
        sl = entry * (1 - direction * (r["sl_mult"] * atr_val / max(entry, 1e-9)))
        trade = {
            "id": f"paper-{int(datetime.now().timestamp())}",
            "symbol": m["symbol"], "tf": m["tf"], "signal": m["signal"],
            "entry_price": entry, "tp": tp, "sl": sl,
            "trail_sl": sl, "trail_step": r["trail_step"],
            "units": r["units"] * direction, "leverage": r["leverage"],
            "status": "open", "opened_at": datetime.now(timezone.utc).isoformat(),
        }
        if "indicators" in m:
            trade["indicators"] = m["indicators"]
        if "ai" in m:
            trade["ai_reason"] = m["ai"].get("reason","")
            trade["ai_conf"] = m["ai"].get("conf",0.0)
            trade["ai_weights"] = m["ai"].get("weights", {})
        if USE_MARGIN:
            self.state["locked_margin"] = float(self.state.get("locked_margin", 0.0)) + abs(trade["units"]*entry)/max(trade["leverage"],1e-9)
        self.state.setdefault("trades", []).append(trade)
        save_state(self.state)
        return {"opened": trade["id"], "symbol": trade["symbol"], "dir": trade["signal"], "entry": entry, "tp": tp, "sl": sl}
class MonitoringAgent(BaseAgent):
    async def run(self) -> str:
        trades = self.state.get("trades", [])
        open_trades = [t for t in trades if t["status"] == "open"]
        if not open_trades:
            self.state["loss_streak"] = max(0, int(self.state.get("loss_streak", 0)) - 1)
            save_state(self.state)
            return "No open trades"
        changed = 0
        for t in open_trades:
            try:
                px = await fetch_last_price_binance(self.session, t["symbol"])
            except Exception as e:
                log(f"Monitor price fetch failed for {t['symbol']}: {e}", "WARN")
                continue
            direction = 1 if t["signal"] == "buy" else -1
            step = float(t.get("trail_step", 0.0))
            entry = float(t["entry_price"])
            tp = float(t["tp"]); sl = float(t["sl"]); trail_sl = float(t.get("trail_sl", sl))
            profit_activate = 0.5 * step
            in_profit = (direction == 1 and px >= entry + profit_activate) or (direction == -1 and px <= entry - profit_activate)
            if step > 0 and in_profit:
                if direction == 1:
                    new_trail = px - step
                    if new_trail > trail_sl:
                        trail_sl = new_trail; sl = max(sl, trail_sl)
                else:
                    new_trail = px + step
                    if new_trail < trail_sl:
                        trail_sl = new_trail; sl = min(sl, trail_sl)
            exit_now = ((direction == 1 and (px >= tp or px <= sl)) or
                        (direction == -1 and (px <= tp or px >= sl)))
            t["sl"] = sl; t["trail_sl"] = trail_sl
            if exit_now:
                exit_price = float(px)
                qty = float(t["units"]) # signed
                pnl_usdt = qty * (exit_price - entry)
                eq = float(self.state.get("equity", PAPER_BALANCE))
                if USE_MARGIN:
                    self.state["locked_margin"] = max(0.0, float(self.state.get("locked_margin", 0.0)) - abs(qty*entry)/max(float(t["leverage"]),1e-9))
                self.state["equity"] = eq + pnl_usdt
                t["status"] = "win" if pnl_usdt > 0 else "loss"
                t["pnl_usdt"] = pnl_usdt
                t["exit_price"] = exit_price
                t["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed += 1
                if pnl_usdt <= 0: self.state["loss_streak"] = int(self.state.get("loss_streak", 0)) + 1
                else: self.state["loss_streak"] = 0
                self.state["history"].append({
                    "id": t["id"], "symbol": t["symbol"], "tf": t["tf"], "signal": t["signal"],
                    "entry": entry, "exit": exit_price, "pnl_usdt": pnl_usdt,
                    "opened_at": t["opened_at"], "closed_at": t["closed_at"]
                })
        if float(self.state.get("equity", PAPER_BALANCE)) <= 0:
            log("Equity depleted. Pausing.", "WARN")
        save_state(self.state)
        return f"Closed {changed} trade(s)" if changed else "Monitoring updated"
class EvolutionaryAgent(BaseAgent):
    def __init__(self, state: Dict[str, Any], session: aiohttp.ClientSession, sem: asyncio.Semaphore, args: argparse.Namespace, gemini_client: GeminiClient, tf: str):
        super().__init__(state, session, sem, args)
        self.gemini_client = gemini_client
        self.tf = tf
    async def run(self) -> Dict[str, Any]:
        closed_trades = [t for t in self.state.get("trades", []) if t.get("status") != "open"]
        losses = [t for t in closed_trades if t.get("status") == "loss"]
        if len(closed_trades) < 1 or not losses:  # Lower threshold, trigger on any loss
            return {"status": "skipped", "reason": "no_losses_or_few_trades"}
        pnls = [t.get("pnl_usdt", 0.0) for t in closed_trades]
        wins = sum(1 for p in pnls if p > 0)
        win_rate = wins / len(pnls) if pnls else 0.0
        total_pnl = sum(pnls)
        avg_pnl = total_pnl / len(pnls) if pnls else 0.0
        # Separate long/short
        long_trades = [t for t in closed_trades if t.get("signal") == "buy"]
        short_trades = [t for t in closed_trades if t.get("signal") == "sell"]
        long_win_rate = sum(1 for t in long_trades if t.get("status") == "win") / len(long_trades) if long_trades else 0.0
        short_win_rate = sum(1 for t in short_trades if t.get("status") == "win") / len(short_trades) if short_trades else 0.0
        # Include config history summary
        hist_summary = "\nPast configs performance: " + "\n".join([f"Config {i}: win_rate={h['performance'].get('win_rate',0):.2f}, pnl={h['performance'].get('total_pnl',0):.2f}" for i, h in enumerate(self.state.get("config_history", [])[-3:])])
        prompt = f"""
You are an expert trading strategy optimizer for crypto perpetuals on {self.tf} timeframe.
Current config:
{json.dumps(self.state["config"], indent=2)}
{hist_summary}

Recent closed trades (with indicators, AI reasons if available):
{json.dumps(closed_trades[-10:], indent=2)}

Performance overall: win_rate={win_rate:.2f}, total_pnl={total_pnl:.2f}, avg_pnl={avg_pnl:.2f}
Long trades win_rate={long_win_rate:.2f}, Short trades win_rate={short_win_rate:.2f}

Analyze losses: Why did they fail? Which indicators/votes likely misled? Patterns in entry/exit? Differences vs wins? Separate long/short analysis.
Suggest mutations to improve maximum win rate and profit: Adjust periods/levels/weights, add/remove rules (possible: rsi, macd, vwap, ichimoku_kijun, bollinger, patterns, fib, breakout, or propose new simple ones like EMA crossover if code-compatible).
Change ensemble_threshold (0.4-0.7), use_trend_factor, adx/atr periods.
If performance poor (win_rate<0.3 or negative pnl), mutate more aggressively (e.g., remove failing rules).
Learn from past configs if available.

Output JSON only: {{"analysis": "<detailed str>", "new_config": <dict>, "reason": "<summary str>"}}
"""
        res = await self.gemini_client.ask_json(self.session, prompt)
        if res and isinstance(res.get("new_config"), dict):
            old_config = self.state["config"]
            new_config = res["new_config"]
            analysis = res.get("analysis", "")
            reason = res.get("reason", "")
            # Update config
            self.state["config"] = new_config
            # Save to history with current perf
            self.state["config_history"].append({
                "config": old_config,
                "performance": {"win_rate": win_rate, "total_pnl": total_pnl, "avg_pnl": avg_pnl}
            })
            if len(self.state["config_history"]) > 20:
                self.state["config_history"] = self.state["config_history"][-20:]
            # Log
            self.state["ai_log"].append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "type": "evolution",
                "analysis": analysis,
                "reason": reason,
                "old_config": old_config,
                "new_config": new_config
            })
            return {"evolved": True, "analysis": analysis, "reason": reason}
        return {"status": "no_suggestion"}
# ---------------- Backtest Engine ----------------
def idx_at_or_before(ts_series: pd.Series, ts: pd.Timestamp) -> Optional[int]:
    i = ts_series.searchsorted(ts, side="right") - 1
    return int(i) if i >= 0 else None
def slip_price(price: float, direction: int, slip_bps: float, side: str) -> float:
    # Slippage against us; fees handled separately
    sign = 1 if (direction == 1 and side == "entry") or (direction == -1 and side == "exit") else -1
    adj = price * (slip_bps / 10_000.0) * sign
    return price + adj
async def backtest(session, sem, args, state):
    bt_symbols = [s.strip().upper() for s in (args.bt_symbols or ",".join(SYMBOLS)).split(",") if s.strip()]
    bt_tfs = [t.strip() for t in (args.bt_tfs or ",".join(TIMEFRAMES)).split(",") if t.strip()]
    base_tf = args.bt_base_tf or DEFAULT_BT_BASE_TF
    hold_bars = int(args.bt_hold_bars or DEFAULT_BT_HOLD_BARS)
    fee_bps = float(args.bt_fee_bps or DEFAULT_BT_FEE_BPS)
    slip_bps = float(args.bt_slippage_bps or DEFAULT_BT_SLIPPAGE_BPS)
    export_csv = args.bt_export_csv or DEFAULT_BT_EXPORT_CSV
    start_eq = float(args.bt_equity or PAPER_BALANCE)
    equity = start_eq
    loss_streak = 0
    # Window
    if args.bt_start:
        start_ms = int(pd.Timestamp(args.bt_start, tz="UTC").value // 10**6)
    else:
        look_ms = INTERVAL_MAP.get(base_tf, 900_000) * 1400
        start_ms = int((pd.Timestamp.utcnow() - pd.Timedelta(milliseconds=look_ms)).value // 10**6)
    end_ms = int(pd.Timestamp(args.bt_end, tz="UTC").value // 10**6) if args.bt_end else None
    log(f"Backtest window: base_tf={base_tf} start_ms={start_ms} end_ms={end_ms} symbols={bt_symbols} tfs={bt_tfs}")
    # Fetch histories
    hist: Dict[str, Dict[str, pd.DataFrame]] = {s: {} for s in bt_symbols}
    for s in bt_symbols:
        for tf in bt_tfs + [base_tf]:
            if tf in hist[s]: continue
            df = await fetch_binance_ohlcv(session, sem, s, tf, limit=1500, start_ms=start_ms, end_ms=end_ms)
            if df is None or df.empty:
                log(f"No data {s}-{tf}", "WARN"); continue
            hist[s][tf] = df
    ref_sym = next((s for s in bt_symbols if hist.get(s, {}).get(base_tf) is not None), None)
    if not ref_sym:
        log("No base timeline found.", "ERROR"); return
    base_df = hist[ref_sym][base_tf]
    base_ts = base_df["ts"].tolist()
    if len(base_ts) < MIN_CANDLES + 5:
        log("Insufficient base timeline.", "ERROR"); return
    def analyze_slice(symbol: str, tf: str, upto_ts: pd.Timestamp) -> Optional[Dict[str, Any]]:
        df = hist.get(symbol, {}).get(tf)
        if df is None: return None
        j = idx_at_or_before(df["ts"], upto_ts)
        if j is None or j < MIN_CANDLES: return None
        sub = df.iloc[:j+1]
        sig, conf, details = ensemble_signal(sub, DEFAULT_CONFIG)  # use default for backtest
        if sig == "hold": return None
        price = float(sub["close"].iloc[-1])
        rng_high = sub["high"].rolling(20).max().iloc[-2]
        rng_low = sub["low"].rolling(20).min().iloc[-2]
        if not math.isfinite(rng_high) or not math.isfinite(rng_low) or rng_high <= rng_low:
            breakout_factor = 1.0
        else:
            mid = (rng_high + rng_low) / 2.0
            breakout_factor = min(1.5, 1.0 + abs(price - mid) / max(1e-6, (rng_high - rng_low)))
        score = conf * breakout_factor
        return {"symbol": symbol, "tf": tf, "sig": sig, "conf": conf, "score": score, "price": price, "details": details, "j": j}
    def simulate_trade(symbol: str, tf: str, entry_bar_idx: int, direction: int,
                       entry_price: float, atr_val: float, tp_mult: float, sl_mult: float,
                       trail_step: float, slip_bps: float) -> Tuple[int, float, float, str]:
        df = hist[symbol][tf]
        tp = entry_price * (1 + direction * (tp_mult * atr_val / max(entry_price, 1e-9)))
        sl = entry_price * (1 - direction * (sl_mult * atr_val / max(entry_price, 1e-9)))
        trail_sl = sl
        for k in range(entry_bar_idx + 1, min(len(df), entry_bar_idx + 1 + hold_bars)):
            op = float(df["open"].iloc[k]); hi = float(df["high"].iloc[k]); lo = float(df["low"].iloc[k]); cl = float(df["close"].iloc[k])
            mid = 0.5*(op+cl)
            profit_activate = 0.5 * trail_step
            in_profit = (direction == 1 and mid >= entry_price + profit_activate) or (direction == -1 and mid <= entry_price - profit_activate)
            if trail_step > 0 and in_profit:
                if direction == 1:
                    new_trail = mid - trail_step
                    if new_trail > trail_sl: trail_sl = new_trail; sl = max(sl, trail_sl)
                else:
                    new_trail = mid + trail_step
                    if new_trail < trail_sl: trail_sl = new_trail; sl = min(sl, trail_sl)
            if direction == 1:
                if lo <= sl: return k, slip_price(sl, direction, slip_bps, side="exit"), sl, "SL"
                if hi >= tp: return k, slip_price(tp, direction, slip_bps, side="exit"), tp, "TP"
            else:
                if hi >= sl: return k, slip_price(sl, direction, slip_bps, side="exit"), sl, "SL"
                if lo <= tp: return k, slip_price(tp, direction, slip_bps, side="exit"), tp, "TP"
        last_k = min(len(df)-1, entry_bar_idx + hold_bars)
        exit_px = slip_price(float(df["close"].iloc[last_k]), direction, slip_bps, side="exit")
        return last_k, exit_px, float(df["close"].iloc[last_k]), "TIME"
    state["bt_equity"] = []
    trades: List[Dict[str, Any]] = []
    open_trade = None # {"until_ts": ts, "pnl": float, "loss": bool}
    for step_i in range(MIN_CANDLES, len(base_ts)-2):
        step_ts = base_ts[step_i]
        # record equity each step
        state["bt_equity"].append({"ts": step_ts.isoformat(), "equity": equity})
        # book deferred pnl at close time
        if open_trade is not None and step_ts >= open_trade["until_ts"]:
            equity += open_trade["pnl"]
            loss_streak = (loss_streak + 1) if open_trade["loss"] else 0
            open_trade = None
            continue
        # skip scanning during simulated hold
        if open_trade is not None and step_ts < open_trade["until_ts"]:
            continue
        if loss_streak >= MAX_LOSS_STREAK or equity <= 0:
            continue
        # Find best candidate up to this time
        best = None
        for s in bt_symbols:
            for tf in bt_tfs:
                info = analyze_slice(s, tf, step_ts)
                if not info: continue
                if best is None or info["score"] > best["score"]:
                    best = info
        if best is None:
            continue
        # Risk / units
        atr_val = float(max(best["details"]["atr"], 1e-6))
        stop_dist = SL_ATR_MULT * atr_val
        risk_usdt = equity * RISK_PCT
        units = max(0.0, risk_usdt / max(stop_dist, 1e-9))
        direction = 1 if best["sig"] == "buy" else -1
        # Optional margin check for BT
        if BT_USE_MARGIN:
            tdf = hist[best["symbol"]][best["tf"]]
            ent_i = best["j"] + 1
            if ent_i >= len(tdf): continue
            entry_preview = float(tdf["open"].iloc[ent_i])
            leverage = min(20.0, max(1.0, best["details"].get("eff_conf", 0.5) * 10.0))
            margin_need = abs(units * entry_preview) / max(leverage,1e-9)
            if margin_need > equity * MAX_MARGIN_PCT:
                continue
        # Entry at next bar open
        tdf = hist[best["symbol"]][best["tf"]]
        ent_i = best["j"] + 1
        if ent_i >= len(tdf): continue
        raw_entry = float(tdf["open"].iloc[ent_i])
        entry_px = slip_price(raw_entry, direction, slip_bps, side="entry")
        # Simulate to exit
        ex_idx, exit_px, ref_px, reason = simulate_trade(
            best["symbol"], best["tf"], ent_i, direction, entry_px, atr_val,
            TP_ATR_MULT, SL_ATR_MULT, TRAIL_ATR_MULT * atr_val, slip_bps
        )
        qty = units * direction
        gross = qty * (exit_px - entry_px)
        fees = (abs(qty * entry_px) + abs(qty * exit_px)) * (fee_bps / 10_000.0)
        pnl = gross - fees
        loss_flag = pnl <= 0.0
        t_open_ts = tdf["ts"].iloc[ent_i].to_pydatetime().isoformat()
        t_close_ts = tdf["ts"].iloc[ex_idx].to_pydatetime().isoformat()
        trades.append({
            "symbol": best["symbol"], "tf": best["tf"], "signal": best["sig"],
            "entry_ts": t_open_ts, "exit_ts": t_close_ts,
            "entry_px": entry_px, "exit_px": exit_px,
            "qty": qty, "gross": gross, "fees": fees, "pnl": pnl, "reason": reason
        })
        # Defer booking until exit ts
        open_trade = {"until_ts": pd.Timestamp(tdf["ts"].iloc[ex_idx]), "pnl": pnl, "loss": loss_flag}
    if open_trade is not None:
        equity += open_trade["pnl"]
        loss_streak = (loss_streak + 1) if open_trade["loss"] else 0
        open_trade = None
    total = len(trades)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    win_rate = (wins / total) * 100.0 if total else 0.0
    profit_pct = ((equity - start_eq) / start_eq * 100.0) if start_eq else 0.0
    eq_df = pd.DataFrame(state["bt_equity"])
    if not eq_df.empty:
        eq_df["equity"] = pd.to_numeric(eq_df["equity"])
        eq_df["cummax"] = eq_df["equity"].cummax()
        dd = (eq_df["equity"] - eq_df["cummax"]) / eq_df["cummax"]
        max_dd = float(dd.min()) * 100.0 if len(dd) else 0.0
        rets = eq_df["equity"].pct_change().fillna(0.0)
        sharpe = (rets.mean() / rets.std() * (252 ** 0.5)) if rets.std() > 0 else 0.0
    else:
        max_dd = 0.0; sharpe = 0.0
    log(f"BT: trades={total} | win%={win_rate:.1f}% | PnL%={profit_pct:.1f}% | maxDD={max_dd:.1f}% | Sharpe~{sharpe:.2f}", "INFO")
    if export_csv:
        try:
            eq_df[["ts","equity"]].to_csv(export_csv, index=False)
            log(f"Backtest equity exported -> {export_csv}")
        except Exception as e:
            log(f"CSV export failed: {e}", "WARN")
    state["bt_trades"] = trades
    save_state(state)
# ---------------- Main ----------------
async def main():
    parser = argparse.ArgumentParser(description="Gemini Multi-Agent Trader (Paper + Backtest)")
    parser.add_argument("--interval", type=int, default=300, help="Loop interval seconds")
    parser.add_argument("--once", action="store_true", help="Run single live cycle (analyze → risk → exec → monitor)")
    # Backtest flags
    parser.add_argument("--backtest", action="store_true", help="Run backtest instead of live loop")
    parser.add_argument("--bt-symbols", type=str, help="Comma symbols for BT, e.g. 'SOLUSDT,ETHUSDT'")
    parser.add_argument("--bt-tfs", type=str, help="Comma timeframes for BT, e.g. '5m,15m,1h'")
    parser.add_argument("--bt-base-tf", type=str, default=DEFAULT_BT_BASE_TF, help="Base TF for stepping")
    parser.add_argument("--bt-start", type=str, help="UTC start 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM'")
    parser.add_argument("--bt-end", type=str, help="UTC end")
    parser.add_argument("--bt-hold-bars", type=int, default=DEFAULT_BT_HOLD_BARS, help="Max holding bars on trade TF")
    parser.add_argument("--bt-equity", type=float, help="Starting equity for BT")
    parser.add_argument("--bt-fee-bps", type=float, default=DEFAULT_BT_FEE_BPS, help="Per-side fee in bps")
    parser.add_argument("--bt-slippage-bps", type=float, default=DEFAULT_BT_SLIPPAGE_BPS, help="Price slippage in bps")
    parser.add_argument("--bt-export-csv", type=str, default=DEFAULT_BT_EXPORT_CSV, help="Export equity curve CSV")
    args = parser.parse_args()
    state = load_state()
    timeout = aiohttp.ClientTimeout(total=180)
    connector = aiohttp.TCPConnector(limit=64, ssl=False)
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    # Gemini client
    gemini_client = GeminiClient(GEMINI_API_KEY, GEMINI_MODEL) if USE_GEMINI else None
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        # Auto-discover symbols with optional liquidity filter
        if AUTO_DISCOVER_SYMBOLS:
            global SYMBOLS
            try:
                valid_syms = await fetch_binance_perp_symbols(session)
                if not valid_syms:
                    log("Symbol discovery failed, proceeding with configured SYMBOLS.", "WARN")
                else:
                    try:
                        t24 = await fetch_24h_tickers(session)
                        valid_syms = apply_liquidity_filter(valid_syms, t24)
                    except Exception as e:
                        log(f"Liquidity filter error: {e}", "WARN")
                    desired_for_bt = (args.bt_symbols or ",".join(SYMBOLS)).split(",") if args.backtest else SYMBOLS
                    resolved, suggestions = resolve_requested_symbols(desired_for_bt, valid_syms)
                    if args.backtest:
                        args.bt_symbols = ",".join(resolved)
                    else:
                        SYMBOLS = resolved
                    if suggestions:
                        for miss, hint in suggestions.items():
                            if miss not in resolved:
                                log(f"Requested '{miss}' not listed. Suggestions: {hint}", "WARN")
                    log(f"Using symbols: {resolved}", "INFO")
            except Exception as e:
                log(f"Symbol discovery error: {e}", "WARN")
        if args.backtest:
            await backtest(session, sem, args, state)
            return
        while True:
            for tf in TIMEFRAMES:
                sub_state = state["per_tf"][tf]
                ai_refiner = AISignalRefiner(sub_state, gemini_client) if USE_GEMINI else None
                analyzer = MultiMarketAnalysisAgent(sub_state, session, sem, args, ai_refiner, tf)
                risker = AdaptiveRiskAgent(sub_state, session, sem, args)
                execer = ExecutionAgent(sub_state, session, sem, args)
                monitor = MonitoringAgent(sub_state, session, sem, args)
                evolver = EvolutionaryAgent(sub_state, session, sem, args, gemini_client, tf)
                try:
                    analysis = await analyzer.run(); log(f"Analysis {tf} -> {str(analysis)[:240]}")
                    risk = await risker.run(); log(f"Risk {tf} -> {str(risk)[:240]}")
                    exec_res = await execer.run(); log(f"Execute {tf} -> {str(exec_res)[:240]}")
                    mon_res = await monitor.run(); log(f"Monitor {tf} -> {mon_res}")
                    evo_res = await evolver.run(); log(f"Evolve {tf} -> {str(evo_res)[:240]}")
                except Exception as e:
                    log(f"Loop error for {tf}: {e}", "ERROR")
            save_state(state)
            if args.once:
                break
            await asyncio.sleep(max(5, args.interval))
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log("Shutdown", "INFO")
