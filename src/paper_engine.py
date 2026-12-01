#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
src/paper_engine.py
Mister Heavy Gamblers - Unified Trading Engine & Simulator Injector
- Position management (Mark-to-market, ATR stop, trailing stop, 15-day time stop)
- Single-share protection on Target 1 (Breakeven lock)
- Quantitative scanner (SMA 150 anchor, Bollinger Squeeze, RVOL)
- Vectorized Monte Carlo simulation engine (1,000 paths, EV optimization)
- MultiIndex yfinance data normalizer
- Concurrency-safe Yahoo Finance integration (SQLite lock mitigation)
- HTML-sanitized Telegram broadcasting
"""

import os
import sys
import json
import html
import urllib.request
import urllib.parse
from datetime import datetime
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import yfinance as yf

# Mitigate yfinance SQLite cache concurrency locks in runner environments
try:
    yf.set_tz_cache_location("/tmp/yf_cache")
except Exception:
    pass

# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

CUSTOM_FILE = os.path.join(DATA_DIR, "portfolio_custom.json")
SCREENER_FILE = os.path.join(DATA_DIR, "portfolio_screener.json")

MAX_ALLOCATION_PER_TRADE = 2500.0  # Max USD allocated per position
MIN_RISK_REWARD = 1.8             # Target Risk-to-Reward ratio
MAX_SECTOR_CONCENTRATION = 4      # Max active positions per sector
MONTE_CARLO_SIMS = 1000           # Number of simulation paths
SIMULATION_DAYS = 15              # Trade horizon in days

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "6289180600")

DEFAULT_PORTFOLIO = {
    "cash": 10000.0,
    "initial_capital": 10000.0,
    "total_equity": 10000.0,
    "total_performance_pct": 0.0,
    "open_positions": [],
    "closed_trades": [],
    "benchmark": {
        "start_price": None,
        "current_price": None,
        "performance_pct": 0.0
    }
}

SCAN_UNIVERSE = [
    "AAPL", "NVDA", "MSFT", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD",
    "PLTR", "ARM", "NET", "CRWD", "PANW", "SHOP", "NOW", "SNOW", "UBER",
    "COIN", "MSTR", "SMCI", "APP", "CELH", "ANET", "DECK", "ONON", "CAVA",
    "ROKU", "SPOT", "AFRM", "MELI", "DASH", "SE"
]

# ==========================================
# FILE I/O
# ==========================================
def load_portfolio(filepath: str) -> Dict[str, Any]:
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[ENGINE] Error loading {filepath}: {e}")
    return DEFAULT_PORTFOLIO.copy()

def save_portfolio(filepath: str, data: Dict[str, Any]):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# ==========================================
# TELEGRAM DISPATCHER (HTML-SANITIZED)
# ==========================================
def send_telegram_message(text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TELEGRAM] Note: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not provided.")
        print(text)
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }

    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            if resp.status == 200:
                print("[TELEGRAM] Message dispatched successfully.")
                return True
    except Exception as e:
        print(f"[TELEGRAM] Dispatch failed: {e}")
    return False

# ==========================================
# YFINANCE DATA NORMALIZER
# ==========================================
def extract_ticker_df(raw_data: Any, ticker: str) -> Optional[pd.DataFrame]:
    """Safely extracts a clean single-ticker DataFrame from yf.download results."""
    if raw_data is None or len(raw_data) == 0:
        return None
    try:
        if isinstance(raw_data.columns, pd.MultiIndex):
            lvl0 = raw_data.columns.get_level_values(0)
            lvl1 = raw_data.columns.get_level_values(1)
            if ticker in lvl0:
                df = raw_data[ticker].copy()
                return df.dropna(how="all")
            elif ticker in lvl1:
                df = raw_data.xs(ticker, axis=1, level=1).copy()
                return df.dropna(how="all")
            return None
        else:
            if ticker in raw_data:
                return raw_data[[ticker]].dropna()
            elif "Close" in raw_data:
                return raw_data.copy().dropna(how="all")
    except Exception as e:
        print(f"[DATA] Error extracting {ticker}: {e}")
    return None

# ==========================================
# MARKET BREADTH & MACRO
# ==========================================
def get_macro_environment() -> Dict[str, Any]:
    env = {
        "vix": 18.0,
        "vix_status": "Neutral",
        "risk_sentiment": "Risk-On"
    }
    try:
        data = yf.download(
            ["^VIX", "XLY", "XLP"],
            period="1mo",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False
        )

        if data is not None and not data.empty:
            vix_df = extract_ticker_df(data, "^VIX")
            if vix_df is not None and "Close" in vix_df:
                vix_closes = vix_df["Close"].dropna()
                if not vix_closes.empty:
                    vix_val = float(vix_closes.iloc[-1])
                    env["vix"] = round(vix_val, 2)
                    if vix_val > 25.0:
                        env["vix_status"] = "High Volatility (Caution)"
                    elif vix_val < 15.0:
                        env["vix_status"] = "Complacent / Low Vol"
                    else:
                        env["vix_status"] = "Normal / Balanced"

            xly_df = extract_ticker_df(data, "XLY")
            xlp_df = extract_ticker_df(data, "XLP")
            if xly_df is not None and xlp_df is not None and "Close" in xly_df and "Close" in xlp_df:
                aligned = pd.concat([xly_df["Close"], xlp_df["Close"]], axis=1).dropna()
                if len(aligned) >= 2:
                    ratio_now = float(aligned.iloc[-1, 0] / aligned.iloc[-1, 1])
                    ratio_prev = float(aligned.iloc[-2, 0] / aligned.iloc[-2, 1])
                    env["risk_sentiment"] = "Risk-On" if ratio_now >= ratio_prev else "Risk-Off / Defensive"
    except Exception as e:
        print(f"[MACRO] Assessment note: {e}")
    return env

# ==========================================
# VECTORIZED MONTE CARLO ENGINE
# ==========================================
def run_monte_carlo(
    entry: float,
    stop_loss: float,
    take_profit: float,
    daily_vol: float,
    days: int = SIMULATION_DAYS,
    num_sims: int = MONTE_CARLO_SIMS
) -> Dict[str, float]:
    """Runs vectorized Geometric Brownian Motion paths to determine empirical Win Rate and EV."""
    if daily_vol <= 0 or entry <= 0 or stop_loss >= entry or take_profit <= entry:
        return {"win_prob": 0.0, "loss_prob": 1.0, "ev_ratio": -1.0}

    np.random.seed(42)
    shocks = np.random.normal(0.0, daily_vol, size=(num_sims, days))
    log_returns = shocks - 0.5 * (daily_vol ** 2)
    cum_returns = np.cumsum(log_returns, axis=1)

    price_paths = np.hstack([np.full((num_sims, 1), entry), entry * np.exp(cum_returns)])

    tp_mask = price_paths >= take_profit
    sl_mask = price_paths <= stop_loss

    tp_hits_day = np.where(tp_mask.any(axis=1), np.argmax(tp_mask, axis=1), 9999)
    sl_hits_day = np.where(sl_mask.any(axis=1), np.argmax(sl_mask, axis=1), 9999)

    win_count = float(np.sum(tp_hits_day < sl_hits_day))
    loss_count = float(np.sum(sl_hits_day < tp_hits_day))

    # Resolve undecided paths at Day 15 close
    final_prices = price_paths[:, -1]
    undecided_indices = np.where((tp_hits_day == 9999) & (sl_hits_day == 9999))[0]
    for idx in undecided_indices:
        if final_prices[idx] > entry:
            win_count += 0.5
        else:
            loss_count += 0.5

    win_prob = win_count / num_sims
    loss_prob = loss_count / num_sims

    risk_per_share = entry - stop_loss
    reward_per_share = take_profit - entry
    r_multiple = reward_per_share / risk_per_share if risk_per_share > 0 else 1.0

    ev = (win_prob * r_multiple) - (loss_prob * 1.0)

    return {
        "win_prob": round(float(win_prob), 3),
        "loss_prob": round(float(loss_prob), 3),
        "ev_ratio": round(float(ev), 2)
    }

# ==========================================
# TECHNICAL SCANNER & SIZING
# ==========================================
def scan_and_evaluate(ticker: str) -> Optional[Dict[str, Any]]:
    try:
        t = yf.Ticker(ticker)
        df = t.history(period="1y", interval="1d")
        if df is None or df.empty:
            print(f"[SCAN] {ticker}: Skipped (empty dataset)")
            return None

        df = df.dropna(subset=["Close", "High", "Low", "Volume"])
        if len(df) < 160:
            print(f"[SCAN] {ticker}: Skipped (insufficient bars: {len(df)})")
            return None

        closes = df["Close"]
        highs = df["High"]
        lows = df["Low"]
        volumes = df["Volume"]

        curr_price = float(closes.iloc[-1])
        if pd.isna(curr_price) or curr_price <= 0:
            return None

        # 1. SMA 150 Trend Anchor (Must be above SMA 150, maximum 15% extension)
        sma_150_series = closes.rolling(window=150).mean().dropna()
        if sma_150_series.empty:
            return None
        sma_150 = float(sma_150_series.iloc[-1])

        if curr_price < sma_150:
            print(f"[SCAN] {ticker}: Rejected (Below SMA 150 -> Price: {curr_price:.2f}, SMA150: {sma_150:.2f})")
            return None

        dist_sma150 = (curr_price - sma_150) / sma_150
        if dist_sma150 > 0.15:
            print(f"[SCAN] {ticker}: Rejected (Over-extended >15% from SMA 150 -> {dist_sma150*100:.1f}%)")
            return None

        # 2. ATR (14) & Daily Volatility
        tr1 = highs - lows
        tr2 = (highs - closes.shift(1)).abs()
        tr3 = (lows - closes.shift(1)).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_14 = float(true_range.rolling(14).mean().dropna().iloc[-1])
        daily_vol = float(closes.pct_change().dropna().tail(20).std())

        if pd.isna(atr_14) or pd.isna(daily_vol) or daily_vol <= 0:
            return None

        # 3. RVOL (Relative Volume against prior 20-day mean)
        prior_vol_mean = float(volumes.iloc[-21:-1].mean()) if len(volumes) >= 21 else float(volumes.mean())
        curr_vol = float(volumes.iloc[-1])
        rvol = round(curr_vol / prior_vol_mean, 2) if prior_vol_mean > 0 else 1.0

        # 4. Bollinger Squeeze Check
        roll_mean = closes.rolling(20).mean()
        roll_std = closes.rolling(20).std()
        bb_width = (4 * roll_std) / roll_mean
        recent_widths = bb_width.tail(20).dropna()
        is_squeeze = bool(bb_width.iloc[-1] <= recent_widths.min() * 1.15) if not recent_widths.empty else False

        # 5. Risk Definition
        stop_dist = max(atr_14 * 1.5, curr_price * 0.025)
        stop_loss = round(curr_price - stop_dist, 2)
        risk = curr_price - stop_loss
        if risk <= 0:
            return None

        target_1 = round(curr_price + (risk * MIN_RISK_REWARD), 2)
        target_2 = round(curr_price + (risk * 2.8), 2)
        trailing_trigger = round(curr_price + risk, 2)

        # 6. Monte Carlo Verification
        mc = run_monte_carlo(curr_price, stop_loss, target_1, daily_vol)
        neutral_threshold = 1.0 / (1.0 + MIN_RISK_REWARD)  # ~35.7% for 1:1.8

        if mc["win_prob"] < neutral_threshold or mc["ev_ratio"] <= 0.01:
            print(f"[SCAN] {ticker}: Rejected by Monte Carlo (Win: {mc['win_prob']*100:.1f}%, EV: {mc['ev_ratio']}R)")
            return None

        # Position Sizing against max allocation
        shares = int(MAX_ALLOCATION_PER_TRADE // curr_price)
        if shares <= 0:
            print(f"[SCAN] {ticker}: Share price (${curr_price}) exceeds max trade budget (${MAX_ALLOCATION_PER_TRADE})")
            return None
        allocated = round(shares * curr_price, 2)

        sector = "Technology"
        try:
            raw_sector = t.info.get("sector")
            if raw_sector:
                sector = str(raw_sector)
        except Exception:
            pass

        return {
            "ticker": ticker,
            "entry_price": round(curr_price, 2),
            "stop_loss": stop_loss,
            "target_1": target_1,
            "target_2": target_2,
            "trailing_trigger": trailing_trigger,
            "shares": shares,
            "allocated_usd": allocated,
            "win_probability": mc["win_prob"],
            "expected_value": mc["ev_ratio"],
            "rvol": rvol,
            "is_squeeze": is_squeeze,
            "sma_150": round(sma_150, 2),
            "sector": sector
        }
    except Exception as err:
        print(f"[SCAN] {ticker} evaluation exception: {err}")
        return None

# ==========================================
# POSITION UPDATE ENGINE
# ==========================================
def process_single_portfolio(portfolio: Dict[str, Any], raw_data: Any, current_spy: Optional[float], now_dt: datetime, now_str: str) -> Dict[str, Any]:
    bm = portfolio.get("benchmark", {})
    if current_spy:
        if not bm.get("start_price"):
            bm["start_price"] = current_spy
        bm["current_price"] = current_spy
        start_p = float(bm["start_price"])
        if start_p > 0:
            bm["performance_pct"] = round(((current_spy - start_p) / start_p) * 100, 2)
        portfolio["benchmark"] = bm

    positions = portfolio.get("open_positions", [])
    still_open = []
    closed_trades = portfolio.get("closed_trades", [])
    cash = float(portfolio.get("cash", 10000.0))

    for pos in positions:
        tk = pos["ticker"]
        df_tk = extract_ticker_df(raw_data, tk)
        if df_tk is None or len(df_tk) == 0:
            still_open.append(pos)
            continue

        latest_close = float(df_tk["Close"].iloc[-1])
        latest_high = float(df_tk["High"].iloc[-1])
        latest_low = float(df_tk["Low"].iloc[-1])

        entry = float(pos["entry_price"])
        shares = int(pos["shares"])
        stop_loss = float(pos["stop_loss"])
        target_1 = float(pos["target_1"])
        target_2 = float(pos.get("target_2", target_1 * 1.08))
        is_trailing = bool(pos.get("trailing_active", False))

        opened_at_str = pos.get("opened_at", now_str)
        try:
            d_parsed = datetime.strptime(opened_at_str, "%d/%m/%Y")
        except Exception:
            try:
                d_parsed = datetime.strptime(opened_at_str, "%Y-%m-%d")
            except Exception:
                d_parsed = now_dt
        days_active = (now_dt - d_parsed).days

        pos["days_active"] = days_active
        pos["current_price"] = latest_close
        pos["current_pnl_pct"] = round(((latest_close - entry) / entry) * 100, 2)
        pos["current_value"] = round(shares * latest_close, 2)

        # 1. Target 2 Hit (Full Exit)
        if latest_high >= target_2:
            pnl = (target_2 - entry) * shares
            cash += shares * target_2
            closed_trades.append({
                "ticker": tk,
                "entry_price": entry,
                "exit_price": target_2,
                "shares": shares,
                "pnl": round(pnl, 2),
                "pnl_pct": round(((target_2 - entry) / entry) * 100, 2),
                "reason": "TARGET_2",
                "opened_at": opened_at_str,
                "closed_at": now_str
            })
            continue

        # 2. Target 1 Hit
        elif latest_high >= target_1 and not is_trailing:
            if shares >= 2:
                half_shares = shares // 2
                remaining_shares = shares - half_shares
                cash += half_shares * target_1
                pnl_half = (target_1 - entry) * half_shares

                closed_trades.append({
                    "ticker": tk,
                    "entry_price": entry,
                    "exit_price": target_1,
                    "shares": half_shares,
                    "pnl": round(pnl_half, 2),
                    "pnl_pct": round(((target_1 - entry) / entry) * 100, 2),
                    "reason": "TARGET_1_HALF",
                    "opened_at": opened_at_str,
                    "closed_at": now_str
                })

                pos["shares"] = remaining_shares
                pos["stop_loss"] = entry  # Trailing stop to breakeven
                pos["trailing_active"] = True
                pos["current_value"] = round(remaining_shares * latest_close, 2)
                still_open.append(pos)
                continue
            else:
                # Single-share protection: Lock in Breakeven Stop
                pos["stop_loss"] = entry
                pos["trailing_active"] = True
                still_open.append(pos)
                continue

        # 3. Stop Loss Hit
        elif latest_low <= stop_loss:
            pnl = (stop_loss - entry) * shares
            cash += shares * stop_loss
            closed_trades.append({
                "ticker": tk,
                "entry_price": entry,
                "exit_price": stop_loss,
                "shares": shares,
                "pnl": round(pnl, 2),
                "pnl_pct": round(((stop_loss - entry) / entry) * 100, 2),
                "reason": "STOP_LOSS",
                "opened_at": opened_at_str,
                "closed_at": now_str
            })
            continue

        # 4. 15-Day Time Stop
        elif days_active >= 15:
            pnl = (latest_close - entry) * shares
            cash += shares * latest_close
            closed_trades.append({
                "ticker": tk,
                "entry_price": entry,
                "exit_price": latest_close,
                "shares": shares,
                "pnl": round(pnl, 2),
                "pnl_pct": round(((latest_close - entry) / entry) * 100, 2),
                "reason": "TIME_STOP_EXPIRED",
                "opened_at": opened_at_str,
                "closed_at": now_str
            })
            continue

        still_open.append(pos)

    portfolio["cash"] = round(cash, 2)
    portfolio["open_positions"] = still_open
    portfolio["closed_trades"] = closed_trades

    positions_value = sum([p["current_value"] for p in still_open])
    total_equity = round(cash + positions_value, 2)
    init_cap = float(portfolio.get("initial_capital", 10000.0))
    total_perf_pct = round(((total_equity - init_cap) / init_cap) * 100, 2) if init_cap > 0 else 0.0

    portfolio["total_equity"] = total_equity
    portfolio["total_performance_pct"] = total_perf_pct
    portfolio["last_updated"] = now_str
    return portfolio

# ==========================================
# INJECTION & TELEGRAM BROADCAST
# ==========================================
def inject_candidate_trade(trade: Dict[str, Any], screener_port: Dict[str, Any], now_str: str, macro: Dict[str, Any]) -> bool:
    open_pos = screener_port.get("open_positions", [])
    cash = float(screener_port.get("cash", 0.0))

    if any(p.get("ticker") == trade["ticker"] for p in open_pos):
        print(f"[INJECT] {trade['ticker']} is already active. Skipping.")
        return False

    same_sector_count = sum(1 for p in open_pos if p.get("sector") == trade["sector"])
    if same_sector_count >= MAX_SECTOR_CONCENTRATION:
        print(f"[INJECT] Sector limit ({MAX_SECTOR_CONCENTRATION}) reached for {trade['sector']}.")
        return False

    available_budget = min(MAX_ALLOCATION_PER_TRADE, cash)
    shares = int(available_budget // trade["entry_price"])
    if shares <= 0:
        print(f"[INJECT] Insufficient cash for {trade['ticker']}. Cash: ${cash:.2f}, Price: ${trade['entry_price']:.2f}")
        return False

    required_cash = round(shares * trade["entry_price"], 2)
    screener_port["cash"] = round(cash - required_cash, 2)

    new_pos = {
        "ticker": trade["ticker"],
        "entry_price": trade["entry_price"],
        "shares": shares,
        "stop_loss": trade["stop_loss"],
        "target_1": trade["target_1"],
        "target_2": trade["target_2"],
        "trailing_active": False,
        "trailing_trigger": trade["trailing_trigger"],
        "win_probability": trade["win_probability"],
        "expected_value": trade["expected_value"],
        "rvol": trade["rvol"],
        "sector": trade["sector"],
        "opened_at": now_str,
        "days_active": 0,
        "current_price": trade["entry_price"],
        "current_pnl_pct": 0.0,
        "current_value": required_cash
    }
    open_pos.append(new_pos)
    screener_port["open_positions"] = open_pos

    # Build Sanitized HTML Card
    safe_ticker = html.escape(str(trade["ticker"]))
    safe_sector = html.escape(str(trade["sector"]))
    safe_sentiment = html.escape(str(macro["risk_sentiment"]))
    safe_vix_status = html.escape(str(macro["vix_status"]))

    squeeze_badge = "🔥 <b>Bollinger Squeeze</b>" if trade["is_squeeze"] else "⚡ <b>Momentum Breakout</b>"
    win_pct = int(trade["win_probability"] * 100)

    msg = (
        f"🎯 <b>מהמרים כבדים | אות מסחר כמותי חדש</b>\n\n"
        f"מניה: <b>${safe_ticker}</b> ({safe_sector})\n"
        f"מצב טכני: {squeeze_badge} | RVOL: <code>{trade['rvol']}x</code>\n\n"
        f"📊 <b>תוכנית פעולה וניהול סיכונים:</b>\n"
        f"• כניסה: <b>${trade['entry_price']}</b>\n"
        f"• יעד 1 (1:{MIN_RISK_REWARD:.1f}): <b>${trade['target_1']}</b>\n"
        f"• יעד 2 (פיבונאצ'י): <b>${trade['target_2']}</b>\n"
        f"• סטופ-לוס (ATR): <b>${trade['stop_loss']}</b>\n"
        f"• טריילינג סטופ מופעל ב: <b>${trade['trailing_trigger']}</b>\n\n"
        f"🎲 <b>מנוע הסתברות (Monte Carlo 1,000 הרצות):</b>\n"
        f"• הסתברות למימוש יעד: <b>{win_pct}%</b>\n"
        f"• תוחלת מתמטית (EV): <b>+{trade['expected_value']}R</b>\n\n"
        f"💼 <b>הקצאת תיק:</b>\n"
        f"• כמות: <b>{shares} מניות</b> (סה\"כ: ${required_cash:,})\n\n"
        f"🌐 <b>סביבת שוק (Macro):</b>\n"
        f"• VIX: <code>{macro['vix']}</code> ({safe_vix_status})\n"
        f"• סנטימנט: <code>{safe_sentiment}</code>\n"
        f"• עוגן מגמה: מחיר מעל SMA 150 (${trade['sma_150']})\n\n"
        f"<i>העסקה נרשמה אוטומטית בסימולטור. מעקב שוטף פעיל.</i>"
    )
    send_telegram_message(msg)
    print(f"[INJECT] Trade ${trade['ticker']} added and broadcasted.")
    return True

# ==========================================
# MAIN EXECUTION ENTRYPOINT
# ==========================================
def update_all_portfolios():
    custom_port = load_portfolio(CUSTOM_FILE)
    screener_port = load_portfolio(SCREENER_FILE)

    now_dt = datetime.now()
    now_str = now_dt.strftime("%d/%m/%Y")

    # 1. Update Existing Open Positions
    all_positions = custom_port.get("open_positions", []) + screener_port.get("open_positions", [])
    tickers_to_fetch = list(set([p["ticker"] for p in all_positions] + ["SPY"]))

    raw_data = None
    if tickers_to_fetch:
        try:
            raw_data = yf.download(
                tickers_to_fetch,
                period="1mo",
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False
            )
        except Exception as e:
            print(f"[DATA] Download exception: {e}")

    # Normalized SPY benchmark price extraction
    current_spy = None
    if raw_data is not None:
        spy_df = extract_ticker_df(raw_data, "SPY")
        if spy_df is not None and not spy_df.empty and "Close" in spy_df:
            spy_closes = spy_df["Close"].dropna()
            if not spy_closes.empty:
                current_spy = float(spy_closes.iloc[-1])

    print("Updating Custom Portfolio...")
    updated_custom = process_single_portfolio(custom_port, raw_data, current_spy, now_dt, now_str)
    save_portfolio(CUSTOM_FILE, updated_custom)

    print("Updating Screener Portfolio...")
    updated_screener = process_single_portfolio(screener_port, raw_data, current_spy, now_dt, now_str)

    # 2. Macro Assessment
    macro = get_macro_environment()
    print(f"[MACRO] VIX: {macro['vix']} ({macro['vix_status']}) | Sentiment: {macro['risk_sentiment']}")

    # 3. Scan & Select Best Setup by Expected Value
    qualified_candidates = []
    for ticker in SCAN_UNIVERSE:
        setup = scan_and_evaluate(ticker)
        if setup:
            print(f"[QUALIFIED] {ticker} | Win Rate: {setup['win_probability']*100:.1f}% | EV: +{setup['expected_value']}R")
            qualified_candidates.append(setup)

    if qualified_candidates:
        # Pick the single highest EV trade
        qualified_candidates.sort(key=lambda x: x["expected_value"], reverse=True)
        best_candidate = qualified_candidates[0]
        print(f"[MATCH] Best Candidate Selected: {best_candidate['ticker']} (EV: +{best_candidate['expected_value']}R)")
        inject_candidate_trade(best_candidate, updated_screener, now_str, macro)
    else:
        print("[SCAN] No candidates passed all technical & Monte Carlo criteria.")

    save_portfolio(SCREENER_FILE, updated_screener)
    print("Both portfolios updated successfully.")

if __name__ == "__main__":
    update_all_portfolios()
