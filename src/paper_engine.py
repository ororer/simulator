#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
src/paper_engine.py
Mister Heavy Gamblers - Unified Trading Engine & Simulator Injector
- Mark-to-market position updates & trailing stops
- Quantitative market scanner (SMA 150 anchor, Bollinger Squeeze, RVOL)
- Monte Carlo 1,000-path scenario & probability engine
- Portfolio injector with risk constraints (max $2,500/trade)
- Rich Telegram trade alert broadcast with transparent logging
"""

import os
import sys
import json
import random
import urllib.request
import urllib.parse
from datetime import datetime
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import yfinance as yf

# Disable yfinance local SQLite caching to prevent "database is locked" errors in CI/CD
try:
    yf.set_tz_cache_location("/tmp/yf_cache")
except Exception:
    pass

# ==========================================
# PATHS & CONFIGURATION
# ==========================================
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

CUSTOM_FILE = os.path.join(DATA_DIR, "portfolio_custom.json")
SCREENER_FILE = os.path.join(DATA_DIR, "portfolio_screener.json")

MAX_ALLOCATION_PER_TRADE = 2500.0  # Max USD per position
MIN_RISK_REWARD = 1.8             # Adjusted realistic swing R:R
MAX_SECTOR_CONCENTRATION = 4      # Max open positions per sector
MONTE_CARLO_SIMS = 1000           # Simulation paths
SIMULATION_DAYS = 15              # Horizon in trading days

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
    "ROKU", "SPOT", "SQ", "AFRM", "MELI", "DASH", "SE"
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
# TELEGRAM DISPATCHER
# ==========================================
def send_telegram_message(text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[TELEGRAM] Note: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing in env.")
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
                print("[TELEGRAM] Trade alert broadcasted successfully.")
                return True
    except Exception as e:
        print(f"[TELEGRAM] Notification failed: {e}")
    return False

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
        tickers = ["^VIX", "XLY", "XLP"]
        data = yf.download(tickers, period="5d", interval="1d", auto_adjust=False, progress=False)
        if not data.empty and "Close" in data:
            closes = data["Close"]
            if "^VIX" in closes and not closes["^VIX"].dropna().empty:
                vix_val = float(closes["^VIX"].dropna().iloc[-1])
                env["vix"] = round(vix_val, 2)
                if vix_val > 25:
                    env["vix_status"] = "High Volatility (Caution)"
                elif vix_val < 15:
                    env["vix_status"] = "Complacent / Low Vol"
                else:
                    env["vix_status"] = "Normal / Balanced"

            if "XLY" in closes and "XLP" in closes:
                xly = closes["XLY"].dropna()
                xlp = closes["XLP"].dropna()
                if len(xly) >= 2 and len(xlp) >= 2:
                    ratio_now = xly.iloc[-1] / xlp.iloc[-1]
                    ratio_prev = xly.iloc[-2] / xlp.iloc[-2]
                    env["risk_sentiment"] = "Risk-On" if ratio_now >= ratio_prev else "Risk-Off / Defensive"
    except Exception as e:
        print(f"[MACRO] Breadth check note: {e}")
    return env

# ==========================================
# MONTE CARLO PROBABILITY ENGINE
# ==========================================
def run_monte_carlo(
    entry: float,
    stop_loss: float,
    take_profit: float,
    daily_vol: float,
    days: int = SIMULATION_DAYS,
    num_sims: int = MONTE_CARLO_SIMS
) -> Dict[str, float]:
    """Simulates 1,000 forward paths to calculate empirical Win Rate and Expected Value."""
    if daily_vol <= 0 or entry <= 0:
        return {"win_prob": 0.50, "loss_prob": 0.50, "ev_ratio": 1.0}

    shocks = np.random.normal(0, daily_vol, size=(num_sims, days))
    price_paths = np.zeros((num_sims, days + 1))
    price_paths[:, 0] = entry

    for t in range(1, days + 1):
        price_paths[:, t] = price_paths[:, t - 1] * np.exp(shocks[:, t - 1] - 0.5 * (daily_vol ** 2))

    tp_hits = 0
    sl_hits = 0

    for path in price_paths:
        tp_idx = np.where(path >= take_profit)[0]
        sl_idx = np.where(path <= stop_loss)[0]

        first_tp = tp_idx[0] if len(tp_idx) > 0 else 9999
        first_sl = sl_idx[0] if len(sl_idx) > 0 else 9999

        if first_tp < first_sl:
            tp_hits += 1
        elif first_sl < first_tp:
            sl_hits += 1

    decided = tp_hits + sl_hits
    win_prob = (tp_hits / decided) if decided > 0 else 0.50
    loss_prob = (sl_hits / decided) if decided > 0 else 0.50

    risk = entry - stop_loss
    reward = take_profit - entry
    r_mult = reward / risk if risk > 0 else 1.0
    ev_val = (win_prob * r_mult) - (loss_prob * 1.0)

    return {
        "win_prob": round(win_prob, 3),
        "loss_prob": round(loss_prob, 3),
        "ev_ratio": round(ev_val, 2)
    }

# ==========================================
# TECHNICAL SCANNER & SIZING
# ==========================================
def scan_and_evaluate(ticker: str) -> Optional[Dict[str, Any]]:
    """Evaluates ticker against trend rules, ATR stop, squeeze, and Monte Carlo."""
    try:
        t = yf.Ticker(ticker)
        df = t.history(period="1y", interval="1d")
        if df.empty or len(df) < 160:
            print(f"[SCAN] {ticker}: Skipped (insufficient data, rows={len(df)})")
            return None

        closes = df["Close"]
        highs = df["High"]
        lows = df["Low"]
        volumes = df["Volume"]
        curr_price = float(closes.iloc[-1])

        # 1. Trend Anchor: Price must be above SMA 150 (within 15% expansion range)
        sma_150 = float(closes.rolling(window=150).mean().iloc[-1])
        if curr_price < sma_150:
            print(f"[SCAN] {ticker}: Rejected (Below SMA 150 -> Price: {curr_price:.2f}, SMA150: {sma_150:.2f})")
            return None
        dist_sma150 = (curr_price - sma_150) / sma_150
        if dist_sma150 > 0.15:
            print(f"[SCAN] {ticker}: Rejected (Over-extended >15% from SMA 150 -> {dist_sma150*100:.1f}%)")
            return None

        # 2. ATR (14) & Volatility
        tr1 = highs - lows
        tr2 = (highs - closes.shift(1)).abs()
        tr3 = (lows - closes.shift(1)).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr_14 = float(true_range.rolling(14).mean().iloc[-1])
        daily_vol = float(closes.pct_change().dropna().tail(20).std())

        # 3. RVOL (20-day Volume)
        avg_vol = float(volumes.tail(20).mean())
        curr_vol = float(volumes.iloc[-1])
        rvol = round(curr_vol / avg_vol, 2) if avg_vol > 0 else 1.0

        # 4. Bollinger Squeeze Check
        roll_mean = closes.rolling(20).mean()
        roll_std = closes.rolling(20).std()
        bb_width = (roll_mean + 2 * roll_std - (roll_mean - 2 * roll_std)) / roll_mean
        is_squeeze = bool(bb_width.iloc[-1] <= bb_width.tail(20).dropna().min() * 1.12)

        # 5. Risk & Reward Calculation
        stop_dist = max(atr_14 * 1.5, curr_price * 0.025)
        stop_loss = round(curr_price - stop_dist, 2)
        risk = curr_price - stop_loss
        if risk <= 0:
            return None

        target_1 = round(curr_price + (risk * MIN_RISK_REWARD), 2)
        target_2 = round(curr_price + (risk * 2.8), 2)
        trailing_trigger = round(curr_price + risk, 2)

        # 6. Monte Carlo Simulation (Calibrated Threshold: Win Prob >= 48%, EV > 0.0)
        mc = run_monte_carlo(curr_price, stop_loss, target_1, daily_vol)
        if mc["win_prob"] < 0.48 or mc["ev_ratio"] <= 0.0:
            print(f"[SCAN] {ticker}: Rejected by Monte Carlo (Win: {mc['win_prob']*100:.1f}%, EV: {mc['ev_ratio']}R)")
            return None

        # Position Sizing
        shares = int(MAX_ALLOCATION_PER_TRADE // curr_price)
        if shares <= 0:
            print(f"[SCAN] {ticker}: Share price exceeds allocation limit.")
            return None
        allocated = round(shares * curr_price, 2)

        sector = "Technology"
        try:
            sector = t.info.get("sector", "Technology")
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
        print(f"[SCAN] Evaluation failed for {ticker}: {err}")
        return None

# ==========================================
# POSITION UPDATE & SIMULATOR LOGIC
# ==========================================
def process_single_portfolio(portfolio, raw_data, spy_perf, current_spy, now_dt, now_str):
    bm = portfolio.get("benchmark", {})
    if current_spy:
        if not bm.get("start_price"):
            bm["start_price"] = current_spy
        bm["current_price"] = current_spy
        start_p = bm["start_price"]
        bm["performance_pct"] = round(((current_spy - start_p) / start_p) * 100, 2)
        portfolio["benchmark"] = bm

    positions = portfolio.get("open_positions", [])
    still_open = []
    closed_trades = portfolio.get("closed_trades", [])
    cash = float(portfolio.get("cash", 10000.0))

    for pos in positions:
        tk = pos["ticker"]
        if tk not in raw_data:
            still_open.append(pos)
            continue

        df_tk = raw_data[tk].dropna()
        if len(df_tk) == 0:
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
            days_active = (now_dt - d_parsed).days
        except Exception:
            days_active = 0

        pos["days_active"] = days_active
        pos["current_price"] = latest_close
        pos["current_pnl_pct"] = round(((latest_close - entry) / entry) * 100, 2)
        pos["current_value"] = round(shares * latest_close, 2)

        # TARGET 2 HIT (Full Exit)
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

        # TARGET 1 HIT (Scale out 50%, activate trailing stop to Breakeven)
        elif latest_high >= target_1 and not is_trailing and shares >= 2:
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
            pos["stop_loss"] = entry  # Trailing stop at breakeven
            pos["trailing_active"] = True
            pos["current_value"] = round(remaining_shares * latest_close, 2)
            still_open.append(pos)
            continue

        # STOP LOSS HIT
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

        # 15-DAY TIME STOP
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
    total_perf_pct = round(((total_equity - init_cap) / init_cap) * 100, 2)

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
        print(f"[INJECT] {trade['ticker']} is already active in portfolio.")
        return False

    same_sector_count = sum(1 for p in open_pos if p.get("sector") == trade["sector"])
    if same_sector_count >= MAX_SECTOR_CONCENTRATION:
        print(f"[INJECT] Sector limit ({MAX_SECTOR_CONCENTRATION}) reached for {trade['sector']}.")
        return False

    required_cash = trade["allocated_usd"]
    if cash < required_cash:
        print(f"[INJECT] Insufficient cash for {trade['ticker']}. Required: ${required_cash}, Available: ${cash}")
        return False

    screener_port["cash"] = round(cash - required_cash, 2)
    new_pos = {
        "ticker": trade["ticker"],
        "entry_price": trade["entry_price"],
        "shares": trade["shares"],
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

    squeeze_badge = "🔥 <b>Bollinger Squeeze</b>" if trade["is_squeeze"] else "⚡ <b>Momentum Breakout</b>"
    win_pct = int(trade["win_probability"] * 100)
    msg = (
        f"🎯 <b>מהמרים כבדים | אות מסחר כמותי חדש</b>\n\n"
        f"מניה: <b>${trade['ticker']}</b> ({trade['sector']})\n"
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
        f"• כמות: <b>{trade['shares']} מניות</b> (סה\"כ: ${trade['allocated_usd']:,})\n\n"
        f"🌐 <b>סביבת שוק (Macro):</b>\n"
        f"• VIX: <code>{macro['vix']}</code> ({macro['vix_status']})\n"
        f"• סנטימנט: <code>{macro['risk_sentiment']}</code>\n"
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

    raw_data = {}
    if tickers_to_fetch:
        raw_data = yf.download(
            tickers_to_fetch,
            period="1mo",
            interval="1d",
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            threads=True
        )

    current_spy = None
    spy_perf = 0.0
    if "SPY" in raw_data:
        spy_df = raw_data["SPY"].dropna()
        if len(spy_df) > 0:
            current_spy = float(spy_df["Close"].iloc[-1])

    print("Updating Custom Portfolio...")
    updated_custom = process_single_portfolio(custom_port, raw_data, spy_perf, current_spy, now_dt, now_str)
    save_portfolio(CUSTOM_FILE, updated_custom)

    print("Updating Screener Portfolio...")
    updated_screener = process_single_portfolio(screener_port, raw_data, spy_perf, current_spy, now_dt, now_str)

    # 2. Market Breadth & Macro Assessment
    macro = get_macro_environment()
    print(f"[MACRO] VIX: {macro['vix']} ({macro['vix_status']}) | Sentiment: {macro['risk_sentiment']}")

    # 3. Scan & Inject Candidate (Quantitative & Monte Carlo Engine)
    candidates = []
    shuffled_pool = SCAN_UNIVERSE.copy()
    random.shuffle(shuffled_pool)

    for ticker in shuffled_pool:
        setup = scan_and_evaluate(ticker)
        if setup:
            print(f"[MATCH] Qualified candidate: {ticker} (Win Rate: {setup['win_probability']*100:.1f}%)")
            candidates.append(setup)
            if len(candidates) >= 1:
                break

    if candidates:
        inject_candidate_trade(candidates[0], updated_screener, now_str, macro)
    else:
        print("[SCAN] No candidates passed the calibrated criteria in this run.")

    # Re-save Screener Portfolio after possible injection
    save_portfolio(SCREENER_FILE, updated_screener)
    print("Both portfolios updated successfully.")

if __name__ == "__main__":
    update_all_portfolios()
