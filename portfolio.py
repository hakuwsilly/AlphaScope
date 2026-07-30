"""
持仓跟踪与多信号退出建议 (Portfolio Manager)
============================================
参照机构:
  - Citadel 多层退出确认（多信号并行触发）
  - Two Sigma 信号半衰期（AR(1) 自相关估算）
  - AQR 移动止损（Chandelier Exit 改良）
  - Bridgewater 宏观状态切换（regime flip → 强制退出）

存储:
  本地 JSON: .cache/portfolio.json（无外部依赖，跨会话持久化）
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

_PORTFOLIO_PATH = os.path.join(os.path.dirname(__file__), ".cache", "portfolio.json")


# ─────────────────────── 存储层 ───────────────────────
def _ensure_dir() -> None:
    os.makedirs(os.path.dirname(_PORTFOLIO_PATH), exist_ok=True)


def load_portfolio() -> List[Dict]:
    """加载所有持仓记录（含已平仓）。"""
    if not os.path.exists(_PORTFOLIO_PATH):
        return []
    try:
        with open(_PORTFOLIO_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("positions", [])
    except Exception:
        return []


def save_portfolio(positions: List[Dict]) -> None:
    _ensure_dir()
    with open(_PORTFOLIO_PATH, "w", encoding="utf-8") as f:
        json.dump({"positions": positions}, f, indent=2, ensure_ascii=False)


def add_position(
    ticker: str,
    entry_date: str,
    entry_price: float,
    allocation_pct: float,
    shares: float = 0.0,
    notes: str = "",
    entry_score: Optional[float] = None,
    entry_macro_beta: Optional[float] = None,
) -> str:
    positions = load_portfolio()
    # 防重复点击：同 ticker + entry_date + open 状态且 10 秒内创建 → 直接返回已有 id
    _now = datetime.now()
    for _p in positions:
        if (
            _p["ticker"] == ticker.upper()
            and _p.get("entry_date") == entry_date
            and _p.get("status") == "open"
        ):
            try:
                _created = datetime.fromisoformat(_p["created_at"])
                if (_now - _created).total_seconds() < 10:
                    return _p["id"]
            except Exception:
                pass
    pid = f"{ticker.upper()}-{entry_date}-{int(datetime.now().timestamp() * 1000)}"
    positions.append({
        "id": pid,
        "ticker": ticker.upper(),
        "entry_date": entry_date,
        "entry_price": float(entry_price),
        "shares": float(shares),
        "allocation_pct": float(allocation_pct),
        "notes": notes,
        "status": "open",
        "entry_score": entry_score,
        "entry_macro_beta": entry_macro_beta,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    })
    save_portfolio(positions)
    return pid


def close_position(pid: str, exit_price: float, exit_date: str) -> None:
    positions = load_portfolio()
    for p in positions:
        if p["id"] == pid and p["status"] == "open":
            p["status"] = "closed"
            p["exit_price"] = float(exit_price)
            p["exit_date"] = exit_date
            entry = float(p["entry_price"])
            p["realized_pnl_pct"] = (exit_price - entry) / entry * 100.0 if entry > 0 else 0.0
            break
    save_portfolio(positions)


def delete_position(pid: str) -> None:
    save_portfolio([p for p in load_portfolio() if p["id"] != pid])


def reopen_position(pid: str) -> None:
    """将已平仓记录恢复为开仓状态（清除平仓字段）。"""
    positions = load_portfolio()
    for p in positions:
        if p["id"] == pid and p.get("status") == "closed":
            p["status"] = "open"
            p.pop("exit_price", None)
            p.pop("exit_date", None)
            p.pop("realized_pnl_pct", None)
            break
    save_portfolio(positions)


def update_position(pid: str, **kwargs) -> None:
    """更新已有持仓字段（id / ticker / status / created_at 不允许修改）。"""
    _immutable = {"id", "ticker", "status", "created_at"}
    positions = load_portfolio()
    for p in positions:
        if p["id"] == pid:
            for k, v in kwargs.items():
                if k not in _immutable:
                    p[k] = v
            break
    save_portfolio(positions)


def open_positions() -> List[Dict]:
    return [p for p in load_portfolio() if p.get("status") == "open"]


def closed_positions() -> List[Dict]:
    return [p for p in load_portfolio() if p.get("status") == "closed"]


# ─────────────────────── 评估层 ───────────────────────
def _signal_halflife(close: pd.Series, lookback: int = 120) -> int:
    """
    动量信号半衰期 (AR(1) 自相关):
      ρ = autocorr(ret_daily, lag=1)
      halflife = log(0.5) / log(|ρ|)    (clip 到 5–30 天)
    ρ ≤ 0   → 均值回归 / 噪声 → 返回 7（保守短线下限，避免武断早退）
    ρ ≥ 0.99 → 强持续趋势 → 返回 30
    """
    if len(close) < 30:
        return 7
    ret = close.pct_change().tail(lookback).dropna()
    if len(ret) < 20:
        return 7
    rho = ret.autocorr(lag=1)
    if rho is None or pd.isna(rho) or rho <= 0:
        return 7
    if rho >= 0.99:
        return 30
    hl = float(np.log(0.5) / np.log(abs(float(rho))))
    return int(np.clip(hl, 5, 30))


def _trailing_stop(
    close: pd.Series,
    entry_price: float,
    entry_ts: pd.Timestamp,
    atr: pd.Series,
    multiplier: float = 2.0,
    hard_floor_pct: float = 0.88,
) -> float:
    """
    Chandelier Exit 改良版移动止损:
      trailing = max(close_since_entry) - multiplier × ATR
      硬地板 = entry_price × hard_floor_pct  (防止 ATR 异常)
    """
    if close.empty:
        return entry_price * hard_floor_pct
    try:
        since = close[close.index >= entry_ts]
        if since.empty:
            since = close.tail(1)
    except Exception:
        since = close.tail(1)
    highest = float(since.max())
    latest_atr = float(atr.iloc[-1]) if (not atr.empty and pd.notna(atr.iloc[-1])) else entry_price * 0.02
    trailing = highest - multiplier * latest_atr
    return max(trailing, entry_price * hard_floor_pct)


def evaluate_position(
    pos: Dict,
    price_data: Dict[str, pd.DataFrame],
    current_scores: Optional[Dict[str, float]] = None,
    current_macro_beta: Optional[float] = None,
) -> Dict:
    """
    多信号持仓评估（Citadel 风格）。
    返回字段（用于 UI 展示）:
      current_price, pnl_pct, pnl_abs, days_held, halflife,
      trailing_stop, dist_to_stop_pct, current_score, score_delta,
      signals(dict), action, action_reason
    action ∈ {HOLD, REDUCE, EXIT, NO_DATA}
    """
    from scoring import compute_atr

    ticker = pos["ticker"]
    entry_price = float(pos["entry_price"])
    entry_date = pos["entry_date"]

    result: Dict = {
        "id": pos.get("id", ""),
        "ticker": ticker,
        "entry_price": entry_price,
        "entry_date": entry_date,
        "allocation_pct": float(pos.get("allocation_pct", 0)),
        "shares": float(pos.get("shares", 0)),
        "notes": pos.get("notes", ""),
    }

    if ticker not in price_data:
        result.update({
            "current_price": None, "pnl_pct": None, "pnl_abs": None,
            "days_held": None, "halflife": None,
            "trailing_stop": None, "dist_to_stop_pct": None,
            "current_score": None, "entry_score": pos.get("entry_score"),
            "score_delta": None,
            "current_macro_beta": current_macro_beta,
            "entry_macro_beta": pos.get("entry_macro_beta"),
            "signals": {},
            "action": "NO_DATA",
            "action_reason": "⚠️ 该股不在本次扫描池中，无实时价格数据",
        })
        return result

    df = price_data[ticker]
    close = df["Close"].squeeze() if isinstance(df["Close"], pd.DataFrame) else df["Close"]
    if close.empty:
        result.update({"action": "NO_DATA", "action_reason": "价格序列为空", "signals": {}})
        return result

    current = float(close.iloc[-1])
    pnl_pct = (current - entry_price) / entry_price * 100.0 if entry_price > 0 else 0.0

    try:
        entry_ts = pd.Timestamp(entry_date)
    except Exception:
        entry_ts = close.index[-1]

    try:
        days_held = int((close.index[-1] - entry_ts).days)
    except Exception:
        days_held = 0
    days_held = max(days_held, 0)

    atr_series = compute_atr(df, 14)
    stop = _trailing_stop(close, entry_price, entry_ts, atr_series, multiplier=2.0)
    halflife = _signal_halflife(close)
    dist_to_stop_pct = (current - stop) / current * 100.0 if current > 0 else 0.0

    cur_score = current_scores.get(ticker) if current_scores else None
    entry_score = pos.get("entry_score")
    if cur_score is not None and entry_score is not None:
        score_delta = float(cur_score) - float(entry_score)
    else:
        score_delta = None

    entry_macro = pos.get("entry_macro_beta")
    macro_flip = (
        current_macro_beta is not None
        and entry_macro is not None
        and float(entry_macro) > 0
        and float(current_macro_beta) <= 0
    )

    # ── 信号采集 ──
    # time_exceeded 和 time_warning 是互斥的两个阶段（不会同时触发）:
    #   阶段 1 (REDUCE 观察): 1.5×halflife < days ≤ 3×halflife
    #   阶段 2 (EXIT 强制):   days > 3×halflife
    signals = {
        "price_hit_stop":   current <= stop,
        "macro_flip":       bool(macro_flip),
        "score_crash":      (score_delta is not None and score_delta < -20),
        "score_weak":       (score_delta is not None and -20 <= score_delta < -10),
        "time_exceeded":    days_held > 3 * halflife,
        "time_warning":     halflife * 1.5 < days_held <= halflife * 3,
        "big_profit":       pnl_pct >= 15.0,
        "big_loss":         pnl_pct <= -8.0,
    }

    exit_votes = sum([
        signals["price_hit_stop"],
        signals["macro_flip"],
        signals["score_crash"],
        signals["time_exceeded"],
        signals["big_loss"],
    ])
    reduce_votes = sum([
        signals["score_weak"],
        signals["time_warning"],
        signals["big_profit"],
    ])

    reasons: List[str] = []
    if exit_votes >= 1:
        action = "EXIT"
        if signals["price_hit_stop"]:
            reasons.append(f"💥 触及移动止损 ${stop:.2f}（当前 ${current:.2f}）")
        if signals["macro_flip"]:
            reasons.append(
                f"🌪 宏观风险分翻负（入场 {entry_macro:+.2f} → 当前 {current_macro_beta:+.2f}）"
            )
        if signals["score_crash"]:
            reasons.append(
                f"📉 评分骤降 {score_delta:+.1f}（入场 {entry_score:.0f} → 当前 {cur_score:.0f}）"
            )
        if signals["time_exceeded"]:
            reasons.append(f"⏰ 持仓 {days_held} 天 > 3 × 信号半衰期 {halflife} 天（信号已彻底衰退）")
        if signals["big_loss"]:
            reasons.append(f"🛑 亏损 {pnl_pct:.1f}% 触发 -8% 硬止损")
    elif reduce_votes >= 1:
        action = "REDUCE"
        if signals["big_profit"]:
            reasons.append(f"🎯 盈利 {pnl_pct:+.1f}%，建议减半锁定利润")
        if signals["score_weak"]:
            reasons.append(
                f"⚠️ 评分下滑 {score_delta:+.1f}"
                + (f"（{entry_score:.0f} → {cur_score:.0f}）" if entry_score else "")
            )
        if signals["time_warning"]:
            reasons.append(f"🕐 持仓 {days_held} 天已超 1.5× 信号半衰期 {halflife} 天（建议减仓观察）")
    else:
        action = "HOLD"
        reasons.append(f"✅ 所有退出信号未触发，距止损 {dist_to_stop_pct:.1f}%")

    result.update({
        "current_price":       current,
        "pnl_pct":             pnl_pct,
        "pnl_abs":             current - entry_price,
        "days_held":           days_held,
        "halflife":            halflife,
        "trailing_stop":       stop,
        "dist_to_stop_pct":    dist_to_stop_pct,
        "current_score":       cur_score,
        "entry_score":         entry_score,
        "score_delta":         score_delta,
        "current_macro_beta":  current_macro_beta,
        "entry_macro_beta":    entry_macro,
        "signals":             signals,
        "action":              action,
        "action_reason":       " · ".join(reasons),
    })
    return result


def evaluate_all_open(
    price_data: Dict[str, pd.DataFrame],
    current_scores: Optional[Dict[str, float]] = None,
    current_macro_beta: Optional[float] = None,
) -> pd.DataFrame:
    """
    批量评估所有开仓记录，返回 DataFrame（按风险严重度排序：EXIT → REDUCE → HOLD）。
    """
    rows = [
        evaluate_position(p, price_data, current_scores, current_macro_beta)
        for p in open_positions()
    ]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    order = {"EXIT": 0, "REDUCE": 1, "HOLD": 2, "NO_DATA": 3}
    df["_ord"] = df["action"].map(order).fillna(4)
    df = df.sort_values("_ord").drop(columns=["_ord"])
    return df.reset_index(drop=True)
