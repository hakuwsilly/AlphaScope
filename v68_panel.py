"""
v6.8 Panel Builder + Stage A/B Preprocessing
─────────────────────────────────────────────
Industrial-grade factor pipeline (Phase 1):
  Stage A: Quantile-Normal transform + Winsorize ±3σ
  Stage B: Cross-sectional Barra-style neutralization
           (industry dummies + log_mcap + beta_252d)

Output: panel DataFrame (date, ticker, f1..f9, ind, mcap, beta, fwd_7d)
    where f1..f9 are neutralized z-scores ready for LightGBM ranker.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from data_sourcing import _load_price_cache, fetch_fundamentals
from scoring import (
    factor_mom_12_1,
    factor_stmom,
    factor_quality,
    factor_low_ivol,
    factor_earnings_revision,
    factor_value,
    factor_trend_structure,
    factor_rs_spy_63,
    factor_liquidity,
    _build_industry_map,
)

logger = logging.getLogger(__name__)

# 12 因子（v6.8 扩展：+ reversal_5d, dist_52w_high, volume_surge）
FACTOR_NAMES = [
    "mom_12_1", "stmom", "quality", "low_ivol",
    "earnings_rev", "value", "trend", "rs_spy", "liquidity",
    "reversal_5d", "dist_52w_high", "volume_surge",
]

# 向后兼容：v6.7 9-因子子集
FACTOR_NAMES_V67 = [
    "mom_12_1", "stmom", "quality", "low_ivol",
    "earnings_rev", "value", "trend", "rs_spy", "liquidity",
]


# ──────────────────────────────────────────────────────────
# v6.8 扩展因子（截面级）
# ──────────────────────────────────────────────────────────

def factor_reversal_5d(price_dict: Dict[str, pd.DataFrame], tickers: List[str]) -> pd.Series:
    """短期反转 = -1 * 5日收益率。买跌得最狠的，卖涨得最猛的（截面）。"""
    out = {}
    for t in tickers:
        df = price_dict.get(t)
        if df is None or len(df) < 6:
            continue
        c = df["Close"]
        out[t] = -float(c.iloc[-1] / c.iloc[-6] - 1.0) * 100.0
    return pd.Series(out)


def factor_dist_52w_high(price_dict: Dict[str, pd.DataFrame], tickers: List[str]) -> pd.Series:
    """距 52 周高点的距离 (负数；接近 0 = 接近高点)。值越大（越接近 0）越强势。"""
    out = {}
    for t in tickers:
        df = price_dict.get(t)
        if df is None or len(df) < 252:
            continue
        c = df["Close"].iloc[-252:]
        hi = float(c.max())
        if hi <= 0:
            continue
        out[t] = float(c.iloc[-1] / hi - 1.0) * 100.0
    return pd.Series(out)


def factor_volume_surge(price_dict: Dict[str, pd.DataFrame], tickers: List[str]) -> pd.Series:
    """近 5 日均量 / 60 日均量 的对数比（异常成交量信号）。"""
    out = {}
    for t in tickers:
        df = price_dict.get(t)
        if df is None or len(df) < 60 or "Volume" not in df.columns:
            continue
        v = df["Volume"].astype(float)
        v5 = float(v.iloc[-5:].mean())
        v60 = float(v.iloc[-60:].mean())
        if v60 <= 0 or v5 <= 0:
            continue
        out[t] = float(np.log(v5 / v60))
    return pd.Series(out)

# ──────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────

def _slice_to(df: pd.DataFrame, asof: pd.Timestamp) -> pd.DataFrame:
    """返回 df.index <= asof 的切片（日级别）。"""
    if df is None or df.empty:
        return df
    df = df.sort_index()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df.loc[df.index <= pd.Timestamp(asof)]


def _forward_return(df: pd.DataFrame, asof: pd.Timestamp, horizon: int = 7) -> Optional[float]:
    """从 asof 之后第 horizon 个交易日的收益率（%）。"""
    if df is None or df.empty:
        return None
    df = df.sort_index()
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    asof = pd.Timestamp(asof)
    past = df.loc[df.index <= asof]
    future = df.loc[df.index > asof]
    if len(past) < 1 or len(future) < horizon:
        return None
    p0 = float(past["Close"].iloc[-1])
    p1 = float(future["Close"].iloc[horizon - 1])
    if p0 <= 0:
        return None
    return (p1 / p0 - 1.0) * 100.0


def _beta_252d(stock_close: pd.Series, spy_close: pd.Series) -> float:
    """OLS β over last 252 daily returns; fallback 1.0 on insufficient data."""
    s_ret = stock_close.pct_change().dropna()
    m_ret = spy_close.pct_change().dropna()
    aligned = pd.concat([s_ret, m_ret], axis=1, join="inner").dropna()
    if len(aligned) < 60:
        return 1.0
    sub = aligned.iloc[-252:]
    y = sub.iloc[:, 0].values
    x = sub.iloc[:, 1].values
    var = ((x - x.mean()) ** 2).sum()
    if var <= 0:
        return 1.0
    cov = ((x - x.mean()) * (y - y.mean())).sum()
    return float(np.clip(cov / var, -3.0, 3.0))


# ──────────────────────────────────────────────────────────
# Panel builder
# ──────────────────────────────────────────────────────────

def build_panel(
    tickers: List[str],
    dates: List[pd.Timestamp],
    fundamentals_df: pd.DataFrame,
    horizon_days: int = 7,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    构建 panel: 每行 = (date, ticker)，列 = [f1..f9_raw, industry, log_mcap, beta_252d, fwd_ret]
    """
    spy_full = _load_price_cache("SPY")
    if spy_full is None:
        raise RuntimeError("SPY price cache missing")

    industry_map = _build_industry_map(tickers)
    rows = []
    for di, d in enumerate(dates):
        if verbose and di % 10 == 0:
            print(f"  [panel] {di+1}/{len(dates)} · {d.date()}", flush=True)

        # Slice price data
        spy_sliced = _slice_to(spy_full, d)
        sliced_price: Dict[str, pd.DataFrame] = {}
        forward_returns: Dict[str, float] = {}
        for t in tickers:
            df_full = _load_price_cache(t)
            if df_full is None:
                continue
            past = _slice_to(df_full, d)
            if len(past) < 260:
                continue
            sliced_price[t] = past
            fwd = _forward_return(df_full, d, horizon=horizon_days)
            if fwd is not None:
                forward_returns[t] = fwd

        if not sliced_price:
            continue

        valid_tickers = list(sliced_price.keys())

        # 9 raw factors (cross-sectional Series)
        f_mom = factor_mom_12_1(sliced_price, valid_tickers)
        f_stm = factor_stmom(sliced_price, valid_tickers)
        f_qua = factor_quality(fundamentals_df.reindex(valid_tickers))
        f_ivl = factor_low_ivol(sliced_price, valid_tickers, spy_sliced)
        f_rev = factor_earnings_revision(fundamentals_df.reindex(valid_tickers))
        f_val = factor_value(fundamentals_df.reindex(valid_tickers))
        f_trd = factor_trend_structure(sliced_price, valid_tickers)
        f_rs  = factor_rs_spy_63(sliced_price, valid_tickers, spy_sliced)
        f_liq = factor_liquidity(sliced_price, valid_tickers)
        # v6.8 extended
        f_rev5 = factor_reversal_5d(sliced_price, valid_tickers)
        f_d52  = factor_dist_52w_high(sliced_price, valid_tickers)
        f_vsg  = factor_volume_surge(sliced_price, valid_tickers)

        # Risk controls
        spy_close = spy_sliced["Close"]
        for t in valid_tickers:
            df_t = sliced_price[t]
            row = {
                "date": d,
                "ticker": t,
                "industry": industry_map.get(t, "none"),
                "mom_12_1": f_mom.get(t, np.nan),
                "stmom":    f_stm.get(t, np.nan),
                "quality":  f_qua.get(t, np.nan),
                "low_ivol": f_ivl.get(t, np.nan),
                "earnings_rev": f_rev.get(t, np.nan),
                "value":    f_val.get(t, np.nan),
                "trend":    f_trd.get(t, np.nan),
                "rs_spy":   f_rs.get(t, np.nan),
                "liquidity": f_liq.get(t, np.nan),
                "reversal_5d":   f_rev5.get(t, np.nan),
                "dist_52w_high": f_d52.get(t, np.nan),
                "volume_surge":  f_vsg.get(t, np.nan),
            }
            # log_mcap
            mcap = fundamentals_df["market_cap"].get(t, np.nan) if "market_cap" in fundamentals_df.columns else np.nan
            row["log_mcap"] = float(np.log1p(mcap)) if pd.notna(mcap) and mcap > 0 else np.nan
            # beta_252d
            row["beta_252d"] = _beta_252d(df_t["Close"], spy_close)
            # forward return label
            row["fwd_ret"] = forward_returns.get(t, np.nan)
            rows.append(row)

    panel = pd.DataFrame(rows)
    if verbose:
        print(f"  [panel] built {len(panel)} rows × {len(panel.columns)} cols", flush=True)
    return panel


# ──────────────────────────────────────────────────────────
# Stage A: Cross-sectional Quantile-Normal + Winsorize
# ──────────────────────────────────────────────────────────

def stage_a_quantile_normal(panel: pd.DataFrame, factor_cols: List[str], winsor: float = 3.0) -> pd.DataFrame:
    """
    每个截面 (date) 上：
      rank → percentile → 标准正态 quantile (Φ⁻¹) → 截断 ±winsor
    NaN 保留为 NaN（下游 LGBM 自动处理）。
    """
    out = panel.copy()
    for col in factor_cols:
        def _xform(s: pd.Series) -> pd.Series:
            x = pd.to_numeric(s, errors="coerce")
            valid = x.dropna()
            if len(valid) < 3:
                return pd.Series(np.nan, index=s.index)
            ranks = valid.rank(method="average") - 0.5
            pct = ranks / len(valid)
            z = pd.Series(norm.ppf(pct.clip(1e-6, 1 - 1e-6)), index=valid.index)
            z = z.clip(-winsor, winsor)
            return z.reindex(s.index)
        out[col] = out.groupby("date", group_keys=False)[col].apply(_xform)
    return out


# ──────────────────────────────────────────────────────────
# Stage B: Barra-style Neutralization
# ──────────────────────────────────────────────────────────

def stage_b_neutralize(
    panel: pd.DataFrame,
    factor_cols: List[str],
    risk_cols: List[str] = None,
    use_industry: bool = True,
) -> pd.DataFrame:
    """
    每个截面 (date) 上跑 OLS:
      f_i = β₀ + Σ βₖ Industry_k + β_mc · log_mcap + β_β · beta_252d + ε
    用残差 ε 替换原值。
    """
    if risk_cols is None:
        risk_cols = ["log_mcap", "beta_252d"]
    out = panel.copy()

    def _design_matrix(grp: pd.DataFrame) -> Tuple[np.ndarray, pd.Index]:
        risk = grp[risk_cols].copy()
        # standardize risk cols (within date)
        for rc in risk_cols:
            mu = risk[rc].mean()
            sd = risk[rc].std() or 1.0
            risk[rc] = (risk[rc] - mu) / sd
        X = [pd.Series(1.0, index=grp.index, name="_const"), risk]
        if use_industry:
            ind_dummies = pd.get_dummies(grp["industry"], prefix="ind", drop_first=True, dtype=float)
            X.append(ind_dummies)
        Xmat = pd.concat(X, axis=1).fillna(0.0)
        return Xmat.values.astype(float), grp.index

    for d, grp in panel.groupby("date"):
        if len(grp) < 5:
            continue
        Xmat, idx = _design_matrix(grp)
        for col in factor_cols:
            y = pd.to_numeric(grp[col], errors="coerce").values.astype(float)
            mask = np.isfinite(y)
            if mask.sum() < 5:
                continue
            try:
                beta_hat, *_ = np.linalg.lstsq(Xmat[mask], y[mask], rcond=None)
                resid = y - Xmat @ beta_hat
                out.loc[idx[mask], col] = resid[mask]
                out.loc[idx[~mask], col] = np.nan
            except np.linalg.LinAlgError:
                pass
    return out


# ──────────────────────────────────────────────────────────
# Convenience: full Stage A → B
# ──────────────────────────────────────────────────────────

def stage_ab_pipeline(panel: pd.DataFrame, factor_cols: List[str] = None) -> pd.DataFrame:
    if factor_cols is None:
        factor_cols = FACTOR_NAMES
    p1 = stage_a_quantile_normal(panel, factor_cols)
    p2 = stage_b_neutralize(p1, factor_cols)
    return p2


if __name__ == "__main__":
    # Quick smoke test
    from config import FULL_UNIVERSE
    tickers = FULL_UNIVERSE[:30]
    dates = pd.date_range("2025-09-01", "2025-12-01", freq="W-WED")[:5]
    fund = fetch_fundamentals(tickers)
    panel = build_panel(tickers, list(dates), fund, horizon_days=7)
    print(panel.head())
    print(f"\nShape: {panel.shape}")
    print(f"NaN rate per factor:")
    print(panel[FACTOR_NAMES].isna().mean().round(3))
    p_neut = stage_ab_pipeline(panel)
    print(f"\nAfter Stage A+B, mean per factor (should be ~0):")
    print(p_neut[FACTOR_NAMES].mean().round(3))
