"""
风险回报比过滤器 (Risk-Reward Filter)  v6.6
v6.0: 7d ML / P75 聚合 / Swing 配置
v6.1: 修复 ATR×2.5 过宽问题 / breakout √7 缩放
v6.2: 趋势感知（ADX→Hurst 代理） / Fibonacci 扩展目标 / 动态 ATR 乘数 / 实战摩擦扣除
v6.3: Chandelier 由“下限”改为“窄止损护栏” / ATR 区间 [1.0, 2.0]
v6.4: 收益校准 ×0.62（仅 swing） / 文献摩擦 0.15/0.10
v6.5: 修复 1d 路径未校准 bug / 引入 EWMA-σ 预测止损（Citadel/P72 风格）
v6.6: Citadel CAM 样式紧止损 (ATR×0.8-1.5, σ hl=5×0.85) / Moskowitz-Ooi-Pedersen 动量溢价 (1+0.5×trend_strength)
      / Fib overshoot 过滤 (≤1.5×structural) / 奖励硬上雐 13% 杀假突破 / RR_min 1.5→1.0
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import (
    MIN_RISK_REWARD_RATIO,
    RR_BLEND_TEMP,
    RR_BREAKOUT_QUANTILE,
    RR_DIVERGENCE_THRESHOLD,
    RR_K_MIN,
    RR_K_MAX,
    RR_MAX_CONFLICT_PENALTY,
    RR_ML_WEIGHT_CAP,
    RR_ML_WEIGHT_CAP_SWING,
    RR_PRESSURE_COEFFICIENTS,
    RR_PRESSURE_COEFFICIENTS_SWING,
    RR_ATR_MULTIPLIER_SHORT,
    RR_ATR_MULTIPLIER_SWING,
    RR_STRUCTURAL_PERCENTILE,
    RR_RECOVERY_THRESHOLD,
    RR_LONG_WINDOW_DISCOUNT_FLOOR,
    # v6.2
    RR_ADX_PERIOD,
    RR_ADX_TREND_FLOOR,
    RR_ADX_TREND_CAP,
    RR_HURST_MAX_BOOST,
    RR_FIB_LEG_LOOKBACK,
    RR_FIB_EXTENSIONS,
    RR_FIB_TRIGGER_BLEND,
    RR_FIB_TRIGGER_TREND,
    RR_DYNAMIC_ATR_MIN,
    RR_DYNAMIC_ATR_MAX,
    RR_DYNAMIC_ATR_BASELINE,
    RR_HV_RANK_LOOKBACK,
    RR_CHANDELIER_FLOOR_PCT,
    RR_CHANDELIER_TRIGGER_PCT,
    RR_FRICTION_REWARD_PCT,
    RR_FRICTION_RISK_PCT,
    RR_NET_RR_GOOD,
    RR_NET_RR_MARGINAL,
    RR_REWARD_CALIBRATION,
    RR_REWARD_CALIBRATION_1D,
    RR_REWARD_CALIBRATION_7D,
    RR_VOL_HALFLIFE,
    RR_VOL_STOP_SIGMA,
    RR_MOMENTUM_KICKER,
    RR_REWARD_HARD_CAP_PCT,
    RR_FIB_OVERSHOOT_RATIO,
    MIN_COMPOSITE_SCORE,
    MACRO_BETA_HARD_GATE,
)
from scoring import compute_atr

# v6.8 RR overlay (Citadel/P72-grade)
try:
    from risk_reward_v68 import compute_rr_v68 as _compute_rr_v68
    _V68_AVAILABLE = True
except Exception:
    _V68_AVAILABLE = False

logger = logging.getLogger(__name__)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """安全取列（兼容 yfinance MultiIndex）。"""
    if name in df.columns:
        s = df[name]
    else:
        cands = [c for c in df.columns if (isinstance(c, tuple) and c[0] == name) or str(c) == name]
        if not cands:
            return pd.Series(dtype=float)
        s = df[cands[0]]
    return s.squeeze() if isinstance(s, pd.DataFrame) else s


def _dynamic_k(close: pd.Series, atr: pd.Series, quantile: float = RR_BREAKOUT_QUANTILE) -> float:
    """计算个股动态 ATR 乘数 k — 基于历史 |5d_return| / ATR% 分布。"""
    ret5 = close.pct_change(5).abs()
    atr_pct = atr / close.replace(0, np.nan)
    ratio = (ret5 / atr_pct).dropna()
    ratio = ratio[np.isfinite(ratio)]
    if len(ratio) < 10:
        return (RR_K_MIN + RR_K_MAX) / 2
    k = float(ratio.quantile(quantile))
    return float(np.clip(k, RR_K_MIN, RR_K_MAX))


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    ex = np.exp(x)
    return ex / (1.0 + ex)


# ============================================================
# v6.2 新增辅助函数
# ============================================================

def _compute_adx(df: pd.DataFrame, period: int = RR_ADX_PERIOD) -> float:
    """
    Wilder ADX (14)。返回最新值（0-100）。
    数据不足或异常时返回 20.0（中性，不触发趋势加成）。
    """
    try:
        high = _col(df, "High")
        low = _col(df, "Low")
        close = _col(df, "Close")
        if min(len(high), len(low), len(close)) < period * 3:
            return 20.0

        up = high.diff()
        dn = -low.diff()
        plus_dm = up.where((up > dn) & (up > 0), 0.0)
        minus_dm = dn.where((dn > up) & (dn > 0), 0.0)

        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        # Wilder smoothing ≈ EWM with alpha=1/period
        atr_w = tr.ewm(alpha=1 / period, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_w.replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_w.replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        adx = dx.ewm(alpha=1 / period, adjust=False).mean()
        val = adx.iloc[-1]
        return float(val) if pd.notna(val) else 20.0
    except Exception:
        return 20.0


def _trend_strength_and_hurst(adx: float) -> tuple:
    """
    将 ADX 映射为：
      - trend_strength ∈ [0, 1]：用于触发 Fib 扩展
      - H_eff ∈ [0.5, 0.8]：作为时间扩散指数（替代 √t）
    ADX≤20 → 震荡（H=0.5）；ADX≥50 → 强趋势（H=0.8）
    """
    floor, cap = RR_ADX_TREND_FLOOR, RR_ADX_TREND_CAP
    strength = float(np.clip((adx - floor) / max(cap - floor, 1e-6), 0.0, 1.0))
    h_eff = 0.5 + RR_HURST_MAX_BOOST * strength
    return strength, h_eff


def _dynamic_atr_multiplier(close: pd.Series, base: float = RR_DYNAMIC_ATR_BASELINE) -> tuple:
    """
    基于个股 HV20 在过去 252 日的分位排名，动态调整 ATR 止损乘数。
    低波股 (rank=0) → 1.2× ；高波股 (rank=1) → 2.2×；中位 → 1.5× 附近。
    返回 (multiplier, hv_rank)。数据不足时返回 (base, 0.5)。
    """
    rets = close.pct_change()
    hv = rets.rolling(20).std() * np.sqrt(252)
    hv_clean = hv.dropna()
    if len(hv_clean) < 60:
        return float(base), 0.5

    lookback = min(RR_HV_RANK_LOOKBACK, len(hv_clean))
    recent_hv = hv_clean.iloc[-lookback:]
    current_hv = hv_clean.iloc[-1]
    rank = float((recent_hv <= current_hv).sum() / len(recent_hv))  # ∈ [0,1]
    mult = RR_DYNAMIC_ATR_MIN + (RR_DYNAMIC_ATR_MAX - RR_DYNAMIC_ATR_MIN) * rank
    return float(np.clip(mult, RR_DYNAMIC_ATR_MIN, RR_DYNAMIC_ATR_MAX)), rank


def _fib_extension_target_pct(close: pd.Series, current_price: float,
                              lookback: int = RR_FIB_LEG_LOOKBACK,
                              extensions: list = None) -> float:
    """
    Fibonacci 扩展目标（真空区突破溢价）：
      leg = 最近 lookback 日 high - low
      target = swing_high + min(extensions-1) × leg
    返回从 current_price 到该目标的涨幅 %（正值）。无效时返回 0。
    """
    if extensions is None:
        extensions = RR_FIB_EXTENSIONS
    if len(close) < lookback or current_price <= 0:
        return 0.0
    recent = close.iloc[-lookback:]
    swing_high = float(recent.max())
    swing_low = float(recent.min())
    leg = swing_high - swing_low
    if leg <= 0:
        return 0.0
    # 用最保守的扩展（1.272），扣除 swing_high 已涵盖的 1.0×
    ext_floor = min(extensions) - 1.0  # 0.272
    fib_target = swing_high + ext_floor * leg
    upside_pct = (fib_target - current_price) / current_price * 100
    return max(0.0, float(upside_pct))


def _chandelier_floor_pct(close: pd.Series, current_price: float,
                          lookback: int = RR_FIB_LEG_LOOKBACK) -> float:
    """
    Chandelier 止损下限：止损不得高于 20d swing low × 0.97（即至少给到 swing low 之下 3%）。
    返回从 current_price 到 floor 的距离 %（正值）。
    """
    if len(close) < lookback or current_price <= 0:
        return 0.0
    swing_low = float(close.iloc[-lookback:].min())
    floor_price = swing_low * RR_CHANDELIER_FLOOR_PCT
    if floor_price >= current_price:
        return 0.0
    return float((current_price - floor_price) / current_price * 100)


def _ewma_vol_stop_pct(close: pd.Series, horizon_days: int,
                       halflife: int = RR_VOL_HALFLIFE,
                       sigma_mult: float = RR_VOL_STOP_SIGMA) -> float:
    """
    v6.5 Citadel/Point72 风格的波动率预测止损：
      σ_daily = sqrt(EWMA(returns², halflife))
      stop% = sigma_mult × σ_daily × sqrt(horizon_days) × 100
    【意义】以预期持仓期间的 86% VaR阈值作为止损下限，避免 ATR(14) 滁后限制。
    文献：RiskMetrics (1996), Almgren-Chriss (2001) Optimal Execution。
    """
    rets = close.pct_change().dropna()
    if len(rets) < 30:
        return 0.0
    var_ewma = rets.ewm(halflife=halflife, adjust=False).var()
    sigma_d = float(var_ewma.iloc[-1] ** 0.5)
    if not np.isfinite(sigma_d) or sigma_d <= 0:
        return 0.0
    return float(sigma_mult * sigma_d * np.sqrt(horizon_days) * 100)


def _classify_quality(rr_net: float) -> str:
    if rr_net >= RR_NET_RR_GOOD:
        return "good"
    if rr_net >= RR_NET_RR_MARGINAL:
        return "marginal"
    return "poor"


def compute_risk_reward_ratio(
    price_data: Dict[str, pd.DataFrame],
    predictions: pd.DataFrame,
    ticker: str,
    horizon: str = "7d",
) -> Dict[str, float]:
    """
    计算单只股票的风险回报比 (v6.0 — 波段优先 + 多分量置信度加权 + P75 聚合)。

    horizon:
      - "1d": 短线 1-2 天 — predicted_1d / ATR×1.0 / 旧压力系数表
      - "5d": 旧版"1周" — predicted_5d / ATR×2.0 / 旧压力系数表（向后兼容）
      - "7d": 波段 3-10 天 (v6.0 推荐) — predicted_7d / ATR×2.5 / 新近距系数表 / P75 聚合 / ML cap=0.35
    """
    if ticker not in price_data:
        return _default_rr()

    df = price_data[ticker]
    if len(df) < 20:
        return _default_rr()

    close = df["Close"].squeeze() if isinstance(df["Close"], pd.DataFrame) else df["Close"]
    current_price = close.iloc[-1]

    atr = compute_atr(df, 14)
    latest_atr = atr.iloc[-1] if not atr.empty and pd.notna(atr.iloc[-1]) else current_price * 0.02

    is_swing = (horizon == "7d")

    # ── horizon 路由 ──
    if horizon == "1d":
        pred_col, conf_col = "predicted_1d", "confidence_1d"
        atr_multiplier = RR_ATR_MULTIPLIER_SHORT
        pressure_coeffs = RR_PRESSURE_COEFFICIENTS
        ml_cap = RR_ML_WEIGHT_CAP
        use_p75 = False
    elif horizon == "7d":
        pred_col, conf_col = "predicted_7d", "confidence_7d"
        # v6.2: ATR 乘数动态计算（覆盖配置静态值）
        atr_multiplier = RR_ATR_MULTIPLIER_SWING  # placeholder, overwritten below
        pressure_coeffs = RR_PRESSURE_COEFFICIENTS_SWING
        ml_cap = RR_ML_WEIGHT_CAP_SWING
        use_p75 = True
    else:  # "5d" 向后兼容
        pred_col, conf_col = "predicted_5d", "confidence_5d"
        atr_multiplier = 2.0
        pressure_coeffs = RR_PRESSURE_COEFFICIENTS
        ml_cap = RR_ML_WEIGHT_CAP
        use_p75 = False

    # ── v6.2 趋势感知 + 动态止损（仅 swing）──
    if is_swing:
        adx_val = _compute_adx(df)
        trend_strength, hurst_eff = _trend_strength_and_hurst(adx_val)
        atr_multiplier, hv_rank = _dynamic_atr_multiplier(close)
    else:
        adx_val = 20.0
        trend_strength, hurst_eff = 0.0, 0.5
        hv_rank = 0.5

    # ── ML 预测值（容错）──
    if ticker in predictions.index:
        if pred_col in predictions.columns:
            ml_pred = predictions.loc[ticker, pred_col]
            ml_conf = predictions.loc[ticker, conf_col]
        else:
            ml_pred = predictions.loc[ticker, "predicted_5d"] if "predicted_5d" in predictions.columns else 0.0
            ml_conf = predictions.loc[ticker, "confidence_5d"] if "confidence_5d" in predictions.columns else 0.0
    else:
        ml_pred = 0.0
        ml_conf = 0.0
    if pd.isna(ml_pred):
        ml_pred = 0.0
    if pd.isna(ml_conf):
        ml_conf = 0.0

    # ── 1. structural 目标（多时间框架阻力位 + 深跌抑制）──
    high_20 = close.rolling(20).max().iloc[-1]
    structural_pairs = []
    drawdown_suppressed = False

    for window, coeff in pressure_coeffs.items():
        if len(close) < window:
            continue
        high_w = close.rolling(window).max().iloc[-1]
        if pd.notna(high_w) and high_w > current_price and current_price > 0:
            ratio_to_high = current_price / high_w
            effective_coeff = coeff
            if window >= 120:
                if ratio_to_high < RR_RECOVERY_THRESHOLD:
                    if window >= 252:
                        drawdown_suppressed = True
                        continue
                    else:
                        discount = max(RR_LONG_WINDOW_DISCOUNT_FLOOR, ratio_to_high)
                        effective_coeff = coeff * discount
                        drawdown_suppressed = True
            upside_w = (high_w - current_price) / current_price * 100
            structural_pairs.append((upside_w * effective_coeff, effective_coeff))

    atr_floor_pct = (0.5 * latest_atr / current_price) * 100

    if not structural_pairs:
        structural_target = atr_floor_pct
    elif use_p75:
        candidates = [v for v, _ in structural_pairs]
        candidates.append(atr_floor_pct)
        structural_target = float(np.percentile(candidates, RR_STRUCTURAL_PERCENTILE))
    else:
        candidates = [v for v, _ in structural_pairs] + [atr_floor_pct]
        structural_target = max(candidates)

    # ── 2. breakout 目标（v6.2: Hurst 时间扩散）──
    k = _dynamic_k(close, atr)
    if is_swing:
        # 7^H_eff : H=0.5→2.65；H=0.8→4.66
        horizon_scale = 7.0 ** hurst_eff
    elif horizon == "5d":
        horizon_scale = 5.0 ** 0.5  # 旧版兼容
    else:
        horizon_scale = 1.0
    breakout_target = (k * latest_atr * horizon_scale / current_price) * 100

    # ── 2b. v6.2 Fibonacci 真空区扩展（仅 swing + 趋势 + 接近 ATH）──
    fib_target = 0.0
    fib_active = False
    # Sigmoid blend 先算（决定是否启用 fib）
    if pd.notna(high_20) and high_20 > 0:
        ratio = current_price / high_20
        blend_temp = RR_BLEND_TEMP * 2.0 if is_swing else RR_BLEND_TEMP
        blend_w = _sigmoid((ratio - 1.0) / blend_temp)
    else:
        blend_w = 0.0

    if is_swing and blend_w >= RR_FIB_TRIGGER_BLEND and trend_strength >= RR_FIB_TRIGGER_TREND:
        fib_target = _fib_extension_target_pct(close, current_price)
        # v6.6 过滤 Fib 假突破：fib_target 不得超过 1.5×structural_target
        # 防止“股价在顶部振荡但另一个 swing low 是三个月前”这种伪信号 (T2 ARM 型)
        if fib_target > breakout_target and fib_target <= structural_target * RR_FIB_OVERSHOOT_RATIO:
            breakout_target = fib_target
            fib_active = True

    # ── 3. Sigmoid 平滑融合 ──
    tech_upside_pct = blend_w * breakout_target + (1 - blend_w) * structural_target

    # v6.7: 删除 Moskowitz-Ooi-Pedersen 时序动量溢价（与 composite 的 stmom/trend 因子共线）
    # 原 v6.6 代码: tech_upside_pct *= 1.0 + RR_MOMENTUM_KICKER * trend_strength
    # 现 RR_MOMENTUM_KICKER=0.0；保留下方 if 块作为 A/B 测试钩子（kicker 调回 >0 即激活）
    if is_swing and trend_strength > 0 and RR_MOMENTUM_KICKER > 0:
        tech_upside_pct *= 1.0 + RR_MOMENTUM_KICKER * trend_strength

    # v6.5 全 horizon 校准（修复 v6.4 中 1d 未校准的 bug）。
    # 5 时点×10 股回测校准：1d 取 0.55，7d 取 0.62 (Hong-Stein 2003 动量衰减)
    if horizon == "1d":
        tech_upside_pct *= RR_REWARD_CALIBRATION_1D
    else:
        tech_upside_pct *= RR_REWARD_CALIBRATION_7D

    # v6.6 奖励硬上雐：预测涨幅 > 13% 一律限住为 13%
    # 依据：Hong-Stein 2003、Daniel-Hirshleifer-Subrahmanyam 1998 —— 过高预期是过度反应不是初始信号
    if tech_upside_pct > RR_REWARD_HARD_CAP_PCT:
        tech_upside_pct = RR_REWARD_HARD_CAP_PCT

    if blend_w > 0.8:
        target_src = "fib_breakout" if fib_active else "breakout"
    elif blend_w < 0.2:
        target_src = "structural"
    else:
        target_src = (f"fib_blended({blend_w:.0%})" if fib_active else f"blended({blend_w:.0%})")

    # ── 4. ML-技术面置信度加权融合 ──
    ML_NEUTRAL_FLOOR = -1.5
    ML_BEARISH_FLOOR = -4.0
    logic_conflict = False

    if ml_pred > 0:
        w_ml = min(ml_conf / 100.0, ml_cap)
        w_tech = 1.0 - w_ml
        effective_upside = w_ml * ml_pred + w_tech * tech_upside_pct

        if tech_upside_pct > 0.01:
            divergence = abs(ml_pred - tech_upside_pct) / tech_upside_pct
            if divergence > RR_DIVERGENCE_THRESHOLD:
                penalty = min(divergence * 0.1, RR_MAX_CONFLICT_PENALTY)
                effective_upside *= (1 - penalty)
                logic_conflict = True
    elif ml_pred >= ML_NEUTRAL_FLOOR:
        effective_upside = tech_upside_pct
    elif ml_pred >= ML_BEARISH_FLOOR:
        effective_upside = tech_upside_pct * 0.7
    else:
        effective_upside = tech_upside_pct * 0.5

    # ── 5. 止损（v6.5：ATR 止损 ∧ EWMA-σ 预测止损 双轨取 max）──
    stop_loss_pct = (latest_atr * atr_multiplier / current_price) * 100
    # v6.5 Citadel/P72 风格：以预期持仓期间 1.5σ (EWMA halflife=10) 作为止损下限
    horizon_days = 7 if is_swing else (5 if horizon == "5d" else 1)
    vol_stop = _ewma_vol_stop_pct(close, horizon_days)
    if vol_stop > stop_loss_pct:
        stop_loss_pct = vol_stop  # 波动率预测门限赢
    # v6.3 历史保留：仅当 ATR 止损过紧 (<2%) 才调用 swing low 作为下限
    if is_swing and stop_loss_pct < RR_CHANDELIER_TRIGGER_PCT:
        chandelier_pct = _chandelier_floor_pct(close, current_price)
        stop_loss_pct = max(stop_loss_pct, chandelier_pct)
    potential_loss = stop_loss_pct

    # 名义 R:R（未扣摩擦）
    if potential_loss > 0 and effective_upside > 0:
        rr_ratio = effective_upside / potential_loss
    else:
        rr_ratio = 0.0

    # ── 6. v6.2 实战摩擦扣除：净 R:R ──
    eff_reward_net = max(0.0, effective_upside - RR_FRICTION_REWARD_PCT)
    eff_risk_net = potential_loss + RR_FRICTION_RISK_PCT
    if eff_risk_net > 0 and eff_reward_net > 0:
        rr_net = eff_reward_net / eff_risk_net
    else:
        rr_net = 0.0
    quality_flag = _classify_quality(rr_net)

    entry_price = round(current_price, 2)
    target_price = round(current_price * (1 + effective_upside / 100), 2)
    stop_price = round(current_price * (1 - stop_loss_pct / 100), 2)

    legacy_rr = {
        "expected_return":   round(ml_pred, 2),
        "potential_loss":    round(potential_loss, 2),
        "risk_reward_ratio": round(rr_ratio, 2),
        "stop_loss_pct":     round(stop_loss_pct, 2),
        "target_price_pct":  round(effective_upside, 2),
        "confidence":        round(ml_conf, 2),
        "target_src":        target_src,
        "entry_price":       entry_price,
        "target_price":      target_price,
        "stop_price":        stop_price,
        "logic_conflict":    logic_conflict,
        "blend_weight":      round(blend_w, 3),
        "drawdown_suppressed": bool(drawdown_suppressed),
        "horizon_used":      horizon,
        # v6.2 新增字段
        "adx":               round(adx_val, 2),
        "trend_strength":    round(trend_strength, 3),
        "hurst_eff":         round(hurst_eff, 3),
        "hv_rank":           round(hv_rank, 3),
        "atr_multiplier":    round(atr_multiplier, 3),
        "fib_active":        bool(fib_active),
        "fib_target_pct":    round(fib_target, 2),
        "rr_net":            round(rr_net, 2),
        "eff_reward_net":    round(eff_reward_net, 2),
        "eff_risk_net":      round(eff_risk_net, 2),
        "quality_flag":      quality_flag,
    }

    # ── v6.8 RR overlay (Citadel/P72-grade) ──
    # 启用条件：RR_USE_V68 = True 且 risk_reward_v68 模块可用
    # 升级内容：
    #   - 风险用 GARCH forward 7d CVaR_95 / v68 LGBM CVaR_95 替代 ATR×固定系数
    #   - 收益用 v68 LGBM q75 + p_up (条件期望) 替代 ML 点估计
    #   - 摩擦用 Almgren-Chriss sqrt(notional/ADV) 替代固定 %
    #   - RR 公式用 E[r|r>0]·P(r>0) / |CVaR|·(1-P(r>0)) 替代 μ/σ
    try:
        from config import RR_USE_V68 as _RR_USE_V68, RR_NOTIONAL_USD as _RR_NOTIONAL
    except Exception:
        _RR_USE_V68 = False
        _RR_NOTIONAL = 100_000.0
    if _V68_AVAILABLE and _RR_USE_V68:
        try:
            return _compute_rr_v68(
                rr_legacy=legacy_rr,
                price_df=df,
                ticker=ticker,
                horizon=horizon,
                notional_usd=_RR_NOTIONAL,
                use_garch=True,
                use_v68_quantiles=True,
            )
        except Exception as _e:
            logger.warning(f"[RR-v68] overlay failed for {ticker}: {_e}, fallback to legacy")
    return legacy_rr


def _default_rr() -> Dict[str, float]:
    return {
        "expected_return": 0.0,
        "potential_loss": 0.0,
        "risk_reward_ratio": 0.0,
        "stop_loss_pct": 0.0,
        "target_price_pct": 0.0,
        "confidence": 0.0,
        "target_src": "N/A",
        "entry_price": 0.0,
        "target_price": 0.0,
        "stop_price": 0.0,
        "logic_conflict": False,
        "blend_weight": 0.0,
        "adx": 0.0,
        "trend_strength": 0.0,
        "hurst_eff": 0.5,
        "hv_rank": 0.5,
        "atr_multiplier": 1.5,
        "fib_active": False,
        "fib_target_pct": 0.0,
        "rr_net": 0.0,
        "eff_reward_net": 0.0,
        "eff_risk_net": 0.0,
        "quality_flag": "poor",
    }


def _resolve_industry(ticker, fundamentals_df, ai_membership_df):
    """解析行业名称：优先基本面(yfinance英文) → 翻译为中文 → 备用 AI 子行业中文标签。"""
    _subsector_label = {
        "semiconductor": "半导体",
        "foundry": "晶圆代工",
        "hbm_memory": "HBM存储",
        "optical_networking": "光通信网络",
        "server_power_cooling": "服务器电源/散热",
        "datacenter_cloud": "数据中心/云",
        "power_infra": "电力基础设施",
        "ai_platform": "AI平台生态",
        "eda_design_tools": "EDA/设计工具",
        "ai_servers": "AI服务器",
        "ai_vertical": "AI垂直应用",
        "edge_computing": "边缘计算",
    }
    # yfinance 行业英文 → 中文映射（覆盖主要AI/科技类行业）
    _en_to_zh = {
        "Semiconductors": "半导体",
        "Semiconductor Equipment & Materials": "半导体设备/材料",
        "Electronic Components": "电子元器件",
        "Electronic Equipment & Instruments": "电子仪器设备",
        "Electronics & Computer Distribution": "电子计算机分发",
        "Technology Hardware, Storage & Peripherals": "硬件/存储/外设",
        "Computer Hardware": "计算机硬件",
        "Software - Infrastructure": "基础软件",
        "Software - Application": "应用软件",
        "Software": "软件",
        "Information Technology Services": "IT服务",
        "Internet Content & Information": "互联网内容/信息",
        "Internet Services & Infrastructure": "互联网基础设施",
        "Communication Equipment": "通信设备",
        "Telecom Services": "电信服务",
        "Computer Systems": "计算机系统",
        "Data Center REITs": "数据中心REITs",
        "REIT - Specialty": "特种REITs",
        "Specialty Industrial Machinery": "专业工业机械",
        "Industrial Machinery & Supplies & Components": "工业机械",
        "Electrical Equipment & Parts": "电气设备/零件",
        "Utilities - Regulated Electric": "管制电力公用事业",
        "Utilities - Independent Power Producers": "独立发电商",
        "Utilities - Renewable": "可再生能源",
        "Electric Utilities": "电力公用事业",
        "Medical Instruments & Supplies": "医疗器械/耗材",
        "Health Information Services": "健康信息服务",
        "Biotechnology": "生物科技",
        "Drug Manufacturers - General": "制药（综合）",
        "Specialty Retail": "特色零售",
        "Auto Manufacturers": "汽车制造",
        "Engineering & Construction": "工程/建设",
        "Building Products & Equipment": "建筑产品/设备",
        "Technology Distributors": "科技分销商",
        "Contract Manufacturers": "合同制造商",
        "Advertising Agencies": "广告代理",
        "Security & Protection Services": "安防服务",
        "Staffing & Employment Services": "人力资源服务",
        "Aerospace & Defense": "航空航天/国防",
        "Diagnostics & Research": "诊断/研究",
    }
    industry = "Unknown"
    if ticker in fundamentals_df.index:
        ind = fundamentals_df.loc[ticker].get("industry")
        if ind and str(ind) not in ("None", "Unknown", "nan"):
            industry = _en_to_zh.get(str(ind), str(ind))  # 翻译；无映射则保留原文
    if industry == "Unknown" and ticker in ai_membership_df.index:
        sub = ai_membership_df.loc[ticker].get("ai_subsector", "")
        industry = _subsector_label.get(sub, "AI上游产业")
    return industry


def filter_by_risk_reward(
    price_data: Dict[str, pd.DataFrame],
    predictions: pd.DataFrame,
    composite_scores: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
    ai_membership_df: pd.DataFrame,
    macro_adjustment: Dict[str, float],
    min_ratio: float = MIN_RISK_REWARD_RATIO,
    min_composite_score: float = MIN_COMPOSITE_SCORE,
    force_horizon: Optional[str] = None,
    return_all: bool = False,
    ml_direction_gate: bool = False,
) -> pd.DataFrame:
    """
    综合过滤并生成推荐表。

    Args:
        ml_direction_gate: v6.7 默认 False（ML 仅作参考列「ML一致性」展示，不参与硬筛）。
                           True 时启用 v6.6 旧行为：硬筛 ML 预测涨幅 ≤ 0 的标的。
                           v6.7 设计：RR 内部已 soft blend ML（cap 0.35），外层不再硬门控，
                           避免 ML 对同一信号的双重耦合（plan v6.7 Q2 决策）。
    """
    all_rows = []
    tickers = composite_scores.index.tolist()

    # ── v5.0 宏观风险分 硬门控 ──
    # 当 macro_beta_signal ≤ MACRO_BETA_HARD_GATE (默认 0.0) 时，全市场禁买：
    # 所有候选直接进入淘汰分支，淘汰原因标注为“宏观禁买”。
    # 参照：Bridgewater 宏观状态切换 / AQR 风险开关
    macro_beta_signal = float(macro_adjustment.get("macro_beta_signal", 0.0))
    macro_hard_gate_active = macro_beta_signal <= MACRO_BETA_HARD_GATE

    for ticker in tickers:
        # v6.0：计算两个时间维度——短线 1d + 波段 7d（5d 仍可向后兼容传入 force_horizon="5d"）
        rr_1d = compute_risk_reward_ratio(price_data, predictions, ticker, "1d")
        if force_horizon == "5d":
            rr_swing = compute_risk_reward_ratio(price_data, predictions, ticker, "5d")
            swing_label = "1周"
        else:
            rr_swing = compute_risk_reward_ratio(price_data, predictions, ticker, "7d")
            swing_label = "波段"

        # v6.0：force_horizon 路由
        if force_horizon == "1d":
            qualified_1d = rr_1d["risk_reward_ratio"] >= min_ratio
            qualified_swing = False
        elif force_horizon in ("5d", "7d", "swing"):
            qualified_1d = False
            qualified_swing = rr_swing["risk_reward_ratio"] >= min_ratio
        else:
            qualified_1d = rr_1d["risk_reward_ratio"] >= min_ratio
            qualified_swing = rr_swing["risk_reward_ratio"] >= min_ratio

        # 行业
        industry = _resolve_industry(ticker, fundamentals_df, ai_membership_df)
        composite = composite_scores.loc[ticker, "composite_score"] if ticker in composite_scores.index else 0

        # 串联三门槛 + ML 方向门控
        rr_pass = qualified_1d or qualified_swing
        composite_pass = composite >= min_composite_score
        macro_pass = not macro_hard_gate_active

        # ML 方向硬门控：取当前 horizon 对应的预测；任一为 NaN 视为通过
        if ml_direction_gate:
            _ml_pred_1d = predictions.loc[ticker, "predicted_1d"] if ticker in predictions.index else np.nan
            # v6.0：波段优先用 7d；若不存在退回 5d
            _swing_col = "predicted_7d" if "predicted_7d" in predictions.columns else "predicted_5d"
            _ml_pred_swing = predictions.loc[ticker, _swing_col] if ticker in predictions.index else np.nan

            if force_horizon == "1d":
                ml_pass = pd.isna(_ml_pred_1d) or _ml_pred_1d > 0
            elif force_horizon in ("5d", "7d", "swing"):
                ml_pass = pd.isna(_ml_pred_swing) or _ml_pred_swing > 0
            else:
                _p1_ok = pd.isna(_ml_pred_1d) or _ml_pred_1d > 0
                _ps_ok = pd.isna(_ml_pred_swing) or _ml_pred_swing > 0
                ml_pass = _p1_ok or _ps_ok
        else:
            ml_pass = True

        recommend = rr_pass and composite_pass and macro_pass and ml_pass

        if recommend:
            # 确定推荐持仓时长
            if qualified_1d and qualified_swing:
                if rr_swing["risk_reward_ratio"] > rr_1d["risk_reward_ratio"]:
                    hold_period, primary_rr = swing_label, rr_swing
                else:
                    hold_period, primary_rr = "1天", rr_1d
            elif qualified_1d:
                hold_period, primary_rr = "1天", rr_1d
            else:
                hold_period, primary_rr = swing_label, rr_swing

            reasons = _generate_reasons(
                ticker, composite_scores, fundamentals_df,
                ai_membership_df, macro_adjustment, primary_rr,
            )
            status = "✅推荐"
            reject_reason = ""
        else:
            # 淘汰：显示维度与用户选择一致
            if force_horizon == "1d":
                primary_rr = rr_1d
            elif force_horizon in ("5d", "7d", "swing"):
                primary_rr = rr_swing
            elif rr_1d["risk_reward_ratio"] >= rr_swing["risk_reward_ratio"]:
                primary_rr = rr_1d
            else:
                primary_rr = rr_swing
            hold_period = "-"
            reasons = ""
            status = "❌淘汰"

            # 诊断淘汰原因
            if not macro_pass:
                reject_reason = f"宏观禁买(macro_beta_signal={macro_beta_signal:+.2f} ≤ {MACRO_BETA_HARD_GATE})"
            elif not composite_pass:
                reject_reason = f"综合评分={composite:.1f} < {min_composite_score:.0f}"
            elif not ml_pass:
                if force_horizon == "1d":
                    _show_pred = predictions.loc[ticker, "predicted_1d"] if ticker in predictions.index else 0.0
                elif force_horizon in ("5d", "7d", "swing"):
                    _show_pred = predictions.loc[ticker, _swing_col] if ticker in predictions.index else 0.0
                else:
                    _show_pred = 0.0
                reject_reason = f"ML方向门控: 预测涨幅={_show_pred:+.2f}% ≤ 0"
            elif primary_rr["target_price_pct"] <= 0:
                reject_reason = "技术上行空间为0（已在高点）"
            elif primary_rr["risk_reward_ratio"] < min_ratio:
                rr_v = primary_rr['risk_reward_ratio']
                ml_v = primary_rr['expected_return']
                ml_note = f" (ML={ml_v:+.1f}%折扣后)" if ml_v < 0 else ""
                reject_reason = f"R:R={rr_v:.2f}{ml_note} < {min_ratio:.1f}"
            else:
                reject_reason = "未满足复合条件"

        # 操作时间建议
        if hold_period == "1天":
            timing_note = "建议: 开盘30分钟确认方向后入场(9:30-10:00 ET), 尾盘30分钟前退出(15:30 ET)"
        elif hold_period in ("波段", "1周"):
            timing_note = "建议: 开盘确认方向后入场, 使用ATR×2.5 移动止损, 持仓 3-10 个交易日"
        else:
            timing_note = ""

        # 逻辑冲突标记
        conflict_flag = "⚠️冲突" if primary_rr.get("logic_conflict", False) else ""

        # v6.7 ML 一致性标签：仅作展示，不参与硬筛（与 ml_direction_gate=False 配套）
        # 同向：ML 预测方向 与 RR 通过性 一致；反向：方向相反（提示交易者注意）
        _ml_pred_for_disp = primary_rr.get("expected_return", 0.0)
        if _ml_pred_for_disp == 0.0:
            ml_consistency = "—"  # ML 缺数
        elif (_ml_pred_for_disp > 0) == bool(rr_pass):
            ml_consistency = "✅同向"
        else:
            ml_consistency = "⚠️反向"

        # v6.2 质量徽章映射
        _quality_badge = {
            "good": "💎 优质",
            "marginal": "⚠️ 临界",
            "poor": "❌ 较差",
        }.get(primary_rr.get("quality_flag", "poor"), "—")

        all_rows.append({
            "代码": ticker,
            "行业": industry,
            "综合评分": round(composite, 2),
            "推荐持仓时长": hold_period,
            "ML预测涨幅(%)": primary_rr["expected_return"],
            "ML置信度": primary_rr.get("confidence", 0),
            "技术目标涨幅(%)": primary_rr["target_price_pct"],
            "ATR止损(%)": primary_rr["stop_loss_pct"],
            "风险回报比": primary_rr["risk_reward_ratio"],
            # v6.7 ML 一致性（展示列，不参与筛选）
            "ML一致性": ml_consistency,
            # v6.2 新增：净 R:R / 质量 / 趋势 / 波动 / Fib
            "净R:R(扣摩擦)": primary_rr.get("rr_net", 0),
            "质量等级": _quality_badge,
            "ADX": primary_rr.get("adx", 0),
            "Hurst_eff": primary_rr.get("hurst_eff", 0.5),
            "止损乘数": primary_rr.get("atr_multiplier", 1.5),
            "HV分位": primary_rr.get("hv_rank", 0.5),
            "Fib扩展": "✅" if primary_rr.get("fib_active", False) else "—",
            "目标来源": primary_rr.get("target_src", "N/A"),
            "入场价($)": primary_rr.get("entry_price", 0),
            "目标价($)": primary_rr.get("target_price", 0),
            "止损价($)": primary_rr.get("stop_price", 0),
            "操作建议": timing_note,
            "逻辑冲突": conflict_flag,
            "筛选状态": status,
            "淘汰原因": reject_reason,
            "核心利好原因": reasons,
        })

    result_df = pd.DataFrame(all_rows)
    if result_df.empty:
        return result_df

    result_df = result_df.sort_values("综合评分", ascending=False).reset_index(drop=True)

    if return_all:
        return result_df

    # 向后兼容：只返回推荐标的，不含状态列
    recommended = result_df[result_df["筛选状态"] == "✅推荐"].copy()
    recommended = recommended.drop(columns=["筛选状态", "淘汰原因"], errors="ignore")
    return recommended.reset_index(drop=True)


def _generate_reasons(
    ticker: str,
    composite_scores: pd.DataFrame,
    fundamentals_df: pd.DataFrame,
    ai_membership_df: pd.DataFrame,
    macro_adjustment: Dict[str, float],
    rr: Dict[str, float],
) -> str:
    """生成自然语言的核心利好原因。"""
    reasons = []

    # AI 产业链
    if ticker in ai_membership_df.index:
        row = ai_membership_df.loc[ticker]
        if row.get("is_ai_upstream", False):
            subsector = row.get("ai_subsector", "")
            subsector_names = {
                "semiconductor": "半导体核心",
                "foundry": "先进制程代工",
                "hbm_memory": "HBM存储",
                "optical_networking": "光通信互联",
                "server_power_cooling": "服务器电源/散热",
                "datacenter_cloud": "数据中心基础设施",
                "power_infra": "电力基础设施",
                "ai_platform": "AI平台生态",
                "eda_design_tools": "EDA/设计工具",
                "ai_servers": "AI服务器",
                "ai_vertical": "AI垂直应用",
                "edge_computing": "边缘计算",
            }
            name = subsector_names.get(subsector, "AI上游")
            reasons.append(f"【AI产业】{name}核心标的")

    # 基本面
    if ticker in fundamentals_df.index:
        fund = fundamentals_df.loc[ticker]
        eps_g = fund.get("eps_growth")
        fcf = fund.get("free_cash_flow")
        if pd.notna(eps_g) and eps_g > 0.15:
            reasons.append(f"【基本面】盈利增速{eps_g*100:.0f}%超预期")
        if pd.notna(fcf) and fcf > 1e9:
            reasons.append(f"【基本面】自由现金流${fcf/1e9:.1f}B充裕")

    # 技术面
    if ticker in composite_scores.index:
        tech = composite_scores.loc[ticker].get("technical_score", 0)
        if tech > 70:
            reasons.append("【技术面】MACD金叉+强势突破形态")
        elif tech > 50:
            reasons.append("【技术面】动量指标积极")

    # 宏观
    risk_level = macro_adjustment.get("risk_level", "medium")
    if risk_level == "low":
        reasons.append("【宏观】市场风险偏好良好")
    elif risk_level == "high":
        reasons.append("【宏观】注意宏观风险，严格止损")

    # R:R
    reasons.append(f"【赔率】风险回报比{rr['risk_reward_ratio']:.1f}:1")

    return " | ".join(reasons) if reasons else "综合评分靠前"




# ============================================================
# v6.2 Self-Test: Scenario Simulation
# ============================================================
def _synth_ohlc_scenario(scenario: str, n_days: int = 260, seed: int = 42) -> pd.DataFrame:
    """
    生成三种典型市场情景的合成 OHLC 数据：
      A: 强动量突破 (steady drift, low noise, near ATH)
      B: 弱势震荡 (sideways AR(1), no drift)
      C: 极高波动 (drift+heavy noise, washout-prone)
    """
    rng = np.random.default_rng(seed)
    if scenario == 'A':
        # 强趋势：稳态强势上涨。drift 主导 noise（>2x），形成持续高 ADX
        daily_drift = 0.006   # ≈ 1.5% 周复利 ~ 强势股
        daily_noise = 0.008
        log_returns = rng.normal(daily_drift, daily_noise, n_days)
    elif scenario == 'B':
        # 震荡：mean-reverting AR(1), 无趋势
        log_returns = np.zeros(n_days)
        x = 0.0
        for i in range(n_days):
            x = 0.7 * x + rng.normal(0, 0.014)
            log_returns[i] = -0.7 * x  # 强 mean reversion 让累积接近 0
        # 重新构造：纯随机 + 反转
        log_returns = rng.normal(0.0, 0.015, n_days)
    else:  # 'C': 高波动
        daily_drift = 0.001
        daily_noise = 0.045   # ≈日 4.5% 波动
        log_returns = rng.normal(daily_drift, daily_noise, n_days)

    log_close = np.log(50.0) + np.cumsum(log_returns)
    close = np.exp(log_close)

    # B 情景：把价格强制限制在 [45, 55] 区间
    if scenario == 'B':
        close = 50.0 + (close - close.mean()) * (3.0 / max(close.std(), 1e-6))

    # 日内振幅：A/B 小，C 大
    intraday = 0.006 if scenario == 'A' else (0.005 if scenario == 'B' else 0.025)
    high = close * (1 + np.abs(rng.normal(0, intraday, n_days)))
    low = close * (1 - np.abs(rng.normal(0, intraday, n_days)))
    open_ = close * (1 + rng.normal(0, intraday * 0.5, n_days))
    df = pd.DataFrame({
        'Open': open_,
        'High': np.maximum.reduce([high, close, open_]),
        'Low': np.minimum.reduce([low, close, open_]),
        'Close': close,
        'Volume': rng.integers(1_000_000, 5_000_000, n_days),
    })
    return df


if __name__ == '__main__':
    print('=' * 76)
    print(' v6.2 风险回报比 — 情景模拟表 (Scenario Simulation)')
    print('=' * 76)

    scenarios = {
        'A': '强动量突破 (Breakout, ADX≈40+, near ATH)',
        'B': '弱势震荡 (Range Bound, ADX≈15)',
        'C': '极高波动 (High Volatility, ATR≈5%)',
    }

    rows = []
    for scen, label in scenarios.items():
        df_synth = _synth_ohlc_scenario(scen, n_days=260, seed=42 if scen=='A' else (7 if scen=='B' else 13))
        # 构造一个空的 predictions（只测技术面+止损路径）
        preds = pd.DataFrame(index=['SYN'], columns=[
            'predicted_7d', 'confidence_7d', 'predicted_5d', 'confidence_5d',
            'predicted_1d', 'confidence_1d',
        ]).fillna(0.0)
        # 给一个温和的 ML 预测，让 ML 不主导
        preds.loc['SYN', 'predicted_7d'] = 3.0
        preds.loc['SYN', 'confidence_7d'] = 50.0
        result = compute_risk_reward_ratio({'SYN': df_synth}, preds, 'SYN', horizon='7d')
        rows.append((scen, label, result))

    # 表头
    cols = ['场景', 'ADX', 'trend_str', 'H_eff', 'HV_rank', 'ATR_mult',
            'tech_target%', 'fib?', 'stop%', 'RR_名义', 'RR_净', '质量']
    widths = [4, 6, 9, 6, 8, 9, 13, 6, 7, 8, 7, 8]
    print()
    print(' | '.join(c.ljust(w) for c, w in zip(cols, widths)))
    print('-' * (sum(widths) + 3 * (len(cols) - 1)))

    for scen, label, r in rows:
        vals = [
            scen,
            f"{r['adx']:.1f}",
            f"{r['trend_strength']:.2f}",
            f"{r['hurst_eff']:.2f}",
            f"{r['hv_rank']:.2f}",
            f"{r['atr_multiplier']:.2f}",
            f"{r['target_price_pct']:.2f}%",
            'Y' if r['fib_active'] else 'N',
            f"{r['stop_loss_pct']:.2f}%",
            f"{r['risk_reward_ratio']:.2f}",
            f"{r['rr_net']:.2f}",
            r['quality_flag'],
        ]
        print(' | '.join(v.ljust(w) for v, w in zip(vals, widths)))

    print()
    print('详细输出:')
    for scen, label, r in rows:
        print(f'\n[{scen}] {label}')
        for k in ['target_src', 'blend_weight', 'fib_target_pct',
                  'eff_reward_net', 'eff_risk_net', 'entry_price',
                  'target_price', 'stop_price']:
            if k in r:
                print(f'  {k:18s}: {r[k]}')

    print()
    print('=' * 76)
    print(' 期望行为验证 (Acceptance Criteria)')
    print('=' * 76)

    a, b, c = [r for _, _, r in rows]
    # A: 强趋势 → ADX 高，trend_strength > 0
    assert a['adx'] >= b['adx'], f"A ADX={a['adx']} 应 >= B ADX={b['adx']}"
    assert a['trend_strength'] > 0.0, f"A trend_strength={a['trend_strength']} 应 >0"
    assert a['target_price_pct'] > 3.0, f"A target={a['target_price_pct']} 应 >3%"
    # B: 弱势震荡 → fib 不启用
    assert b['fib_active'] == False, 'B Fib 不应启用'
    # C: 高波动 → ATR mult 至少在 v6.4 区间下限以上 (>=1.0)
    assert c['atr_multiplier'] >= 1.0, f"C ATR mult={c['atr_multiplier']} 应>=1.0"
    # C 单日波动 4.5%，ATR 自然高，止损宽于 B
    assert c['stop_loss_pct'] > b['stop_loss_pct'], 'C 止损应宽于 B'
    print('  ✅ A: 强动量 ADX 最高 + 目标 >3%')
    print('  ✅ B: 震荡不触发 Fib')
    print('  ✅ C: 高波自动加宽止损')
    print()
    print('All assertions passed.')
