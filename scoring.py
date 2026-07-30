"""
多维度加权评分系统 (Scoring System) — v6.0 方案B（平衡型多因子）
─────────────────────────────────────────────────────────────
权重分配 (Total = 100%，与 config.SCHEME_B_WEIGHTS 保持单一事实源)：
  1. M_12_1       (18%)  Jegadeesh & Titman (1993)  12-1 月截面动量
  2. STMOM        (15%)  Medhat & Schmeling (2022)  短动量 × 换手率条件
  3. Quality      (15%)  Novy-Marx (2013) / AQR QMJ 盈利能力+现金流
  4. Low-IVOL     (12%)  Ang, Hodrick, Xing, Zhang (2006) 低特质波动
  5. EarnRevision (12%)  分析师预期修正代理（eps_growth + rev_growth）
  6. Trend        (10%)  George & Hwang (2004) 52W high + 多均线结构
  7. RS_63        (10%)  Grinblatt & Moskowitz (1999) 相对强度
  8. Liquidity     (8%)  Amihud (2002) 成交额 + 硬门控 ($5M/日)

核心流程：winsorize(±3σ) → 行业中性化 → z-score → 加权求和 → 映射 0-100
宏观 macro_beta_signal 已降级为门控（≤0 清空推荐池），不计入评分。
AI 产业链已降级为股票池过滤器，不计入评分。

v5.x 遗留函数（score_fundamentals / score_ai_resonance / score_technical_momentum /
score_macro_beta / compute_composite_score 4-arg 版本）保留为兼容入口，
供不具备 price_data 的调用点使用，但不再是主评分路径。
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import (
    MACD_FAST,
    MACD_SIGNAL,
    MACD_SLOW,
    MA_LONG_PERIOD,
    MTM_PERIODS,
    OBV_TREND_PERIOD,
    RS_LOOKBACK_DAYS,
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
    RSI_PERIOD,
    SHARPE_LOOKBACK,
    WEIGHTS,
    AI_PURITY_ENABLERS,
    AI_PURITY_ADOPTERS,
    SECTOR_BETA_MAP,
)

logger = logging.getLogger(__name__)


# ============================================================
# 技术指标计算
# ============================================================

def compute_rsi(series: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """计算 RSI 指标。"""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi


def compute_macd(
    series: pd.Series,
    fast: int = MACD_FAST,
    slow: int = MACD_SLOW,
    signal: int = MACD_SIGNAL,
) -> Dict[str, pd.Series]:
    """计算 MACD 指标，返回 macd_line, signal_line, histogram。"""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return {
        "macd_line": macd_line,
        "signal_line": signal_line,
        "histogram": histogram,
    }


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """安全获取列，处理 MultiIndex 和普通列名两种情况。"""
    if name in df.columns:
        s = df[name]
    else:
        # 兼容 yfinance MultiIndex 列 ('Close', 'NVDA') 等
        candidates = [c for c in df.columns if (isinstance(c, tuple) and c[0] == name) or str(c) == name]
        if candidates:
            s = df[candidates[0]]
        else:
            return pd.Series(dtype=float)
    return s.squeeze() if isinstance(s, pd.DataFrame) else s


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """计算 ATR (Average True Range)，用于止损/风控。"""
    try:
        high = _col(df, "High")
        low = _col(df, "Low")
        close = _col(df, "Close")
        if high.empty or low.empty or close.empty:
            return pd.Series(dtype=float)
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period, min_periods=period).mean()
        return atr
    except Exception:
        return pd.Series(dtype=float)


def compute_obv_trend(df: pd.DataFrame, period: int = OBV_TREND_PERIOD) -> float:
    """
    计算 OBV 趋势斜率（量价共振指标）。
    正斜率 = 成交量支持上涨（量价配合），负斜率 = 量价背离或下跌。
    返回标准化后的斜率（相对于近期OBV均值），范围约 -1 ~ +1。
    """
    try:
        close = _col(df, "Close")
        volume = _col(df, "Volume")
        if close.empty or volume.empty or len(close) < period + 5:
            return 0.0
        # 计算 OBV（量能累计）
        direction = np.sign(close.diff()).fillna(0)
        obv = (direction * volume).cumsum()
        # 取近 period 天的 OBV，计算线性趋势斜率
        recent_obv = obv.tail(period).reset_index(drop=True)
        if len(recent_obv) < 5:
            return 0.0
        x = np.arange(len(recent_obv))
        slope = float(np.polyfit(x, recent_obv, 1)[0])
        # 用 OBV 近期均值标准化，消除股票间成交量量级差异
        avg_obv_abs = float(recent_obv.abs().mean())
        if avg_obv_abs > 0:
            slope_norm = slope / avg_obv_abs
        else:
            slope_norm = 0.0
        return float(np.clip(slope_norm, -1.0, 1.0))
    except Exception:
        return 0.0


# ============================================================
# 1. 基本面质量评分 (35%) — v4.1 重构
# ============================================================

def score_fundamentals(fundamentals_df: pd.DataFrame) -> pd.Series:
    """
    基本面质量因子评分 (35% 权重)。

    v4.1 核心改进 — 修复"估值陷阱"致命伤：
    ─────────────────────────────────────────
    旧版缺陷：PE 5-30 最高分 → 把所有高PE成长股（NVDA PE=40+）剔除
    修复方案：
      1. 废除静态PE。引入 PEG（P/E to Growth）——适合高增长AI公司。
         PEG < 1 → 相对低估（+25）| PEG 1-2 → 合理（+15）| PEG 2-3 → 溢价（+8）
      2. 新增 R&D/Revenue 比 ——技术壁垒衡量指标。
         > 20%（NVDA/GOOGL级别）→ +20 | 10-20% → +12 | 5-10% → +5
      3. 保留 FCF（绝对量 + 正现金流）、ROE、利润率

    评分上限：原始满分约 100分，归一化至 [0, 100]
    """
    scores = pd.Series(0.0, index=fundamentals_df.index, dtype=float)

    for ticker in fundamentals_df.index:
        row = fundamentals_df.loc[ticker]
        s = 0.0

        # ── 1. 自由现金流 (FCF) — 最大 30 分 ──
        fcf = row.get("free_cash_flow")
        if pd.notna(fcf) and fcf > 0:
            s += 20
            if fcf > 1e9:   # > $1B 超大FCF
                s += 10

        # ── 2. PEG (P/E to Growth) — 最大 25 分 ──
        # 优先使用 yfinance 提供的 pegRatio；若无则用 PE/eps_growth 估算
        peg = row.get("peg_ratio")
        if pd.isna(peg) or peg is None:
            pe = row.get("pe_ratio")
            eps_g = row.get("eps_growth")
            if pd.notna(pe) and pd.notna(eps_g) and eps_g > 0 and pe > 0:
                peg = pe / (eps_g * 100)   # EPS增长率 % 形式
        if pd.notna(peg) and peg is not None and peg > 0:
            if peg < 1.0:
                s += 25     # 增速充分支撑估值（经典成长股优质区间）
            elif peg < 2.0:
                s += 15     # 合理溢价
            elif peg < 3.0:
                s += 8      # 较高但尚可
            # peg >= 3 or < 0: 不加分

        # ── 3. ROE（净资产收益率）— 最大 20 分 ──
        roe = row.get("roe")
        if pd.notna(roe):
            if roe > 0.25:
                s += 20
            elif roe > 0.15:
                s += 12
            elif roe > 0.08:
                s += 5

        # ── 4. R&D / Revenue 比（技术壁垒指标）— 最大 20 分 ──
        rd = row.get("rd_expense")
        rev = row.get("total_revenue")
        if pd.notna(rd) and pd.notna(rev) and rev > 0 and rd > 0:
            rd_ratio = rd / rev
            if rd_ratio > 0.20:
                s += 20     # NVDA/GOOGL 级别高研发密度
            elif rd_ratio > 0.10:
                s += 12
            elif rd_ratio > 0.05:
                s += 5
        else:
            # R&D数据缺失时用毛利率作为技术壁垒代理（高毛利通常对应高技术护城河）
            margin = row.get("profit_margin")
            if pd.notna(margin):
                if margin > 0.30:
                    s += 8      # 部分替代
                elif margin > 0.15:
                    s += 4

        # ── 5. 利润率（净利润质量）— 最大 10 分 ──
        margin = row.get("profit_margin")
        if pd.notna(margin):
            if margin > 0.20:
                s += 10
            elif margin > 0.10:
                s += 5

        # ── 6. EPS 增长率（成长验证）— 最大 15 分 ──
        eps_g = row.get("eps_growth")
        if pd.notna(eps_g):
            if eps_g > 0.25:
                s += 15
            elif eps_g > 0.10:
                s += 8
            elif eps_g > 0:
                s += 3

        scores[ticker] = s

    # 归一化到 [0, 100]
    max_score = scores.max()
    if max_score > 0:
        scores = (scores / max_score) * 100
    return scores


# ============================================================
# 2. AI 纯度/共振评分 (10%) — v4.1 降级为辅助权重
# ============================================================

def score_ai_resonance(
    ai_membership_df: pd.DataFrame,
    macro_adjustment: Dict[str, float],
) -> pd.Series:
    """
    AI 纯度/共振评分（辅助权重 10%）。

    v4.1 重新定位：从"主驱动力(30%)"降级为"行业溢价系数(10%)"。
    ─────────────────────────────────────────────────────────────
    设计哲学：区分 Enabler（核心赋能者）与 Adopter（边缘受益者）：
      - Enabler: 无AI就无法正常运转的公司（芯片/EDA/封装/数据中心硬件）
        → 基础分 100，乘以子行业溢价系数（0.7~1.0）
      - Adopter: 用AI改善产品的公司（SaaS/垂直应用/电力基建）
        → 基础分 60，乘以子行业系数（0.5~0.8）
    宏观加成（VIX低/情绪好时 Tech加成微幅提升）。
    """
    # Enabler子行业 → 满分100 × 权重
    enabler_weights = {
        "semiconductor":    1.00,   # GPU/AI芯片：最高纯度
        "eda_design_tools": 1.00,   # EDA工具：AI芯片必需品
        "foundry":          0.95,   # 晶圆代工
        "hbm_memory":       0.90,   # HBM存储/先进封装
        "optical_networking": 0.85, # AI数据中心网络
        "server_power_cooling": 0.85,# AI服务器电源散热
        "ai_servers":       0.80,   # AI服务器整机
    }
    # Adopter子行业 → 满分60 × 权重
    adopter_weights = {
        "datacenter_cloud": 0.80,   # 云/数据中心平台
        "ai_platform":      0.75,   # AI软件/安全/开发工具
        "edge_computing":   0.70,   # 边缘AI
        "ai_vertical":      0.60,   # SaaS/机器人/自动驾驶
        "power_infra":      0.50,   # 电力基础设施（间接受益）
    }

    tech_boost = macro_adjustment.get("tech_weight_boost", 0.0)
    scores = pd.Series(0.0, index=ai_membership_df.index, dtype=float)

    for ticker in ai_membership_df.index:
        row = ai_membership_df.loc[ticker]
        is_ai = row.get("is_ai_upstream", False)
        subsector = row.get("ai_subsector", "none")

        if not is_ai:
            scores[ticker] = 5   # 非AI候选池基础分
            continue

        if subsector in enabler_weights:
            base = 100
            w = enabler_weights[subsector]
        elif subsector in adopter_weights:
            base = 60
            w = adopter_weights[subsector]
        else:
            base = 50
            w = 0.5

        s = base * w * (1 + tech_boost * 0.5)   # 宏观加成幅度减半（辅助权重）
        scores[ticker] = min(s, 100)

    return scores


# ============================================================
# 3. 技术面动量评分 (25%) — v4.1 全面动量化重构
# ============================================================

def score_technical_momentum(
    price_data: Dict[str, pd.DataFrame],
    tickers: List[str],
    spy_data: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """
    技术面动量评分（25% 权重）。

    v4.1 核心改进 — 修复"动量错配"致命伤：
    ─────────────────────────────────────────
    旧版缺陷：RSI 30-50(超卖回升) +30 → 专门奖励"跌得深"的逆势股
             → AI龙头（NVDA RSI=70+）得0分，跌30%的垃圾股反而得高分

    修复方案：删除所有"超卖奖励"逻辑，改为全面动量驱动：
      1. 相对强度(Relative Strength vs SPY)  — 最大35分：
           跑赢SPX 50%+ → +35 | 跑赢20%+ → +25 | 跑赢5%+ → +15 | 同步 → +8
      2. 价格动能(MTM, 1/3/6月均值)          — 最大25分：
           综合MTM > 30% → +25 | >15% → +18 | >5% → +10 | >0 → +4
      3. OBV趋势（量价共振）                 — 最大15分：
           OBV强势上扬 → +15 | 温和上升 → +8 | 下降 → 0
      4. RSI 动量确认（确认强势，不再奖励低RSI）— 最大15分：
           RSI ≥ 65 → +15（趋势强劲） | RSI 50-65 → +8 | RSI < 50 → 0
      5. MACD 趋势确认                       — 最大15分：
           金叉 → +15 | 柱状图扩大 → +10 | 死叉惩罚 → -8
      6. 均线结构（趋势方向）                — 最大10分：
           价格 > MA20 & MA20 > MA50 → +10 | 部分满足 → +5
    """
    scores = pd.Series(0.0, index=tickers, dtype=float)

    # 计算 SPY 基准收益率（用于相对强度）
    spy_returns = {}   # period -> spy_return
    if spy_data is not None and len(spy_data) >= 30:
        try:
            spy_close = _col(spy_data, "Close")
            for period in MTM_PERIODS:
                if len(spy_close) >= period:
                    spy_ret = (spy_close.iloc[-1] / spy_close.iloc[-period] - 1)
                    spy_returns[period] = float(spy_ret)
        except Exception:
            pass

    for ticker in tickers:
        if ticker not in price_data:
            continue
        df = price_data[ticker]
        if len(df) < 30:
            continue
        try:
            close = _col(df, "Close")
            if close.empty:
                continue
            s = 0.0

            # ── 1. 相对强度 (RS vs SPY) ────────────────────
            # 使用 RS_LOOKBACK_DAYS (约6个月) 的相对收益率
            rs_period = min(RS_LOOKBACK_DAYS, len(close) - 1)
            if rs_period >= 20:
                stock_ret = float(close.iloc[-1] / close.iloc[-rs_period] - 1)
                spy_ret_ref = spy_returns.get(
                    # 选最接近 rs_period 的已计算窗口
                    min(MTM_PERIODS, key=lambda p: abs(p - rs_period)),
                    None
                )
                if spy_ret_ref is not None:
                    rs_ratio = stock_ret - spy_ret_ref   # 超额收益（百分点）
                else:
                    rs_ratio = stock_ret    # 无SPY数据时用绝对收益代替

                if rs_ratio > 0.50:
                    s += 35    # 大幅跑赢 SPY 50%+ → 明确领涨
                elif rs_ratio > 0.20:
                    s += 25    # 跑赢 20%+
                elif rs_ratio > 0.05:
                    s += 15    # 跑赢 5%+
                elif rs_ratio > -0.05:
                    s += 8     # 基本同步（±5%以内）
                # 跑输 SPY >5% → 不加分

            # ── 2. 价格动能 (MTM，多时间框架) ──────────────
            mtm_scores = []
            for period in MTM_PERIODS:
                if len(close) >= period:
                    ret = float(close.iloc[-1] / close.iloc[-period] - 1)
                    mtm_scores.append(ret)
            if mtm_scores:
                avg_mtm = float(np.mean(mtm_scores))
                if avg_mtm > 0.30:
                    s += 25
                elif avg_mtm > 0.15:
                    s += 18
                elif avg_mtm > 0.05:
                    s += 10
                elif avg_mtm > 0:
                    s += 4
                # 负收益 → 不加分（动量为负则无奖励）

            # ── 3. OBV 趋势（量价共振）──────────────────────
            obv_slope = compute_obv_trend(df)
            if obv_slope > 0.3:
                s += 15    # 量能强势支撑
            elif obv_slope > 0.05:
                s += 8     # 温和量能配合
            # 负OBV斜率 → 量价背离，不加分

            # ── 4. RSI 动量确认（确认强势，而非奖励超卖）──
            # 重要修复：RSI高 = 趋势强劲，此处奖励高RSI
            rsi = compute_rsi(close)
            latest_rsi = float(rsi.iloc[-1]) if not rsi.empty else 50
            if pd.notna(latest_rsi):
                if latest_rsi >= 65:
                    s += 15    # 强势区间（AI龙头常驻区间）
                elif latest_rsi >= 50:
                    s += 8     # 温和强势
                # RSI < 50 → 不加分（弱势阶段）
                # 注意：不再惩罚高RSI（旧版 RSI≥75 → -10 已删除）

            # ── 5. MACD 趋势确认 ─────────────────────────────
            macd = compute_macd(close)
            hist = macd["histogram"]
            if len(hist) >= 2:
                curr_hist = hist.iloc[-1]
                prev_hist = hist.iloc[-2]
                if pd.notna(curr_hist) and pd.notna(prev_hist):
                    if curr_hist > 0 and prev_hist <= 0:
                        s += 15   # 金叉（最强信号）
                    elif curr_hist > prev_hist and curr_hist > 0:
                        s += 10   # 柱状图扩大（动量加速）
                    elif curr_hist < 0 and prev_hist >= 0:
                        s -= 8    # 死叉（看空信号）

            # ── 6. 均线结构（趋势方向确认）──────────────────
            ma20 = close.rolling(20).mean()
            ma50 = close.rolling(50).mean()
            structure_pts = 0
            if len(ma20) > 0 and pd.notna(ma20.iloc[-1]):
                if close.iloc[-1] > ma20.iloc[-1]:
                    structure_pts += 5    # 价格站上20日均线
                if len(ma50) > 0 and pd.notna(ma50.iloc[-1]):
                    if ma20.iloc[-1] > ma50.iloc[-1]:
                        structure_pts += 5  # 多头排列
            s += structure_pts

            scores[ticker] = max(s, 0)
        except Exception as exc:
            logger.debug("技术评分 %s 异常: %s", ticker, exc)
            continue

    # 归一化到 [0, 100]
    valid = scores[scores > 0]
    if len(valid) > 0 and valid.max() > 0:
        scores = scores.clip(lower=0)
        scores = (scores / scores.max()) * 100
    return scores


# ============================================================
# 4. 宏观风险分 评分 (35%) — v5.0 机构化重构
# ============================================================
# 参照框架：
#   - Bridgewater : 宏观状态切换 / 风险开关
#   - MSCI Barra  : 行业与宏观作为正交风险暴露维度
#   - AQR         : 时间序列信号（宏观方向）决定全市场风险偏好
#
# 子项权重（组内 = 100%，再映射到 [0, 100]）：
#   1. 宏观环境分 (60%) — macro_beta_signal ∈ [-1,1] 线性映射
#   2. 行业beta  (25%) — SECTOR_BETA_MAP × 宏观方向 (顺周期/防御切换)
#   3. 个股beta  (15%) — 相对宏观方向修正，控制个股成分 ≤ 20%
# ============================================================

def score_macro_beta(
    price_data: Dict[str, pd.DataFrame],
    tickers: List[str],
    macro_adjustment: Dict[str, float],
    fundamentals_df: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """
    宏观风险分 评分（35% 权重）— 纯宏观+行业方向信号。

    设计目标：
    ─────────────────────────────────────────
    避免“宏观赔率”把个股Sharpe/MA混入的旧问题。
    当宏观风险分_signal ≤ 0 时，所有股票得分压到 ≤ 25（后续由 risk_reward 硬门控禁买）。
    """
    signal = float(macro_adjustment.get("macro_beta_signal", 0.0))
    global_mul = float(macro_adjustment.get("global_odds_multiplier", 1.0))

    # ── (1) 宏观环境分 (60%)：signal 从 [-1,1] 映射到 [0,100] ──
    #   signal= 1  → 100 ;  signal= 0  → 50 ;  signal=-1 → 0
    env_score = 50.0 + signal * 50.0
    env_score = float(np.clip(env_score, 0.0, 100.0))

    # 当宏观禁买区间 (signal<=0)，全局压制，让推荐链路失效
    env_gate_mul = 1.0 if signal > 0 else 0.5  # 负方向直接腰斩

    scores = pd.Series(0.0, index=tickers, dtype=float)

    # 取 AI 子行业 → 行业 beta
    ai_subsector_map: Dict[str, str] = {}
    stock_beta_map: Dict[str, float] = {}
    if fundamentals_df is not None:
        if "ai_subsector" in fundamentals_df.columns:
            ai_subsector_map = fundamentals_df["ai_subsector"].to_dict()
        if "beta" in fundamentals_df.columns:
            stock_beta_map = fundamentals_df["beta"].to_dict()

    for ticker in tickers:
        try:
            # ── (2) 行业beta 分量 (25%) ──
            sub = ai_subsector_map.get(ticker, "none") or "none"
            sector_beta = float(SECTOR_BETA_MAP.get(sub, 1.0))
            # 顺周期逻辑：宏观好 → 高beta 加分；宏观差 → 低beta (<1) 反而加分
            if signal >= 0:
                # 高beta 受益；以 1.0 为基准 ±0.35 映射
                sec_raw = 50.0 + (sector_beta - 1.0) * 100.0   # 1.35→85, 0.80→20
            else:
                # 防御反转：低beta 反而加分
                sec_raw = 50.0 + (1.0 - sector_beta) * 100.0
            sec_score = float(np.clip(sec_raw, 0.0, 100.0))

            # ── (3) 个股beta 修正 (15%) ──
            sb = stock_beta_map.get(ticker, None)
            if sb is None or pd.isna(sb):
                stk_score = 50.0   # 数据缺失 → 中性
            else:
                sb = float(sb)
                # 方向一致性：宏观为正→高beta个股加分；宏观为负→低beta个股加分
                if signal >= 0:
                    stk_raw = 50.0 + (sb - 1.0) * 40.0
                else:
                    stk_raw = 50.0 + (1.0 - sb) * 40.0
                stk_score = float(np.clip(stk_raw, 0.0, 100.0))

            # ── 组内加权（60/25/15）──
            raw = env_score * 0.60 + sec_score * 0.25 + stk_score * 0.15

            # 应用全局宏观乘数（来自 VIX/情绪/事件风险 综合调整）
            raw *= global_mul
            # 宏观负方向二次压制（保证 signal≤0 时多数股票无法通过综合评分门槛）
            raw *= env_gate_mul

            scores[ticker] = float(np.clip(raw, 0.0, 100.0))
        except Exception as exc:
            logger.debug("宏观风险分 评分 %s 异常: %s", ticker, exc)
            scores[ticker] = 0.0

    return scores


# ── 兼容别名：保持外部调用不中断 ──
def score_macro_odds(
    price_data: Dict[str, pd.DataFrame],
    tickers: List[str],
    macro_adjustment: Dict[str, float],
    fundamentals_df: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """[DEPRECATED] v5.0 起改名为 score_macro_beta，此处仅保留转发别名。"""
    return score_macro_beta(price_data, tickers, macro_adjustment, fundamentals_df)


def _legacy_score_macro_odds_unused(*args, **kwargs) -> pd.Series:
    """[REMOVED] v4.1 逻辑在 v5.0 中被 score_macro_beta 替代；保留占位避免外部 import 失败。"""
    raise NotImplementedError("score_macro_odds 已在 v5.0 重构为 score_macro_beta")


# ============================================================
# 5. 综合评分 — v6.0 方案B（平衡型多因子）
# ============================================================
# 9 因子横截面框架（v6.7）：
#   winsorize(±3σ) → 行业中性化（子行业均值中心化） → z-score → 加权求和 → 线性映射至 0-100
#
# 因子清单（引用学术文献）：
#   1. M_12_1      (18%)  Jegadeesh & Titman (1993)
#   2. STMOM       (15%)  Medhat & Schmeling (2022, RFS)
#   3. Quality     (15%)  Novy-Marx (2013) / AQR QMJ
#   4. Low-IVOL    (12%)  Ang, Hodrick, Xing, Zhang (2006)
#   5. EarnRevision(12%)  分析师预期改进（yfinance 代理）
#   6. Trend       (10%)  George & Hwang (2004) 52W high
#   7. RS_63       (10%)  Grinblatt & Moskowitz (1999)
#   8. Liquidity    (8%)  Amihud (2002) 成交额因子 + 硬门控
#
# 宏观因子已降级为硬门控（macro_engine.macro_beta_signal ≤ 0 → 清空推荐池）
# AI 共振降级为股票池过滤器（AI_UPSTREAM_POOL）
# ============================================================

def _winsorize_zscore(series: pd.Series, sigma: float = 3.0) -> pd.Series:
    """横截面 winsorize ±σ → z-score。空 Series / 全 NaN 返回全 0。"""
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        return pd.Series(0.0, index=series.index)
    mu = s.mean(skipna=True)
    sd = s.std(skipna=True)
    if not sd or np.isnan(sd) or sd == 0:
        return pd.Series(0.0, index=series.index)
    z = (s - mu) / sd
    z = z.clip(lower=-sigma, upper=sigma)
    # 再 winsorize 后再标准化一次以稳定尺度
    mu2 = z.mean(skipna=True)
    sd2 = z.std(skipna=True) or 1.0
    return ((z - mu2) / sd2).fillna(0.0)


def _industry_neutralize(raw: pd.Series, industry_map: Dict[str, str]) -> pd.Series:
    """行业中性化：减去所属子行业均值。industry_map 缺失者归入 'none'。"""
    if raw.empty:
        return raw
    groups = pd.Series({t: industry_map.get(t, "none") for t in raw.index}, index=raw.index)
    df = pd.DataFrame({"v": pd.to_numeric(raw, errors="coerce"), "g": groups})
    means = df.groupby("g")["v"].transform("mean")
    return (df["v"] - means).fillna(0.0)


# ── 单因子原值计算（截面 Series） ───────────────────────────

def factor_mom_12_1(price_data: Dict[str, pd.DataFrame], tickers: List[str]) -> pd.Series:
    """Jegadeesh-Titman (1993) 12-1月动量: P[t-21] / P[t-252] - 1。"""
    out = {}
    for t in tickers:
        df = price_data.get(t)
        if df is None or df.empty:
            continue
        close = _col(df, "Close").dropna()
        if len(close) < 260:
            continue
        try:
            p_21 = float(close.iloc[-22])
            p_252 = float(close.iloc[-253])
            if p_252 > 0:
                out[t] = p_21 / p_252 - 1.0
        except Exception:
            continue
    return pd.Series(out, dtype=float)


def factor_stmom(price_data: Dict[str, pd.DataFrame], tickers: List[str]) -> pd.Series:
    """Medhat-Schmeling (2022) 短期动量 × 换手率条件。
    r_1m = P[t-1]/P[t-21] - 1
    turnover_20d = mean(volume / shares_out)；shares_out 缺失时用 dollar_vol 的分位数代理。
    高换手分位(≥70%) → r_1m；低换手(≤30%) → -r_1m；中位 → 0.5·r_1m
    """
    r1m = {}
    turnover_proxy = {}  # 用 20D 成交量 / 20D 均量 的 z 代理
    for t in tickers:
        df = price_data.get(t)
        if df is None or df.empty:
            continue
        close = _col(df, "Close").dropna()
        vol = _col(df, "Volume").dropna()
        if len(close) < 25 or len(vol) < 25:
            continue
        try:
            p_now = float(close.iloc[-1])
            p_21 = float(close.iloc[-22])
            if p_21 > 0:
                r1m[t] = p_now / p_21 - 1.0
            # 换手率代理：最近20日成交量均值 / 过去252日成交量中位数
            vol_recent = float(vol.iloc[-20:].mean())
            vol_hist = float(vol.iloc[-min(252, len(vol)):].median()) or 1.0
            turnover_proxy[t] = vol_recent / vol_hist
        except Exception:
            continue
    r1m_s = pd.Series(r1m, dtype=float)
    to_s = pd.Series(turnover_proxy, dtype=float)
    if r1m_s.empty:
        return r1m_s
    # 计算换手率分位
    common = r1m_s.index.intersection(to_s.index)
    r1m_s = r1m_s.reindex(common)
    to_s = to_s.reindex(common)
    q30 = to_s.quantile(0.30)
    q70 = to_s.quantile(0.70)
    def _sign(t, r):
        x = to_s.get(t, np.nan)
        if np.isnan(x):
            return 0.5 * r
        if x >= q70:
            return r
        if x <= q30:
            return -r
        return 0.5 * r
    return pd.Series({t: _sign(t, r) for t, r in r1m_s.items()}, dtype=float)


def factor_reversal_5d(price_data: Dict[str, pd.DataFrame], tickers: List[str]) -> pd.Series:
    """v6.8 短期反转因子（Jegadeesh 1990, Lehmann 1990, RFS 1990）。

    raw = -(P[t]/P[t-5] - 1)   # 上周涨多 → 这周大概率回吐 → 因子值低（坏分）
                               # 上周跌多 → 这周大概率反弹 → 因子值高（好分）

    经验：5-10 日 forward 持仓期最强的横截面 alpha 来源之一。
    AQR 2014《Style Investing》：1-week reversal 在 1990-2014 年美股 IR≈0.6，
    与动量因子相关性 -0.3（天然对冲）；高换手 / 小盘段尤其显著。
    使用 5 日窗口而非 1 日：避开盘口噪声、覆盖一周完整波动。
    """
    out = {}
    for t in tickers:
        df = price_data.get(t)
        if df is None or df.empty:
            continue
        close = _col(df, "Close").dropna()
        if len(close) < 6:
            continue
        try:
            p_now = float(close.iloc[-1])
            p_5 = float(close.iloc[-6])
            if p_5 > 0:
                # 反向：上周表现好 → 因子分低
                out[t] = -(p_now / p_5 - 1.0)
        except Exception:
            continue
    return pd.Series(out, dtype=float)


def factor_quality(fundamentals_df: pd.DataFrame) -> pd.Series:
    """Novy-Marx (2013) / AQR QMJ: 0.4·z(ROE) + 0.3·z(profit_margin) + 0.3·z(FCF/market_cap)。
    由于基本面数据未提供 total_assets，此处用 market_cap 作为分母近似 FCF yield。
    """
    if fundamentals_df is None or fundamentals_df.empty:
        return pd.Series(dtype=float)
    roe = pd.to_numeric(fundamentals_df.get("roe"), errors="coerce")
    pm = pd.to_numeric(fundamentals_df.get("profit_margin"), errors="coerce")
    fcf = pd.to_numeric(fundamentals_df.get("free_cash_flow"), errors="coerce")
    mcap = pd.to_numeric(fundamentals_df.get("market_cap"), errors="coerce")
    fcf_yield = fcf / mcap.replace(0, np.nan)

    z_roe = _winsorize_zscore(roe.fillna(roe.median()))
    z_pm = _winsorize_zscore(pm.fillna(pm.median()))
    z_fy = _winsorize_zscore(fcf_yield.fillna(fcf_yield.median()))
    raw = 0.4 * z_roe + 0.3 * z_pm + 0.3 * z_fy
    return raw


def factor_low_ivol(
    price_data: Dict[str, pd.DataFrame],
    tickers: List[str],
    spy_df: Optional[pd.DataFrame],
    window: int = 60,
) -> pd.Series:
    """Ang-Hodrick-Xing-Zhang (2006) 特质波动率：
    对 r_stock = α + β·r_SPY 做 60 日滚动 OLS，取残差标准差。
    返回 -IVOL（低波高分），按因子"越高越好"约定。
    """
    if spy_df is None or spy_df.empty:
        return pd.Series(dtype=float)
    spy_close = _col(spy_df, "Close").dropna()
    spy_ret = spy_close.pct_change().dropna()
    out = {}
    for t in tickers:
        df = price_data.get(t)
        if df is None or df.empty:
            continue
        close = _col(df, "Close").dropna()
        ret = close.pct_change().dropna()
        # 对齐
        aligned = pd.concat([ret, spy_ret], axis=1, join="inner").dropna()
        if len(aligned) < window:
            continue
        sub = aligned.iloc[-window:]
        y = sub.iloc[:, 0].values
        x = sub.iloc[:, 1].values
        try:
            # OLS: y = a + b·x
            x_mean = x.mean(); y_mean = y.mean()
            cov = ((x - x_mean) * (y - y_mean)).sum()
            var = ((x - x_mean) ** 2).sum() or 1e-12
            beta = cov / var
            alpha = y_mean - beta * x_mean
            resid = y - (alpha + beta * x)
            ivol = float(np.std(resid, ddof=1))
            out[t] = -ivol  # 负号：低波动 → 高因子值
        except Exception:
            continue
    return pd.Series(out, dtype=float)


def factor_earnings_revision(fundamentals_df: pd.DataFrame) -> pd.Series:
    """v6.7 真实分析师预期修正因子（替代 v6.6 的 eps_growth 噪音代理）。

    优先使用 yfinance 真实数据：
      0.7 × z(eps_rev_30d_pct)   ← 30 日 EPS 预测净修正比 ∈ [-1,1]
      0.3 × z(upgrade_net_30d)   ← 30 日券商升降级净次数

    若真实数据覆盖率 < 30%（yfinance 限速或免费数据缺失），自动 fallback 到
    v6.6 旧代理：0.6×eps_growth + 0.4×revenue_growth（弱代理但保证不为空）。

    保留函数名 `factor_earnings_revision` 以兼容 compute_composite_score_v6 调用；
    新名 `factor_analyst_revision` 是别名（更准确的语义）。
    """
    if fundamentals_df is None or fundamentals_df.empty:
        return pd.Series(dtype=float)

    eps_rev = pd.to_numeric(fundamentals_df.get("eps_rev_30d_pct"), errors="coerce")
    upgrade = pd.to_numeric(fundamentals_df.get("upgrade_net_30d"), errors="coerce")

    # 数据稀疏检测：覆盖率 < 30% 走 fallback
    n = len(fundamentals_df)
    real_coverage = (eps_rev.notna().sum() + upgrade.notna().sum()) / max(2 * n, 1)
    if real_coverage < 0.30:
        eps_g = pd.to_numeric(fundamentals_df.get("eps_growth"), errors="coerce")
        rev_g = pd.to_numeric(fundamentals_df.get("revenue_growth"), errors="coerce")
        return 0.6 * eps_g.fillna(0) + 0.4 * rev_g.fillna(0)

    z_rev = _winsorize_zscore(eps_rev.fillna(eps_rev.median() if eps_rev.notna().any() else 0.0))
    z_up = _winsorize_zscore(upgrade.fillna(upgrade.median() if upgrade.notna().any() else 0.0))
    return 0.7 * z_rev + 0.3 * z_up


# v6.7 别名：更准确的语义命名（factor_earnings_revision 是历史名）
factor_analyst_revision = factor_earnings_revision


def factor_value(fundamentals_df: pd.DataFrame) -> pd.Series:
    """v6.7 价值因子（Fama-French HML / AQR Value 简化版）。

    raw = 0.4 × z(1/forward_pe) + 0.4 × z(fcf/market_cap) + 0.2 × z(1/peg_ratio)

    要点：
      - 1/forward_pe = earnings_yield，远期更前瞻；缺失时回退到 1/pe_ratio
      - fcf/market_cap = FCF yield（与 quality 因子的 FCF 分量重叠但不冗余 ——
        quality 看绝对盈利能力，value 看估值合理性）
      - 1/peg = 增长调整后估值倒数（高增长股不会被 P/E 误伤）
      - 负 PE / 负 PEG → NaN（亏损公司无法用此因子定价，由其他因子决定）
    """
    if fundamentals_df is None or fundamentals_df.empty:
        return pd.Series(dtype=float)

    fpe = pd.to_numeric(fundamentals_df.get("forward_pe"), errors="coerce")
    pe = pd.to_numeric(fundamentals_df.get("pe_ratio"), errors="coerce")
    # forward_pe 缺失则用 trailing pe；只取正值
    fpe = fpe.where(fpe > 0)
    pe_pos = pe.where(pe > 0)
    fpe_eff = fpe.fillna(pe_pos)
    earnings_yield = 1.0 / fpe_eff

    fcf = pd.to_numeric(fundamentals_df.get("free_cash_flow"), errors="coerce")
    mcap = pd.to_numeric(fundamentals_df.get("market_cap"), errors="coerce")
    fcf_yield = fcf / mcap.replace(0, np.nan)

    peg = pd.to_numeric(fundamentals_df.get("peg_ratio"), errors="coerce")
    peg = peg.where(peg > 0)
    peg_inv = 1.0 / peg

    z_ey = _winsorize_zscore(earnings_yield.fillna(earnings_yield.median() if earnings_yield.notna().any() else 0.0))
    z_fy = _winsorize_zscore(fcf_yield.fillna(fcf_yield.median() if fcf_yield.notna().any() else 0.0))
    z_pg = _winsorize_zscore(peg_inv.fillna(peg_inv.median() if peg_inv.notna().any() else 0.0))
    return 0.4 * z_ey + 0.4 * z_fy + 0.2 * z_pg


def factor_trend_structure(price_data: Dict[str, pd.DataFrame], tickers: List[str]) -> pd.Series:
    """George-Hwang (2004) 52周高点距离 + 多均线结构：
    0.4·I(MA50>MA200) + 0.3·clip((P-MA50)/MA50, 0, 10%)/10% + 0.3·(P-L52)/(H52-L52)
    """
    out = {}
    for t in tickers:
        df = price_data.get(t)
        if df is None or df.empty:
            continue
        close = _col(df, "Close").dropna()
        if len(close) < 210:
            continue
        try:
            p = float(close.iloc[-1])
            ma50 = float(close.iloc[-50:].mean())
            ma200 = float(close.iloc[-200:].mean())
            last_252 = close.iloc[-min(252, len(close)):]
            high52 = float(last_252.max())
            low52 = float(last_252.min())
            part1 = 1.0 if ma50 > ma200 else 0.0
            part2 = float(np.clip((p - ma50) / (ma50 or 1e-9), 0.0, 0.10)) / 0.10
            rng = (high52 - low52) or 1e-9
            part3 = float(np.clip((p - low52) / rng, 0.0, 1.0))
            out[t] = 0.4 * part1 + 0.3 * part2 + 0.3 * part3
        except Exception:
            continue
    return pd.Series(out, dtype=float)


def factor_rs_spy_63(
    price_data: Dict[str, pd.DataFrame],
    tickers: List[str],
    spy_df: Optional[pd.DataFrame],
) -> pd.Series:
    """63日相对强度 vs. SPY: (P[t]/P[t-63]) / (SPY[t]/SPY[t-63]) - 1"""
    if spy_df is None or spy_df.empty:
        return pd.Series(dtype=float)
    spy_close = _col(spy_df, "Close").dropna()
    if len(spy_close) < 64:
        return pd.Series(dtype=float)
    spy_ret63 = float(spy_close.iloc[-1]) / float(spy_close.iloc[-64]) or 1e-9
    out = {}
    for t in tickers:
        df = price_data.get(t)
        if df is None or df.empty:
            continue
        close = _col(df, "Close").dropna()
        if len(close) < 64:
            continue
        try:
            r = float(close.iloc[-1]) / float(close.iloc[-64])
            out[t] = r / spy_ret63 - 1.0
        except Exception:
            continue
    return pd.Series(out, dtype=float)


def factor_liquidity(price_data: Dict[str, pd.DataFrame], tickers: List[str]) -> pd.Series:
    """20日日均成交额（log 变换后用作因子）。"""
    out = {}
    for t in tickers:
        df = price_data.get(t)
        if df is None or df.empty:
            continue
        close = _col(df, "Close").dropna()
        vol = _col(df, "Volume").dropna()
        if len(close) < 20 or len(vol) < 20:
            continue
        try:
            dv = (close.iloc[-20:] * vol.iloc[-20:]).mean()
            out[t] = float(np.log1p(max(dv, 0.0)))
        except Exception:
            continue
    return pd.Series(out, dtype=float)


def _dollar_volume_20d(price_data: Dict[str, pd.DataFrame], tickers: List[str]) -> pd.Series:
    """返回 20 日平均成交额（$，未 log 变换），用于硬门控。"""
    out = {}
    for t in tickers:
        df = price_data.get(t)
        if df is None or df.empty:
            continue
        close = _col(df, "Close").dropna()
        vol = _col(df, "Volume").dropna()
        if len(close) < 20 or len(vol) < 20:
            continue
        try:
            out[t] = float((close.iloc[-20:] * vol.iloc[-20:]).mean())
        except Exception:
            continue
    return pd.Series(out, dtype=float)


def _build_industry_map(tickers: List[str]) -> Dict[str, str]:
    """基于 AI_UPSTREAM_POOL 构建 ticker → 子行业 的映射。"""
    from config import AI_UPSTREAM_POOL
    m = {}
    for sector, ts in AI_UPSTREAM_POOL.items():
        for t in ts:
            m[t] = sector
    return {t: m.get(t, "none") for t in tickers}


def compute_composite_score_v6(
    price_data: Dict[str, pd.DataFrame],
    fundamentals_df: pd.DataFrame,
    spy_df: Optional[pd.DataFrame] = None,
    tickers: Optional[List[str]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """
    Scheme B 10-factor composite score (v6.9.1 IC-evidence-based).
    波段权重降序：EarningsRev(27%) > M_12_1(21%) > RS_SPY(17%) > Quality(15%) >
                Trend(12%) > Liquidity(5%) > Reversal_5d(3%)。
    短线权重：通过 weights 参数传入 SCHEME_B_WEIGHTS_SHORT。
    实证基础：108 股 × 55 日 Spearman rank-IC IR（波段 5-10d avg）。
    流程: 原值 → winsorize(±3σ) → 行业中性化 → z-score → 加权求和 → 映射 0-100。
    额外：日均成交额 < LIQUIDITY_MIN_DOLLAR_VOL 的股票 composite 归零。
    """
    from config import (SCHEME_B_WEIGHTS, LIQUIDITY_MIN_DOLLAR_VOL, FACTOR_WINSOR_SIGMA,
                       STALE_REV_DROP_THRESHOLD, STALE_REV_ER_THRESHOLD, STALE_REV_DISCOUNT)

    if tickers is None:
        tickers = list(price_data.keys())

    ind_map = _build_industry_map(tickers)

    # 1) 原始因子
    f_mom = factor_mom_12_1(price_data, tickers)
    f_stm = factor_stmom(price_data, tickers)
    f_qua = factor_quality(fundamentals_df).reindex(tickers)
    f_ivl = factor_low_ivol(price_data, tickers, spy_df)
    f_rev = factor_earnings_revision(fundamentals_df).reindex(tickers)
    f_val = factor_value(fundamentals_df).reindex(tickers)  # v6.7
    f_trd = factor_trend_structure(price_data, tickers)
    f_rs  = factor_rs_spy_63(price_data, tickers, spy_df)
    f_liq = factor_liquidity(price_data, tickers)
    f_rev5 = factor_reversal_5d(price_data, tickers)  # v6.8 新增：5 日反转

    # 2) 行业中性化 + winsorize + zscore（IVOL/Quality/Revision 已在自己内部处理）
    def prep(raw: pd.Series) -> pd.Series:
        if raw is None or raw.empty:
            return pd.Series(0.0, index=tickers)
        neutral = _industry_neutralize(raw, ind_map)
        return _winsorize_zscore(neutral, sigma=FACTOR_WINSOR_SIGMA).reindex(tickers).fillna(0.0)

    z_mom = prep(f_mom)
    z_stm = prep(f_stm)
    z_qua = prep(f_qua)
    z_ivl = prep(f_ivl)
    z_rev = prep(f_rev)
    z_val = prep(f_val)  # v6.7
    z_trd = prep(f_trd)
    z_rs  = prep(f_rs)
    z_liq = prep(f_liq)
    z_rev5 = prep(f_rev5)  # v6.8

    # ── Stale-revision discount (v6.9) ──────────────────────────────────────
    # f_rev5 = -(P[-1]/P[-6]-1)；正值代表股票已下跌。
    # 若 5日跌幅 > STALE_REV_DROP_THRESHOLD（5%）且 earnings_rev 0-100 分 ≥ 55，
    # 则视为"过期修正"——yfinance 30d 滚动窗口尚未反映近期指引下调，
    # 将 z_rev 折扣至 60%。实证: IC IR +2.522 → +2.784（n=416）。
    _er_0100 = ((z_rev.clip(-3, 3) + 3.0) / 6.0 * 100.0).fillna(0.0)
    _raw_drop_5d = f_rev5.reindex(tickers).fillna(0.0)          # 正=已跌
    _stale_mask = (_raw_drop_5d > STALE_REV_DROP_THRESHOLD) & (_er_0100 >= STALE_REV_ER_THRESHOLD)
    z_rev = z_rev.copy()
    z_rev[_stale_mask] *= STALE_REV_DISCOUNT
    # ────────────────────────────────────────────────────────────────────────

    # 3) 加权求和（z 单位）
    w = weights if weights is not None else SCHEME_B_WEIGHTS
    composite_z = (
        w["mom_12_1"] * z_mom
        + w["stmom"] * z_stm
        + w["quality"] * z_qua
        + w["low_ivol"] * z_ivl
        + w["earnings_rev"] * z_rev
        + w.get("value", 0.0) * z_val  # v6.7（兼容旧 SCHEME_B_WEIGHTS 无 value 键）
        + w["trend"] * z_trd
        + w["rs_spy"] * z_rs
        + w["liquidity"] * z_liq
        + w.get("reversal_5d", 0.0) * z_rev5  # v6.8（兼容旧权重无 reversal_5d 键）
    )

    # 4) z → 0-100 映射：(z+3)/6 裁剪再 ×100
    composite_100 = ((composite_z.clip(-3, 3) + 3.0) / 6.0 * 100.0).fillna(0.0)

    # 5) 流动性硬门控
    dv = _dollar_volume_20d(price_data, tickers).reindex(tickers).fillna(0.0)
    low_liq_mask = dv < LIQUIDITY_MIN_DOLLAR_VOL
    composite_100[low_liq_mask] = 0.0

    # 6) 单因子 0-100 显示分（每个因子独立映射）
    def to_100(z: pd.Series) -> pd.Series:
        return ((z.clip(-3, 3) + 3.0) / 6.0 * 100.0).fillna(0.0)

    df = pd.DataFrame({
        # Scheme B 新因子分（0-100 展示）
        "mom_12_1_score":     to_100(z_mom),
        "stmom_score":        to_100(z_stm),
        "quality_score":      to_100(z_qua),
        "low_ivol_score":     to_100(z_ivl),
        "earnings_rev_score": to_100(z_rev),
        "value_score":        to_100(z_val),  # v6.7
        "trend_score":        to_100(z_trd),
        "rs_spy_score":       to_100(z_rs),
        "liquidity_score":    to_100(z_liq),
        "reversal_5d_score":  to_100(z_rev5),  # v6.8
        # 过期修正标志（v6.9）：True = 已应用折扣系数 0.6
        "earnings_rev_stale_flag": _stale_mask.reindex(tickers).fillna(False),
        # 原始单因子值（供调试/展示）
        "mom_12_1_raw":     f_mom.reindex(tickers),
        "stmom_raw":        f_stm.reindex(tickers),
        "dollar_vol_20d":   dv,
        "low_liquidity_gate": low_liq_mask.astype(int),
        # 综合分
        "composite_score":  composite_100,
    }, index=tickers)

    # 7) 向后兼容别名列（UI 历史代码依赖这些名字，不破坏渲染）
    #    按 Scheme B 权重反推的"聚合分"：
    df["fundamental_score"]  = df["quality_score"]                         # 旧基本面 ≈ 新 Quality
    df["technical_score"]    = (
        df["mom_12_1_score"] * 0.4 + df["stmom_score"] * 0.25 +
        df["trend_score"] * 0.2 + df["rs_spy_score"] * 0.15
    )                                                                       # 旧技术面 = 动量/趋势合成
    df["ai_resonance_score"] = 0.0                                         # 不再参与
    df["macro_beta_score"]   = 0.0                                         # 不再参与
    df["macro_odds_score"]   = 0.0                                         # 最旧别名

    df = df.sort_values("composite_score", ascending=False)
    return df


def compute_composite_score(
    fundamental_scores: pd.Series,
    ai_scores: pd.Series,
    technical_scores: pd.Series,
    macro_scores: pd.Series,
) -> pd.DataFrame:
    """[DEPRECATED v6.0] 遗留 4 因子加权入口。

    Scheme B 使用 compute_composite_score_v6(price_data, fundamentals_df, spy_df)。
    本函数保留用于不具备 price_data 的调用点：将旧 4 因子按 v5 权重合成，
    同时生成 Scheme B 新因子列的 0 占位，保证 UI 不崩。
    """
    common = fundamental_scores.index.intersection(ai_scores.index)\
        .intersection(technical_scores.index)\
        .intersection(macro_scores.index)

    df = pd.DataFrame({
        "fundamental_score": fundamental_scores.reindex(common).fillna(0),
        "ai_resonance_score": ai_scores.reindex(common).fillna(0),
        "technical_score": technical_scores.reindex(common).fillna(0),
        "macro_beta_score": macro_scores.reindex(common).fillna(0),
    })
    df["macro_odds_score"] = df["macro_beta_score"]
    # 旧 v5 权重合成（已弃用，仅兜底）
    df["composite_score"] = (
        df["fundamental_score"] * 0.30
        + df["technical_score"] * 0.60
        + df["ai_resonance_score"] * 0.10
    )
    # Scheme B 新因子列的占位零值，保证下游访问不 KeyError
    for col in ["mom_12_1_score", "stmom_score", "quality_score", "low_ivol_score",
                "earnings_rev_score", "value_score", "trend_score", "rs_spy_score", "liquidity_score"]:
        df[col] = 0.0
    df = df.sort_values("composite_score", ascending=False)
    return df


# ============================================================
# 6. 评分详情函数 (供 UI 评分卡展开使用)
# ============================================================

def score_fundamentals_detail(fundamentals_df: pd.DataFrame, ticker: str) -> Dict:
    """返回单只股票基本面评分的详细分解（v4.1 新版逻辑）。"""
    if ticker not in fundamentals_df.index:
        return {"total_raw": 0, "items": [], "note": "无基本面数据"}

    row = fundamentals_df.loc[ticker]
    items = []
    s = 0.0

    # ── FCF ──
    fcf = row.get("free_cash_flow")
    if pd.notna(fcf) and fcf > 0:
        pts = 20 + (10 if fcf > 1e9 else 0)
        s += pts
        items.append({"指标": "自由现金流(FCF)", "原始值": f"${fcf/1e9:.2f}B" if abs(fcf) >= 1e9 else f"${fcf/1e6:.0f}M",
                       "判定": "> $1B(+30)" if fcf > 1e9 else "> 0(+20)", "得分": f"+{pts}"})
    else:
        items.append({"指标": "自由现金流(FCF)", "原始值": f"${fcf/1e6:.0f}M" if pd.notna(fcf) else "N/A",
                       "判定": "≤ 0 或 N/A", "得分": "+0"})

    # ── PEG (v4.1 废除静态PE，改用PEG) ──
    peg = row.get("peg_ratio")
    if pd.isna(peg) or peg is None:
        pe = row.get("pe_ratio")
        eps_g = row.get("eps_growth")
        if pd.notna(pe) and pd.notna(eps_g) and eps_g > 0 and pe > 0:
            peg = pe / (eps_g * 100)
    if pd.notna(peg) and peg is not None and peg > 0:
        if peg < 1.0:
            pts, cond = 25, "< 1.0 (增速充分支撑估值)"
        elif peg < 2.0:
            pts, cond = 15, "1.0–2.0 (合理溢价)"
        elif peg < 3.0:
            pts, cond = 8, "2.0–3.0 (较高溢价)"
        else:
            pts, cond = 0, "≥ 3.0 (高度溢价)"
        s += pts
        items.append({"指标": "PEG (PE/增长率)", "原始值": f"{peg:.2f}", "判定": cond, "得分": f"+{pts}"})
    else:
        items.append({"指标": "PEG (PE/增长率)", "原始值": "N/A", "判定": "无法计算（需PE>0且EPS增长>0）", "得分": "+0"})

    # ── ROE ──
    roe = row.get("roe")
    if pd.notna(roe):
        if roe > 0.25:
            pts, cond = 20, "> 25%"
        elif roe > 0.15:
            pts, cond = 12, "> 15%"
        elif roe > 0.08:
            pts, cond = 5, "> 8%"
        else:
            pts, cond = 0, "≤ 8%"
        s += pts
        items.append({"指标": "ROE", "原始值": f"{roe*100:.1f}%", "判定": cond, "得分": f"+{pts}"})
    else:
        items.append({"指标": "ROE", "原始值": "N/A", "判定": "无数据", "得分": "+0"})

    # ── R&D / Revenue 比（v4.1 新增）──
    rd = row.get("rd_expense")
    rev = row.get("total_revenue")
    if pd.notna(rd) and pd.notna(rev) and rev > 0 and rd > 0:
        rd_ratio = rd / rev
        if rd_ratio > 0.20:
            pts, cond = 20, f"> 20% ({rd_ratio*100:.1f}%)"
        elif rd_ratio > 0.10:
            pts, cond = 12, f"> 10% ({rd_ratio*100:.1f}%)"
        elif rd_ratio > 0.05:
            pts, cond = 5, f"> 5% ({rd_ratio*100:.1f}%)"
        else:
            pts, cond = 0, f"< 5% ({rd_ratio*100:.1f}%)"
        s += pts
        items.append({"指标": "R&D/营收比", "原始值": f"{rd_ratio*100:.1f}%",
                       "判定": cond, "得分": f"+{pts}"})
    else:
        # 用毛利率代理
        margin = row.get("profit_margin")
        if pd.notna(margin) and margin > 0.30:
            pts, cond = 8, f"净利率代理 > 30%({margin*100:.1f}%)"
        elif pd.notna(margin) and margin > 0.15:
            pts, cond = 4, f"净利率代理 > 15%({margin*100:.1f}%)"
        else:
            pts, cond = 0, "R&D数据不可用"
        s += pts
        items.append({"指标": "R&D/营收比", "原始值": "N/A(用净利率代理)", "判定": cond, "得分": f"+{pts}"})

    # ── 利润率 ──
    margin = row.get("profit_margin")
    if pd.notna(margin):
        if margin > 0.20:
            pts, cond = 10, "> 20%"
        elif margin > 0.10:
            pts, cond = 5, "> 10%"
        else:
            pts, cond = 0, "≤ 10%"
        s += pts
        items.append({"指标": "净利润率", "原始值": f"{margin*100:.1f}%", "判定": cond, "得分": f"+{pts}"})
    else:
        items.append({"指标": "净利润率", "原始值": "N/A", "判定": "无数据", "得分": "+0"})

    # ── EPS 增长率 ──
    eps_g = row.get("eps_growth")
    if pd.notna(eps_g):
        if eps_g > 0.25:
            pts, cond = 15, "> 25%"
        elif eps_g > 0.10:
            pts, cond = 8, "> 10%"
        elif eps_g > 0:
            pts, cond = 3, "> 0%"
        else:
            pts, cond = 0, "≤ 0%"
        s += pts
        items.append({"指标": "EPS增长率", "原始值": f"{eps_g*100:.1f}%", "判定": cond, "得分": f"+{pts}"})
    else:
        items.append({"指标": "EPS增长率", "原始值": "N/A", "判定": "无数据", "得分": "+0"})

    return {"total_raw": s, "items": items, "note": "v4.1: PEG替代静态PE，新增R&D比 | 归一化后最高分=100"}


def score_ai_resonance_detail(ai_membership_df: pd.DataFrame, macro_adjustment: Dict, ticker: str) -> Dict:
    """返回单只股票 AI 纯度/共振评分的详细分解（v4.1 新版：辅助权重10%）。"""
    if ticker not in ai_membership_df.index:
        return {"total_raw": 0, "items": [], "note": "不在 AI 候选池中"}

    row = ai_membership_df.loc[ticker]
    is_ai = row.get("is_ai_upstream", False)
    subsector = row.get("ai_subsector", "none")
    tech_boost = macro_adjustment.get("tech_weight_boost", 0.0)

    enabler_weights = {
        "semiconductor": 1.00, "eda_design_tools": 1.00, "foundry": 0.95,
        "hbm_memory": 0.90, "optical_networking": 0.85, "server_power_cooling": 0.85,
        "ai_servers": 0.80,
    }
    adopter_weights = {
        "datacenter_cloud": 0.80, "ai_platform": 0.75, "edge_computing": 0.70,
        "ai_vertical": 0.60, "power_infra": 0.50,
    }

    items = []
    if not is_ai:
        items.append({"指标": "AI产业成员", "原始值": "❌ 否", "判定": "基础分 5", "得分": "5"})
        return {"total_raw": 5, "items": items, "note": "v4.1: 辅助权重10%, 非成员基础分=5"}

    if subsector in enabler_weights:
        purity_type = "✅ 核心赋能者(Enabler)"
        base = 100
        w = enabler_weights[subsector]
    elif subsector in adopter_weights:
        purity_type = "⚡ 边缘受益者(Adopter)"
        base = 60
        w = adopter_weights[subsector]
    else:
        purity_type = "ℹ️ 候选池成员"
        base = 50
        w = 0.5

    s = base * w * (1 + tech_boost * 0.5)
    items.append({"指标": "AI产业类型", "原始值": purity_type, "判定": f"基础分{base}", "得分": f"{base}"})
    items.append({"指标": "子行业溢价", "原始值": subsector, "判定": f"×{w:.2f}", "得分": f"={base*w:.1f}"})
    items.append({"指标": "宏观Tech加成(×0.5衰减)", "原始值": f"{tech_boost:+.2f}", "判定": f"×(1+{tech_boost*0.5:.2f})", "得分": f"={s:.1f}"})

    return {"total_raw": min(s, 100), "items": items, "note": "v4.1: 仅作行业溢价(10%权重)，Enabler基础100 vs Adopter基础60"}


def score_technical_detail(
    price_data: Dict[str, pd.DataFrame],
    ticker: str,
    spy_data: Optional[pd.DataFrame] = None,
) -> Dict:
    """返回单只股票技术面评分的详细分解（v4.1 动量化重构）。"""
    if ticker not in price_data:
        return {"total_raw": 0, "items": [], "note": "无价格数据"}
    df = price_data[ticker]
    if len(df) < 30:
        return {"total_raw": 0, "items": [], "note": "数据不足 30 天"}
    close = _col(df, "Close")
    if close.empty:
        return {"total_raw": 0, "items": [], "note": "无收盘价数据"}

    items = []
    s = 0.0

    # ── 相对强度 (RS vs SPY) ──
    rs_period = min(RS_LOOKBACK_DAYS, len(close) - 1)
    if rs_period >= 20:
        stock_ret = float(close.iloc[-1] / close.iloc[-rs_period] - 1)
        spy_ret = None
        if spy_data is not None and len(spy_data) >= rs_period:
            spy_close = _col(spy_data, "Close")
            if not spy_close.empty and len(spy_close) >= rs_period:
                spy_ret = float(spy_close.iloc[-1] / spy_close.iloc[-rs_period] - 1)
        if spy_ret is not None:
            rs_excess = stock_ret - spy_ret
            rs_label = f"超额收益 vs SPY = {rs_excess*100:+.1f}%"
        else:
            rs_excess = stock_ret
            rs_label = f"绝对收益(无SPY数据) = {rs_excess*100:+.1f}%"
        if rs_excess > 0.50:
            pts, cond = 35, f"大幅跑赢(>50%): {rs_label}"
        elif rs_excess > 0.20:
            pts, cond = 25, f"跑赢(>20%): {rs_label}"
        elif rs_excess > 0.05:
            pts, cond = 15, f"跑赢(>5%): {rs_label}"
        elif rs_excess > -0.05:
            pts, cond = 8, f"同步(±5%以内): {rs_label}"
        else:
            pts, cond = 0, f"跑输: {rs_label}"
        s += pts
        items.append({"指标": f"相对强度RS({rs_period}日)", "原始值": f"股票{stock_ret*100:+.1f}% / SPY{spy_ret*100:+.1f}%" if spy_ret is not None else f"{stock_ret*100:+.1f}%", "判定": cond.split(":")[0], "得分": f"+{pts}"})

    # ── 价格动能 (MTM) ──
    mtm_scores = []
    for period in MTM_PERIODS:
        if len(close) >= period:
            ret = float(close.iloc[-1] / close.iloc[-period] - 1)
            mtm_scores.append(ret)
    if mtm_scores:
        avg_mtm = float(np.mean(mtm_scores))
        if avg_mtm > 0.30:
            pts, cond = 25, f"> 30%均值({avg_mtm*100:.1f}%)"
        elif avg_mtm > 0.15:
            pts, cond = 18, f"> 15%均值({avg_mtm*100:.1f}%)"
        elif avg_mtm > 0.05:
            pts, cond = 10, f"> 5%均值({avg_mtm*100:.1f}%)"
        elif avg_mtm > 0:
            pts, cond = 4, f"> 0({avg_mtm*100:.1f}%)"
        else:
            pts, cond = 0, f"负收益({avg_mtm*100:.1f}%)"
        s += pts
        items.append({"指标": f"价格动能MTM(1/3/6月均)", "原始值": f"{avg_mtm*100:+.1f}%", "判定": cond, "得分": f"+{pts}"})

    # ── OBV 趋势 ──
    obv_slope = compute_obv_trend(df)
    if obv_slope > 0.3:
        pts, cond = 15, f"量能强势支撑(slope={obv_slope:.2f})"
    elif obv_slope > 0.05:
        pts, cond = 8, f"温和量能(slope={obv_slope:.2f})"
    else:
        pts, cond = 0, f"量价背离或中性(slope={obv_slope:.2f})"
    s += pts
    items.append({"指标": "OBV趋势", "原始值": f"{obv_slope:.3f}", "判定": cond, "得分": f"+{pts}"})

    # ── RSI 动量确认（v4.1：奖励高RSI而非超卖）──
    rsi = compute_rsi(close)
    latest_rsi = float(rsi.iloc[-1]) if not rsi.empty else 50
    if pd.notna(latest_rsi):
        if latest_rsi >= 65:
            pts, cond = 15, f"强势区间≥65(AI龙头常驻): RSI={latest_rsi:.1f}"
        elif latest_rsi >= 50:
            pts, cond = 8, f"温和强势50-65: RSI={latest_rsi:.1f}"
        else:
            pts, cond = 0, f"弱势<50: RSI={latest_rsi:.1f}"
        s += pts
        items.append({"指标": f"RSI({RSI_PERIOD}) 动量确认", "原始值": f"{latest_rsi:.1f}", "判定": cond.split(":")[0], "得分": f"+{pts}"})

    # ── MACD ──
    macd = compute_macd(close)
    hist = macd["histogram"]
    if len(hist) >= 2:
        curr_hist, prev_hist = hist.iloc[-1], hist.iloc[-2]
        if pd.notna(curr_hist) and pd.notna(prev_hist):
            if curr_hist > 0 and prev_hist <= 0:
                pts, cond = 15, "金叉"
            elif curr_hist > prev_hist and curr_hist > 0:
                pts, cond = 10, "柱状图扩大(动量加速)"
            elif curr_hist < 0 and prev_hist >= 0:
                pts, cond = -8, "死叉"
            else:
                pts, cond = 0, "中性"
            s += pts
            items.append({"指标": "MACD", "原始值": f"hist={curr_hist:.4f}", "判定": cond, "得分": f"{pts:+d}"})

    # ── 均线结构 ──
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    ma_pts, ma_cond = 0, []
    if len(ma20) > 0 and pd.notna(ma20.iloc[-1]):
        if close.iloc[-1] > ma20.iloc[-1]:
            ma_pts += 5
            ma_cond.append("价格>MA20")
        if len(ma50) > 0 and pd.notna(ma50.iloc[-1]) and ma20.iloc[-1] > ma50.iloc[-1]:
            ma_pts += 5
            ma_cond.append("MA20>MA50多头")
    s += ma_pts
    items.append({"指标": "均线结构", "原始值": f"MA20={ma20.iloc[-1]:.2f}" if pd.notna(ma20.iloc[-1]) else "N/A",
                   "判定": ", ".join(ma_cond) if ma_cond else "弱势结构", "得分": f"+{ma_pts}"})

    return {"total_raw": max(s, 0), "items": items, "note": "v4.1: RS+MTM+OBV为主，RSI奖励强势非超卖 | 归一化最高=100"}


def score_macro_beta_detail(
    price_data: Dict[str, pd.DataFrame],
    macro_adjustment: Dict[str, float],
    ticker: str,
    fundamentals_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """
    返回单只股票 宏观风险分 评分的详细分解（v5.0 机构化重构）。

    组内权重：宏观环境 60% + 行业beta 25% + 个股beta 15%
    参照：Bridgewater 宏观状态切换 / MSCI Barra 风险暴露分解 / AQR 时间序列信号
    """
    signal = float(macro_adjustment.get("macro_beta_signal", 0.0))
    global_mul = float(macro_adjustment.get("global_odds_multiplier", 1.0))
    regime = macro_adjustment.get("macro_beta_regime", "neutral")

    items = []

    # ── (1) 宏观环境分 (60%) ──
    env_score = float(np.clip(50.0 + signal * 50.0, 0.0, 100.0))
    items.append({
        "指标": "宏观环境 (60%)",
        "原始值": f"signal={signal:+.3f} / regime={regime}",
        "判定": f"线性映射 [-1,1]→[0,100] = {env_score:.1f}",
        "得分": f"×0.60 = {env_score*0.60:.1f}",
    })

    # ── (2) 行业beta (25%) ──
    sub = "none"
    sector_beta = 1.0
    if fundamentals_df is not None and ticker in fundamentals_df.index:
        sub = fundamentals_df.loc[ticker].get("ai_subsector", "none") or "none"
        sector_beta = float(SECTOR_BETA_MAP.get(sub, 1.0))
    if signal >= 0:
        sec_raw = 50.0 + (sector_beta - 1.0) * 100.0
        sec_note = f"顺周期：高beta加分 (sec_β={sector_beta:.2f})"
    else:
        sec_raw = 50.0 + (1.0 - sector_beta) * 100.0
        sec_note = f"防御反转：低beta加分 (sec_β={sector_beta:.2f})"
    sec_score = float(np.clip(sec_raw, 0.0, 100.0))
    items.append({
        "指标": "行业beta (25%)",
        "原始值": f"{sub} β={sector_beta:.2f}",
        "判定": sec_note + f" → {sec_score:.1f}",
        "得分": f"×0.25 = {sec_score*0.25:.1f}",
    })

    # ── (3) 个股beta (15%) ──
    sb = None
    if fundamentals_df is not None and ticker in fundamentals_df.index:
        sb = fundamentals_df.loc[ticker].get("beta", None)
    if sb is None or pd.isna(sb):
        stk_score = 50.0
        stk_note = "数据缺失 → 中性 50"
        stk_val = "N/A"
    else:
        sb = float(sb)
        if signal >= 0:
            stk_raw = 50.0 + (sb - 1.0) * 40.0
        else:
            stk_raw = 50.0 + (1.0 - sb) * 40.0
        stk_score = float(np.clip(stk_raw, 0.0, 100.0))
        stk_note = f"方向一致性修正 → {stk_score:.1f}"
        stk_val = f"β={sb:.2f}"
    items.append({
        "指标": "个股beta (15%)",
        "原始值": stk_val,
        "判定": stk_note,
        "得分": f"×0.15 = {stk_score*0.15:.1f}",
    })

    raw = env_score * 0.60 + sec_score * 0.25 + stk_score * 0.15
    raw_before_mul = raw
    raw *= global_mul
    env_gate_mul = 1.0 if signal > 0 else 0.5
    raw *= env_gate_mul
    final = float(np.clip(raw, 0.0, 100.0))

    items.append({
        "指标": "全局宏观乘数",
        "原始值": f"global_mul={global_mul:.2f}×",
        "判定": f"VIX/情绪/事件风险 综合 → {raw_before_mul:.1f}×{global_mul:.2f}",
        "得分": f"= {raw_before_mul*global_mul:.1f}",
    })
    if env_gate_mul < 1.0:
        items.append({
            "指标": "宏观负方向压制",
            "原始值": "signal ≤ 0",
            "判定": "全市场风险开关关闭 → ×0.50",
            "得分": f"= {final:.1f}",
        })

    return {
        "total_raw": final,
        "items": items,
        "note": "v5.0 宏观风险分：Bridgewater风险开关 + MSCI Barra行业暴露 + AQR时间序列信号 | 组内加权 60/25/15 | signal≤0 触发全市场禁买",
    }


# ── 兼容别名：旧UI仍可能调用 score_macro_odds_detail ──
def score_macro_odds_detail(
    price_data: Dict[str, pd.DataFrame],
    macro_adjustment: Dict[str, float],
    ticker: str,
    fundamentals_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """[DEPRECATED] 转发到 score_macro_beta_detail。"""
    return score_macro_beta_detail(price_data, macro_adjustment, ticker, fundamentals_df)


def _legacy_score_macro_odds_detail_unused(
    price_data: Dict[str, pd.DataFrame],
    macro_adjustment: Dict[str, float],
    ticker: str,
) -> Dict:
    if ticker not in price_data:
        return {"total_raw": 0, "items": [], "note": "无价格数据"}
    df = price_data[ticker]
    if len(df) < 30:
        return {"total_raw": 0, "items": [], "note": "数据不足 30 天"}
    close = _col(df, "Close")
    if close.empty:
        return {"total_raw": 0, "items": [], "note": "无收盘价数据"}

    global_multiplier = macro_adjustment.get("global_odds_multiplier", 1.0)
    risk_level = macro_adjustment.get("risk_level", "medium")
    items = []
    s = 3.0
    items.append({"指标": "基础分", "原始值": "-", "判定": "所有有效股票", "得分": "+3"})

    # ── Sharpe 风险调整收益 ──
    lookback = min(SHARPE_LOOKBACK, len(close) - 1)
    if lookback >= 20:
        returns = close.pct_change().dropna().tail(lookback)
        if len(returns) >= 15:
            ann_ret = float(returns.mean()) * 252
            ann_vol = float(returns.std()) * np.sqrt(252)
            sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
            if sharpe > 1.5:
                pts, cond = 35, f"> 1.5 优质"
            elif sharpe > 0.8:
                pts, cond = 25, f"> 0.8 良好"
            elif sharpe > 0.3:
                pts, cond = 12, f"> 0.3 一般"
            elif sharpe > 0:
                pts, cond = 4, f"> 0 微正"
            else:
                pts, cond = 0, f"< 0 负Sharpe"
            s += pts
            items.append({"指标": f"Sharpe({lookback}日年化)", "原始值": f"{sharpe:.2f}",
                           "判定": f"Sharpe={sharpe:.2f} {cond}", "得分": f"+{pts}"})

    # ── 250日均线百分位 ──
    current = float(close.iloc[-1])
    ma_period = min(MA_LONG_PERIOD, len(close) - 1)
    if ma_period >= 20:
        ma_long = close.rolling(ma_period).mean()
        ma_val = float(ma_long.iloc[-1]) if pd.notna(ma_long.iloc[-1]) else None
        if ma_val and ma_val > 0:
            ratio = current / ma_val
            if ratio >= 1.20:
                pts, cond = 25, f"强势通道 price={ratio:.2f}×MA"
            elif ratio >= 1.05:
                pts, cond = 18, f"健康上升 price={ratio:.2f}×MA"
            elif ratio >= 1.00:
                pts, cond = 12, f"刚突破均线 price={ratio:.2f}×MA"
            elif ratio >= 0.90:
                pts, cond = 5, f"接近均线 price={ratio:.2f}×MA"
            else:
                pts, cond = 0, f"弱势 price={ratio:.2f}×MA"
            s += pts
            items.append({"指标": f"{ma_period}日均线百分位", "原始值": f"{ratio:.2f}×MA",
                           "判定": cond, "得分": f"+{pts}"})

    # ── ATR 波动率品质 ──
    atr_series = compute_atr(df)
    if len(atr_series) > 0 and pd.notna(atr_series.iloc[-1]) and current > 0:
        atr_pct = float(atr_series.iloc[-1]) / current
        if atr_pct < 0.02:
            pts, cond = 10, "低波动(<2%) 稳定"
        elif atr_pct < 0.05:
            pts, cond = 5, "中等(2-5%)"
        else:
            pts, cond = 0, "高波动(>5%)"
        s += pts
        items.append({"指标": "ATR波动率", "原始值": f"{atr_pct*100:.2f}%", "判定": cond, "得分": f"+{pts}"})

    # ── 宏观乘数 ──
    pre_macro = s
    s *= global_multiplier
    if risk_level == "high":
        s *= 0.75
        rl_note = "HIGH → ×0.75"
    elif risk_level == "low":
        s *= 1.10
        rl_note = "LOW → ×1.10"
    else:
        rl_note = "MEDIUM → ×1.0"
    items.append({"指标": "宏观全局乘数", "原始值": f"{global_multiplier:.2f}×, 风险={risk_level}", "判定": rl_note, "得分": f"={s:.1f}"})

    return {"total_raw": max(s, 0), "items": items, "note": "v4.1: Sharpe+250MA百分位，已消除与技术面的因子重叠 | P90归一化"}


# ============================================================
# 7. Scheme B v6.7 单股 9 因子详情（供 UI 评分详情查看器使用）
# ============================================================

def score_scheme_b_detail(
    ticker: str,
    price_data: Dict[str, pd.DataFrame],
    fundamentals_df: pd.DataFrame,
    spy_df: Optional[pd.DataFrame],
    composite_df: pd.DataFrame,
    weights: Optional[Dict[str, float]] = None,
) -> Dict:
    """
    返回指定股票 10 因子（v6.9.1）的完整计算细节（原始值 + 公式 + 中间量 + 最终得分）。
    供 UI "评分详情查看器" 逐股展示。
    weights: 可选，传入 SCHEME_B_WEIGHTS_SHORT 以显示短线模式权重；默认使用波段权重。
    """
    from config import SCHEME_B_WEIGHTS, LIQUIDITY_MIN_DOLLAR_VOL

    # v6.9.1: 权重从外部传入（短线/波段可切换），UI 显示与实际计算一致
    _active_weights = weights if weights is not None else SCHEME_B_WEIGHTS
    _w = lambda k: round(_active_weights.get(k, 0.0) * 100)
    out: Dict[str, Dict] = {}
    df = price_data.get(ticker)
    close = _col(df, "Close").dropna() if df is not None else pd.Series(dtype=float)
    vol = _col(df, "Volume").dropna() if df is not None else pd.Series(dtype=float)

    # 快速获取该股票 composite_df 中的最终得分
    row = composite_df.loc[ticker].to_dict() if ticker in composite_df.index else {}

    # ── 1. M_12_1 (Jegadeesh-Titman 1993) ─────────────────
    if len(close) >= 260:
        p_21 = float(close.iloc[-22]); p_252 = float(close.iloc[-253])
        raw = p_21 / p_252 - 1.0 if p_252 > 0 else 0.0
        out["M_12_1"] = {
            "title": "②  12-1 月动量 (M_12_1)",
            "weight_pct": _w("mom_12_1"),
            "citation": "Jegadeesh & Titman (1993) — Journal of Finance",
            "formula": r"M_{12\text{-}1} = \dfrac{P_{t-21}}{P_{t-252}} - 1",
            "inputs": [
                {"参数": "P[t-21] (21 交易日前)", "值": f"${p_21:.2f}"},
                {"参数": "P[t-252] (252 交易日前)", "值": f"${p_252:.2f}"},
            ],
            "raw": raw,
            "raw_str": f"{raw*100:+.2f}%",
            "interpretation": "剔除最近 1 个月反转，保留 12-1 月动量延续性。",
            "final_score": row.get("mom_12_1_score", 0.0),
        }
    else:
        out["M_12_1"] = {"title": "②  12-1 月动量 (M_12_1)", "weight_pct": _w("mom_12_1"),
                        "note": "需 260+ 日历史数据（当前不足）", "final_score": row.get("mom_12_1_score", 0.0)}

    # ── 2. STMOM (Medhat-Schmeling 2022) ──────────────────
    if len(close) >= 22 and len(vol) >= 22:
        p_now = float(close.iloc[-1]); p_21 = float(close.iloc[-22])
        r1m = p_now / p_21 - 1.0 if p_21 > 0 else 0.0
        vol_recent = float(vol.iloc[-20:].mean())
        vol_hist = float(vol.iloc[-min(252, len(vol)):].median()) or 1.0
        turnover = vol_recent / vol_hist
        # 截面分位（从 composite_df 隐式；这里用 raw 列推断分位）
        if "stmom_raw" in composite_df.columns:
            _all_tr = composite_df["stmom_raw"]  # 复用
        cond_label = "高换手(≥70%ile) → 顺势"
        if turnover < 1.0:
            cond_label = "低换手(≤30%ile) → 反转（符号取反）" if turnover < 0.85 else "中位 → 衰减 ×0.5"
        out["STMOM"] = {
            "title": "⑧  短期动量 × 换手率 (STMOM) · ⚪ v6.9.1已归零 (OOS IC IR≈0)",
            "weight_pct": _w("stmom"),
            "citation": "Medhat & Schmeling (2022) — Review of Financial Studies",
            "formula": r"r_{1m} = \dfrac{P_t}{P_{t-21}} - 1;\ \text{sign} = f(\text{turnover quantile})",
            "inputs": [
                {"参数": "P_t / P[t-21]", "值": f"${p_now:.2f} / ${p_21:.2f}"},
                {"参数": "r_1m (1月收益)", "值": f"{r1m*100:+.2f}%"},
                {"参数": "20D 成交量 / 历史中位", "值": f"{turnover:.2f}×"},
            ],
            "raw": r1m,
            "raw_str": cond_label,
            "interpretation": "高换手伴随价格变动 → 延续；低换手异常上涨 → 反转。",
            "final_score": row.get("stmom_score", 0.0),
        }
    else:
        out["STMOM"] = {"title": "⑧  短期动量 × 换手率 (STMOM)", "weight_pct": _w("stmom"),
                       "note": "需 22+ 日历史", "final_score": row.get("stmom_score", 0.0)}

    # ── 3. Quality (Novy-Marx / AQR QMJ) ──────────────────
    q_inputs = []
    if fundamentals_df is not None and ticker in fundamentals_df.index:
        frow = fundamentals_df.loc[ticker]
        roe = pd.to_numeric(frow.get("roe"), errors="coerce")
        pm = pd.to_numeric(frow.get("profit_margin"), errors="coerce")
        fcf = pd.to_numeric(frow.get("free_cash_flow"), errors="coerce")
        mcap = pd.to_numeric(frow.get("market_cap"), errors="coerce")
        fcf_yield = (fcf / mcap) if pd.notna(fcf) and pd.notna(mcap) and mcap > 0 else float("nan")
        q_inputs = [
            {"参数": "ROE (股东权益回报率)", "值": f"{roe*100:.1f}%" if pd.notna(roe) else "—"},
            {"参数": "Profit Margin (净利率)", "值": f"{pm*100:.1f}%" if pd.notna(pm) else "—"},
            {"参数": "FCF / MarketCap (现金流收益率)", "值": f"{fcf_yield*100:.2f}%" if pd.notna(fcf_yield) else "—"},
        ]
    out["Quality"] = {
        "title": "④  质量因子 (Quality)",
        "weight_pct": _w("quality"),
        "citation": "Novy-Marx (2013) / AQR QMJ",
        "formula": r"Q = 0.4 \cdot z(\text{ROE}) + 0.3 \cdot z(\text{PM}) + 0.3 \cdot z(\text{FCF}/\text{MCap})",
        "inputs": q_inputs,
        "interpretation": "高盈利能力 + 高利润率 + 高现金流收益率 → 高质量。",
        "final_score": row.get("quality_score", 0.0),
    }

    # ── 4. Low-IVOL (Ang-Hodrick-Xing-Zhang 2006) ─────────
    ivol_val = None
    beta_val = None; alpha_val = None
    if spy_df is not None and not spy_df.empty and len(close) >= 62:
        spy_close = _col(spy_df, "Close").dropna()
        spy_ret = spy_close.pct_change().dropna()
        ret = close.pct_change().dropna()
        aligned = pd.concat([ret, spy_ret], axis=1, join="inner").dropna()
        if len(aligned) >= 60:
            sub = aligned.iloc[-60:]
            y = sub.iloc[:, 0].values; x = sub.iloc[:, 1].values
            x_m = x.mean(); y_m = y.mean()
            cov = ((x - x_m) * (y - y_m)).sum()
            var = ((x - x_m) ** 2).sum() or 1e-12
            beta_val = cov / var
            alpha_val = y_m - beta_val * x_m
            resid = y - (alpha_val + beta_val * x)
            ivol_val = float(np.std(resid, ddof=1))
    out["Low_IVOL"] = {
        "title": "⑨  低特质波动率 (Low-IVOL) · ⚪ v6.9.1已归零 (AI宇宙全horizon负IC)",
        "weight_pct": _w("low_ivol"),
        "citation": "Ang, Hodrick, Xing & Zhang (2006) — Journal of Finance",
        "formula": r"r_{stock} = \alpha + \beta \cdot r_{SPY} + \varepsilon;\ \ \text{IVOL} = \sigma(\varepsilon)_{60D};\ \ \text{factor} = -\text{IVOL}",
        "inputs": [
            {"参数": "α (截距)", "值": f"{alpha_val*100:.3f}%" if alpha_val is not None else "—"},
            {"参数": "β (市场暴露)", "值": f"{beta_val:.2f}" if beta_val is not None else "—"},
            {"参数": "IVOL (60日残差标准差)", "值": f"{ivol_val*100:.2f}%" if ivol_val is not None else "—"},
        ],
        "interpretation": "低 IVOL 历史上长期 Sharpe 显著高于高 IVOL（因子值 = −IVOL，越低波动得分越高）。",
        "final_score": row.get("low_ivol_score", 0.0),
    }

    # ── 3. Revision (v6.7 真实分析师修正：yfinance.eps_revisions + upgrades_downgrades) ──
    rev_inputs = []
    rev_used_real = False
    rev_formula = r"\text{Rev} = 0.6 \cdot \text{EPS}_{growth} + 0.4 \cdot \text{Revenue}_{growth}"
    rev_citation = "代理指标 fallback（yfinance 限速或真实分析师数据覆盖 < 30%）"
    rev_interp = "当前 fallback 到 v6.6 年增长率代理；yfinance.eps_revisions / upgrades_downgrades 可用时自动切回真实信号。"
    rev_raw_str = None  # v6.8: 显式给出原始有符号值
    if fundamentals_df is not None and ticker in fundamentals_df.index:
        frow = fundamentals_df.loc[ticker]
        eps_rev_30d = pd.to_numeric(frow.get("eps_rev_30d_pct"), errors="coerce")
        upgrade_net = pd.to_numeric(frow.get("upgrade_net_30d"), errors="coerce")
        if pd.notna(eps_rev_30d) or pd.notna(upgrade_net):
            rev_used_real = True
            rev_formula = (
                r"\text{Rev}_{raw} = 0.7 \cdot z\!\left(\dfrac{up_{30d}-down_{30d}}{up_{30d}+down_{30d}}\right)"
                r" + 0.3 \cdot z(\text{Upgrade}_{net,30d})"
            )
            rev_citation = "✅ yfinance 真实分析师数据：Ticker.eps_revisions + Ticker.upgrades_downgrades"
            # 关键：显式说明这是过去 30 天的修正，对最近 1-3 天的指引下调有滞后
            rev_interp = (
                "【是什么】上调 EPS 预期的股票下一期跑赢（PEAD/Revision Drift, Bernard-Thomas 1989 / Womack 1996）。\n\n"
                "【数据】eps_rev_30d_pct = (上调次数 − 下调次数) / (上调 + 下调)，∈ [−1, +1]\n"
                "   · +1 = 全部分析师上调（强多头信号）\n"
                "   · 0  = 一半上调一半下调（中性）\n"
                "   · −1 = 全部分析师下调（强空头信号）\n\n"
                "【⚠️ 关键限制】yfinance 的 eps_revisions 是**过去 30 天滚动窗口**，"
                "对最近 1-3 个交易日的指引/财报事件**有滞后**——若公司昨天刚下调指引，"
                "当下取数仍可能反映前 29 天分析师的乐观情绪。"
                "**判别方法**：若该股 5 日跌幅 ≥ 8% 但 Revision 分仍 ≥ 60，"
                "说明 yfinance 数据未追上事件——应等待下一次扫描（24h 缓存刷新后）再确认。"
            )
            # v6.8 原始值字符串（让用户一眼看清是正是负）
            er_str = f"{eps_rev_30d*100:+.1f}%" if pd.notna(eps_rev_30d) else "N/A"
            un_str = f"{int(upgrade_net):+d} 次" if pd.notna(upgrade_net) else "N/A"
            er_label = (
                "上调主导" if (pd.notna(eps_rev_30d) and eps_rev_30d > 0.1) else
                "下调主导" if (pd.notna(eps_rev_30d) and eps_rev_30d < -0.1) else "中性"
            )
            rev_raw_str = (
                f"30d EPS 修正净比 = {er_str} ({er_label}) | 30d 升降级净次数 = {un_str}"
            )
            rev_inputs = [
                {"参数": "EPS 修正净比 (30d)",
                 "值": f"{eps_rev_30d*100:+.1f}%" if pd.notna(eps_rev_30d) else "— (未覆盖)"},
                {"参数": "券商升降级净次数 (30d)",
                 "值": f"{int(upgrade_net):+d} 次" if pd.notna(upgrade_net) else "— (未覆盖)"},
                {"参数": "结论", "值": er_label},
                {"参数": "数据源", "值": "yfinance.Ticker.eps_revisions + upgrades_downgrades"},
            ]
        else:
            eps_g = pd.to_numeric(frow.get("eps_growth"), errors="coerce")
            rev_g = pd.to_numeric(frow.get("revenue_growth"), errors="coerce")
            rev_raw_str = (
                f"⚠️ Fallback 到 TTM 历史增长率（非前瞻指引）: "
                f"EPS_TTM={eps_g*100:+.1f}% · Rev_TTM={rev_g*100:+.1f}%"
                if pd.notna(eps_g) and pd.notna(rev_g) else None
            )
            rev_inputs = [
                {"参数": "EPS Growth (TTM, 历史)", "值": f"{eps_g*100:+.1f}%" if pd.notna(eps_g) else "—"},
                {"参数": "Revenue Growth (TTM, 历史)", "值": f"{rev_g*100:+.1f}%" if pd.notna(rev_g) else "—"},
                {"参数": "状态", "值": "⚠️ 真实分析师修正数据未覆盖 → TTM 增长率 fallback（**不反映最新指引**）"},
            ]
    out["Revision"] = {
        "title": f"①  分析师预期修正 (EarnRevision){' ✅真实' if rev_used_real else ' ⚠️fallback(TTM)'}",
        "weight_pct": _w("earnings_rev"),
        "citation": rev_citation,
        "formula": rev_formula,
        "inputs": rev_inputs,
        "raw_str": rev_raw_str,  # v6.8: 让 UI 显示原始有符号值
        "interpretation": rev_interp,
        "final_score": row.get("earnings_rev_score", 0.0),
    }

    # ── 5b. Value (HML 价值因子, v6.7 新增) ───────────────
    val_inputs = []
    if fundamentals_df is not None and ticker in fundamentals_df.index:
        frow = fundamentals_df.loc[ticker]
        fpe = pd.to_numeric(frow.get("forward_pe"), errors="coerce")
        if pd.isna(fpe) or fpe <= 0:
            fpe = pd.to_numeric(frow.get("pe_ratio"), errors="coerce")
        ey = (1.0 / fpe) if pd.notna(fpe) and fpe > 0 else float("nan")
        fcf = pd.to_numeric(frow.get("free_cash_flow"), errors="coerce")
        mcap = pd.to_numeric(frow.get("market_cap"), errors="coerce")
        fcf_y = (fcf / mcap) if pd.notna(fcf) and pd.notna(mcap) and mcap > 0 else float("nan")
        peg = pd.to_numeric(frow.get("peg_ratio"), errors="coerce")
        inv_peg = (1.0 / peg) if pd.notna(peg) and peg > 0 else float("nan")
        val_inputs = [
            {"参数": "Forward P/E", "值": f"{fpe:.2f}" if pd.notna(fpe) else "—"},
            {"参数": "Earnings Yield = 1/FPE", "值": f"{ey*100:.2f}%" if pd.notna(ey) else "—"},
            {"参数": "FCF / MarketCap", "值": f"{fcf_y*100:.2f}%" if pd.notna(fcf_y) else "—"},
            {"参数": "PEG", "值": f"{peg:.2f}" if pd.notna(peg) else "—"},
            {"参数": "1/PEG（PEG 越低估值越便宜）", "值": f"{inv_peg:.2f}" if pd.notna(inv_peg) else "—"},
        ]
    out["Value"] = {
        "title": "⑩  价值因子 (Value, HML) · ⚪ v6.9已归零 (OOS IC IR=−0.86)",
        "weight_pct": _w("value"),
        "citation": "Fama & French (1993) HML / Asness, Moskowitz, Pedersen (2013) Value Everywhere",
        "formula": r"\text{Val} = 0.4 \cdot z(1/\text{Forward PE}) + 0.4 \cdot z(\text{FCF}/\text{MCap}) + 0.2 \cdot z(1/\text{PEG})",
        "inputs": val_inputs,
        "interpretation": "v6.7 新增：高 earnings yield + 高 FCF yield + 低 PEG → 高分。补价值维度，与动量类因子互补（IR≈0.4 历史）。",
        "final_score": row.get("value_score", 0.0),
    }

    # ── 6. Trend (George-Hwang 2004) ──────────────────────
    tr_inputs = []
    if len(close) >= 210:
        p = float(close.iloc[-1])
        ma50 = float(close.iloc[-50:].mean())
        ma200 = float(close.iloc[-200:].mean())
        last_252 = close.iloc[-min(252, len(close)):]
        high52 = float(last_252.max()); low52 = float(last_252.min())
        part1 = 1.0 if ma50 > ma200 else 0.0
        part2 = float(np.clip((p - ma50) / (ma50 or 1e-9), 0.0, 0.10)) / 0.10
        rng = (high52 - low52) or 1e-9
        part3 = float(np.clip((p - low52) / rng, 0.0, 1.0))
        tr_inputs = [
            {"参数": "当前价 / MA50 / MA200", "值": f"${p:.2f} / ${ma50:.2f} / ${ma200:.2f}"},
            {"参数": "52周高 / 52周低", "值": f"${high52:.2f} / ${low52:.2f}"},
            {"参数": "MA50>MA200 (多头排列)", "值": "是 → +0.40" if part1 else "否 → 0"},
            {"参数": "(P-MA50)/MA50 截断 [0,10%]", "值": f"{part2*0.30:.3f} (已×0.30)"},
            {"参数": "52W 位置 (P-L52)/(H52-L52)", "值": f"{part3*0.30:.3f} (已×0.30)"},
        ]
    out["Trend"] = {
        "title": "⑤  趋势结构 (Trend)",
        "weight_pct": _w("trend"),
        "citation": "George & Hwang (2004) — Journal of Finance",
        "formula": r"T = 0.4 \cdot \mathbb{I}(MA_{50}>MA_{200}) + 0.3 \cdot \text{clip}\!\left(\tfrac{P-MA_{50}}{MA_{50}},0,10\%\right)/10\% + 0.3 \cdot \tfrac{P-L_{52W}}{H_{52W}-L_{52W}}",
        "inputs": tr_inputs,
        "interpretation": "多均线多头排列 + 接近 52 周高点 = 强趋势。",
        "final_score": row.get("trend_score", 0.0),
    }

    # ── 7. RS_63 (Grinblatt-Moskowitz 1999) ───────────────
    rs_inputs = []
    if spy_df is not None and not spy_df.empty and len(close) >= 64:
        spy_close = _col(spy_df, "Close").dropna()
        if len(spy_close) >= 64:
            p_t = float(close.iloc[-1]); p_63 = float(close.iloc[-64])
            sp_t = float(spy_close.iloc[-1]); sp_63 = float(spy_close.iloc[-64])
            stock_r = p_t / p_63 - 1.0
            spy_r = sp_t / sp_63 - 1.0
            rs = (p_t / p_63) / (sp_t / sp_63) - 1.0
            rs_inputs = [
                {"参数": "股票 63D 收益", "值": f"{stock_r*100:+.2f}%"},
                {"参数": "SPY 63D 收益", "值": f"{spy_r*100:+.2f}%"},
                {"参数": "超额收益 RS_63", "值": f"{rs*100:+.2f}%"},
            ]
    out["RS_63"] = {
        "title": "③  63 日相对强度 (RS vs SPY)",
        "weight_pct": _w("rs_spy"),
        "citation": "Grinblatt & Moskowitz (1999)",
        "formula": r"RS_{63} = \dfrac{P_t / P_{t-63}}{SPY_t / SPY_{t-63}} - 1",
        "inputs": rs_inputs,
        "interpretation": "衡量近 3 个月相对 SPY 的超额强度，>0 为跑赢。",
        "final_score": row.get("rs_spy_score", 0.0),
    }

    # ── 8. Liquidity (Amihud 2002 + 硬门控) ───────────────
    liq_inputs = []
    gate_flag = False
    if len(close) >= 20 and len(vol) >= 20:
        dv20 = float((close.iloc[-20:] * vol.iloc[-20:]).mean())
        gate_flag = dv20 < LIQUIDITY_MIN_DOLLAR_VOL
        liq_inputs = [
            {"参数": "20日日均成交额 (ADV)", "值": f"${dv20/1e6:.2f}M"},
            {"参数": "硬门控阈值", "值": f"${LIQUIDITY_MIN_DOLLAR_VOL/1e6:.0f}M/日"},
            {"参数": "门控状态", "值": ("❌ 已触发（composite 归零）" if gate_flag else "✅ 通过")},
        ]
    out["Liquidity"] = {
        "title": "⑥  流动性 (Liquidity)",
        "weight_pct": _w("liquidity"),
        "citation": "Amihud (2002) — Journal of Financial Markets",
        "formula": r"\text{Liq} = \log_{1p}(\overline{P \times V}_{20D});\ \ \text{Gate: ADV} \ge \$10\text{M/day}",
        "inputs": liq_inputs,
        "interpretation": "既作为轻量因子（log 变换后 z-score），又作为硬门控（低于阈值 composite 归零）。",
        "final_score": row.get("liquidity_score", 0.0),
        "gate_triggered": gate_flag,
    }

    # ── 10. v6.8 Reversal_5d (Jegadeesh 1990 / Lehmann 1990 / AQR 2014) ─────────
    if len(close) >= 6:
        p_now_r = float(close.iloc[-1]); p_5 = float(close.iloc[-6])
        rev_raw = -(p_now_r / p_5 - 1.0) if p_5 > 0 else 0.0
        ret_5d = (p_now_r / p_5 - 1.0) if p_5 > 0 else 0.0
        out["Reversal_5d"] = {
            "title": "⑦  5日短期反转 (Reversal_5d)",
            "weight_pct": _w("reversal_5d"),
            "citation": "Jegadeesh (1990) JF / Lehmann (1990) QJE / AQR Asness-Frazzini-Pedersen (2014)",
            "formula": r"\text{Rev}_{5d} = -\left(\dfrac{P_t}{P_{t-5}} - 1\right)",
            "inputs": [
                {"参数": "P_t (今日收盘)", "值": f"${p_now_r:.2f}"},
                {"参数": "P[t-5] (5 交易日前)", "值": f"${p_5:.2f}"},
                {"参数": "5D 实际涨跌幅", "值": f"{ret_5d*100:+.2f}%"},
                {"参数": "反转因子原始值（取负号）", "值": f"{rev_raw*100:+.2f}%"},
            ],
            "raw": rev_raw,
            "raw_str": (
                f"5日跌 {ret_5d*100:.2f}% → 反转因子 +{rev_raw*100:.2f}% → 横截面排名靠前"
                if ret_5d < 0 else
                f"5日涨 {ret_5d*100:.2f}% → 反转因子 {rev_raw*100:.2f}% → 横截面排名靠后"
            ),
            "interpretation": (
                "【是什么】纯机械短期均值回归：取「过去 5 日涨跌幅」加负号，"
                "跌得越多分数越高，涨得越多分数越低。"
                "学术上由 Jegadeesh (1990, JF) 与 Lehmann (1990, QJE) 同年独立证明，"
                "AQR 2014《Style Investing》将其纳入主流多因子模型，"
                "是 5-10 日 horizon 横截面 IC 最强的单一因子（≈ +0.05~+0.08）。\n\n"
                "【为什么有效】流动性冲击（恐慌抛盘、指数被动调仓、对冲基金 deleverage）"
                "造成的短期暴跌通常会被做市商和短线交易者提供流动性后回补——这是 alpha 来源。\n\n"
                "【⚠️ 失效场景：价值陷阱】当大跌由**基本面恶化驱动**"
                "（指引下调、盈利预期下修、行业周期反转）时，下跌会延续而非反弹"
                "（Lakonishok-Shleifer-Vishny 1994）。"
                "**判别方法**：若反转分数高 (≥70) 但「预期修正」分数低 (≤45)，"
                "或「Quality / Value」也偏弱，则是价值陷阱信号——本系统会在顶部弹出警告。"
            ),
            "final_score": row.get("reversal_5d_score", 0.0),
        }
    else:
        out["Reversal_5d"] = {"title": "⑦  5日短期反转 (Reversal_5d)", "weight_pct": _w("reversal_5d"),
                             "note": "需 6+ 日历史", "final_score": row.get("reversal_5d_score", 0.0)}

    # ── 综合得分 ──
    out["COMPOSITE"] = {
        "composite_score": row.get("composite_score", 0.0),
        "weighted_sum": (
            row.get("mom_12_1_score", 0) * SCHEME_B_WEIGHTS["mom_12_1"]
            + row.get("stmom_score", 0) * SCHEME_B_WEIGHTS["stmom"]
            + row.get("quality_score", 0) * SCHEME_B_WEIGHTS["quality"]
            + row.get("low_ivol_score", 0) * SCHEME_B_WEIGHTS["low_ivol"]
            + row.get("earnings_rev_score", 0) * SCHEME_B_WEIGHTS["earnings_rev"]
            + row.get("value_score", 0) * SCHEME_B_WEIGHTS.get("value", 0.0)
            + row.get("trend_score", 0) * SCHEME_B_WEIGHTS["trend"]
            + row.get("rs_spy_score", 0) * SCHEME_B_WEIGHTS["rs_spy"]
            + row.get("liquidity_score", 0) * SCHEME_B_WEIGHTS["liquidity"]
            + row.get("reversal_5d_score", 0) * SCHEME_B_WEIGHTS.get("reversal_5d", 0.0)
        ),
        "gate_triggered": bool(row.get("low_liquidity_gate", 0)),
        "dollar_vol_20d": float(row.get("dollar_vol_20d", 0.0)),
        "gate_threshold": float(LIQUIDITY_MIN_DOLLAR_VOL),
    }

    return out
