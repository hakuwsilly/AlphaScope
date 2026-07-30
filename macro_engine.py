"""
宏观因子评分引擎 (Macro Sentiment Engine)
- 分析新闻标题中的利多/利空关键词
- 检测 72 小时内的重大宏观事件
- 当新闻采集失败时，通过 VIX 和 S&P500 波动率数据推断市场状态
- 输出全局宏观情绪评分与个股调整因子
"""

import logging
import re
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    MACRO_BEARISH_KEYWORDS,
    MACRO_BULLISH_KEYWORDS,
    MACRO_EVENT_TYPES,
    TRUMP_POLICY_KEYWORDS,
)

logger = logging.getLogger(__name__)


# ============================================================
# 0. 市场波动率回退 (VIX / SPY)
# ============================================================

def _fetch_vix_risk() -> Dict[str, float]:
    """
    尝试通过 akshare 获取 VIX 指数（或代理 ETF VIXY）近期波动率，
    当新闻数据为空时作为风险评估的回退手段。

    VIX 解读 (以 CBOE VIX 指数近似值为准):
      < 15  → 低风险 (市场平静)
      15-25 → 中等风险 (正常波动)
      25-35 → 高风险 (市场焦虑)
      > 35  → 极高风险 (恐慌)

    数据来源优先级:
      1. akshare stock_us_daily("VIX") — 直接读 VIX 指数
      2. akshare stock_us_daily("VIXY") — ProShares VIX ETF，价格约为 VIX×1.0~1.3，
         作为代理（过去一年价格区间 18-50 → 对应 VIX 约 15-40）
      3. SPY 近20日年化波动率 — 实际波动率代替隐含波动率

    Returns:
        {
            "vix_value": float,          # VIX 近似当前值 (0 = 获取失败)
            "vix_display": str,          # 用于 UI 展示的字符串，含数据源说明
            "vix_risk_level": str,       # "low" / "medium" / "high" / "unknown"
            "vix_sentiment": float,      # -1 ~ +1 (基于 VIX 反推的市场情绪)
            "spy_volatility": float,     # SPY 近20日波动率 (年化, 小数形式)
        }
    """
    result = {
        "vix_value": 0.0,
        "vix_display": "N/A",
        "vix_source": "",        # "direct" | "SPY_vol" | "VIXY" | ""
        "vixy_price": 0.0,       # VIXY ETF price stored for UI reference
        "vix_risk_level": "unknown",
        "vix_sentiment": 0.0,
        "spy_volatility": 0.0,
    }

    # ── 尝试获取 SPY 波动率 (最稳定的数据源) ─────────────────
    try:
        import akshare as ak
        spy_df = ak.stock_us_daily(symbol="SPY", adjust="qfq")
        if spy_df is not None and len(spy_df) >= 25:
            spy_df["date"] = pd.to_datetime(spy_df["date"])
            spy_df = spy_df.sort_values("date")
            returns = spy_df["close"].pct_change().dropna().tail(20)
            vol_daily = float(returns.std())
            vol_annual = vol_daily * np.sqrt(252)
            result["spy_volatility"] = round(vol_annual, 4)
            # 用 SPY 年化波动率 × 100 估算 VIX 近似值（实现波动率≈隐含波动率）
            spy_vix_proxy = vol_annual * 100
            logger.info("SPY 近20日年化波动率: %.2f%% (VIX代理≈%.1f)", vol_annual * 100, spy_vix_proxy)
    except Exception as e:
        logger.debug("SPY 波动率获取失败: %s", str(e)[:80])

    # ── 尝试 1: akshare 直接读 VIX 指数 ──────────────────────
    vix_fetched = False
    try:
        import akshare as ak
        vix_df = ak.stock_us_daily(symbol="VIX", adjust="")
        if vix_df is not None and not vix_df.empty:
            vix_df["date"] = pd.to_datetime(vix_df["date"])
            latest_vix = float(vix_df.sort_values("date")["close"].iloc[-1])
            result["vix_value"] = round(latest_vix, 2)
            result["vix_display"] = f"{latest_vix:.1f}"
            result["vix_source"] = "direct"
            vix_fetched = True
            logger.info("VIX (直接) 当前值: %.2f", latest_vix)
    except Exception as e:
        logger.debug("VIX 直接获取失败: %s", str(e)[:80])

    # ── 尝试 2: VIXY ETF 价格 (辅助参考，不直接用作 VIX 等级) ──
    # VIXY 是 ProShares 短期VIX期货ETF，美元价格≠VIX百分比，正常市场约为真实VIX的1.5倍
    vixy_price_raw = 0.0
    try:
        import akshare as ak
        vixy_df = ak.stock_us_daily(symbol="VIXY", adjust="")
        if vixy_df is not None and not vixy_df.empty:
            vixy_df["date"] = pd.to_datetime(vixy_df["date"])
            vixy_price_raw = float(vixy_df.sort_values("date")["close"].iloc[-1])
            result["vixy_price"] = round(vixy_price_raw, 2)
            logger.info("VIXY 价格: %.2f (参考，非直接VIX值)", vixy_price_raw)
    except Exception as e:
        logger.debug("VIXY 获取失败: %s", str(e)[:80])

    # ── 选择最终 VIX 代表值（仅当 CBOE 直接获取失败时） ─────────
    if not vix_fetched:
        spy_vol = result["spy_volatility"]
        if spy_vol > 0:
            # 优先用 SPY 年化波动率×100（与VIX量纲一致，都是百分比，避免VIXY溢价误判）
            spy_vix_proxy = spy_vol * 100
            result["vix_value"] = round(spy_vix_proxy, 2)
            # v5.6: 简化展示 — 直接当作 VIX 数值，不再加冗长括注
            result["vix_display"] = f"{spy_vix_proxy:.1f}"
            result["vix_source"] = "SPY_vol"
            vix_fetched = True
            logger.info("使用SPY波动率作为VIX代理: %.2f%% (VIXY参考:%.2f)", spy_vix_proxy, vixy_price_raw)
        elif vixy_price_raw > 0:
            # 最后备选: VIXY价格÷1.5 换算为VIX近似值（历史平均比值）
            vix_est = round(vixy_price_raw / 1.5, 1)
            result["vix_value"] = vix_est
            result["vix_display"] = f"{vix_est:.1f}"
            result["vix_source"] = "VIXY"
            vix_fetched = True
            logger.info("VIXY折算VIX估算: %.2f (原始VIXY:%.2f)", vix_est, vixy_price_raw)

    # ── VIX 等级判断 ─────────────────────────────────────────
    latest_vix = result["vix_value"]
    if latest_vix > 0:
        if latest_vix < 15:
            result["vix_risk_level"] = "low"
            result["vix_sentiment"] = 0.3
        elif latest_vix < 25:
            result["vix_risk_level"] = "medium"
            result["vix_sentiment"] = 0.0
        elif latest_vix < 35:
            result["vix_risk_level"] = "high"
            result["vix_sentiment"] = -0.4
        else:
            result["vix_risk_level"] = "high"
            result["vix_sentiment"] = -0.7

    logger.info("VIX评估 → 值:%.1f, 风险:%s, 情绪:%.2f",
                latest_vix, result["vix_risk_level"], result["vix_sentiment"])
    return result


# ============================================================
# 1. 新闻情绪分析
# ============================================================

# 否定词：关键词左/右窗内出现则翻转该关键词的极性
# v5.3 修正：移除 "cools/cooling/eased" 等状态词（contextual，会误翻转 "rate cut as inflation cools"）
_NEGATION_WORDS = {
    "no", "not", "n't", "never", "without", "unlikely",
    "won't", "wont", "doesn't", "doesnt", "didn't", "didnt",
    "reject", "rejects", "rejected", "deny", "denies", "denied",
    "avoid", "avoids", "avoided", "overblown", "unfounded",
    "despite",
}
# v5.3 按极性分组的右侧 trailing negator —— 解决两类误判：
#   (a) bearish kw 被通用 trailing 误翻转（如 "iran ... stall" 把 iran 翻为利多）
#   (b) bullish kw 被状态词误翻转（如 "rate cut as inflation cools" 把 rate cut 翻为利空）
# _BEARISH_NEGATORS：仅当关键词本身 bearish 时生效，将其翻转为 bullish
#                   （如 "recession unlikely" → 利多，"war averted" → 利多）
_BEARISH_NEGATORS = {
    "unlikely", "overblown", "unfounded", "averted",
    "avoided", "fades", "faded", "eased", "easing",
    "rejected", "ruled",  # 配合 "ruled out"
}
# _BULLISH_NEGATORS：仅当关键词本身 bullish 时生效，将其翻转为 bearish
#                   （如 "peace talks stall" → 利空，"deal collapses" → 利空）
_BULLISH_NEGATORS = {
    "unlikely", "overblown", "unfounded", "averted", "avoided",
    "stall", "stalls", "stalled", "stalling",
    "fail", "fails", "failed", "failing",
    "collapse", "collapses", "collapsed", "collapsing",
    "breakdown", "halt", "halts", "halted",
    "crumble", "crumbles", "crumbled",
    "unravel", "unravels", "unraveled",
    "derail", "derails", "derailed",
    "fizzle", "fizzles", "fizzled",
    "rejected", "ruled",
    # v5.6: 推迟/延后/取消类（"rate cut pushed back" → 利空）
    "pushed", "postponed", "postpone", "delayed", "delay", "delays",
    "scrapped", "scrap", "shelved", "shelve",
    "back",      # 配合 "pushed back" / "rolled back"
    "rolled",    # "rolled back"
}
# 旧字段保留供向后兼容（其它模块若引用）—— 取并集
_TRAILING_NEGATORS = _BEARISH_NEGATORS | _BULLISH_NEGATORS
_NEGATION_WINDOW = 4  # 窗口大小（词数）

# v5.3 关键词正则缓存：用 \b 词边界严格匹配，杜绝 "war" 命中 "warren/warsaw/warsh"
_KEYWORD_REGEX_CACHE: Dict[str, "re.Pattern"] = {}

def _kw_regex(kw: str) -> "re.Pattern":
    """为关键词构造词边界正则。多词关键词允许内部多空格容错。"""
    if kw in _KEYWORD_REGEX_CACHE:
        return _KEYWORD_REGEX_CACHE[kw]
    parts = [re.escape(p) for p in kw.lower().split()]
    body = r"\s+".join(parts) if parts else re.escape(kw.lower())
    # \b 仅在词字符 ↔ 非词字符边界处匹配，因此 "war" 不会命中 warren/warsh
    pat = re.compile(rf"\b{body}\b", re.IGNORECASE)
    _KEYWORD_REGEX_CACHE[kw] = pat
    return pat

# v5.3 关键词极性查表（O(1) 判定 kw 属于 bull / bear / neutral）
_KW_POLARITY_CACHE: Dict[str, str] = {}

def _kw_polarity(kw: str) -> str:
    """返回 'bull' / 'bear' / 'neutral'，结果缓存。"""
    cached = _KW_POLARITY_CACHE.get(kw)
    if cached is not None:
        return cached
    if kw in MACRO_BULLISH_KEYWORDS:
        pol = "bull"
    elif kw in MACRO_BEARISH_KEYWORDS:
        pol = "bear"
    else:
        pol = "neutral"
    _KW_POLARITY_CACHE[kw] = pol
    return pol


def _match_keyword_with_negation(headline_lower: str, kw: str) -> Tuple[int, int]:
    """
    在 headline 中匹配 kw，返回 (positive_hits, negated_hits)。
    v5.3：(1) 用 \\b 词边界正则替代裸 substring，修复 "war" → "warren/warsh" 误命中；
          (2) trailing 否定词按极性分组，避免 "stall" 误翻转 bearish kw、
              "cools/eased" 误翻转 bullish kw。
    negated_hits 表示被前/后 N 词窗内否定词修饰的命中（极性被翻转）。
    """
    pos, neg = 0, 0
    pat = _kw_regex(kw)
    polarity = _kw_polarity(kw)
    if polarity == "bull":
        trailing_set = _BULLISH_NEGATORS
    elif polarity == "bear":
        trailing_set = _BEARISH_NEGATORS
    else:
        trailing_set = set()  # neutral 关键词（如 trump 政策词）不参与极性翻转
    for m in pat.finditer(headline_lower):
        idx, end_idx = m.start(), m.end()
        # 左窗：idx 之前 40 字符内取最后 _NEGATION_WINDOW 个 token
        left = headline_lower[max(0, idx - 40):idx]
        left_tokens = re.findall(r"[a-z']+", left)[-_NEGATION_WINDOW:]
        left_bigram = " ".join(left_tokens[-2:]) if len(left_tokens) >= 2 else ""
        left_neg = (
            any(tok in _NEGATION_WORDS for tok in left_tokens)
            or left_bigram in _NEGATION_WORDS
        )
        # 右窗：end_idx 之后 40 字符内取前 _NEGATION_WINDOW 个 token
        right = headline_lower[end_idx:end_idx + 40]
        right_tokens = re.findall(r"[a-z']+", right)[:_NEGATION_WINDOW]
        right_neg = any(tok in trailing_set for tok in right_tokens)
        if left_neg or right_neg:
            neg += 1
        else:
            pos += 1
    return pos, neg


def _keyword_score(headline: str, keywords: list, weight: float = 1.0) -> float:
    """旧接口：仅返回净正命中数（保持向后兼容）。"""
    h = headline.lower()
    total = 0
    for kw in keywords:
        p, n = _match_keyword_with_negation(h, kw)
        total += (p - n)
    return max(total, 0) * weight


def analyze_news_sentiment(news_df: pd.DataFrame) -> Dict[str, float]:
    """
    分析新闻 DataFrame，返回情绪指标字典。v5.1 新增否定检测：
    "no rate cut" / "recession unlikely" 等被识别为反向信号。

    Returns:
        {
            "bullish_score": float,   # 利多信号总分（否定翻转后）
            "bearish_score": float,   # 利空信号总分（否定翻转后）
            "net_sentiment": float,   # 净情绪 (-1.0 ~ +1.0)
            "trump_policy_risk": float,  # 特朗普政策风险 (0~1)
            "headline_count": int,
            "negation_flips": int,    # 被否定检测翻转的命中数（诊断用）
        }
    """
    if news_df.empty:
        logger.info("无新闻数据，返回中性情绪")
        return {
            "bullish_score": 0.0,
            "bearish_score": 0.0,
            "net_sentiment": 0.0,
            "trump_policy_risk": 0.0,
            "headline_count": 0,
            "matched_headline_count": 0,
            "negation_flips": 0,
            "bullish_evidence": [],
            "bearish_evidence": [],
            "flip_evidence": [],
            "news_time_range": {"oldest": None, "newest": None},
            "news_source_counts": {},
        }

    # v5.6: 跨头条去重（同一标题在不同来源/抓取批次中重复出现时只计 1 次）
    if "headline" in news_df.columns:
        _norm = news_df["headline"].astype(str).str.lower().str.strip()
        # 折叠多空格
        _norm = _norm.str.replace(r"\s+", " ", regex=True)
        news_df = news_df.loc[~_norm.duplicated()].reset_index(drop=True)

    total_bull = 0.0   # 净利多（利多匹配 − 利多被否定 + 利空被否定）
    total_bear = 0.0   # 净利空（利空匹配 − 利空被否定 + 利多被否定）
    trump_hits = 0.0
    flips = 0
    # v5.2 透明化：收集命中证据（用于 UI 展示，让用户看到关键词截取准确）
    bull_hits_evidence: list = []   # [{"keyword":..., "headline":..., "source":..., "timestamp":...}]
    bear_hits_evidence: list = []
    flip_evidence: list = []        # 被否定翻转的命中

    matched_headlines: set = set()  # v5.4: 至少命中 1 个关键词的头条集合，用于"实际使用的新闻数"

    for _, row in news_df.iterrows():
        h_raw = str(row.get("headline", ""))
        h = h_raw.lower()
        _src = str(row.get("source", ""))
        _ts = row.get("timestamp", "")

        # ── v5.4：先按 headline 聚合，再决定 (a) 计分 (b) 证据归类（避免双重计入）──
        bull_kws_direct: list = []   # 该头条直接命中的利多关键词
        bear_kws_direct: list = []   # 该头条直接命中的利空关键词
        bull_kws_flipped: list = []  # 该头条 bullish kw 被否定（=利空贡献）
        bear_kws_flipped: list = []  # 该头条 bearish kw 被否定（=利多贡献）

        for kw in MACRO_BULLISH_KEYWORDS:
            p, n = _match_keyword_with_negation(h, kw)
            if p > 0:
                bull_kws_direct.append(kw)
            if n > 0:
                bull_kws_flipped.append(kw)
        for kw in MACRO_BEARISH_KEYWORDS:
            p, n = _match_keyword_with_negation(h, kw)
            if p > 0:
                bear_kws_direct.append(kw)
            if n > 0:
                bear_kws_flipped.append(kw)
        for kw in TRUMP_POLICY_KEYWORDS:
            p, n = _match_keyword_with_negation(h, kw)
            trump_hits += (p + n) * 1.5

        # ── 计分（每条头条对每个极性最多贡献 1，避免单条新闻被多关键词放大）──
        # 利多 = 直接利多命中 OR 利空被翻转
        has_bull = bool(bull_kws_direct) or bool(bear_kws_flipped)
        # 利空 = 直接利空命中 OR 利多被翻转
        has_bear = bool(bear_kws_direct) or bool(bull_kws_flipped)
        if has_bull:
            total_bull += 1
        if has_bear:
            total_bear += 1
        # 翻转计数仅用于诊断，仍逐 kw 累计
        flips += len(bull_kws_flipped) + len(bear_kws_flipped)

        if has_bull or has_bear:
            matched_headlines.add(h_raw)

        # ── 证据归类：按"显性优先"原则去重（同一条头条不重复出现在多个 Tab）──
        #    1) 若有直接利多命中 → 进利多 Tab；忽略 bear→bull 翻转（避免冗余）
        #    2) elif 有 bear→bull 翻转 → 进 flip Tab
        #    同样规则用于利空侧。
        # v5.6 进一步：同一头条对同极性的多个关键词合并为单条记录，
        #            keyword 字段以 "kw1, kw2, ..." 形式展示。
        if bull_kws_direct:
            bull_hits_evidence.append({
                "keyword": ", ".join(bull_kws_direct),
                "headline": h_raw, "source": _src, "timestamp": _ts,
            })
        elif bear_kws_flipped:
            flip_evidence.append({
                "keyword": ", ".join(bear_kws_flipped),
                "headline": h_raw, "source": _src, "timestamp": _ts,
                "polarity": "bearish→bullish",
            })
        if bear_kws_direct:
            bear_hits_evidence.append({
                "keyword": ", ".join(bear_kws_direct),
                "headline": h_raw, "source": _src, "timestamp": _ts,
            })
        elif bull_kws_flipped:
            flip_evidence.append({
                "keyword": ", ".join(bull_kws_flipped),
                "headline": h_raw, "source": _src, "timestamp": _ts,
                "polarity": "bullish→bearish",
            })

    n = len(news_df)
    n_matched = len(matched_headlines)  # v5.4：实际命中关键词的头条数
    # 标准化到 [0, 1] 区间（按总头条数归一，保留原口径）
    bull_norm = min(total_bull / max(n, 1), 1.0)
    bear_norm = min(total_bear / max(n, 1), 1.0)

    # 净情绪：[-1, +1]
    denom = bull_norm + bear_norm
    if denom > 0:
        net_sentiment = (bull_norm - bear_norm) / denom
    else:
        net_sentiment = 0.0

    # 特朗普政策风险
    trump_risk = min(trump_hits / max(n * 0.5, 1), 1.0)

    # v5.2 透明化：时间范围（最早/最晚）+ 来源分布
    time_range = {"oldest": None, "newest": None}
    source_counts: dict = {}
    if "timestamp" in news_df.columns:
        try:
            ts_series = pd.to_datetime(news_df["timestamp"], errors="coerce", utc=True).dropna()
            if not ts_series.empty:
                time_range["oldest"] = ts_series.min().isoformat()
                time_range["newest"] = ts_series.max().isoformat()
        except Exception:
            pass
    if "source" in news_df.columns:
        try:
            source_counts = news_df["source"].value_counts().to_dict()
        except Exception:
            source_counts = {}

    result = {
        "bullish_score": round(bull_norm, 4),
        "bearish_score": round(bear_norm, 4),
        "net_sentiment": round(net_sentiment, 4),
        "trump_policy_risk": round(trump_risk, 4),
        "headline_count": n,
        "matched_headline_count": n_matched,   # v5.4: 实际命中关键词的头条数
        "negation_flips": int(flips),
        # v5.2 透明化字段（UI 展示用，不参与计算）
        "bullish_evidence": bull_hits_evidence[:30],   # 最多 30 条防止 UI 卡顿
        "bearish_evidence": bear_hits_evidence[:30],
        "flip_evidence": flip_evidence[:20],
        "news_time_range": time_range,
        "news_source_counts": source_counts,
    }
    logger.info("宏观情绪分析: %s", result)
    return result


# ============================================================
# 1b. 市场隐含情绪 (Citadel/Point72 风格)
# ============================================================
# 理念：新闻是后验（backward-looking），真正的 forward-looking sentiment
# 来自市场定价。本函数构造 4 个市场隐含信号并 z-score 融合：
#   · SPY 20日动量 (MTM)         — 短期趋势
#   · SPY vs 50MA 偏离            — 中期趋势结构
#   · VIX z-score (60日)          — 恐慌/平静偏离度
#   · 新闻情绪 (已做否定处理)      — 辅助宏观叙事
# 权重参考 AQR / Bridgewater 多信号组合：市场主导 80%，新闻仅占 20%。

def compute_market_implied_sentiment(
    news_net: float,
    news_count: int,
) -> Dict[str, float]:
    """
    抓取 SPY/VIX 近 60 个交易日价格，构造市场隐含情绪 ∈ [-1, +1]。

    各分项 z-score / 归一化后 clip 到 [-1, 1]，然后加权合成。
    即使某分项失败，剩余分项会自动重新归一权重。

    Returns dict with keys:
        spy_mtm_20d, spy_trend_50ma, vix_zscore, news_component,
        composite_sentiment, market_source_ok
    """
    result = {
        "spy_mtm_20d": 0.0,
        "spy_trend_50ma": 0.0,
        "vix_zscore": 0.0,
        "news_component": float(np.clip(news_net, -1.0, 1.0)),
        "composite_sentiment": float(np.clip(news_net, -1.0, 1.0)),
        "market_source_ok": False,
        "market_signals_used": 0,
    }

    try:
        import akshare as ak
    except Exception as e:
        logger.warning("akshare 不可用，市场隐含情绪降级为仅新闻: %s", str(e)[:80])
        return result

    signals = {}  # name -> value ∈ [-1, 1]

    # ── ① SPY 20日动量 ──
    try:
        spy_df = ak.stock_us_daily(symbol="SPY", adjust="qfq")
        if spy_df is not None and len(spy_df) >= 60:
            spy_df = spy_df.sort_values("date").reset_index(drop=True)
            close = spy_df["close"].astype(float)
            # 20日累计收益
            mtm_20d = (close.iloc[-1] / close.iloc[-21] - 1) if len(close) >= 21 else 0.0
            # 用 tanh(mtm/0.03) 归一化：±3% 月度收益≈±76% 信号强度
            signals["spy_mtm_20d"] = float(np.tanh(mtm_20d / 0.03))
            result["spy_mtm_20d"] = round(signals["spy_mtm_20d"], 4)

            # ── ② SPY vs 50MA ──
            if len(close) >= 50:
                ma50 = close.rolling(50).mean().iloc[-1]
                dev = (close.iloc[-1] / ma50 - 1) if ma50 > 0 else 0.0
                # ±5% 偏离映射到 ±1
                signals["spy_trend_50ma"] = float(np.clip(dev / 0.05, -1.0, 1.0))
                result["spy_trend_50ma"] = round(signals["spy_trend_50ma"], 4)

            result["market_source_ok"] = True
    except Exception as e:
        logger.warning("SPY 市场信号获取失败: %s", str(e)[:80])

    # ── ③ VIX z-score（高 VIX = 负信号）──
    try:
        vix_df = ak.stock_us_daily(symbol="VIX", adjust="")
        if vix_df is not None and len(vix_df) >= 60:
            vix_df = vix_df.sort_values("date").reset_index(drop=True)
            v = vix_df["close"].astype(float).tail(60)
            z = (v.iloc[-1] - v.mean()) / (v.std() + 1e-9)
            # 翻转：VIX 高于均值 → 负情绪；clip 到 ±2σ→±1
            signals["vix_zscore"] = float(np.clip(-z / 2.0, -1.0, 1.0))
            result["vix_zscore"] = round(signals["vix_zscore"], 4)
    except Exception as e:
        logger.debug("VIX z-score 获取失败: %s", str(e)[:80])

    # ── ④ 新闻情绪（已做否定处理）──
    # v5.4 修正：以"实际命中关键词的条数"（matched_count）为信心基准，
    # 而非总抓取条数。抓到 70 条但只有 8 条含关键词时，使用 8 计算信心。
    # 新闻不足 20 条时信心降权
    news_conf = min(news_count / 20.0, 1.0) if news_count > 0 else 0.0
    news_signal = float(np.clip(news_net, -1.0, 1.0)) * news_conf
    signals["news"] = news_signal

    # ── 加权融合 ──
    # 目标权重：SPY动量 30% · SPY趋势 25% · VIX z 25% · 新闻 20%
    target_weights = {
        "spy_mtm_20d":   0.30,
        "spy_trend_50ma": 0.25,
        "vix_zscore":    0.25,
        "news":          0.20,
    }
    available = {k: v for k, v in signals.items() if k in target_weights}
    result["market_signals_used"] = len(available)
    if not available:
        return result

    w_sum = sum(target_weights[k] for k in available)
    composite = sum(available[k] * target_weights[k] for k in available) / w_sum
    result["composite_sentiment"] = round(float(np.clip(composite, -1.0, 1.0)), 4)

    logger.info(
        "市场隐含情绪: SPY-MTM=%.3f / SPY-Trend=%.3f / VIX-Z=%.3f / News=%.3f → composite=%.3f",
        result["spy_mtm_20d"], result["spy_trend_50ma"],
        result["vix_zscore"], news_signal, result["composite_sentiment"],
    )
    return result


# ============================================================
# 2. 经济事件风险评估
# ============================================================

def assess_event_risk(events_df: pd.DataFrame) -> Dict[str, float]:
    """
    评估未来 72 小时内经济事件的整体风险水平。

    Returns:
        {
            "event_risk": float,       # 0 (无风险) ~ 1 (高风险)
            "fomc_imminent": bool,     # FOMC 是否临近
            "cpi_imminent": bool,      # CPI 是否临近
            "high_impact_count": int,  # 高影响事件数
        }
    """
    if events_df.empty:
        return {
            "event_risk": 0.0,
            "fomc_imminent": False,
            "cpi_imminent": False,
            "high_impact_count": 0,
        }

    high_impact = 0
    fomc_flag = False
    cpi_flag = False

    for _, row in events_df.iterrows():
        name = str(row.get("event_name", "")).upper()
        impact = row.get("impact_level", 1)

        if impact >= 3:
            high_impact += 1

        if "FOMC" in name or "FED" in name or "INTEREST RATE" in name:
            fomc_flag = True
        if "CPI" in name or "CONSUMER PRICE" in name:
            cpi_flag = True
        if "PPI" in name or "PRODUCER PRICE" in name:
            high_impact += 1

    # 事件风险评分
    event_risk = min(high_impact * 0.2 + (0.3 if fomc_flag else 0) + (0.2 if cpi_flag else 0), 1.0)

    return {
        "event_risk": round(event_risk, 4),
        "fomc_imminent": fomc_flag,
        "cpi_imminent": cpi_flag,
        "high_impact_count": high_impact,
    }


# ============================================================
# 3. 全局宏观调整因子
# ============================================================

def compute_macro_adjustment(
    sentiment: Dict[str, float],
    event_risk: Dict[str, float],
    vix_info: Optional[Dict] = None,
) -> Dict[str, float]:
    """
    综合新闻情绪与事件风险，生成全局调整因子。

    风险级别 (risk_level) 计算公式：
      combined_risk = 事件风险×0.45 + (1-净情绪)×0.15 + 特朗普政策风险×0.15 + VIX风险×0.25
      LOW   : combined_risk < 0.30
      MEDIUM: 0.30 ≤ combined_risk < 0.55
      HIGH  : combined_risk ≥ 0.55
      VIX提升规则: 若VIX评级为high → 直接提升至high；
                   若VIX评级为medium且公式结果为low → 提升至medium

    赔率乘数 (global_odds_multiplier) 公式：
      基准 = 1.0
      + 净情绪 × 0.3   (利多方向时提高，利空时降低)
      − 事件风险 × 0.3 (高影响经济事件临近时降低)
      − 特朗普政策风险 × 0.15 (贸易政策不确定性惩罚)
      最终范围 [0.5, 1.5]

    Returns:
        {
            "global_odds_multiplier": float,  # 全局赔率乘数 (0.5 ~ 1.5)
            "tech_weight_boost": float,        # 科技股额外权重 (-0.2 ~ +0.2)
            "risk_level": str,                 # "low" / "medium" / "high"
        }
    """
    net = sentiment.get("net_sentiment", 0.0)
    trump_risk = sentiment.get("trump_policy_risk", 0.0)
    evt_risk = event_risk.get("event_risk", 0.0)

    # ---- 全局赔率乘数 ----
    # 基准 1.0；利多则提高，利空/高事件风险则降低
    odds = 1.0
    odds += net * 0.3           # 情绪贡献 ±0.3
    odds -= evt_risk * 0.3      # 事件风险惩罚
    odds -= trump_risk * 0.15   # 特朗普政策不确定性惩罚
    odds = float(np.clip(odds, 0.5, 1.5))

    # ---- 科技股权重调整 ----
    # 降息预期 + 利多情绪 → 上调科技权重
    tech_boost = 0.0
    if net > 0.2 and evt_risk < 0.3:
        tech_boost = 0.15  # 宏观环境平稳 + 利多 → 加强科技
    elif net < -0.2 or evt_risk > 0.5:
        tech_boost = -0.1  # 利空环境 → 降低科技权重

    # ---- 风险级别 ----
    # VIX 贡献值: low=0.1, medium=0.3, high=0.5, unknown=0.2
    _vix_risk_weight = {"low": 0.1, "medium": 0.3, "high": 0.5, "unknown": 0.2}
    vix_rl = (vix_info or {}).get("vix_risk_level", "unknown")
    vix_contrib = _vix_risk_weight.get(vix_rl, 0.2)

    # combined_risk 公式权重合计=1.0: 事件45%+情绪15%+特朗普15%+VIX25%
    combined_risk = (evt_risk * 0.45
                     + (1 - net) * 0.15
                     + trump_risk * 0.15
                     + vix_contrib * 0.25)
    if combined_risk >= 0.55:
        risk_level = "high"
    elif combined_risk >= 0.30:
        risk_level = "medium"
    else:
        risk_level = "low"

    # VIX 直接提升规则（防止新闻缺失时虚报低风险）
    if vix_rl == "high" and risk_level != "high":
        risk_level = "high"
    elif vix_rl == "medium" and risk_level == "low":
        risk_level = "medium"

    result = {
        "global_odds_multiplier": round(odds, 4),
        "tech_weight_boost": round(tech_boost, 4),
        "risk_level": risk_level,
    }

    # ── v5.1 宏观风险分 signal ∈ [-1, 1] ──
    # 采用市场隐含 composite_sentiment 取代单纯新闻 net_sentiment：
    #   composite = 0.30×SPY20d动量 + 0.25×SPY趋势 + 0.25×VIX-z + 0.20×新闻(否定处理后)
    # 与 Citadel / Point72 / AQR 的做法对齐：市场价格是 forward-looking，
    # 新闻仅作辅助证据。保留 net_sentiment 作为诊断回显。
    composite_net = sentiment.get("composite_sentiment", net)
    _vix_bipolar = {"low": 0.5, "medium": 0.0, "high": -0.6, "unknown": -0.1}
    vix_component = _vix_bipolar.get(vix_rl, -0.1)
    macro_beta_signal = (
        0.55 * float(composite_net)
        - 0.30 * float(evt_risk)
        + 0.15 * float(vix_component)
    )
    # clip 到 [-1, 1]
    macro_beta_signal = float(np.clip(macro_beta_signal, -1.0, 1.0))
    result["macro_beta_signal"] = round(macro_beta_signal, 4)
    result["macro_beta_regime"] = (
        "bullish"  if macro_beta_signal >  0.15 else
        "neutral"  if macro_beta_signal >  0.0  else
        "bearish"  if macro_beta_signal > -0.3  else
        "risk_off"
    )

    logger.info("宏观调整因子: %s", result)
    return result


# ============================================================
# 4. 对外统一接口
# ============================================================

def run_macro_engine(
    news_df: pd.DataFrame,
    events_df: pd.DataFrame,
) -> Dict[str, float]:
    """
    运行完整宏观引擎，返回合并后的调整因子字典。

    当新闻数据不足（< 3 条）时，自动启用 VIX/SPY 波动率回退，
    避免因新闻采集失败而输出误导性的 "低风险" 判断。
    """
    sentiment = analyze_news_sentiment(news_df)
    evt_risk = assess_event_risk(events_df)

    # ── VIX 回退：新闻太少时用市场波动率补充 ──
    vix_info = {"vix_value": 0.0, "vix_display": "N/A", "vix_risk_level": "unknown", "vix_sentiment": 0.0, "spy_volatility": 0.0}
    if sentiment.get("headline_count", 0) < 3:
        logger.info("新闻数据不足 (%d 条), 启用 VIX/SPY 波动率回退", sentiment.get("headline_count", 0))
        vix_info = _fetch_vix_risk()
        # 用 VIX 情绪覆盖（如果 VIX 获取成功）
        if vix_info["vix_risk_level"] != "unknown":
            sentiment["net_sentiment"] = vix_info["vix_sentiment"]
            sentiment["source_note"] = "VIX回退(新闻不足)"
        else:
            # 新闻和 VIX 都没拿到 → 设置为 medium 而非 low
            sentiment["net_sentiment"] = -0.1  # 轻微偏空（保守）
            sentiment["source_note"] = "数据不足(保守估计)"
    else:
        # 新闻足够时也获取 VIX/SPY（不覆盖情绪，仅用于风险级别修正）
        vix_info = _fetch_vix_risk()

    # ── v5.1 市场隐含情绪（Citadel/Point72 风格）──
    # 将 SPY 动量/趋势/VIX z-score/新闻 融合为 composite_sentiment
    # 这是 macro_beta_signal 的真实来源，新闻仅占 20% 权重
    # v5.4：传入 matched_count 而非 total count，让信心只反映实际信号密度
    market_sent = compute_market_implied_sentiment(
        news_net=sentiment.get("net_sentiment", 0.0),
        news_count=sentiment.get("matched_headline_count", sentiment.get("headline_count", 0)),
    )
    sentiment["composite_sentiment"] = market_sent["composite_sentiment"]
    sentiment["spy_mtm_20d"] = market_sent["spy_mtm_20d"]
    sentiment["spy_trend_50ma"] = market_sent["spy_trend_50ma"]
    sentiment["vix_zscore"] = market_sent["vix_zscore"]
    sentiment["news_component"] = market_sent["news_component"]
    sentiment["market_source_ok"] = market_sent["market_source_ok"]
    sentiment["market_signals_used"] = market_sent["market_signals_used"]

    adjustment = compute_macro_adjustment(sentiment, evt_risk, vix_info)

    # 合并所有指标
    combined = {}
    combined.update(sentiment)
    combined.update(evt_risk)
    combined.update(adjustment)
    combined.update(vix_info)
    return combined
