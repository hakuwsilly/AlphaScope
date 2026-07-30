"""
数据采集层：使用 yfinance 获取股价与基本面数据，使用 BeautifulSoup 抓取宏观新闻。
磁盘缓存：价格数据当天有效（避免 Yahoo Finance 速率限制）。
"""

import datetime as dt
import logging
import os
import random
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf
try:
    import akshare as ak
    _AKSHARE_AVAILABLE = True
except ImportError:
    _AKSHARE_AVAILABLE = False
from bs4 import BeautifulSoup

from config import (
    AI_UPSTREAM_POOL,
    FULL_UNIVERSE,
    LOOKBACK_DAYS,
    NEWS_LOOKBACK_HOURS,
)

logger = logging.getLogger(__name__)

# 自动检测系统代理并配置到 yfinance，解决 Yahoo Finance 在全局代理环境下不能访问的问题
def _configure_yf_proxy():
    """显式把系统代理/全局 VPN 传递给 yfinance。"""
    proxy = None
    # 优先读环境变量
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        val = os.environ.get(var)
        if val:
            proxy = val
            break
    # 其次读 Windows 注册表代理设置
    if not proxy:
        try:
            sys_proxies = urllib.request.getproxies()
            proxy = sys_proxies.get("https") or sys_proxies.get("http")
        except Exception:
            pass
    if proxy:
        # yfinance 1.x 底层使用 curl_cffi，需通过环境变量传递代理
        # （直接设 yf.config.network.proxy 会将字符串传给 curl_cffi 的 proxies 参数，
        #   curl_cffi 期望 dict，导致 'str' object has no attribute 'get'）
        os.environ.setdefault("HTTP_PROXY",  proxy)
        os.environ.setdefault("HTTPS_PROXY", proxy)
        os.environ.setdefault("ALL_PROXY",   proxy)
        try:
            yf.config.network.retries = 2
        except AttributeError:
            pass
        logger.debug("已为 yfinance 设置系统代理: %s", proxy)
    return proxy

_configured_proxy = _configure_yf_proxy()

logger = logging.getLogger(__name__)

# ============================================================
# 磁盘缓存配置
# ============================================================
_BASE_DIR = Path(__file__).parent
CACHE_DIR_PRICE = _BASE_DIR / ".cache" / "price"
CACHE_DIR_FUND  = _BASE_DIR / ".cache" / "fundamentals"
CACHE_MAX_AGE_HOURS = 6  # 缓存有效时长（小时）


def _cache_is_fresh(path: Path, max_age_hours: float = CACHE_MAX_AGE_HOURS) -> bool:
    """判断缓存文件是否仍在有效期内。"""
    if not path.exists():
        return False
    age_h = (time.time() - path.stat().st_mtime) / 3600
    return age_h < max_age_hours


def _load_price_cache(ticker: str) -> Optional[pd.DataFrame]:
    path = CACHE_DIR_PRICE / f"{ticker}.parquet"
    if not _cache_is_fresh(path):
        return None
    try:
        df = pd.read_parquet(path)
        logger.debug("[缓存] 从磁盘加载 %s 价格数据", ticker)
        return df
    except Exception:
        return None


def _save_price_cache(ticker: str, df: pd.DataFrame):
    CACHE_DIR_PRICE.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(CACHE_DIR_PRICE / f"{ticker}.parquet")
    except Exception as e:
        logger.debug("缓存写入失败 %s: %s", ticker, e)


def _fund_record_has_data(record: dict) -> bool:
    """判断基本面记录是否包含有效数据（非全空）。"""
    return any(
        k != "ticker" and v is not None and not (isinstance(v, float) and pd.isna(v))
        for k, v in record.items()
    )


def _load_fund_cache(ticker: str) -> Optional[dict]:
    path = CACHE_DIR_FUND / f"{ticker}.parquet"
    if not _cache_is_fresh(path):
        return None
    try:
        row = pd.read_parquet(path)
        rec = row.iloc[0].to_dict()
        # 若缓存内容全为空（旧版速率限制时写入的毒化记录），视为缓存未命中
        if not _fund_record_has_data(rec):
            return None
        return rec
    except Exception:
        return None


def _save_fund_cache(ticker: str, record: dict):
    """仅当 record 包含有效数据时才写入缓存，避免将空记录毒化缓存。"""
    if not _fund_record_has_data(record):
        return  # 空记录不写入，下次运行重新尝试获取
    CACHE_DIR_FUND.mkdir(parents=True, exist_ok=True)
    try:
        pd.DataFrame([record]).to_parquet(CACHE_DIR_FUND / f"{ticker}.parquet")
    except Exception as e:
        logger.debug("基本面缓存写入失败 %s: %s", ticker, e)


def clear_cache():
    """清除所有缓存（强制重新下载）。"""
    import shutil
    cache_root = _BASE_DIR / ".cache"
    if cache_root.exists():
        shutil.rmtree(cache_root)
        logger.info("缓存已清除")

# ============================================================
# 1. 股价数据采集
# ============================================================

def _normalize_price_df(df: pd.DataFrame) -> pd.DataFrame:
    """标准化列名，只保留 OHLCV 五列。"""
    # 处理 MultiIndex 列名 (Close, NVDA) → Close
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]).strip() for c in df.columns]
    else:
        df.columns = [str(c).strip().title() for c in df.columns]
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep].dropna(subset=["Close"])
    return df


def _akshare_download_full(ticker: str) -> Optional[pd.DataFrame]:
    """
    使用 akshare 下载单只美股完整历史日线数据（不限日期范围）。
    缓存完整历史，查询时再按需裁切，确保 ML 模型有足够行数训练。
    """
    if not _AKSHARE_AVAILABLE:
        return None
    try:
        df = ak.stock_us_daily(symbol=ticker, adjust="qfq")
        if df is None or df.empty:
            return None
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df = _normalize_price_df(df.copy())
        return df if not df.empty else None
    except Exception as exc:
        logger.debug("akshare 获取完整历史 %s 失败: %s", ticker, str(exc)[:100])
        return None


def _yfinance_download(
    ticker: str,
    start: dt.datetime,
    end: dt.datetime,
    max_retries: int = 2,
    base_delay: float = 3.0,
) -> Optional[pd.DataFrame]:
    """
    使用 yfinance Ticker.history() 下载（备选数据源）。
    在网络可访问 Yahoo Finance 时使用。
    """
    for attempt in range(max_retries):
        try:
            df = yf.Ticker(ticker).history(
                start=start,
                end=end,
                auto_adjust=True,
                timeout=20,
            )
            if df is None or df.empty:
                return None
            df = _normalize_price_df(df.copy())
            return df if not df.empty else None
        except Exception as exc:
            msg = str(exc)
            is_rate = "Rate" in msg or "429" in msg or "Too Many" in msg or "403" in msg
            wait = base_delay * (2 ** attempt) + random.uniform(0.5, 2.0)
            if attempt < max_retries - 1 and not is_rate:
                time.sleep(wait)
            else:
                if is_rate:
                    logger.debug("%s yfinance 速率限制，跳过 yfinance", ticker)
                return None
    return None


def _single_download(
    ticker: str,
    start: dt.datetime,
    end: dt.datetime,
) -> Optional[pd.DataFrame]:
    """
    下载单只股票数据，返回完整历史（akshare 优先）或回退到按日期范围下载（yfinance）。
    返回的 DataFrame 可能是完整历史（供缓存），也可能是日期筛选后的数据。
    """
    # 1) 优先 akshare：返回完整历史，不做日期筛选（缓存全量数据）
    if _AKSHARE_AVAILABLE:
        df = _akshare_download_full(ticker)
        if df is not None:
            return df
        time.sleep(random.uniform(0.3, 0.8))

    # 2) 回退到 yfinance（只下载所需日期范围）
    df = _yfinance_download(ticker, start, end)
    if df is not None:
        return df

    logger.warning("%s: akshare 和 yfinance 均无法获取数据", ticker)
    return None


def fetch_price_data(
    tickers: List[str],
    lookback_days: int = LOOKBACK_DAYS,
) -> Dict[str, pd.DataFrame]:
    """
    获取股票历史价格数据。
    - 先查磁盘缓存（有效期 6 小时），命中则直接使用；
    - 缺失则逐只调用 Ticker.history()，每只间隔 2.5~4 秒，
      每 10 只额外停顿 2 秒，有效规避 Yahoo Finance 速率限制；
    - 成功后立即写入缓存，下次无需重新下载。
    """
    if not tickers:
        return {}

    end   = dt.datetime.now()
    # lookback_days 现在是交易日数; 转换为日历天 (×7/5 + 10%节假日缓冲)
    calendar_days = int(lookback_days * 7 / 5 * 1.1)
    start = end - dt.timedelta(days=calendar_days)

    result:   Dict[str, pd.DataFrame] = {}
    to_fetch: List[str] = []

    # ── 先读缓存，按 start 裁切 ─────────────────────────────
    # MIN_CACHED_ROWS: 缓存数据至少需要这么多行才有意义；
    # 若 < 此值说明是旧版按日期过滤的短缓存，需重新下载全量历史。
    MIN_CACHED_ROWS = 50

    for ticker in tickers:
        cached = _load_price_cache(ticker)
        if cached is not None and len(cached) >= MIN_CACHED_ROWS:
            # 缓存包含全量历史，裁切到所需区间
            try:
                sliced = cached.loc[str(start.date()):]
            except Exception:
                sliced = cached
            if not sliced.empty:
                result[ticker] = sliced
            else:
                to_fetch.append(ticker)
        else:
            to_fetch.append(ticker)  # 缓存过短或不存在，重新下载

    cached_n = len(result)
    fetch_n  = len(to_fetch)
    logger.info("价格数据: 缓存命中 %d 只，需下载 %d 只", cached_n, fetch_n)

    if not to_fetch:
        logger.info("全部来自缓存，跳过网络请求")
        return result

    # ── 逐只下载（单请求 + 随机延迟） ───────────────────────
    est_min = fetch_n * 3.5 / 60
    logger.info("开始逐只下载 %d 只股票（预计约 %.0f 分钟）…", fetch_n, est_min)

    for idx, ticker in enumerate(to_fetch, 1):
        # _single_download 优先返回完整历史（akshare），或回退到日期筛选（yfinance）
        full_df = _single_download(ticker, start, end)
        if full_df is not None:
            _save_price_cache(ticker, full_df)  # 缓存完整历史
            try:
                sliced = full_df.loc[str(start.date()):]
            except Exception:
                sliced = full_df
            if not sliced.empty:
                result[ticker] = sliced

        # 每下载 10 只打印进度并额外停顿
        if idx % 10 == 0:
            logger.info("下载进度 %d/%d，已获取 %d 只（含缓存 %d 只）",
                        idx, fetch_n, len(result), cached_n)
            time.sleep(2.0)
        elif idx < fetch_n:
            time.sleep(random.uniform(2.5, 4.0))

    logger.info("价格数据采集完成: %d / %d 只", len(result), len(tickers))
    return result


def load_full_history(tickers: List[str]) -> Dict[str, pd.DataFrame]:
    """
    返回缓存中的完整历史数据（不做日期裁切），供 ML 训练使用。
    仅读取已有缓存，不触发网络下载。
    """
    result: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        cached = _load_price_cache(ticker)
        if cached is not None and len(cached) >= 50:
            result[ticker] = cached
    return result


# ============================================================
# 2. 基本面数据采集
# ============================================================

_FUND_COLUMNS = [
    "pe_ratio", "forward_pe", "eps_growth", "revenue_growth",
    "roe", "free_cash_flow", "market_cap", "beta",
    "profit_margin", "sector", "industry", "short_name",
    # v4.1 新增：PEG、R&D投入、营收（用于计算R&D/Revenue比）
    "peg_ratio",       # P/E to Growth — 衡量高成长估值合理性（废除静态PE）
    "rd_expense",      # 研发支出(TTM) — 衡量技术壁垒/创新投入
    "total_revenue",   # 总营收(TTM) — 用于计算R&D占比
    # v6.7 新增：真实分析师数据（替代 earnings_growth 噪音代理）
    "eps_rev_30d_pct", # 30 日 EPS 修正净比 ∈ [-1,1]，(up30 - down30)/(up30+down30)
    "upgrade_net_30d", # 30 日券商升降级净次数 (up - down)
]


def _fetch_eps_revisions_30d(ticker_obj) -> Optional[float]:
    """从 yfinance.Ticker.eps_revisions 计算 30 日 EPS 预测净修正比 ∈ [-1,1]。
    返回 None 表示数据不可用（启用 fallback）。
    """
    try:
        df = ticker_obj.eps_revisions
        if df is None or df.empty:
            return None
        # 优先取 0q 行（当季）；若不存在则取 0y
        for key in ("0q", "+1q", "0y", "+1y"):
            if key in df.index:
                row = df.loc[key]
                up = float(row.get("upLast30days", 0) or 0)
                dn = float(row.get("downLast30days", 0) or 0)
                total = up + dn
                if total <= 0:
                    continue
                return (up - dn) / total
        return None
    except Exception:
        return None


def _fetch_upgrade_net_30d(ticker_obj) -> Optional[float]:
    """从 yfinance.Ticker.upgrades_downgrades 计算 30 日券商升降级净次数。
    返回 None 表示数据不可用。
    """
    try:
        df = ticker_obj.upgrades_downgrades
        if df is None or df.empty:
            return None
        # index 为 datetime；筛选近 30 天
        cutoff = pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=30)
        idx = df.index
        if hasattr(idx, "tz") and idx.tz is not None:
            idx_naive = idx.tz_convert(None) if hasattr(idx, "tz_convert") else idx.tz_localize(None)
        else:
            idx_naive = idx
        recent = df[idx_naive >= cutoff]
        if recent.empty:
            return 0.0
        action_col = None
        for c in ("Action", "action"):
            if c in recent.columns:
                action_col = c
                break
        if action_col is None:
            return None
        actions = recent[action_col].astype(str).str.lower()
        up = int(actions.str.contains("up").sum())
        dn = int(actions.str.contains("down").sum())
        return float(up - dn)
    except Exception:
        return None


def _empty_fundamentals() -> pd.DataFrame:
    """返回结构正确的空基本面 DataFrame。"""
    df = pd.DataFrame(columns=_FUND_COLUMNS)
    df.index.name = "ticker"
    return df


def fetch_fundamentals(tickers: List[str], sleep_sec: float = 1.0) -> pd.DataFrame:
    """
    获取基本面指标，优先从磁盘缓存读取（有效期 6 小时）。
    只对缓存缺失的股票发起网络请求。
    """
    if not tickers:
        return _empty_fundamentals()

    records  = []
    to_fetch = []

    # ---- 先读缓存 ----
    for ticker in tickers:
        cached = _load_fund_cache(ticker)
        if cached is not None:
            records.append(cached)
        else:
            to_fetch.append(ticker)

    if to_fetch:
        logger.info("基本面: 缓存命中 %d 只，需网络请求 %d 只",
                    len(tickers) - len(to_fetch), len(to_fetch))

    # ---- 网络请求 ----
    _yf_rate_limited = False   # 一旦触发限速就跳过后续所有请求
    for ticker in to_fetch:
        rec = {"ticker": ticker}
        if not _yf_rate_limited:
            try:
                yf_tk = yf.Ticker(ticker)
                info = yf_tk.info
                # v6.7 真实分析师数据（容错；失败时为 None，下游 factor_analyst_revision 自动 fallback）
                eps_rev_30d = _fetch_eps_revisions_30d(yf_tk)
                upgrade_net = _fetch_upgrade_net_30d(yf_tk)
                rec = {
                    "ticker": ticker,
                    "pe_ratio": info.get("trailingPE") or info.get("forwardPE"),
                    "forward_pe": info.get("forwardPE"),
                    "eps_growth": info.get("earningsGrowth"),
                    "revenue_growth": info.get("revenueGrowth"),
                    "roe": info.get("returnOnEquity"),
                    "free_cash_flow": info.get("freeCashflow"),
                    "market_cap": info.get("marketCap"),
                    "beta": info.get("beta"),
                    "profit_margin": info.get("profitMargins"),
                    "sector": info.get("sector", "Unknown"),
                    "industry": info.get("industry", "Unknown"),
                    "short_name": info.get("shortName", ticker),
                    # v4.1 新增字段
                    "peg_ratio": info.get("pegRatio"),                  # yfinance 直接提供 PEG
                    "rd_expense": info.get("researchDevelopment"),       # R&D支出TTM
                    "total_revenue": info.get("totalRevenue"),           # 总营收TTM
                    # v6.7 真实分析师数据
                    "eps_rev_30d_pct": eps_rev_30d,
                    "upgrade_net_30d": upgrade_net,
                }
            except Exception as e:
                msg = str(e)
                if "Rate" in msg or "429" in msg or "Too Many" in msg or "403" in msg:
                    _yf_rate_limited = True
                    logger.warning("基本面: Yahoo Finance 速率限制，跳过剩余 %d 只",
                                   len(to_fetch) - to_fetch.index(ticker) - 1)
                else:
                    logger.warning("获取 %s 基本面失败: %s", ticker, e)

        records.append(rec)
        _save_fund_cache(ticker, rec)
        if not _yf_rate_limited:
            time.sleep(sleep_sec + random.uniform(0.2, 0.8))

    if not records:
        return _empty_fundamentals()

    df = pd.DataFrame(records)
    if "ticker" not in df.columns:
        return _empty_fundamentals()

    # 确保所有预期列都存在
    for col in _FUND_COLUMNS:
        if col not in df.columns:
            df[col] = None

    df = df.set_index("ticker")
    return df


# ============================================================
# 3. AI 产业链归属识别
# ============================================================

def get_ai_subsector(ticker: str) -> Optional[str]:
    """返回股票所属的 AI 上游子行业，不属于则返回 None。"""
    for subsector, members in AI_UPSTREAM_POOL.items():
        if ticker in members:
            return subsector
    return None


def build_ai_membership(tickers: List[str]) -> pd.DataFrame:
    """构建 AI 产业链成员表。"""
    rows = []
    for t in tickers:
        sub = get_ai_subsector(t)
        rows.append({
            "ticker": t,
            "is_ai_upstream": sub is not None,
            "ai_subsector": sub or "none",
        })
    return pd.DataFrame(rows).set_index("ticker")


# ============================================================
# 4. 宏观新闻采集（RSS + BeautifulSoup 爬取公开来源）
# ============================================================

_COMMON_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def _scrape_google_news_rss() -> List[Dict]:
    """通过 Google News RSS 抓取市场类新闻标题 (最可靠来源)。
    v5.4：扩展查询关键词，覆盖宏观情绪关键词常出现的话题域，
    显著提升 keyword-match rate（从 ~10% 提升到 ~30%+）。"""
    headlines = []
    # v5.4: 多查询直接对齐宏观关键词主题：rate cut / tariff / recession / war / AI / earnings / oil / geopolitics
    queries = [
        "stock+market",
        "federal+reserve+rate",
        "AI+technology+market",
        "tariff+trade",
        "inflation+CPI",
        "recession+outlook",
        "earnings+beat",
        "geopolitical+risk+oil",
        "fed+policy+dovish+hawkish",
        "ceasefire+peace+talks",
    ]
    for q in queries:
        try:
            url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
            resp = requests.get(url, headers=_COMMON_HEADERS, timeout=12)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "xml")
            for item in soup.find_all("item", limit=12):
                title = item.find("title")
                pub = item.find("pubDate")
                if title:
                    text = title.get_text(strip=True)
                    if text and len(text) > 15:
                        # v5.4: 优先采用 RSS 自带的 pubDate 时间戳，体现真实新闻时效
                        ts_str = dt.datetime.now(dt.timezone.utc).isoformat()
                        if pub and pub.get_text(strip=True):
                            try:
                                _parsed = pd.to_datetime(pub.get_text(strip=True), utc=True, errors="coerce")
                                if _parsed is not None and not pd.isna(_parsed):
                                    ts_str = _parsed.isoformat()
                            except Exception:
                                pass
                        headlines.append({
                            "source": "google_news",
                            "headline": text,
                            "timestamp": ts_str,
                        })
        except Exception as e:
            logger.debug("Google News RSS (%s) 失败: %s", q, str(e)[:80])
    return headlines


def _scrape_marketwatch_rss() -> List[Dict]:
    """通过 MarketWatch RSS 抓取市场新闻。"""
    headlines = []
    feeds = [
        "https://feeds.marketwatch.com/marketwatch/topstories/",
        "https://feeds.marketwatch.com/marketwatch/marketpulse/",
    ]
    for feed_url in feeds:
        try:
            resp = requests.get(feed_url, headers=_COMMON_HEADERS, timeout=12)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "xml")
            for item in soup.find_all("item", limit=15):
                title = item.find("title")
                if title:
                    text = title.get_text(strip=True)
                    if text and len(text) > 15:
                        headlines.append({
                            "source": "marketwatch",
                            "headline": text,
                            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                        })
        except Exception as e:
            logger.debug("MarketWatch RSS 失败: %s", str(e)[:80])
    return headlines


def _scrape_cnbc_headlines() -> List[Dict]:
    """从 CNBC 抓取近期头条。"""
    headlines = []
    try:
        url = "https://www.cnbc.com/world/?region=world"
        resp = requests.get(url, headers=_COMMON_HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup.find_all(["a", "span"], class_=True, limit=50):
            text = tag.get_text(strip=True)
            if text and len(text) > 20:
                headlines.append({
                    "source": "cnbc",
                    "headline": text,
                    "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                })
    except Exception as e:
        logger.warning("CNBC 抓取失败: %s", e)
    return headlines


def _scrape_finviz_news() -> List[Dict]:
    """从 Finviz 抓取近期新闻标题。"""
    headlines = []
    try:
        url = "https://finviz.com/news.ashx"
        resp = requests.get(url, headers=_COMMON_HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for row in soup.find_all("tr", class_="nn", limit=40):
            a_tag = row.find("a")
            if a_tag:
                text = a_tag.get_text(strip=True)
                if text and len(text) > 10:
                    headlines.append({
                        "source": "finviz",
                        "headline": text,
                        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                    })
    except Exception as e:
        logger.warning("Finviz 抓取失败: %s", e)
    return headlines


def fetch_macro_news() -> pd.DataFrame:
    """
    聚合多个来源的宏观新闻，返回 DataFrame。
    列: source, headline, timestamp
    优先级: Google News RSS > MarketWatch RSS > CNBC > Finviz

    v5.6 时效性过滤：仅保留最近 3 天（72h）内的头条。
      - 模型聚焦"近端宏观叙事"对次日方向性的影响（事件衰减遵循
        Tetlock 2007 的新闻情绪半衰期 ≈ 1-2 个交易日）。
      - 超过 72h 的旧闻已被市场吸收，纳入会引入"陈旧噪音"。
    """
    all_headlines = []
    all_headlines.extend(_scrape_google_news_rss())
    all_headlines.extend(_scrape_marketwatch_rss())
    all_headlines.extend(_scrape_cnbc_headlines())
    all_headlines.extend(_scrape_finviz_news())

    if not all_headlines:
        logger.warning("未能抓取到任何新闻标题，将使用中性宏观评分")
        return pd.DataFrame(columns=["source", "headline", "timestamp"])

    df = pd.DataFrame(all_headlines)
    # 去重
    df = df.drop_duplicates(subset=["headline"]).reset_index(drop=True)

    # v5.6 时效性过滤：仅保留 72h 内的新闻（无法解析时间戳的保守保留）
    NEWS_FRESHNESS_HOURS = 72
    try:
        ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        cutoff = pd.Timestamp.utcnow() - pd.Timedelta(hours=NEWS_FRESHNESS_HOURS)
        keep_mask = ts.isna() | (ts >= cutoff)
        n_dropped = int((~keep_mask).sum())
        if n_dropped > 0:
            logger.info("时效性过滤：丢弃 %d 条 > %dh 的旧闻", n_dropped, NEWS_FRESHNESS_HOURS)
        df = df.loc[keep_mask].reset_index(drop=True)
    except Exception as e:
        logger.debug("时效性过滤失败（保留全部）：%s", e)

    logger.info("共抓取 %d 条去重&近端新闻标题 (来源: %s)", len(df),
                dict(df["source"].value_counts()))
    return df


# ============================================================
# 5. 经济日历事件采集
# ============================================================

def fetch_upcoming_events() -> pd.DataFrame:
    """
    获取未来 72 小时内的关键经济事件。
    使用 Investing.com 公开日历或 fallback 到预定义列表。
    """
    # 预定义 2026 年重要经济事件时间表（示例）
    # 实际部署时应从 API 或网页动态获取
    now = dt.datetime.now(dt.timezone.utc)
    lookahead = now + dt.timedelta(hours=72)

    known_events = [
        # 格式: (日期, 事件类型, 描述, 影响级别)
        # 这里使用动态扫描作为 fallback
    ]

    try:
        url = "https://www.investing.com/economic-calendar/"
        headers_req = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(url, headers=headers_req, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        events = []
        for row in soup.find_all("tr", class_="js-event-item", limit=30):
            event_name_tag = row.find("td", class_="event")
            if event_name_tag:
                name = event_name_tag.get_text(strip=True)
                # 检查是否高影响事件
                bulls = row.find_all("i", class_="grayFullBullishIcon")
                impact = len(bulls) if bulls else 1
                events.append({
                    "event_name": name,
                    "impact_level": impact,
                    "within_72h": True,
                })
        if events:
            return pd.DataFrame(events)
    except Exception as e:
        logger.warning("经济日历抓取失败: %s", e)

    return pd.DataFrame(columns=["event_name", "impact_level", "within_72h"])
