"""
v6.8 预测准确度回测：30 个股 × 5 个随机时点 × 5 日前向真实涨跌幅。

流程（每个 (ticker, anchor_date) 单元）：
  1. 从 .cache/price/{t}.parquet 直接读取（绕过 6h 缓存新鲜度门控）
  2. 截取 anchor_date 之前的所有数据 (slice = price.loc[:anchor_date])
     —— 严格 point-in-time，杜绝前视偏差
  3. compute_composite_score_v6 → 综合分 (0-100)
  4. compute_risk_reward_ratio (predictions=空, horizon=7d) → target_price_pct (纯技术目标涨幅 %)
  5. 实际 5 日前向收益 = (close[anchor_date+5td] / close[anchor_date] - 1) * 100

输出：
  outputs/_bt_predicted_vs_actual.csv  (明细)
  outputs/_bt_predicted_vs_actual.log  (汇总统计)

汇总指标：
  - MAE / RMSE / 中位绝对误差
  - 方向命中率 (sign hit rate)
  - 预测 vs 实际 Pearson 相关
  - 每个时点 TOP-5 预测涨幅 vs 实际表现
  - 综合分高分 (≥75) 组 vs 低分 (≤45) 组的实际收益差 (long-short spread)
"""
from __future__ import annotations

import logging
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# 项目根目录加入 sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import FULL_UNIVERSE
from scoring import compute_composite_score_v6
from risk_reward import compute_risk_reward_ratio

CACHE_PRICE = ROOT / ".cache" / "price"
CACHE_FUND = ROOT / ".cache" / "fundamentals"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

LOG_PATH = OUTPUTS / "_bt_predicted_vs_actual.log"
CSV_PATH = OUTPUTS / "_bt_predicted_vs_actual.csv"

# ── 日志配置 ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("bt")

# ── 配置 ──
N_TICKERS = 108  # v6.9: 用全宇宙避免小样本噪声（30 太小）
N_DATES = 5
FWD_DAYS = 5  # 5 个交易日前向
SEED = 20260430
random.seed(SEED)
np.random.seed(SEED)

# 候选时点窗口：过去 6 个月（保证有足够前向数据）
ANCHOR_WINDOW_START = pd.Timestamp("2025-10-30")
ANCHOR_WINDOW_END = pd.Timestamp("2026-04-15")  # 离今天至少留 5 个交易日


def load_price_direct(ticker: str) -> Optional[pd.DataFrame]:
    """绕过 6h 缓存门控，直接读取 parquet。"""
    p = CACHE_PRICE / f"{ticker}.parquet"
    if not p.exists():
        return None
    try:
        df = pd.read_parquet(p)
        if df.empty or "Close" not in df.columns:
            return None
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        return df
    except Exception as e:
        log.debug("读取 %s 失败: %s", ticker, e)
        return None


def load_fundamentals() -> pd.DataFrame:
    """加载所有 ticker 的基本面（从 parquet 缓存）。"""
    rows = []
    for fp in CACHE_FUND.glob("*.parquet"):
        try:
            df = pd.read_parquet(fp)
            if df.empty:
                continue
            rec = df.iloc[0].to_dict()
            rows.append(rec)
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    fund = pd.DataFrame(rows)
    if "ticker" in fund.columns:
        fund = fund.set_index("ticker")
    return fund


def load_spy() -> Optional[pd.DataFrame]:
    return load_price_direct("SPY")


def select_universe() -> List[str]:
    """筛选有充足历史数据的股票，随机抽 30 只。"""
    candidates: List[str] = []
    for t in FULL_UNIVERSE:
        df = load_price_direct(t)
        if df is None:
            continue
        # 需要：起始日 ≤ 窗口起点 - 400d (有 1+ 年历史) 且 终止日 ≥ 窗口终点 + 10d (5个交易日 buffer)
        if df.index.min() > (ANCHOR_WINDOW_START - pd.Timedelta(days=400)):
            continue
        if df.index.max() < (ANCHOR_WINDOW_END + pd.Timedelta(days=10)):
            continue
        candidates.append(t)
    log.info("可用股票：%d / %d", len(candidates), len(FULL_UNIVERSE))
    if len(candidates) < N_TICKERS:
        return candidates
    return random.sample(candidates, N_TICKERS)


def select_dates(spy_df: pd.DataFrame) -> List[pd.Timestamp]:
    """从 SPY 交易日历中随机抽 5 个，确保每个之后有 ≥ FWD_DAYS 个交易日。"""
    cal = spy_df.index
    cal = cal[(cal >= ANCHOR_WINDOW_START) & (cal <= ANCHOR_WINDOW_END)]
    cal = list(cal)
    # 确保前向有 FWD_DAYS 天
    full_cal = list(spy_df.index)
    valid = []
    for d in cal:
        idx = full_cal.index(d)
        if idx + FWD_DAYS < len(full_cal):
            valid.append(d)
    if len(valid) < N_DATES:
        return valid
    return sorted(random.sample(valid, N_DATES))


def actual_5d_return(price_df: pd.DataFrame, anchor: pd.Timestamp) -> Optional[float]:
    """anchor 当天收盘价 → anchor + FWD_DAYS 个交易日后收盘价。"""
    cal = price_df.index
    if anchor not in cal:
        # 找最近的交易日
        prior = cal[cal <= anchor]
        if prior.empty:
            return None
        anchor = prior[-1]
    idx = list(cal).index(anchor)
    if idx + FWD_DAYS >= len(cal):
        return None
    p0 = float(price_df["Close"].iloc[idx])
    p1 = float(price_df["Close"].iloc[idx + FWD_DAYS])
    if p0 <= 0:
        return None
    return (p1 / p0 - 1.0) * 100.0


def slice_history_at(price_data: Dict[str, pd.DataFrame], anchor: pd.Timestamp) -> Dict[str, pd.DataFrame]:
    """把所有股票数据截到 anchor 当天（含）。"""
    out = {}
    for t, df in price_data.items():
        sl = df.loc[:anchor]
        if len(sl) >= 60:  # 最低数据要求
            out[t] = sl
    return out


def run_one_date(
    anchor: pd.Timestamp,
    full_price: Dict[str, pd.DataFrame],
    fundamentals: pd.DataFrame,
    spy_full: pd.DataFrame,
    tickers: List[str],
) -> pd.DataFrame:
    """对单一时点跑全套评分 + 实际 5d 涨跌幅。"""
    log.info("─" * 60)
    log.info("时点 %s — 计算综合分 & 技术目标 …", anchor.date())

    sliced = slice_history_at(full_price, anchor)
    sliced_spy = spy_full.loc[:anchor]
    valid_tickers = [t for t in tickers if t in sliced]
    log.info("  有效 ticker = %d / %d", len(valid_tickers), len(tickers))

    # 综合分
    scores = compute_composite_score_v6(
        sliced, fundamentals, spy_df=sliced_spy, tickers=valid_tickers
    )

    # 技术目标涨幅（pred_pct 用空 predictions → 纯技术）
    empty_pred = pd.DataFrame(index=valid_tickers)
    rows = []
    for t in valid_tickers:
        try:
            rr = compute_risk_reward_ratio(sliced, empty_pred, t, horizon="7d")
            target_pct = rr.get("target_price_pct", np.nan)
        except Exception as e:
            log.debug("RR fail %s: %s", t, e)
            target_pct = np.nan

        actual_pct = actual_5d_return(full_price[t], anchor)
        composite = float(scores.loc[t, "composite_score"]) if t in scores.index else np.nan

        rows.append({
            "anchor_date": anchor.date(),
            "ticker": t,
            "composite_score": composite,
            "predicted_target_pct": target_pct,  # 7d 技术目标涨幅 %
            "actual_5d_pct": actual_pct,
            "error": (target_pct - actual_pct) if pd.notna(target_pct) and pd.notna(actual_pct) else np.nan,
            "abs_error": abs(target_pct - actual_pct) if pd.notna(target_pct) and pd.notna(actual_pct) else np.nan,
            "sign_hit": int(np.sign(target_pct) == np.sign(actual_pct))
                if pd.notna(target_pct) and pd.notna(actual_pct) and target_pct != 0 and actual_pct != 0 else np.nan,
        })

    df = pd.DataFrame(rows).dropna(subset=["actual_5d_pct"])
    log.info("  完成 %s — %d 条有效记录", anchor.date(), len(df))
    return df


def summarize(all_results: pd.DataFrame) -> None:
    """打印汇总统计。"""
    log.info("=" * 70)
    log.info("总体结果（%d 条预测）", len(all_results))
    log.info("=" * 70)

    df = all_results.dropna(subset=["predicted_target_pct", "actual_5d_pct"])

    log.info("预测目标涨幅分布：mean=%+.2f%% median=%+.2f%% std=%.2f%%",
             df["predicted_target_pct"].mean(), df["predicted_target_pct"].median(),
             df["predicted_target_pct"].std())
    log.info("实际 5d 收益分布：  mean=%+.2f%% median=%+.2f%% std=%.2f%%",
             df["actual_5d_pct"].mean(), df["actual_5d_pct"].median(),
             df["actual_5d_pct"].std())

    log.info("")
    log.info("误差指标：")
    log.info("  MAE  (平均绝对误差) = %.2f%%", df["abs_error"].mean())
    log.info("  Med-AE (中位绝对误差) = %.2f%%", df["abs_error"].median())
    log.info("  RMSE = %.2f%%", np.sqrt((df["error"] ** 2).mean()))
    log.info("  平均偏差 (bias)     = %+.2f%%（正=过度乐观，负=过度悲观）", df["error"].mean())

    log.info("")
    log.info("方向命中率 (sign hit rate)：")
    valid_sign = df["sign_hit"].dropna()
    if len(valid_sign):
        hit = valid_sign.mean()
        log.info("  %.1f%% (%d / %d)", hit * 100, int(valid_sign.sum()), len(valid_sign))
        log.info("  基准（随机猜）：50%%   ->  %s", "[OK] 优于随机" if hit > 0.5 else "[X] 不如随机")

    log.info("")
    log.info("Pearson 相关 (预测 vs 实际)：")
    if len(df) > 5:
        corr = df[["predicted_target_pct", "actual_5d_pct"]].corr().iloc[0, 1]
        log.info("  ρ = %+.3f   ->  %s",
                 corr,
                 "[OK] 显著正相关" if corr > 0.15 else
                 "[~] 弱相关" if corr > 0 else "[X] 负相关，预测系统失效")

    log.info("")
    log.info("综合分分组实际收益（long-short spread）：")
    high = df[df["composite_score"] >= 75]["actual_5d_pct"]
    low = df[df["composite_score"] <= 45]["actual_5d_pct"]
    log.info("  高分组 (≥75)：n=%d, 实际 5d 平均 = %+.2f%%", len(high), high.mean() if len(high) else float("nan"))
    log.info("  低分组 (≤45)：n=%d, 实际 5d 平均 = %+.2f%%", len(low), low.mean() if len(low) else float("nan"))
    if len(high) and len(low):
        spread = high.mean() - low.mean()
        log.info("  Spread = %+.2f%%   ->  %s",
                 spread,
                 "[OK] 综合分有筛选力" if spread > 0.5 else
                 "[~] 弱筛选力" if spread > 0 else "[X] 综合分反向")

    # 每个时点 TOP-5 预测 vs 实际
    log.info("")
    log.info("=" * 70)
    log.info("逐时点 TOP-5 预测涨幅 → 实际表现")
    log.info("=" * 70)
    for d, sub in all_results.groupby("anchor_date"):
        sub = sub.dropna(subset=["predicted_target_pct"]).sort_values("predicted_target_pct", ascending=False).head(5)
        log.info("")
        log.info("[D] %s — TOP-5 预测", d)
        log.info("   %-6s | %-10s | %-10s | %-10s | %-8s",
                 "Ticker", "综合分", "预测 7d", "实际 5d", "命中?")
        for _, r in sub.iterrows():
            hit = "[HIT]" if pd.notna(r["sign_hit"]) and r["sign_hit"] == 1 else "[MISS]"
            log.info("   %-6s | %8.1f   | %+8.2f%%  | %+8.2f%%  | %s",
                     r["ticker"], r["composite_score"],
                     r["predicted_target_pct"], r["actual_5d_pct"], hit)
        # 这 5 只的实际平均
        actual_top5_mean = sub["actual_5d_pct"].mean()
        log.info("   >> TOP-5 平均实际 5d 收益 = %+.2f%%", actual_top5_mean)

    # ── v6.9 新增：按 composite_score 排序的 TOP-5（这才是实际筛选用法）──
    log.info("")
    log.info("=" * 70)
    log.info("逐时点 TOP-5 按【综合分】排序 → 实际表现 (v6.9 实际筛选模式)")
    log.info("=" * 70)
    cs_top5_perf = []
    cs_bot5_perf = []
    spy_perf = []
    for d, sub in all_results.groupby("anchor_date"):
        sub = sub.dropna(subset=["composite_score", "actual_5d_pct"])
        if len(sub) < 10:
            continue
        sub_sorted = sub.sort_values("composite_score", ascending=False)
        top5 = sub_sorted.head(5)
        bot5 = sub_sorted.tail(5)
        log.info("")
        log.info("[D] %s — TOP-5 (综合分排序)", d)
        log.info("   %-6s | %-10s | %-10s | %-8s",
                 "Ticker", "综合分", "实际 5d", "正收益?")
        for _, r in top5.iterrows():
            tag = "[+]" if r["actual_5d_pct"] > 0 else "[-]"
            log.info("   %-6s | %8.1f   | %+8.2f%%  | %s",
                     r["ticker"], r["composite_score"], r["actual_5d_pct"], tag)
        top5_mean = top5["actual_5d_pct"].mean()
        bot5_mean = bot5["actual_5d_pct"].mean()
        univ_mean = sub["actual_5d_pct"].mean()
        log.info("   >> TOP-5 平均 = %+.2f%% | BOT-5 平均 = %+.2f%% | 全样本平均 = %+.2f%% | LS spread = %+.2f%%",
                 top5_mean, bot5_mean, univ_mean, top5_mean - bot5_mean)
        cs_top5_perf.append(top5_mean)
        cs_bot5_perf.append(bot5_mean)
        spy_perf.append(univ_mean)

    if cs_top5_perf:
        log.info("")
        log.info("【综合分 TOP-5 汇总】")
        log.info("  TOP-5 平均 5d 收益 = %+.2f%%（超越全样本 %+.2f%%）",
                 np.mean(cs_top5_perf), np.mean(cs_top5_perf) - np.mean(spy_perf))
        log.info("  BOT-5 平均 5d 收益 = %+.2f%%", np.mean(cs_bot5_perf))
        log.info("  Long-Short spread = %+.2f%%", np.mean(cs_top5_perf) - np.mean(cs_bot5_perf))
        # 命中率：TOP-5 正收益占比
        all_top5_returns = []
        for d, sub in all_results.groupby("anchor_date"):
            sub = sub.dropna(subset=["composite_score", "actual_5d_pct"])
            if len(sub) >= 10:
                top5 = sub.sort_values("composite_score", ascending=False).head(5)
                all_top5_returns.extend(top5["actual_5d_pct"].tolist())
        if all_top5_returns:
            arr = np.array(all_top5_returns)
            log.info("  TOP-5 个股正收益命中率 = %.1f%% (%d / %d)",
                     (arr > 0).mean() * 100, (arr > 0).sum(), len(arr))

    log.info("")
    log.info("=" * 70)
    log.info("结论")
    log.info("=" * 70)
    mae = df["abs_error"].mean()
    bias = df["error"].mean()
    hit_rate = valid_sign.mean() if len(valid_sign) else float("nan")
    corr = df[["predicted_target_pct", "actual_5d_pct"]].corr().iloc[0, 1] if len(df) > 5 else float("nan")

    log.info("• 预测目标涨幅是 **7 日波段技术目标**（最大可达涨幅），与实际 **5 日收益**比较：")
    log.info("  - 尺度匹配：技术目标平均 %+.1f%% vs 实际 5d 平均 %+.1f%%（前者通常更乐观）",
             df["predicted_target_pct"].mean(), df["actual_5d_pct"].mean())
    log.info("• MAE = %.1f%% — 单只股票的预测-实际差距", mae)
    log.info("• 方向命中率 = %.1f%%", hit_rate * 100 if pd.notna(hit_rate) else float("nan"))
    log.info("• 横截面 Pearson ρ = %+.2f — %s",
             corr, "正相关说明高预测涨幅的股票事后确实涨得多" if corr > 0 else "负相关说明排序失败")
    log.info("• 综合分 long-short 月度 spread = %+.2f%%（高分组 - 低分组实际 5d 收益）",
             (high.mean() - low.mean()) if len(high) and len(low) else float("nan"))
    log.info("")
    log.info("详细数据已存入：%s", CSV_PATH)
    log.info("日志已存入：    %s", LOG_PATH)


def main():
    log.info("v6.8 预测准确度回测启动 (seed=%d)", SEED)
    log.info("目标：30 ticker × 5 日期 × predict 7d 技术目标 vs 实际 5d 涨跌幅")
    log.info("窗口：%s ~ %s", ANCHOR_WINDOW_START.date(), ANCHOR_WINDOW_END.date())

    # 1. 加载基本面 & SPY
    log.info("加载基本面缓存 …")
    fundamentals = load_fundamentals()
    log.info("  fundamentals: %d ticker × %d 列", len(fundamentals), len(fundamentals.columns))

    log.info("加载 SPY …")
    spy = load_spy()
    if spy is None:
        log.error("SPY 数据缺失！退出。")
        return
    log.info("  SPY 数据：%s ~ %s (%d 行)", spy.index.min().date(), spy.index.max().date(), len(spy))

    # 2. 选股 + 选时
    log.info("筛选股票 …")
    tickers = select_universe()
    log.info("  抽样 %d 只：%s", len(tickers), ", ".join(tickers))

    log.info("筛选时点 …")
    anchors = select_dates(spy)
    log.info("  抽样 %d 个时点：%s", len(anchors), ", ".join(str(d.date()) for d in anchors))

    # 3. 加载所有抽样股票 + SPY 的完整价格
    log.info("加载股票完整价格 …")
    full_price: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = load_price_direct(t)
        if df is not None:
            full_price[t] = df

    # 4. 跑每个时点
    all_results: List[pd.DataFrame] = []
    for d in anchors:
        res = run_one_date(d, full_price, fundamentals, spy, tickers)
        all_results.append(res)

    if not all_results:
        log.error("无任何回测结果。")
        return

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(CSV_PATH, index=False)
    log.info("已保存 %d 条记录 → %s", len(combined), CSV_PATH)

    # 5. 汇总
    summarize(combined)


if __name__ == "__main__":
    main()
