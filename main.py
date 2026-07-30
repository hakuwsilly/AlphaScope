"""
主程序入口 (Main Orchestrator)
整合所有模块，运行完整的个股潜力预测流程。

使用方法:
    python main.py              # 运行筛选（使用默认候选池）
    python main.py --export     # 导出结果到 CSV
    python main.py --top 10     # 只显示前 10 名
"""

import argparse
import datetime as dt
import logging
import sys
import warnings

import pandas as pd

from config import FULL_UNIVERSE, WEIGHTS, SCHEME_B_WEIGHTS, MIN_RISK_REWARD_RATIO, SPX_BENCHMARK
from data_sourcing import (
    build_ai_membership,
    clear_cache,
    fetch_fundamentals,
    fetch_macro_news,
    fetch_price_data,
    fetch_upcoming_events,
)
from macro_engine import run_macro_engine
from ml_model import StockPredictor
from risk_reward import filter_by_risk_reward
from scoring import (
    compute_composite_score,
    compute_composite_score_v6,
    score_ai_resonance,
    score_fundamentals,
    score_macro_odds,
    score_technical_momentum,
)

warnings.filterwarnings("ignore")

# ============================================================
# 日志配置
# ============================================================

def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ============================================================
# 结果展示
# ============================================================

def display_results(result_df: pd.DataFrame, macro_info: dict):
    """美观地打印筛选结果。"""
    import io, sys as _sys
    # 强制 UTF-8 输出，避免 Windows GBK 编码问题
    if hasattr(_sys.stdout, "reconfigure"):
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n" + "=" * 100)
    print("  美股个股潜力预测报告  ".center(100, "="))
    print(f"  生成时间: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ".center(100))
    print("=" * 100)

    # 宏观概览
    print("\n┌─── 宏观环境概览 ───────────────────────────────────────────┐")
    risk = macro_info.get("risk_level", "N/A")
    risk_emoji = {"low": "✅ 低风险", "medium": "⚠️  中等风险", "high": "🔴 高风险"}.get(risk, risk)
    print(f"│  市场风险级别:   {risk_emoji}")
    print(f"│  净情绪指数:     {macro_info.get('net_sentiment', 0):.2f}  (-1=极度利空, +1=极度利多)")
    print(f"│  全局赔率乘数:   {macro_info.get('global_odds_multiplier', 1.0):.2f}")
    print(f"│  科技股权重调整: {macro_info.get('tech_weight_boost', 0):+.2f}")
    print(f"│  FOMC临近:       {'是' if macro_info.get('fomc_imminent') else '否'}")
    print(f"│  CPI临近:        {'是' if macro_info.get('cpi_imminent') else '否'}")
    print(f"│  新闻样本量:     {macro_info.get('headline_count', 0)} 条")
    print("└────────────────────────────────────────────────────────────┘")

    # 评分权重说明 — v6.7-final 方案B（3-10天波段多因子）
    print("\n┌─── 评分权重 v6.7-final 方案B（3-10天波段多因子）──────────┐")
    w = SCHEME_B_WEIGHTS
    print(f"│  Quality {w['quality']*100:.0f}% | Value {w['value']*100:.0f}% | EarnRev {w['earnings_rev']*100:.0f}% | STMOM {w['stmom']*100:.0f}%")
    print(f"│  12-1M {w['mom_12_1']*100:.0f}% | Trend {w['trend']*100:.0f}% | RS_63 {w['rs_spy']*100:.0f}% | Low-IVOL {w['low_ivol']*100:.0f}% | Liquidity {w['liquidity']*100:.0f}%")
    print(f"│  宏观: 仅作为硬门控（signal ≤ 0 → 清空推荐池），不参与评分")
    print("└────────────────────────────────────────────────────────────┘")

    if result_df.empty:
        print("\n  ⚠️  本次筛选未找到满足 风险回报比 ≥ %.1f:1 的推荐标的。" % MIN_RISK_REWARD_RATIO)
        print("   可能原因: 宏观环境不佳 / 个股赔率不足 / 技术面弱势")
        print("   建议: 降低 MIN_RISK_REWARD_RATIO 或扩大候选池。\n")
        return

    # 推荐列表
    print(f"  共筛选出 {len(result_df)} 只推荐标的 (满足 R:R ≥ {MIN_RISK_REWARD_RATIO:.1f}:1)")
    print("─" * 100)

    # 显示核心列
    display_cols = [
        "代码", "行业", "综合评分", "推荐持仓时长",
        "ML预测涨幅(%)", "ML置信度", "技术目标涨幅(%)", "ATR止损(%)", "风险回报比",
    ]
    available_cols = [c for c in display_cols if c in result_df.columns]
    print(result_df[available_cols].to_string(index=False))

    # 逐只展示利好原因
    print("\n" + "─" * 100)
    print("  核心利好逻辑:")
    print("─" * 100)
    for _, row in result_df.iterrows():
        ticker = row["代码"]
        reasons = row.get("核心利好原因", "")
        hold = row.get("推荐持仓时长", "")
        rr = row.get("风险回报比", 0)
        target = row.get("技术目标涨幅(%)", 0)
        stop = row.get("ATR止损(%)", 0)
        print(f"\n  [{ticker}] 持仓={hold} | 目标涨幅={target}% | 止损={stop}% | R:R={rr}:1")
        # 逐条拆分原因
        for r in reasons.split(" | "):
            print(f"    → {r}")

    print("\n" + "=" * 100)
    print("  [免责声明] 以上结果仅供参考，不构成投资建议。投资有风险，入市需谨慎。")
    print("=" * 100 + "\n")


# ============================================================
# 主流程
# ============================================================

def run_screening(top_n: int = 20, export: bool = False, verbose: bool = False):
    """执行完整的筛选流程。"""
    setup_logging(verbose)
    logger = logging.getLogger("main")

    tickers = FULL_UNIVERSE
    logger.info("候选池: %d 只股票", len(tickers))

    # ────────────────────────────────────────────
    # Step 1: 数据采集
    # ────────────────────────────────────────────
    print("\n[1/6] 正在采集股价数据（首次运行约3-5分钟，缓存后秒级完成）...")
    print("      提示: 数据缓存在 .cache/ 目录，6小时内重复运行无需重新下载")
    # v6.0: 同时拉取 SPY 基准（用于 IVOL/RS 因子计算）
    price_tickers = list(tickers) + [SPX_BENCHMARK]
    price_data = fetch_price_data(price_tickers)
    spy_df = price_data.pop(SPX_BENCHMARK, None)
    active_tickers = list(price_data.keys())
    logger.info("有效股票数: %d（SPY 基准数据: %s）",
                len(active_tickers), "已获取" if spy_df is not None else "缺失")

    if not active_tickers:
        print("\n⚠️  未能获取任何股票价格数据。")
        print("   可能原因: 网络连接问题 / Yahoo Finance 仍在限速")
        print("   建议: 等待 30 秒后重试，或检查网络连接。\n")
        return pd.DataFrame()

    print("[2/6] 正在采集基本面数据...")
    try:
        fundamentals_df = fetch_fundamentals(active_tickers)
    except Exception as e:
        logger.warning("基本面数据采集异常: %s，使用空数据继续", e)
        from data_sourcing import _empty_fundamentals
        fundamentals_df = _empty_fundamentals()

    print("[2/6] 正在识别 AI 产业链成员...")
    ai_membership_df = build_ai_membership(active_tickers)

    # ────────────────────────────────────────────
    # Step 2: 宏观引擎
    # ────────────────────────────────────────────
    print("[3/6] 正在分析宏观环境...")
    news_df = fetch_macro_news()
    events_df = fetch_upcoming_events()
    macro_info = run_macro_engine(news_df, events_df)

    # ────────────────────────────────────────────
    # Step 3: 多维度评分 — v6.0 方案B（平衡型多因子）
    # ────────────────────────────────────────────
    print("[4/6] 正在计算 9 因子综合评分 (Scheme B v6.7)...")
    # 主评分路径：9 因子 Scheme B v6.7
    composite = compute_composite_score_v6(
        price_data=price_data,
        fundamentals_df=fundamentals_df,
        spy_df=spy_df,
        tickers=active_tickers,
    )
    # 保留 AI 共振 / 技术面细分分数作为 UI 详情展示（不参与评分加权）
    try:
        ai_scores = score_ai_resonance(ai_membership_df, macro_info)
        tech_scores_legacy = score_technical_momentum(price_data, active_tickers)
        composite["ai_resonance_score"] = ai_scores.reindex(composite.index).fillna(0.0)
        composite["technical_legacy_score"] = tech_scores_legacy.reindex(composite.index).fillna(0.0)
    except Exception as exc:
        logger.debug("辅助展示评分计算异常（不影响主评分）: %s", exc)
    logger.info("综合评分完成，Top5:\n%s", composite.head())

    # ────────────────────────────────────────────
    # Step 4: ML 预测
    # ────────────────────────────────────────────
    print("[5/6] 正在训练 ML 模型并预测...")
    predictor = StockPredictor()
    predictions = predictor.train_and_predict(price_data, active_tickers)

    # ────────────────────────────────────────────
    # Step 5: 风险回报过滤
    # ────────────────────────────────────────────
    print("[6/6] 正在筛选最终推荐 (R:R ≥ 3:1)...")
    result_df = filter_by_risk_reward(
        price_data=price_data,
        predictions=predictions,
        composite_scores=composite,
        fundamentals_df=fundamentals_df,
        ai_membership_df=ai_membership_df,
        macro_adjustment=macro_info,
    )

    # 截取 Top N
    if len(result_df) > top_n:
        result_df = result_df.head(top_n)

    # ────────────────────────────────────────────
    # Step 6: 输出
    # ────────────────────────────────────────────
    display_results(result_df, macro_info)

    if export and not result_df.empty:
        filename = f"screening_result_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        result_df.to_csv(filename, index=False, encoding="utf-8-sig")
        print(f"  结果已导出: {filename}\n")

    return result_df


# ============================================================
# CLI 入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="美股个股潜力预测 — AI产业链强势筛选器",
    )
    parser.add_argument(
        "--top", type=int, default=20,
        help="显示前 N 名推荐 (默认 20)",
    )
    parser.add_argument(
        "--export", action="store_true",
        help="导出结果到 CSV 文件",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="显示详细日志",
    )
    parser.add_argument(
        "--clear-cache", action="store_true",
        help="清除本地缓存，强制重新下载所有数据",
    )
    args = parser.parse_args()

    if args.clear_cache:
        clear_cache()
        print("✅ 缓存已清除，将重新下载所有数据\n")

    run_screening(top_n=args.top, export=args.export, verbose=args.verbose)


if __name__ == "__main__":
    main()
