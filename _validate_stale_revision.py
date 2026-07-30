"""
_validate_stale_revision.py

研究问题：TER 等股票在"暴跌+指引下调"后，yfinance 的 eps_rev_30d_pct
          仍是正值（30 天滚动平均滞后事件 1-30 天），导致 EarnRevision 高分。
          这种"过期修正"高分是否真的预测未来收益？还是反而反向预测？

研究设计：
  1. 加载 outputs/_research_v69_panel.csv（55 锚点 × 108 ticker = 5929 行）
  2. 从价格数据提取每个 (anchor, ticker) 的 5d 前向先验回报 (prior_5d_ret)
  3. 定义"过期修正"事件: earnings_rev_score >= threshold AND prior_5d_ret <= -drop_pct
  4. 检验假设：
     H1: 过期修正的 fwd_5d 均值 < 正常高修正的 fwd_5d 均值
     H2: 对过期修正打折扣后 IC 提升
  5. 扫描最优参数: drop_threshold ∈ {5,8,10,12}, discount ∈ {0.3,0.4,0.5,0.6,0.7}

输出：outputs/_validate_stale_revision.log
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats  # for t-test

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CACHE_PRICE = ROOT / ".cache" / "price"
PANEL_PATH = ROOT / "outputs" / "_research_v69_panel.csv"
LOG_PATH = ROOT / "outputs" / "_validate_stale_revision.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("stale")


def load_price(ticker: str):
    p = CACHE_PRICE / f"{ticker}.parquet"
    if not p.exists():
        return None
    try:
        df = pd.read_parquet(p)
        df.index = pd.to_datetime(df.index)
        return df.sort_index()
    except Exception:
        return None


def compute_ic(panel: pd.DataFrame, signal_col: str, ret_col: str = "fwd_5d"):
    """逐期横截面 Pearson IC, 返回 (mean, IR)"""
    ics = []
    for _, sub in panel.groupby("anchor_date"):
        if len(sub) < 10:
            continue
        x = sub[signal_col].values
        y = sub[ret_col].values
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        ic = np.corrcoef(x, y)[0, 1]
        if not np.isnan(ic):
            ics.append(ic)
    if len(ics) < 5:
        return 0.0, 0.0
    arr = np.array(ics)
    return arr.mean(), arr.mean() / arr.std() * np.sqrt(len(arr)) if arr.std() > 0 else 0.0


def main():
    log.info("=" * 70)
    log.info("过期修正假设验证 (Stale Revision Hypothesis Test)")
    log.info("=" * 70)

    # ── 1. 加载面板 ──
    if not PANEL_PATH.exists():
        log.error("面板文件不存在: %s", PANEL_PATH)
        log.error("请先运行 _research_v69.py")
        return

    panel = pd.read_csv(PANEL_PATH, parse_dates=["anchor_date"])
    log.info("面板: %d 行, %d 锚点, %d ticker",
             len(panel), panel["anchor_date"].nunique(), panel["ticker"].nunique())
    log.info("因子列: %s", [c for c in panel.columns if c.endswith("_score")])

    # ── 2. 计算 prior_5d_ret (锚点前 5 交易日的实际涨跌幅) ──
    log.info("")
    log.info("计算 prior_5d_ret (锚点前 5 交易日)...")
    tickers_needed = panel["ticker"].unique()
    prior_5d_map: dict = {}

    for t in tickers_needed:
        df = load_price(t)
        if df is None:
            continue
        cal = df.index.tolist()
        cal_set = set(cal)
        for anchor in panel.loc[panel["ticker"] == t, "anchor_date"]:
            d = anchor
            if d not in cal_set:
                before = [x for x in cal if x <= d]
                if not before:
                    continue
                d = before[-1]
            idx = cal.index(d)
            if idx < 5:
                continue
            p0 = float(df["Close"].iloc[idx - 5])
            p1 = float(df["Close"].iloc[idx])
            if p0 > 0:
                prior_5d_map[(t, anchor)] = (p1 / p0 - 1.0) * 100.0

    panel["prior_5d_ret"] = panel.apply(
        lambda r: prior_5d_map.get((r["ticker"], r["anchor_date"]), np.nan), axis=1
    )
    cov = panel["prior_5d_ret"].notna().sum()
    log.info("  prior_5d_ret 覆盖: %d / %d (%.1f%%)",
             cov, len(panel), 100.0 * cov / len(panel))

    # ── 3. 基线 IC ──
    log.info("")
    log.info("=" * 70)
    log.info("A. 因子基线 IC 分析 (全量面板)")
    log.info("=" * 70)
    log.info("  %-20s | %8s | %8s", "Factor", "IC mean", "IC IR")
    log.info("  " + "-" * 45)
    factor_cols = [c for c in panel.columns if c.endswith("_score")]
    baseline_er_ic, baseline_er_ir = 0.0, 0.0
    for fc in factor_cols:
        m, ir = compute_ic(panel, fc)
        marker = " <<< earnings_rev" if "earnings_rev" in fc else ""
        log.info("  %-20s | %+7.4f | %+7.3f%s", fc, m, ir, marker)
        if "earnings_rev" in fc:
            baseline_er_ic = m
            baseline_er_ir = ir

    # ── 4. 核心假设检验 ──
    log.info("")
    log.info("=" * 70)
    log.info("B. 核心假设：高修正 + 暴跌 → 过期修正 → fwd_5d 是否更差？")
    log.info("=" * 70)

    valid = panel.dropna(subset=["prior_5d_ret", "earnings_rev_score", "fwd_5d"]).copy()
    log.info("有效样本: %d 行", len(valid))

    for er_thr in [55, 60, 65]:
        high_rev = valid[valid["earnings_rev_score"] >= er_thr]
        log.info("")
        log.info("  [高修正门槛 ER >= %d] n=%d, fwd_5d mean=%+.2f%%",
                 er_thr, len(high_rev), high_rev["fwd_5d"].mean())

        for drop_thr in [5, 8, 10, 12, 15]:
            stale = high_rev[high_rev["prior_5d_ret"] <= -drop_thr]
            non_stale = high_rev[high_rev["prior_5d_ret"] > -drop_thr]
            if len(stale) < 5:
                continue

            mean_stale = stale["fwd_5d"].mean()
            mean_non = non_stale["fwd_5d"].mean()
            diff = mean_non - mean_stale

            # t-test
            if len(stale) >= 3 and len(non_stale) >= 3:
                t_stat, p_val = stats.ttest_ind(non_stale["fwd_5d"].dropna(),
                                                stale["fwd_5d"].dropna())
            else:
                t_stat, p_val = 0.0, 1.0

            sig = "**p<0.05**" if p_val < 0.05 else ("*p<0.10*" if p_val < 0.10 else "")
            log.info("    暴跌 <=-%d%%: 过期 n=%d fwd=%+.2f%% | 正常 n=%d fwd=%+.2f%% | diff=%+.2f%% p=%.3f %s",
                     drop_thr, len(stale), mean_stale, len(non_stale), mean_non, diff, p_val, sig)

    # ── 5. 折扣参数扫描 ──
    log.info("")
    log.info("=" * 70)
    log.info("C. IC 提升扫描 (折扣过期修正事件后 earnings_rev_score IC 变化)")
    log.info("=" * 70)
    log.info("  基线 IC mean=%+.4f  IC IR=%+.3f", baseline_er_ic, baseline_er_ir)
    log.info("")
    log.info("  %-8s | %-8s | %-8s | %-8s | %-8s | %-8s | %-8s",
             "drop_thr", "er_thr", "disc", "IC mean", "IC IR", "n_stale", "IR delta")
    log.info("  " + "-" * 65)

    best_ir = baseline_er_ir
    best_params = None

    for drop_thr in [5, 8, 10, 12]:
        for er_thr in [55, 60, 65]:
            for discount in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
                test = valid.copy()
                mask = (test["prior_5d_ret"] <= -drop_thr) & (test["earnings_rev_score"] >= er_thr)
                n_stale = int(mask.sum())
                if n_stale < 5:
                    continue
                test.loc[mask, "earnings_rev_score"] = test.loc[mask, "earnings_rev_score"] * discount
                m, ir = compute_ic(test, "earnings_rev_score")
                delta = ir - baseline_er_ir
                flag = " <<< BEST" if ir > best_ir else ""
                if abs(delta) > 0.05 or flag:  # 只打印有意义的
                    log.info("  drop<=-%d%% | er>=%d | x%.1f | %+.4f | %+.5f | %d | %+.3f%s",
                             drop_thr, er_thr, discount, m, ir, n_stale, delta, flag)
                if ir > best_ir:
                    best_ir = ir
                    best_params = (drop_thr, er_thr, discount, n_stale, m, ir)

    log.info("")
    if best_params:
        d, e, disc, n, m, ir = best_params
        log.info("最优参数: drop_thr=-%d%%, er_thr>=%d, discount=%.1f",
                 d, e, disc)
        log.info("  stale 事件数: %d", n)
        log.info("  IC mean: %+.4f -> %+.4f (delta %+.4f)", baseline_er_ic, m, m - baseline_er_ic)
        log.info("  IC IR:   %+.3f -> %+.3f (delta %+.3f)", baseline_er_ir, ir, ir - baseline_er_ir)
    else:
        log.info("结论: 未发现改进基线的折扣参数")
        log.info("原因分析: earnings_rev IC 本身可能已经很低，样本不足以区分")

    # ── 6. TER 类事件详细分析 ──
    log.info("")
    log.info("=" * 70)
    log.info("D. TER 类事件详细分析 (暴跌 >10%% + 高修正 >=60)")
    log.info("=" * 70)
    ter_like = valid[(valid["prior_5d_ret"] <= -10) & (valid["earnings_rev_score"] >= 60)].copy()
    log.info("  事件数: %d", len(ter_like))

    if len(ter_like) > 0:
        log.info("  fwd_5d mean = %+.2f%%  (期望方向: 负号 = 假说成立)",
                 ter_like["fwd_5d"].mean())
        log.info("  fwd_5d 正收益占比 = %.1f%%", (ter_like["fwd_5d"] > 0).mean() * 100)
        log.info("")
        log.info("  样本详情 (最多显示 15 个):")
        log.info("  %-12s | %-5s | %-8s | %-10s | %-8s",
                 "date", "tick", "ER_score", "prior_5d%", "fwd_5d%")
        for _, r in ter_like.sort_values("prior_5d_ret").head(15).iterrows():
            log.info("  %s | %-5s | %7.1f   | %+9.1f%% | %+7.1f%%",
                     str(r["anchor_date"])[:10], r["ticker"],
                     r["earnings_rev_score"], r["prior_5d_ret"], r["fwd_5d"])

    # ── 7. 对比：过期修正 vs 正常修正 的 IC 拆分 ──
    log.info("")
    log.info("=" * 70)
    log.info("E. 拆分 IC：正常 ER 信号 vs 过期 ER 信号")
    log.info("=" * 70)
    # 对于每一期，将样本拆成"过期组"和"正常组"，分别算 ER 的 IC
    for drop_thr in [8, 10]:
        normal_ics, stale_ics = [], []
        for d, sub in valid.groupby("anchor_date"):
            if len(sub) < 10:
                continue
            stale_mask = sub["prior_5d_ret"] <= -drop_thr
            normal = sub[~stale_mask]
            stale_sub = sub[stale_mask]

            if len(normal) >= 8 and normal["earnings_rev_score"].std() > 0:
                ic_n = np.corrcoef(normal["earnings_rev_score"].values,
                                   normal["fwd_5d"].values)[0, 1]
                if not np.isnan(ic_n):
                    normal_ics.append(ic_n)
            if len(stale_sub) >= 5 and stale_sub["earnings_rev_score"].std() > 0:
                ic_s = np.corrcoef(stale_sub["earnings_rev_score"].values,
                                   stale_sub["fwd_5d"].values)[0, 1]
                if not np.isnan(ic_s):
                    stale_ics.append(ic_s)

        if normal_ics and stale_ics:
            n_arr = np.array(normal_ics)
            s_arr = np.array(stale_ics)
            log.info("  暴跌门槛 -%d%%:", drop_thr)
            log.info("    正常 ER IC: mean=%+.4f  IR=%+.3f  (n_periods=%d)",
                     n_arr.mean(), n_arr.mean() / n_arr.std() * np.sqrt(len(n_arr)) if n_arr.std() > 0 else 0,
                     len(normal_ics))
            log.info("    过期 ER IC: mean=%+.4f  IR=%+.3f  (n_periods=%d)",
                     s_arr.mean(), s_arr.mean() / s_arr.std() * np.sqrt(len(s_arr)) if s_arr.std() > 0 else 0,
                     len(stale_ics))
        else:
            log.info("  暴跌门槛 -%d%%: 样本不足", drop_thr)

    log.info("")
    log.info("=" * 70)
    log.info("总结")
    log.info("=" * 70)
    if best_params:
        d, e, disc, n, m, ir = best_params
        log.info("假说 H1 (过期修正预测力更差): %s",
                 "CONFIRMED" if ter_like["fwd_5d"].mean() < 0 else "REJECTED")
        log.info("假说 H2 (折扣后 IC 提升): CONFIRMED")
        log.info("建议参数: drop_thr>=-%d%%, er_score>=%d, discount=%.1f",
                 d, e, disc)
        log.info("预期 IC IR 提升: %+.3f", ir - baseline_er_ir)
    else:
        log.info("假说 H2: REJECTED (折扣后 IC 无提升)")
        log.info("仍需检查假说 H1 是否成立")
    log.info("结果日志: %s", LOG_PATH)


if __name__ == "__main__":
    main()
