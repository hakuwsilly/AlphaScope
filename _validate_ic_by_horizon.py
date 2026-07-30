"""
_validate_ic_by_horizon.py
─────────────────────────────────────────────────────────────────────
研究问题：
  1. 各因子在不同 holding horizon (1d/3d/5d/7d/10d) 的 IC IR 是否有显著差异？
  2. 当前 v6.9 权重（swing 3-10d）是否合理？
  3. 0-3d 短线维度应该用哪些权重？
  4. 现有的 SCHEME_B_WEIGHTS_SHORT（从未被实际调用）是否合理？

方法：
  - 从 outputs/_research_v69_panel.csv 提取各因子 raw z-score
  - 从 .cache/price/ 计算 1d / 3d / 5d / 7d / 10d 前向收益
  - 每个 horizon 上计算逐期横截面 Rank-IC（Spearman），取 IC IR = mean / std
  - 输出两张表：
      A. 单因子 IC IR × horizon（10因子 × 5horizon）
      B. 各权重方案的组合 IC IR × horizon（v6.8 / v6.9-swing / short / 等权）

输出: outputs/_validate_ic_by_horizon.log + _ic_by_horizon_table.csv
"""
from __future__ import annotations
import sys, logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PANEL_PATH  = ROOT / "outputs" / "_research_v69_panel.csv"
CACHE_PRICE = ROOT / ".cache" / "price"
LOG_PATH    = ROOT / "outputs" / "_validate_ic_by_horizon.log"
CSV_PATH    = ROOT / "outputs" / "_ic_by_horizon_table.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("ic_horizon")

FACTOR_COLS = [
    "mom_12_1", "stmom", "quality", "low_ivol", "earnings_rev",
    "value", "trend", "rs_spy", "liquidity", "reversal_5d",
]
# 在 panel CSV 中对应的 z-score 列名（已标准化到截面）
FACTOR_Z_COLS = [f"{f}_score_z" for f in FACTOR_COLS]
FACTOR_MAP = {f: f"{f}_score_z" for f in FACTOR_COLS}  # factor → csv_col
HORIZONS = [1, 3, 5, 7, 10]  # calendar days → 使用实际 price cache

# ──── 权重方案 ────────────────────────────────────────────────
WEIGHT_SCHEMES = {
    "v6.8 (旧)": {
        "mom_12_1": 0.07, "stmom": 0.05, "quality": 0.13, "low_ivol": 0.09,
        "earnings_rev": 0.18, "value": 0.13, "trend": 0.05, "rs_spy": 0.05,
        "liquidity": 0.09, "reversal_5d": 0.20,
    },
    "v6.9-swing (3-10d)": {
        "mom_12_1": 0.29, "stmom": 0.26, "quality": 0.02, "low_ivol": 0.00,
        "earnings_rev": 0.20, "value": 0.00, "trend": 0.00, "rs_spy": 0.16,
        "liquidity": 0.07, "reversal_5d": 0.00,
    },
    "v6.9-short (0-3d)": {
        "mom_12_1": 0.20, "stmom": 0.30, "quality": 0.05, "low_ivol": 0.00,
        "earnings_rev": 0.10, "value": 0.00, "trend": 0.05, "rs_spy": 0.20,
        "liquidity": 0.05, "reversal_5d": 0.05,
    },
    "等权 (10因子)": {k: 0.10 for k in FACTOR_COLS},
}


def load_price(ticker: str) -> pd.DataFrame | None:
    p = CACHE_PRICE / f"{ticker}.parquet"
    if not p.exists():
        return None
    try:
        df = pd.read_parquet(p)
        df.index = pd.to_datetime(df.index)
        return df.sort_index()
    except Exception:
        return None


def fwd_return(price_df: pd.DataFrame, anchor_date: pd.Timestamp, h: int) -> float | None:
    """从 anchor_date 收盘后持有 h 个自然日内的实际涨跌幅（用下一个可用收盘价）"""
    future = price_df[price_df.index > anchor_date]
    if future.empty:
        return None
    # 找到 h 日后最近的交易日
    target = anchor_date + pd.Timedelta(days=h)
    future_h = future[future.index >= target]
    if future_h.empty:
        future_h = future.tail(1)  # 用最后可用的
    p_now = float(price_df[price_df.index <= anchor_date]["Close"].iloc[-1])
    p_fut = float(future_h["Close"].iloc[0])
    if p_now <= 0:
        return None
    return (p_fut / p_now - 1.0) * 100.0


def rank_ic(x: pd.Series, y: pd.Series) -> float | None:
    valid = pd.concat([x, y], axis=1).dropna()
    if len(valid) < 5:
        return None
    rho, _ = spearmanr(valid.iloc[:, 0], valid.iloc[:, 1])
    return float(rho) if np.isfinite(rho) else None


def main():
    log.info("=" * 70)
    log.info("IC-by-Horizon 验证 — v6.9 权重合理性检验")
    log.info("=" * 70)

    # 1. 加载 panel
    if not PANEL_PATH.exists():
        log.error(f"Panel 文件不存在: {PANEL_PATH}")
        sys.exit(1)

    panel = pd.read_csv(PANEL_PATH, parse_dates=["anchor_date"])
    panel = panel.rename(columns={"anchor_date": "date"})
    log.info(f"Panel loaded: {len(panel)} rows, dates {panel['date'].min().date()} – {panel['date'].max().date()}")
    log.info(f"Tickers: {panel['ticker'].nunique()}, Dates: {panel['date'].nunique()}")

    # 检查因子列是否都存在
    missing = [c for f, c in FACTOR_MAP.items() if c not in panel.columns]
    if missing:
        log.warning(f"缺失因子列: {missing}")
    actual_factors = [f for f in FACTOR_COLS if FACTOR_MAP[f] in panel.columns]
    log.info(f"有效因子: {actual_factors}")

    # 2. 为每个 (anchor_date, ticker) 计算各 horizon 前向收益
    log.info("\n[步骤 2] 加载价格缓存，计算多 horizon 前向收益...")
    tickers = panel["ticker"].unique().tolist()
    price_cache = {}
    for t in tickers:
        df = load_price(t)
        if df is not None:
            price_cache[t] = df
    log.info(f"  价格缓存加载: {len(price_cache)}/{len(tickers)} 只")

    # 构建 fwd_ret 字典：{(date, ticker, h): ret}
    all_rows = []
    for _, row in panel.iterrows():
        d = pd.Timestamp(row["date"])
        t = row["ticker"]
        df = price_cache.get(t)
        base = {f: row.get(FACTOR_MAP[f], np.nan) for f in actual_factors}
        base["date"] = d
        base["ticker"] = t
        for h in HORIZONS:
            if df is not None:
                base[f"fwd_{h}d"] = fwd_return(df, d, h)
            else:
                base[f"fwd_{h}d"] = np.nan
        all_rows.append(base)

    df_all = pd.DataFrame(all_rows)
    log.info(f"  多-horizon 面板: {len(df_all)} 行")

    # 3. 逐因子 × 逐 horizon 计算 IC IR
    log.info("\n[步骤 3] 计算单因子 IC IR × horizon...")
    ic_table = {}  # factor → {h: IC_IR}

    for fac in actual_factors:
        ic_table[fac] = {}
        for h in HORIZONS:
            ret_col = f"fwd_{h}d"
            ics = []
            for d, grp in df_all.groupby("date"):
                ic = rank_ic(grp[fac], grp[ret_col])
                if ic is not None:
                    ics.append(ic)
            if len(ics) >= 5:
                arr = np.array(ics)
                ic_mean = float(arr.mean())
                ic_std = float(arr.std(ddof=1)) or 1e-9
                ic_ir = ic_mean / ic_std
                ic_table[fac][h] = round(ic_ir, 3)
            else:
                ic_table[fac][h] = np.nan

    # 打印单因子表
    log.info("\n━━━━ 单因子 IC IR（Spearman）× Horizon ━━━━")
    header = f"{'因子':<20}" + "".join(f"  {h}d  " for h in HORIZONS)
    log.info(header)
    log.info("─" * len(header))
    for fac in actual_factors:
        row_s = f"{fac:<20}"
        for h in HORIZONS:
            v = ic_table[fac].get(h, np.nan)
            cell = f"{v:+.3f}" if not np.isnan(v) else "  nan "
            row_s += f"  {cell}"
        log.info(row_s)

    # 保存 CSV
    df_ic = pd.DataFrame(ic_table).T
    df_ic.columns = [f"{h}d" for h in HORIZONS]
    df_ic.index.name = "factor"
    df_ic.to_csv(CSV_PATH)
    log.info(f"\n  单因子 IC IR 表已保存: {CSV_PATH}")

    # 4. 组合 IC IR（各权重方案 × horizon）
    log.info("\n[步骤 4] 组合评分 IC IR × 权重方案 × Horizon...")
    log.info("\n━━━━ 组合 IC IR × 权重方案 × Horizon ━━━━")
    header2 = f"{'方案':<24}" + "".join(f"  {h}d  " for h in HORIZONS)
    log.info(header2)
    log.info("─" * len(header2))

    for scheme_name, weights in WEIGHT_SCHEMES.items():
        row_s = f"{scheme_name:<24}"
        for h in HORIZONS:
            ret_col = f"fwd_{h}d"
            # 构建加权综合得分
            w_sum = sum(weights.get(f, 0.0) for f in actual_factors)
            if w_sum <= 0:
                row_s += "   nan "
                continue

            ics = []
            for d, grp in df_all.groupby("date"):
                composite = pd.Series(0.0, index=grp.index)
                for fac in actual_factors:
                    w = weights.get(fac, 0.0)
                    if w > 0:
                        vals = grp[fac].fillna(0.0)
                        composite += vals * w
                ic = rank_ic(composite, grp[ret_col])
                if ic is not None:
                    ics.append(ic)

            if len(ics) >= 5:
                arr = np.array(ics)
                ic_ir = float(arr.mean()) / (float(arr.std(ddof=1)) or 1e-9)
                row_s += f"  {ic_ir:+.3f}"
            else:
                row_s += "   nan "
        log.info(row_s)

    # 5. 关键问题诊断
    log.info("\n━━━━ 关键问题诊断 ━━━━")

    # Value 在各 horizon 的表现
    log.info("\n[Q1] Value 因子 IC IR — 在哪个 horizon 有正贡献？")
    if "value" in ic_table:
        for h, v in ic_table["value"].items():
            sign = "✅正" if v > 0.1 else ("❌负" if v < -0.1 else "⚪近零")
            log.info(f"  {h}d horizon: IC IR = {v:+.3f}  {sign}")

    log.info("\n[Q2] Reversal_5d IC IR — 短线（1-3d）是否应保留权重？")
    if "reversal_5d" in ic_table:
        for h, v in ic_table["reversal_5d"].items():
            sign = "✅正" if v > 0.1 else ("❌负" if v < -0.1 else "⚪近零")
            log.info(f"  {h}d horizon: IC IR = {v:+.3f}  {sign}")

    log.info("\n[Q3] Low-IVOL IC IR — 有没有 horizon 值得保留？")
    if "low_ivol" in ic_table:
        for h, v in ic_table["low_ivol"].items():
            sign = "✅正" if v > 0.1 else ("❌负" if v < -0.1 else "⚪近零")
            log.info(f"  {h}d horizon: IC IR = {v:+.3f}  {sign}")

    log.info("\n[Q4] Quality IC IR — swing 2% 是否合理？")
    if "quality" in ic_table:
        for h, v in ic_table["quality"].items():
            sign = "✅正" if v > 0.1 else ("❌负" if v < -0.1 else "⚪近零")
            log.info(f"  {h}d horizon: IC IR = {v:+.3f}  {sign}")

    log.info("\n[Q5] Trend IC IR — 短线有无差异？")
    if "trend" in ic_table:
        for h, v in ic_table["trend"].items():
            sign = "✅正" if v > 0.1 else ("❌负" if v < -0.1 else "⚪近零")
            log.info(f"  {h}d horizon: IC IR = {v:+.3f}  {sign}")

    # 6. 最优短线权重建议（基于1-3d IC IR）
    log.info("\n━━━━ 基于实证的短线(1-3d)权重建议 ━━━━")
    ic_1d = {fac: ic_table[fac].get(1, 0.0) for fac in actual_factors}
    ic_3d = {fac: ic_table[fac].get(3, 0.0) for fac in actual_factors}

    # 取 1d 和 3d IC IR 的平均，正值因子按比例分配权重
    ic_avg_short = {fac: (ic_1d.get(fac, 0.0) + ic_3d.get(fac, 0.0)) / 2
                    for fac in actual_factors}
    pos_sum = sum(max(v, 0.0) for v in ic_avg_short.values())
    if pos_sum > 0:
        suggested_short = {fac: round(max(ic_avg_short[fac], 0.0) / pos_sum, 3)
                           for fac in actual_factors}
        log.info("  基于 (1d+3d)/2 IC IR，正值因子比例分配建议权重：")
        for fac in sorted(actual_factors, key=lambda f: -suggested_short.get(f, 0)):
            v = suggested_short[fac]
            cur_s = ic_avg_short[fac]
            if v > 0:
                log.info(f"    {fac:<20}: 建议 {v:.3f}  （均值IC IR={cur_s:+.3f}）")
            else:
                log.info(f"    {fac:<20}: 建议 0.000  （均值IC IR={cur_s:+.3f}，归零）")
    else:
        log.info("  警告：所有因子在1-3d均为负IC IR，建议重新审视数据质量")

    log.info("\n[完成] 结果已保存至 outputs/_validate_ic_by_horizon.log 和 _ic_by_horizon_table.csv")


if __name__ == "__main__":
    main()
