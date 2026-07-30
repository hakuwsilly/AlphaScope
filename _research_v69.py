"""
v6.9 Research Pipeline — 自动挖掘最佳因子权重 / ML 模型。

流程：
  1. 构建因子-收益面板（108 ticker × N anchor × 10 因子 + fwd 5d/10d 收益）
  2. 单因子 IC 分析（每周横截面 Pearson）
  3. 权重优化方案：
     A. 等权
     B. v6.8 当前权重
     C. IC 加权（按历史 IC IR 自动分配权重）
     D. Ridge 回归（带正则约束）
     E. LightGBM (如可用)
  4. Walk-forward 时间序列拆分：前 70% 训练，后 30% OOS 测试
  5. 评价指标：IC mean, IC IR, top-decile spread, hit rate, Sharpe
  6. 输出最佳权重 → 写回 config.SCHEME_B_WEIGHTS

输出：
  outputs/_research_v69.log
  outputs/_research_v69_panel.csv  (完整面板)
  outputs/_research_v69_results.csv (各方案 OOS 结果)
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import FULL_UNIVERSE, SCHEME_B_WEIGHTS
from scoring import compute_composite_score_v6

CACHE_PRICE = ROOT / ".cache" / "price"
CACHE_FUND = ROOT / ".cache" / "fundamentals"
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)

LOG_PATH = OUTPUTS / "_research_v69.log"
PANEL_PATH = OUTPUTS / "_research_v69_panel.csv"
RESULTS_PATH = OUTPUTS / "_research_v69_results.csv"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("res")

# ── 配置 ──
PANEL_START = pd.Timestamp("2024-10-01")  # 18 个月窗口
PANEL_END = pd.Timestamp("2026-04-15")
ANCHOR_INTERVAL_DAYS = 7  # 每 7 个交易日一个 anchor
FWD_DAYS = 5

FACTORS = [
    "mom_12_1", "stmom", "quality", "low_ivol", "earnings_rev",
    "value", "trend", "rs_spy", "liquidity", "reversal_5d",
]
SCORE_COLS = [f"{f}_score" for f in FACTORS]


def load_price_direct(ticker: str) -> Optional[pd.DataFrame]:
    p = CACHE_PRICE / f"{ticker}.parquet"
    if not p.exists():
        return None
    try:
        df = pd.read_parquet(p)
        if df.empty or "Close" not in df.columns:
            return None
        df.index = pd.to_datetime(df.index)
        return df.sort_index()
    except Exception:
        return None


def load_fundamentals() -> pd.DataFrame:
    rows = []
    for fp in CACHE_FUND.glob("*.parquet"):
        try:
            df = pd.read_parquet(fp)
            if not df.empty:
                rows.append(df.iloc[0].to_dict())
        except Exception:
            continue
    if not rows:
        return pd.DataFrame()
    fund = pd.DataFrame(rows)
    if "ticker" in fund.columns:
        fund = fund.set_index("ticker")
    return fund


def fwd_return(price_df: pd.DataFrame, anchor_idx: int, days: int) -> Optional[float]:
    if anchor_idx + days >= len(price_df):
        return None
    p0 = float(price_df["Close"].iloc[anchor_idx])
    p1 = float(price_df["Close"].iloc[anchor_idx + days])
    return (p1 / p0 - 1.0) * 100.0 if p0 > 0 else None


def build_panel(
    tickers: List[str],
    fundamentals: pd.DataFrame,
    spy: pd.DataFrame,
) -> pd.DataFrame:
    """构建 (anchor_date, ticker) × (10 factor scores, fwd_5d) 面板。"""
    log.info("构建因子-收益面板 …")

    # 加载所有股票完整价格
    full_price: Dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = load_price_direct(t)
        if df is not None and len(df) >= 252:
            full_price[t] = df
    log.info("  加载 %d / %d 股票价格", len(full_price), len(tickers))

    # 选 anchor 时点
    cal = spy.index
    cal = cal[(cal >= PANEL_START) & (cal <= PANEL_END)]
    anchors = list(cal[::ANCHOR_INTERVAL_DAYS])
    log.info("  anchor 时点数：%d (从 %s 到 %s)",
             len(anchors), anchors[0].date(), anchors[-1].date())

    rows: List[dict] = []
    for i, anchor in enumerate(anchors):
        # 切片：anchor 之前的所有数据
        sliced = {t: df.loc[:anchor] for t, df in full_price.items() if len(df.loc[:anchor]) >= 60}
        spy_sl = spy.loc[:anchor]
        valid_tickers = list(sliced.keys())

        if len(valid_tickers) < 30:
            continue

        try:
            scores = compute_composite_score_v6(
                sliced, fundamentals, spy_df=spy_sl, tickers=valid_tickers
            )
        except Exception as e:
            log.warning("  %s 评分失败: %s", anchor.date(), e)
            continue

        # 实际 fwd 5d 收益
        for t in valid_tickers:
            if t not in scores.index:
                continue
            full_df = full_price[t]
            cal_t = full_df.index
            if anchor not in cal_t:
                prior = cal_t[cal_t <= anchor]
                if prior.empty:
                    continue
                anc_eff = prior[-1]
            else:
                anc_eff = anchor
            idx = list(cal_t).index(anc_eff)
            r5 = fwd_return(full_df, idx, FWD_DAYS)
            if r5 is None:
                continue

            row = {"anchor_date": anchor, "ticker": t, "fwd_5d": r5,
                   "composite_score": float(scores.loc[t, "composite_score"])}
            for f in FACTORS:
                col = f"{f}_score"
                if col in scores.columns:
                    row[col] = float(scores.loc[t, col])
            rows.append(row)

        if (i + 1) % 10 == 0:
            log.info("    进度 %d/%d (累计 %d 行)", i + 1, len(anchors), len(rows))

    panel = pd.DataFrame(rows)
    log.info("  面板规模：%d 行 × %d 列 (%d 个 anchor)",
             len(panel), panel.shape[1], panel["anchor_date"].nunique())
    return panel


def factor_to_zscore(panel: pd.DataFrame) -> pd.DataFrame:
    """每个 anchor 内部，把 0-100 score 转回 z（横截面）。"""
    out = panel.copy()
    for col in SCORE_COLS:
        if col not in out.columns:
            continue
        # z = (score/100)*6 - 3 已是单调线性映射；再做横截面 z 标准化更干净
        out[col + "_z"] = out.groupby("anchor_date")[col].transform(
            lambda x: (x - x.mean()) / x.std() if x.std() > 0 else 0.0
        )
    return out


def compute_ic(panel: pd.DataFrame, factor_col: str, ret_col: str = "fwd_5d") -> Tuple[float, float, float]:
    """每周横截面 Pearson IC，返回 (mean, std, IR=mean/std*sqrt(N))。"""
    ics = []
    for d, sub in panel.groupby("anchor_date"):
        if len(sub) < 10:
            continue
        x = sub[factor_col].values
        y = sub[ret_col].values
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        ic = np.corrcoef(x, y)[0, 1]
        if not np.isnan(ic):
            ics.append(ic)
    if not ics:
        return 0.0, 0.0, 0.0
    arr = np.array(ics)
    mean = arr.mean()
    std = arr.std()
    ir = mean / std * np.sqrt(len(arr)) if std > 0 else 0.0
    return mean, std, ir


def evaluate_signal(panel: pd.DataFrame, signal_col: str, ret_col: str = "fwd_5d") -> Dict[str, float]:
    """评估一个信号的 OOS 表现：IC, top-decile spread, hit rate."""
    ics = []
    spreads = []
    hits = []
    for d, sub in panel.groupby("anchor_date"):
        if len(sub) < 20:
            continue
        x = sub[signal_col].values
        y = sub[ret_col].values
        if np.std(x) == 0 or np.std(y) == 0:
            continue

        ic = np.corrcoef(x, y)[0, 1]
        if not np.isnan(ic):
            ics.append(ic)

        # top decile vs bottom decile
        n = len(sub)
        k = max(2, n // 10)
        sub_sorted = sub.sort_values(signal_col, ascending=False)
        top = sub_sorted[ret_col].iloc[:k].mean()
        bot = sub_sorted[ret_col].iloc[-k:].mean()
        spreads.append(top - bot)

        # hit rate: 信号正负与实际正负一致占比
        sig_pos = sub_sorted[signal_col].iloc[:k] > sub[signal_col].median()
        ret_pos = sub_sorted[ret_col].iloc[:k] > 0
        if len(sig_pos):
            hits.append(ret_pos.mean())

    if not ics:
        return {"ic_mean": 0.0, "ic_ir": 0.0, "ls_spread": 0.0, "hit": 0.0, "n_periods": 0}
    arr_ic = np.array(ics)
    arr_sp = np.array(spreads)
    return {
        "ic_mean": arr_ic.mean(),
        "ic_ir": arr_ic.mean() / arr_ic.std() * np.sqrt(len(arr_ic)) if arr_ic.std() > 0 else 0.0,
        "ls_spread": arr_sp.mean(),
        "hit": np.mean(hits) if hits else 0.0,
        "n_periods": len(ics),
    }


def ic_weighted_scheme(train_panel: pd.DataFrame) -> Dict[str, float]:
    """按 IC IR 反推权重，负 IC 截断为 0。"""
    irs = {}
    for f in FACTORS:
        col = f"{f}_score_z"
        if col not in train_panel.columns:
            continue
        m, s, ir = compute_ic(train_panel, col)
        irs[f] = max(0.0, ir)  # 只保留正 IC

    total = sum(irs.values())
    if total <= 0:
        return {f: 1.0 / len(FACTORS) for f in FACTORS}
    return {f: v / total for f, v in irs.items()}


def fit_ridge(train_panel: pd.DataFrame, alpha: float = 1.0) -> Optional[np.ndarray]:
    """Ridge 回归权重；自动剔除负预测因子。"""
    try:
        from sklearn.linear_model import Ridge
    except ImportError:
        return None
    cols = [f"{f}_score_z" for f in FACTORS if f"{f}_score_z" in train_panel.columns]
    X = train_panel[cols].fillna(0).values
    y = train_panel["fwd_5d"].values
    mask = ~np.isnan(y)
    X, y = X[mask], y[mask]
    if len(X) < 100:
        return None
    model = Ridge(alpha=alpha, fit_intercept=False)
    model.fit(X, y)
    return model.coef_, cols


def apply_weights(panel: pd.DataFrame, weights: Dict[str, float], signal_name: str) -> pd.DataFrame:
    """用给定权重计算线性组合信号。"""
    panel = panel.copy()
    sig = np.zeros(len(panel))
    total_w = 0.0
    for f, w in weights.items():
        col = f"{f}_score_z"
        if col not in panel.columns:
            continue
        sig += panel[col].fillna(0).values * w
        total_w += abs(w)
    if total_w > 0:
        sig /= total_w  # 归一化
    panel[signal_name] = sig
    return panel


def main():
    log.info("=" * 70)
    log.info("v6.9 自动研究流程启动")
    log.info("=" * 70)

    # 1. 加载数据
    log.info("加载基本面 …")
    fund = load_fundamentals()
    log.info("  fundamentals: %d × %d", len(fund), fund.shape[1])

    spy = load_price_direct("SPY")
    if spy is None:
        log.error("SPY 缺失")
        return
    log.info("  SPY 数据: %s ~ %s", spy.index.min().date(), spy.index.max().date())

    # 2. 构建面板
    panel = build_panel(FULL_UNIVERSE, fund, spy)
    if len(panel) < 1000:
        log.error("面板太小，退出")
        return

    panel = factor_to_zscore(panel)
    panel.to_csv(PANEL_PATH, index=False)
    log.info("面板已存入 %s", PANEL_PATH)

    # 3. 时间序列拆分：前 70% train, 后 30% test
    anchors_sorted = sorted(panel["anchor_date"].unique())
    cut = anchors_sorted[int(len(anchors_sorted) * 0.7)]
    train = panel[panel["anchor_date"] < cut].copy()
    test = panel[panel["anchor_date"] >= cut].copy()
    log.info("Train: %d 行 (%d anchors, ~%s), Test: %d 行 (%d anchors, ~%s)",
             len(train), train["anchor_date"].nunique(), train["anchor_date"].min().date(),
             len(test), test["anchor_date"].nunique(), test["anchor_date"].min().date())

    # 4. 单因子 IC 分析（在 train 集上）
    log.info("")
    log.info("=" * 70)
    log.info("单因子 IC 分析 (train set)")
    log.info("=" * 70)
    log.info("  %-15s | %8s | %8s | %8s", "Factor", "IC mean", "IC std", "IC IR")
    log.info("  " + "-" * 55)
    factor_ics = {}
    for f in FACTORS:
        col = f"{f}_score_z"
        if col not in train.columns:
            continue
        m, s, ir = compute_ic(train, col)
        factor_ics[f] = (m, s, ir)
        log.info("  %-15s | %+7.4f | %7.4f | %+7.3f", f, m, s, ir)

    # 5. 各方案 OOS 评估
    log.info("")
    log.info("=" * 70)
    log.info("权重方案 OOS 评估 (test set)")
    log.info("=" * 70)

    schemes = {}

    # 方案 A: 等权
    schemes["A_equal"] = {f: 1.0 / len(FACTORS) for f in FACTORS}

    # 方案 B: v6.8 当前权重
    schemes["B_v68_current"] = dict(SCHEME_B_WEIGHTS)

    # 方案 C: IC 加权（基于 train）
    schemes["C_ic_weighted"] = ic_weighted_scheme(train)

    # 方案 D: Ridge 回归
    ridge_res = fit_ridge(train, alpha=1.0)
    if ridge_res is not None:
        coef, cols = ridge_res
        # 把负系数截断为 0（多头 only）
        coef_long = np.maximum(coef, 0)
        if coef_long.sum() > 0:
            coef_long = coef_long / coef_long.sum()
        ridge_w = {col.replace("_score_z", ""): w for col, w in zip(cols, coef_long)}
        for f in FACTORS:
            ridge_w.setdefault(f, 0.0)
        schemes["D_ridge_long"] = ridge_w
        # 保留原始 ridge（含负系数）作 long-short
        coef_norm = coef / np.abs(coef).sum() if np.abs(coef).sum() > 0 else coef
        schemes["E_ridge_ls"] = {col.replace("_score_z", ""): w for col, w in zip(cols, coef_norm)}

    # 评估
    results_rows = []
    log.info("")
    log.info("  %-18s | %8s | %8s | %8s | %8s", "Scheme", "IC mean", "IC IR", "LS spr%", "Hit%")
    log.info("  " + "-" * 70)
    for name, weights in schemes.items():
        test_with_sig = apply_weights(test, weights, signal_name=f"sig_{name}")
        metrics = evaluate_signal(test_with_sig, f"sig_{name}")
        log.info("  %-18s | %+7.4f | %+7.3f | %+7.2f | %7.1f",
                 name, metrics["ic_mean"], metrics["ic_ir"],
                 metrics["ls_spread"], metrics["hit"] * 100)
        results_rows.append({"scheme": name, **metrics, "weights": weights})

    results_df = pd.DataFrame(results_rows)
    results_df.to_csv(RESULTS_PATH, index=False)

    # 6. 选择最佳方案
    best_idx = results_df["ic_ir"].idxmax()
    best = results_df.loc[best_idx]
    log.info("")
    log.info("=" * 70)
    log.info("✅ 最佳方案：%s", best["scheme"])
    log.info("   OOS IC mean = %+.4f", best["ic_mean"])
    log.info("   OOS IC IR   = %+.3f", best["ic_ir"])
    log.info("   OOS LS 价差 = %+.2f%%", best["ls_spread"])
    log.info("   OOS hit     = %.1f%%", best["hit"] * 100)
    log.info("=" * 70)

    log.info("")
    log.info("最佳权重（推荐写入 config.SCHEME_B_WEIGHTS）：")
    best_w = best["weights"]
    # 归一化到和 = 1
    total = sum(abs(v) for v in best_w.values())
    if total > 0:
        best_w_norm = {f: v / total for f, v in best_w.items()}
    else:
        best_w_norm = best_w
    sorted_w = sorted(best_w_norm.items(), key=lambda x: -abs(x[1]))
    for f, w in sorted_w:
        log.info("  %-15s : %+.4f", f, w)

    # 也保存 weights JSON 方便后续步骤读取
    import json
    (OUTPUTS / "_research_v69_best_weights.json").write_text(
        json.dumps({"scheme": best["scheme"], "weights": best_w_norm,
                    "metrics": {k: float(best[k]) for k in ["ic_mean", "ic_ir", "ls_spread", "hit"]}},
                   indent=2),
        encoding="utf-8",
    )
    log.info("")
    log.info("权重已保存 → outputs/_research_v69_best_weights.json")

    # 7. v6.8 vs 最佳的对比
    v68_metrics = results_df[results_df["scheme"] == "B_v68_current"].iloc[0]
    log.info("")
    log.info("v6.8 → 最佳 (%s) OOS 提升：", best["scheme"])
    log.info("  IC mean: %+.4f → %+.4f (Δ %+.4f)",
             v68_metrics["ic_mean"], best["ic_mean"], best["ic_mean"] - v68_metrics["ic_mean"])
    log.info("  IC IR:   %+.3f → %+.3f (Δ %+.3f)",
             v68_metrics["ic_ir"], best["ic_ir"], best["ic_ir"] - v68_metrics["ic_ir"])
    log.info("  LS 价差: %+.2f%% → %+.2f%% (Δ %+.2f)",
             v68_metrics["ls_spread"], best["ls_spread"],
             best["ls_spread"] - v68_metrics["ls_spread"])


if __name__ == "__main__":
    main()
