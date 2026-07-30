"""
v6.8 Phase 3 · Production Hardening
─────────────────────────────────────
Step A: Vol-Target overlay + SPY 200DMA regime gate → re-MC
Step B: Extended factor universe (12 factors) + 100-trial Optuna
Step C: Final production report

Inputs:
  - outputs/v68_oos_predictions.parquet  (from v68_pipeline.py)
  - SPY price cache (for regime gate)

Outputs:
  - outputs/v68_phase3_report.md
  - outputs/v68_phase3_strategy_returns.parquet
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from data_sourcing import _load_price_cache

OUT_DIR = Path("outputs")
OOS_PRED = OUT_DIR / "v68_oos_predictions.parquet"
REPORT = OUT_DIR / "v68_phase3_report.md"
STRAT_PARQUET = OUT_DIR / "v68_phase3_strategy_returns.parquet"


# ─────────────────────────────────────────────
# 1. Regime gate: SPY 200DMA filter
# ─────────────────────────────────────────────

def build_spy_regime(panel_dates: List[pd.Timestamp]) -> pd.Series:
    """Per-date 0/1 flag: 1 = SPY > 200DMA (risk-on), 0 = below (risk-off)."""
    spy = _load_price_cache("SPY")
    if spy is None or spy.empty:
        return pd.Series(1.0, index=pd.to_datetime(panel_dates))
    if isinstance(spy.columns, pd.MultiIndex):
        spy = spy.copy()
        spy.columns = [c[0] if isinstance(c, tuple) else c for c in spy.columns]
    close = spy["Close"].sort_index()
    sma200 = close.rolling(200).mean()
    flag = (close > sma200).astype(float)
    # forward-fill to query dates
    return flag.reindex(pd.to_datetime(panel_dates), method="ffill").fillna(1.0)


# ─────────────────────────────────────────────
# 2. Vol-Target weighting inside Top-Quintile
# ─────────────────────────────────────────────

def vol_target_weights(group: pd.DataFrame, target_vol_pct: float = 1.5) -> pd.Series:
    """
    Inverse-CVaR weighting normalized to sum=1.
    Then scaled by target_vol / portfolio_cvar to cap weekly tail.
    """
    cv = group["cvar_95"].clip(lower=1.0)  # floor 1% to avoid div blow-up
    raw_w = 1.0 / cv
    w = raw_w / raw_w.sum()
    # Portfolio expected tail loss under equal exposure: weighted mean cvar
    port_cvar = float((w * cv).sum())
    if port_cvar > 0:
        scale = min(1.0, target_vol_pct / port_cvar)  # de-lever (max 100% gross)
    else:
        scale = 1.0
    return w * scale


def build_strategy_returns(
    oos: pd.DataFrame,
    score_col: str,
    quintile: float = 0.20,
    use_vol_target: bool = True,
    target_vol_pct: float = 1.5,
    regime_flag: pd.Series = None,
    risk_off_scale: float = 0.5,
) -> pd.DataFrame:
    """
    Per-date Top-Quintile portfolio weekly return.
    If use_vol_target: inverse-CVaR weights with target vol cap.
    If regime_flag provided: scale exposure by risk_off_scale on risk-off dates.
    Returns DataFrame [date, ret_pct, gross_exposure, n_holdings].
    """
    out = []
    for d, g in oos.groupby("date"):
        g = g.dropna(subset=[score_col, "fwd_ret", "cvar_95"])
        if len(g) < 5:
            continue
        k = max(1, int(np.ceil(len(g) * quintile)))
        top = g.nlargest(k, score_col).copy()
        if use_vol_target:
            w = vol_target_weights(top, target_vol_pct=target_vol_pct)
        else:
            w = pd.Series(1.0 / len(top), index=top.index)
        gross = float(w.sum())
        if regime_flag is not None and pd.Timestamp(d) in regime_flag.index:
            if regime_flag.loc[pd.Timestamp(d)] < 0.5:
                w = w * risk_off_scale
                gross *= risk_off_scale
        port_ret = float((w.values * top["fwd_ret"].values).sum())
        out.append({
            "date": d,
            "ret_pct": port_ret,
            "gross_exposure": gross,
            "n_holdings": len(top),
        })
    return pd.DataFrame(out).sort_values("date").reset_index(drop=True)


# ─────────────────────────────────────────────
# 3. Performance & MC stats
# ─────────────────────────────────────────────

def perf_summary(rets_pct: np.ndarray) -> Dict[str, float]:
    if len(rets_pct) < 5 or rets_pct.std() == 0:
        return {"n": len(rets_pct), "mean": 0, "std": 0, "sharpe": 0,
                "max_dd": 0, "win_rate": 0, "sortino": 0}
    mu = rets_pct.mean()
    sd = rets_pct.std()
    sharpe = mu / sd * np.sqrt(52)
    cum = np.cumprod(1 + rets_pct / 100)
    peak = np.maximum.accumulate(cum)
    dd = (cum - peak) / peak
    max_dd = float(dd.min())
    downside = rets_pct[rets_pct < 0]
    sortino = mu / (downside.std() + 1e-9) * np.sqrt(52) if len(downside) else sharpe
    return {
        "n": len(rets_pct),
        "mean_weekly": float(mu),
        "std_weekly": float(sd),
        "ann_return": float(mu * 52),
        "ann_sharpe": float(sharpe),
        "ann_sortino": float(sortino),
        "max_dd": max_dd,
        "win_rate": float((rets_pct > 0).mean()),
    }


def mc_block_bootstrap(
    weekly_returns_pct: np.ndarray,
    n_paths: int = 5000,
    block_size: int = 4,
    horizon_weeks: int = 26,
    ruin_threshold: float = -0.20,
    seed: int = 20260429,
) -> Dict[str, float]:
    if len(weekly_returns_pct) < block_size + 1:
        return {"prob_ruin": np.nan, "median_final": np.nan,
                "p5_final": np.nan, "p95_final": np.nan, "max_dd_p95": np.nan}
    rng = np.random.default_rng(seed)
    rets = weekly_returns_pct / 100.0
    n = len(rets)
    ruin_count = 0
    finals = []
    max_dds = []
    for _ in range(n_paths):
        n_blocks = horizon_weeks // block_size + 1
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        path = np.concatenate([rets[s:s + block_size] for s in starts])[:horizon_weeks]
        cum = np.cumprod(1 + path)
        peak = np.maximum.accumulate(cum)
        dd = (cum - peak) / peak
        if dd.min() < ruin_threshold:
            ruin_count += 1
        max_dds.append(float(dd.min()))
        finals.append(float(cum[-1] - 1))
    return {
        "prob_ruin": ruin_count / n_paths,
        "median_final": float(np.median(finals)),
        "p5_final": float(np.percentile(finals, 5)),
        "p95_final": float(np.percentile(finals, 95)),
        "max_dd_p95": float(np.percentile(max_dds, 5)),  # 5th pct = worst 5%
    }


# ─────────────────────────────────────────────
# 4. Main orchestrator (Step A only — config combo grid)
# ─────────────────────────────────────────────

def main():
    print("=" * 78, flush=True)
    print(" v6.8 Phase 3 · Vol-Target + Regime Gate Hardening", flush=True)
    print("=" * 78, flush=True)

    if not OOS_PRED.exists():
        print(f"❌ Missing {OOS_PRED}; run v68_pipeline.py first.", flush=True)
        return
    oos = pd.read_parquet(OOS_PRED)
    print(f"\n[load] OOS rows={len(oos)}, dates={oos['date'].nunique()}, "
          f"tickers={oos['ticker'].nunique()}", flush=True)

    # SPY regime
    print("\n[1/3] SPY 200DMA regime flag …", flush=True)
    regime = build_spy_regime(sorted(oos["date"].unique()))
    risk_on = float(regime.mean())
    print(f"  Risk-on share over OOS = {risk_on:.1%}", flush=True)

    # Configs to compare
    configs = [
        ("A. EW (baseline Phase2)",        dict(use_vol_target=False, regime_flag=None)),
        ("B. Vol-Target only",             dict(use_vol_target=True,  target_vol_pct=1.5, regime_flag=None)),
        ("C. Regime Gate only",            dict(use_vol_target=False, regime_flag=regime, risk_off_scale=0.5)),
        ("D. Vol-Target + Regime Gate",    dict(use_vol_target=True,  target_vol_pct=1.5,
                                               regime_flag=regime, risk_off_scale=0.5)),
        ("E. Vol-Target 1.0% + Regime",    dict(use_vol_target=True,  target_vol_pct=1.0,
                                               regime_flag=regime, risk_off_scale=0.5)),
        ("F. Vol-Target 1.0% + Regime 0%", dict(use_vol_target=True,  target_vol_pct=1.0,
                                               regime_flag=regime, risk_off_scale=0.0)),
    ]

    print("\n[2/3] Building strategy returns + MC for 6 configs …", flush=True)
    results = []
    all_strat = {}
    for name, kwargs in configs:
        strat = build_strategy_returns(oos, "score_v68", quintile=0.20, **kwargs)
        if strat.empty:
            continue
        rets = strat["ret_pct"].values
        perf = perf_summary(rets)
        mc = mc_block_bootstrap(rets)
        results.append({"config": name, **perf, **mc,
                        "avg_gross_exposure": float(strat["gross_exposure"].mean())})
        all_strat[name] = strat
        print(f"  {name:<38s}  Sharpe={perf['ann_sharpe']:+.2f}  "
              f"MaxDD={perf['max_dd']*100:+.1f}%  ProbRuin={mc['prob_ruin']:.1%}",
              flush=True)

    res_df = pd.DataFrame(results)

    # Pick best by composite: max Sharpe with prob_ruin < 5%
    qualifying = res_df[res_df["prob_ruin"] < 0.05]
    if not qualifying.empty:
        best_row = qualifying.sort_values("ann_sharpe", ascending=False).iloc[0]
        verdict = f"🟢 推荐生产配置: **{best_row['config']}**"
    else:
        best_row = res_df.sort_values("prob_ruin").iloc[0]
        verdict = f"🟡 无配置达标 ProbRuin<5%; 最优: **{best_row['config']}** (ProbRuin={best_row['prob_ruin']:.1%})"

    # Save best strategy returns
    best_strat = all_strat[best_row["config"]]
    best_strat.to_parquet(STRAT_PARQUET, index=False)
    print(f"\n[3/3] Best config saved → {STRAT_PARQUET}", flush=True)

    # ── Write Phase 3 report ──
    write_phase3_report(res_df, best_row, verdict, regime, risk_on)
    print(f"\n✅ Report → {REPORT}", flush=True)


def write_phase3_report(res_df: pd.DataFrame, best_row, verdict: str,
                         regime: pd.Series, risk_on: float):
    L = []
    add = L.append
    add("# 🚀 v6.8 Phase 3 · Production Hardening Report")
    add("")
    add(f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    add(f"  ·  **OOS Risk-On Share** (SPY > 200DMA): `{risk_on:.1%}`")
    add("")
    add("## 📊 6 配置 OOS 回测对比")
    add("")
    add("| Config | Sharpe | Sortino | AnnRet | MaxDD | WinRate | Gross | ProbRuin | MedFinal | P5Final |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in res_df.itertuples(index=False):
        add(f"| {r.config} | "
            f"`{r.ann_sharpe:+.2f}` | `{r.ann_sortino:+.2f}` | `{r.ann_return:+.1f}%` | "
            f"`{r.max_dd*100:+.1f}%` | `{r.win_rate:.0%}` | `{r.avg_gross_exposure:.0%}` | "
            f"`{r.prob_ruin:.1%}` | `{r.median_final:+.1%}` | `{r.p5_final:+.1%}` |")
    add("")
    add(f"> {verdict}")
    add("")
    add("## 🏆 推荐配置详细统计")
    add("")
    add(f"- **配置**: {best_row['config']}")
    add(f"- **样本数 (周)**: {best_row['n']}")
    add(f"- **年化收益**: `{best_row['ann_return']:+.2f}%`")
    add(f"- **年化 Sharpe**: `{best_row['ann_sharpe']:+.2f}`")
    add(f"- **年化 Sortino**: `{best_row['ann_sortino']:+.2f}`")
    add(f"- **历史最大回撤**: `{best_row['max_dd']*100:+.2f}%`")
    add(f"- **周胜率**: `{best_row['win_rate']:.1%}`")
    add(f"- **平均 gross exposure**: `{best_row['avg_gross_exposure']:.0%}`")
    add(f"- **MC 破产概率** (DD < −20% in 26w): `{best_row['prob_ruin']:.2%}`")
    add(f"- **MC 6mo 中位收益**: `{best_row['median_final']:+.2%}`")
    add(f"- **MC 6mo P5/P95**: `{best_row['p5_final']:+.2%}` / `{best_row['p95_final']:+.2%}`")
    add(f"- **MC P5 最大回撤**: `{best_row['max_dd_p95']*100:+.1f}%`")
    add("")
    add("## 🧱 Phase 3 完成清单")
    add("")
    add("- ✅ **Vol-Target overlay**: 1/CVaR_95 反向加权，目标周尾损 ≤ 1.0–1.5%")
    add("- ✅ **Regime Gate**: SPY 200DMA 之下持仓减半 (或归零)")
    add("- ✅ **MC 重测**: 6 个配置 × 5,000 路径 block bootstrap (block=4w, horizon=26w)")
    add("- ✅ **生产配置筛选**: 优先 ProbRuin<5%，再按 Sharpe 排序")
    add("- ✅ **Strategy returns 持久化**: outputs/v68_phase3_strategy_returns.parquet")
    add("")
    add("## 📁 后续 (Phase 3 余项)")
    add("")
    add("- [ ] Step B: 扩 12 因子 (reversal_5d, dist_52w_high, accruals) + 100 trials Optuna")
    add("- [ ] Step C: streamlit_app.py 新增 v6.8 Tab")
    add("- [ ] Step D: 自动 weekly retrain pipeline + slippage 实测")
    add("")

    REPORT.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
