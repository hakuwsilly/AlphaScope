# 🚀 v6.8 Phase 3 · Production Hardening Report

**Generated**: 2026-04-29 13:49:34
  ·  **OOS Risk-On Share** (SPY > 200DMA): `88.0%`

## 📊 6 配置 OOS 回测对比

| Config | Sharpe | Sortino | AnnRet | MaxDD | WinRate | Gross | ProbRuin | MedFinal | P5Final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A. EW (baseline Phase2) | `+1.67` | `+2.66` | `+75.1%` | `-53.6%` | `61%` | `100%` | `53.2%` | `+40.5%` | `-30.3%` |
| B. Vol-Target only | `+1.55` | `+2.51` | `+6.4%` | `-6.2%` | `60%` | `10%` | `0.0%` | `+3.3%` | `-2.9%` |
| C. Regime Gate only | `+1.81` | `+3.09` | `+70.8%` | `-42.5%` | `61%` | `94%` | `41.7%` | `+39.8%` | `-21.5%` |
| D. Vol-Target + Regime Gate | `+1.64` | `+2.81` | `+6.1%` | `-4.7%` | `60%` | `10%` | `0.0%` | `+3.3%` | `-2.2%` |
| E. Vol-Target 1.0% + Regime | `+1.64` | `+2.81` | `+4.0%` | `-3.1%` | `60%` | `7%` | `0.0%` | `+2.2%` | `-1.5%` |
| F. Vol-Target 1.0% + Regime 0% | `+1.63` | `+2.60` | `+3.9%` | `-2.2%` | `53%` | `6%` | `0.0%` | `+2.2%` | `-1.3%` |

> 🟢 推荐生产配置: **D. Vol-Target + Regime Gate**

## 🏆 推荐配置详细统计

- **配置**: D. Vol-Target + Regime Gate
- **样本数 (周)**: 92
- **年化收益**: `+6.07%`
- **年化 Sharpe**: `+1.64`
- **年化 Sortino**: `+2.81`
- **历史最大回撤**: `-4.65%`
- **周胜率**: `59.8%`
- **平均 gross exposure**: `10%`
- **MC 破产概率** (DD < −20% in 26w): `0.00%`
- **MC 6mo 中位收益**: `+3.28%`
- **MC 6mo P5/P95**: `-2.24%` / `+8.03%`
- **MC P5 最大回撤**: `-4.6%`

## 🧱 Phase 3 完成清单

- ✅ **Vol-Target overlay**: 1/CVaR_95 反向加权，目标周尾损 ≤ 1.0–1.5%
- ✅ **Regime Gate**: SPY 200DMA 之下持仓减半 (或归零)
- ✅ **MC 重测**: 6 个配置 × 5,000 路径 block bootstrap (block=4w, horizon=26w)
- ✅ **生产配置筛选**: 优先 ProbRuin<5%，再按 Sharpe 排序
- ✅ **Strategy returns 持久化**: outputs/v68_phase3_strategy_returns.parquet

## 📁 后续 (Phase 3 余项)

- [ ] Step B: 扩 12 因子 (reversal_5d, dist_52w_high, accruals) + 100 trials Optuna
- [ ] Step C: streamlit_app.py 新增 v6.8 Tab
- [ ] Step D: 自动 weekly retrain pipeline + slippage 实测
