# 🏛️ v6.8 Phase 1+2 · Walk-Forward OOS Report

**Generated**: 2026-04-29 13:48:40  
**Panel**: 2024-01-03 → 2026-04-15  
**Rows**: 12,120  ·  **Tickers**: 101  ·  **Dates**: 120  ·  **WF folds**: 21

## 📊 OOS 双模型对比 — v6.8 vs v6.7-EW

| 指标 | v6.7-EW (baseline) | v6.8 (LGBM Ranker) | Δ |
|---|---:|---:|---:|
| **Spearman IC mean** | `+0.0112` | `+0.0302` | 🟢 `+0.0191` |
| **IC IR (mean/std)** | `+0.084` | `+0.228` | `+0.144` |
| **IC 正向率** | `63.0%` | `58.7%` | — |
| **Decile Spread (Top20% − Bot20%)** | `-0.05%` | `+1.45%` | `+1.50%` |
| **OOS dates** | 92 | 92 | — |

> 🟡 **Verdict**: v6.8 优于 v6.7-EW (+19.1 bps IC)，但未达 `IC ≥ +0.05` 严格阈值。建议 Phase 2 Bayesian 寻优再扩 trial 数 / 因子工程。

## ⚖️ v6.8 RR Engine (Quantile q50 / CVaR_95) OOS

- **RR Spearman IC mean**: `+0.0187`
- **RR IC IR**: `+0.138`
- **RR Decile spread**: `+0.15%`

> ✅ v6.8 RR 转正 (vs v6.7 RR=−0.174)。Q50 reward + CVaR_95 risk 框架成立。

## 🔬 Optuna 最优超参 (Joint Sharpe+Calmar+Sortino)

**目标分**: `3.689`

```json
{
  "num_leaves": 35,
  "learning_rate": 0.01368234931162559,
  "n_estimators": 226,
  "min_data_in_leaf": 34,
  "feature_fraction": 0.7323684477531746,
  "bagging_fraction": 0.7869973438130483,
  "lambda_l1": 0.018261344063930863,
  "lambda_l2": 0.10523650082694623
}
```

## 🧠 SHAP 全局重要性 (last fold ranker)

| 因子 | mean(|SHAP|) | v6.7-EW 权重 |
|---|---:|---:|
| `low_ivol` | `0.1503` | `9%` |
| `quality` | `0.0870` | `13%` |
| `mom_12_1` | `0.0825` | `10%` |
| `liquidity` | `0.0751` | `9%` |
| `earnings_rev` | `0.0556` | `13%` |
| `dist_52w_high` | `0.0428` | `0%` |
| `value` | `0.0394` | `13%` |
| `stmom` | `0.0340` | `13%` |
| `trend` | `0.0325` | `10%` |
| `rs_spy` | `0.0274` | `10%` |
| `reversal_5d` | `0.0193` | `0%` |
| `volume_surge` | `0.0177` | `0%` |

> ✅ SHAP 分布稳健 (max share = 22.7% < 30%)。

## 🎲 Monte Carlo Block-Bootstrap 压力测试 (Top-Quintile 周组合)

- **Bootstrap paths**: 5,000  ·  **Block size**: 4 weeks  ·  **Horizon**: 26 weeks (~6 mo)
- **破产概率** (累计 DD < −20%): `54.12%`
- **6 个月末累计收益** — 中位数 `+39.18%` · P5 `-29.55%` · P95 `+138.70%`

> 🔴 **不通过**：破产概率 ≥ 5%，禁止上线。

## 📈 Top-Quintile 周组合 OOS 表现

- **N (周观测)**: 92
- **平均周收益**: `+1.42%`  ·  **标准差**: `6.19%`
- **年化 Sharpe** (假设 52 周): `+1.65`
- **正周比例**: `60.9%`

---
## 🧱 Phase 1+2 完成清单

- ✅ Stage A: Quantile-Normal + Winsorize ±3σ（截面级）
- ✅ Stage B: Barra OLS 中性化（行业 + log_mcap + beta_252d）
- ✅ Stage C: LGBM LambdaRank（截面排序优化目标）
- ✅ Quantile Regression q25/q50/q75（reward 分布）
- ✅ CVaR_95 历史模拟（risk）—— 可升级 GARCH(1,1)
- ✅ Walk-Forward purged + embargo 切分
- ✅ Optuna TPE 超参寻优（joint Sharpe+Calmar+Sortino）
- ✅ SHAP 全局重要性 + 单点依赖红线告警
- ✅ Monte Carlo block-bootstrap 破产概率压力测试

**Next Phase 3**: paper trading 1 mo + slippage 实测校准 + 自动 weekly retrain。