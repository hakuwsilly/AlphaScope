<div align="center">

# 📈 AlphaScope

### AI Supply-Chain · Next-Day Momentum Screener

**A quant-grade screening engine that hunts US-equity AI supply-chain names with strong next-day upside potential — powered by academic factor models, machine learning, a macro-sentiment engine, and institutional-style risk/reward filtering.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data](https://img.shields.io/badge/Data-yfinance-purple.svg)](https://github.com/ranaroussi/yfinance)

[English](#-overview) · [中文说明](#-中文说明)

</div>

---

## ✨ Overview

**AlphaScope** ranks a curated universe of **~100 US-listed AI supply-chain companies** (chips, foundries, HBM memory, servers, data-center power & cooling, EDA tools, models & platforms, edge computing) and surfaces the names with the strongest short-term / next-day momentum potential.

It combines four independent engines into a single, explainable score:

| Engine | What it does |
| :-- | :-- |
| 🧮 **Multi-Factor Scoring** | 8 peer-reviewed factors (momentum, quality, low-vol, trend, liquidity…) with industry-neutral z-scores |
| 🤖 **ML Prediction** | Gradient-boosted panel model with walk-forward cross-validation & confidence intervals |
| 🌐 **Macro Engine** | News-sentiment + VIX/SPY volatility fallback + event proximity (FOMC / CPI) gating |
| ⚖️ **Risk / Reward Filter** | Institutional-style ATR / EWMA-σ stops, Fibonacci targets, RR-ratio gate |

Everything runs locally — no paid data feeds required. Results are viewable in a rich **Streamlit web dashboard** or exported to CSV.

> ⚠️ **Disclaimer:** AlphaScope is a research & educational tool. It does **not** constitute financial advice. Markets are risky; always do your own due diligence.
>
> <img width="1899" height="868" alt="image" src="https://github.com/user-attachments/assets/fe5a8397-add5-441b-a5a0-bd5d63470277" />


---

## 🚀 Key Features

- **~100-stock AI supply-chain universe** across 5 categories, fully configurable in [`config.py`](config.py).
- **8-factor academic scoring model** — Jegadeesh & Titman momentum, Novy-Marx/AQR quality, Ang et al. low-IVOL, George & Hwang 52-week-high trend, Amihud liquidity, and more.
- **Machine-learning next-day return prediction** with sample-decay weighting, cross-sectional demeaning, and 95% confidence intervals.
- **Macro-sentiment engine** with automatic VIX/SPY volatility fallback when news is sparse, plus FOMC/CPI event-proximity gating.
- **Institutional risk/reward filter** — dynamic ATR multipliers, EWMA-σ predictive stops, Fibonacci-extension targets, and a hard RR-ratio gate.
- **Portfolio tracker** with multi-signal exit logic (Citadel-style confirmation, Two-Sigma signal half-life, Chandelier trailing stops).
- **Bilingual Streamlit dashboard** (EN/中文) with light/dark themes, per-sector filtering, and interactive prediction charts.
- **Disk caching** to respect Yahoo Finance rate limits.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A[config.py<br/>~100-stock AI universe + params] --> B[data_sourcing.py<br/>yfinance prices + fundamentals + news]
    B --> C[macro_engine.py<br/>sentiment / VIX fallback / event gating]
    B --> D[scoring.py<br/>8-factor industry-neutral z-scores]
    B --> E[ml_model.py<br/>gradient-boosted panel prediction]
    D --> F[risk_reward.py<br/>ATR / EWMA-σ stops · Fib targets · RR gate]
    E --> F
    C --> F
    F --> G[main.py<br/>orchestrator + ranking + CSV export]
    F --> H[streamlit_app.py<br/>interactive web dashboard]
    G --> I[portfolio.py<br/>holdings tracking + exit signals]
```

---

## 📦 Installation

**Requirements:** Python 3.10+

```bash
# 1. Clone
git clone https://github.com/hakuwsilly/AlphaScope.git
cd AlphaScope

# 2. (Recommended) create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🖥️ Usage

### Option A — Web Dashboard (recommended)

```bash
python -m streamlit run streamlit_app.py
```
Then open <http://localhost:8501>. Windows users can simply double-click **`run_web.bat`**.

### Option B — Command Line

```bash
python main.py                 # run the screener with the default universe
python main.py --export        # export results to outputs/screening_result_*.csv
python main.py --top 10        # show only the top 10 ranked names
python main.py --export --top 20
```
Windows users can double-click **`run_screener.bat`**.

---

## 📁 Project Structure

```
AlphaScope/
├── main.py              # Orchestrator / CLI entry point
├── streamlit_app.py     # Interactive web dashboard (EN/中文)
├── config.py            # AI universe, factor weights, thresholds
├── data_sourcing.py     # yfinance prices/fundamentals + news scraping + cache
├── scoring.py           # 8-factor academic scoring system
├── ml_model.py          # Gradient-boosted panel prediction model
├── macro_engine.py      # Macro sentiment + VIX/SPY fallback + event gating
├── risk_reward.py       # ATR/EWMA-σ stops, Fibonacci targets, RR gate
├── portfolio.py         # Holdings tracker + multi-signal exit logic
├── requirements.txt
├── run_web.bat          # One-click launch (Windows) — web UI
├── run_screener.bat     # One-click launch (Windows) — CLI
├── scripts/             # Self-check & audit utilities
└── outputs/             # Backtest reports + exported screening results
```

---

## 🧪 Methodology Notes

- **Factor weights** live in `SCHEME_B_WEIGHTS` inside [`config.py`](config.py) and are the single source of truth for the scoring pipeline.
- Raw factors are **winsorized (±3σ) → industry-neutralized → z-scored → weighted** into a 0–100 composite.
- The ML model uses a **single panel (all-tickers) gradient-boosted regressor** with `ticker_id` / `sector_id` categoricals and walk-forward expanding-window CV for IC / directional-accuracy diagnostics.
- The macro engine **degrades gracefully**: if news collection fails, it falls back to VIX and S&P 500 realized volatility to infer the market regime.

---

## 🗺️ Version Management

This repository doubles as the version-control home for the project. Development history, backtest reports, and research experiments live under `outputs/` and the `v68_*` / `_research_*` modules. Contributions and issues are welcome — open a PR or an issue on GitHub.

---

## 📄 License

Released under the [MIT License](LICENSE). © 2026 hakuwsilly.

---
---

<a name="-中文说明"></a>

## 🀄 中文说明

**AlphaScope** 是一个面向美股 **AI 产业链（约 100 只标的）** 的量化选股引擎，用于挖掘**次日/短期**具有强上涨潜力的股票。它把四个独立引擎融合成一个可解释的综合评分：

| 引擎 | 作用 |
| :-- | :-- |
| 🧮 **多因子评分** | 8 个学术因子（动量、质量、低波动、趋势、流动性…），行业中性化 z-score |
| 🤖 **机器学习预测** | 梯度提升面板模型，walk-forward 交叉验证 + 置信区间 |
| 🌐 **宏观引擎** | 新闻情绪 + VIX/SPY 波动率回退 + FOMC/CPI 事件临近门控 |
| ⚖️ **风险回报过滤** | 机构风格 ATR/EWMA-σ 止损、斐波那契目标、RR 比率门控 |

全程**本地运行，无需付费数据源**。结果可在 **Streamlit 网页看板**中查看，或导出 CSV。

> ⚠️ **免责声明：** 本项目仅供研究与学习，**不构成任何投资建议**。股市有风险，投资需谨慎。

### 安装

```bash
git clone https://github.com/hakuwsilly/AlphaScope.git
cd AlphaScope
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 使用

**网页看板（推荐）** — 运行后打开 <http://localhost:8501>，Windows 可直接双击 `run_web.bat`：

```bash
python -m streamlit run streamlit_app.py
```

**命令行** — Windows 可直接双击 `run_screener.bat`：

```bash
python main.py                 # 使用默认股票池运行筛选
python main.py --export        # 导出结果到 CSV
python main.py --top 10        # 只显示前 10 名
```

### 核心特性

- **约 100 只 AI 产业链股票池**，五大类别（算力/芯片、云/数据中心、模型/平台、垂直应用、边缘计算），可在 [`config.py`](config.py) 自由配置。
- **8 因子学术评分模型**：动量、质量、低特质波动、52 周高趋势、流动性等。
- **机器学习次日收益预测**：样本衰减加权 + 截面去均值 + 95% 置信区间。
- **宏观情绪引擎**：新闻不足时自动回退 VIX/SPY 波动率，FOMC/CPI 事件临近门控。
- **机构级风险回报过滤**：动态 ATR、EWMA-σ 预测止损、斐波那契目标、RR 硬门控。
- **持仓跟踪器**：多信号退出逻辑（Citadel 确认、Two-Sigma 信号半衰期、Chandelier 移动止损）。
- **中英文双语看板**，支持亮/暗主题、按板块筛选、交互式预测图表。

</div>
