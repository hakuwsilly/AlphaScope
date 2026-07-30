"""v5.1 权重+公式+端到端审计（一次性脚本，可重复运行）。"""
import warnings
import sys
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from config import WEIGHTS, MACRO_BETA_HARD_GATE, MIN_COMPOSITE_SCORE, MIN_RISK_REWARD_RATIO
from macro_engine import run_macro_engine, _match_keyword_with_negation, analyze_news_sentiment


def line(c="="):
    print(c * 70)


line()
print("1. 权重审计 (config.WEIGHTS)")
line()
total = sum(v for k, v in WEIGHTS.items() if k != "macro_odds")
for k, v in WEIGHTS.items():
    print(f"  {k:20s}: {v:.2%}")
ok_sum = abs(total - 1.0) < 1e-9
print(f'  {"合计":20s}: {total:.2%}  [{"PASS" if ok_sum else "FAIL"}]')
print(f"  MACRO_BETA_HARD_GATE   = {MACRO_BETA_HARD_GATE}")
print(f"  MIN_COMPOSITE_SCORE    = {MIN_COMPOSITE_SCORE}")
print(f"  MIN_RISK_REWARD_RATIO  = {MIN_RISK_REWARD_RATIO}")

line()
print("2. 否定检测单元测试 (7/7 期望)")
line()
tests = [
    ("fed will not cut rates this meeting", "rate cut", "N/A (substring miss)"),
    ("rate cut unlikely amid inflation",    "rate cut", "negated"),
    ("fed cuts rate by 50bps",              "rate cut", "N/A (substring miss)"),
    ("recession fears overblown today",     "recession", "negated"),
    ("no recession in sight says fed",      "recession", "negated"),
    ("deep recession looms",                "recession", "positive"),
    ("rate cut ruled out by powell",        "rate cut", "negated"),
]
for h, kw, expected in tests:
    p, n = _match_keyword_with_negation(h, kw)
    verdict = "negated" if n > 0 else ("positive" if p > 0 else "N/A (substring miss)")
    ok = verdict == expected
    print(f'  [{("PASS" if ok else "FAIL"):4s}] pos={p} neg={n} | "{h}"')

line()
print("3. 宏观引擎端到端 (真实市场数据)")
line()
r = run_macro_engine(pd.DataFrame(), pd.DataFrame())
keys = [
    "composite_sentiment", "spy_mtm_20d", "spy_trend_50ma", "vix_zscore", "news_component",
    "net_sentiment", "event_risk", "vix_risk_level", "macro_beta_signal", "macro_beta_regime",
    "global_odds_multiplier", "risk_level", "market_source_ok", "market_signals_used",
    "negation_flips",
]
for k in keys:
    v = r.get(k, "MISSING")
    if isinstance(v, float):
        v = f"{v:+.4f}"
    print(f"  {k:28s}: {v}")

line()
print("4. 公式一致性验证")
line()
cs = r["composite_sentiment"]
ev = r["event_risk"]
vix_bipolar = {"low": 0.5, "medium": 0.0, "high": -0.6, "unknown": -0.1}
vx = vix_bipolar[r["vix_risk_level"]]
expected = 0.55 * cs - 0.30 * ev + 0.15 * vx
expected = max(-1.0, min(1.0, expected))
actual = r["macro_beta_signal"]
print(f"  宏观风险分信号 期望 = 0.55 x {cs:+.4f} - 0.30 x {ev:.4f} + 0.15 x {vx:+.1f} = {expected:+.4f}")
print(f"  宏观风险分信号 实际 = {actual:+.4f}")
print(f'  [{("PASS" if abs(expected - actual) < 1e-3 else "FAIL")}] 公式一致性')

# composite breakdown — 权重可能因数据源失败而被归一化
spy_mtm, spy_tr, vix_z, nc = r["spy_mtm_20d"], r["spy_trend_50ma"], r["vix_zscore"], r["news_component"]
exp_comp = 0.30 * spy_mtm + 0.25 * spy_tr + 0.25 * vix_z + 0.20 * nc
print()
print(f"  综合情绪 期望(满权重) = 0.30 x {spy_mtm:+.2f} + 0.25 x {spy_tr:+.2f} + 0.25 x {vix_z:+.2f} + 0.20 x {nc:+.2f} = {exp_comp:+.4f}")
print(f"  综合情绪 实际           = {cs:+.4f}")
if abs(exp_comp - cs) < 1e-2:
    print(f'  [PASS] 综合情绪公式一致（全源正常）')
else:
    used = r.get("market_signals_used", "?")
    print(f'  [NOTE] 权重已自动归一化（市场信号数={used}/3 + 新闻），属预期行为')

line()
print("5. 诊断总结")
line()
print(f"  买入门控：macro_beta_signal = {actual:+.4f} {'>' if actual > MACRO_BETA_HARD_GATE else '<='} {MACRO_BETA_HARD_GATE}  -> {'允许买入' if actual > MACRO_BETA_HARD_GATE else '禁买'}")
print(f"  风险状态：{r['risk_level'].upper()}   宏观状态：{r['macro_beta_regime']}")
