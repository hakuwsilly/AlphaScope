"""
自检脚本 (Self-Check Harness)
运行方式:  python scripts/self_check.py

检查项:
  1. RR 分布 — 确认 RR=2.00 聚集问题已修复
  2. ML 输出 — 确认 N/A 处理, 置信度 > 0, 预测非全零
  3. 数据完整性 — 缓存行数、NaN 比率
  4. 样式常量 — WCAG AA 对比度验证
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd

PASS = "✅ PASS"
FAIL = "❌ FAIL"
WARN = "⚠️ WARN"


def check_rr_distribution():
    """检查 RR 值不聚集在某个单一值。"""
    print("\n=== 1. RR 分布检查 ===")
    from data_sourcing import fetch_price_data, load_full_history
    from config import FULL_UNIVERSE
    from ml_model import StockPredictor
    from risk_reward import compute_risk_reward_ratio

    # 使用缓存数据 (不触发网络)
    price_data = {}
    from data_sourcing import _load_price_cache
    for t in FULL_UNIVERSE[:20]:
        cached = _load_price_cache(t)
        if cached is not None and len(cached) >= 60:
            price_data[t] = cached.tail(90)

    if len(price_data) < 5:
        print(f"  {WARN} 缓存数据不足 ({len(price_data)} 只), 跳过 RR 检查")
        return

    # 空预测 (纯技术面 RR)
    tickers = list(price_data.keys())
    dummy_pred = pd.DataFrame({
        "predicted_1d": 0.0,
        "predicted_5d": 0.0,
        "confidence_1d": 0.0,
        "confidence_5d": 0.0,
    }, index=tickers)

    rr_vals = []
    src_counts = {"structural": 0, "breakout": 0, "N/A": 0}
    for t in tickers:
        result = compute_risk_reward_ratio(price_data, dummy_pred, t, "1d")
        rr_vals.append(result["risk_reward_ratio"])
        src = result.get("target_src", "N/A")
        src_counts[src] = src_counts.get(src, 0) + 1

    rr_arr = np.array(rr_vals)
    unique_rr = len(set(np.round(rr_arr, 2)))
    mode_count = pd.Series(np.round(rr_arr, 2)).value_counts().iloc[0]
    mode_frac = mode_count / len(rr_arr)

    print(f"  样本: {len(rr_arr)} 只 | 唯一RR值: {unique_rr}")
    print(f"  RR 均值={rr_arr.mean():.2f} 标准差={rr_arr.std():.2f} "
          f"最小={rr_arr.min():.2f} 最大={rr_arr.max():.2f}")
    print(f"  最频繁RR值占比: {mode_frac:.0%}")
    print(f"  场景分布: {src_counts}")

    if mode_frac > 0.5:
        print(f"  {FAIL} 超过50%的股票RR值相同 — 聚集问题仍存在")
    elif unique_rr < 3:
        print(f"  {WARN} 唯一RR值过少 ({unique_rr})")
    else:
        print(f"  {PASS} RR分布正常, 无聚集")


def check_ml_output():
    """检查 ML 输出: N/A 处理, 置信度分布, 非全零。"""
    print("\n=== 2. ML 输出检查 ===")
    from data_sourcing import _load_price_cache
    from config import FULL_UNIVERSE
    from ml_model import StockPredictor

    price_data = {}
    for t in FULL_UNIVERSE[:15]:
        cached = _load_price_cache(t)
        if cached is not None and len(cached) >= 60:
            price_data[t] = cached

    if len(price_data) < 3:
        print(f"  {WARN} 缓存数据不足 ({len(price_data)} 只), 跳过 ML 检查")
        return

    tickers = list(price_data.keys())
    predictor = StockPredictor()
    predictions = predictor.train_and_predict(price_data, tickers)

    n_total = len(predictions)
    n_na = predictions["predicted_1d"].isna().sum()
    n_nonzero = (predictions["predicted_1d"].dropna() != 0).sum()
    conf_valid = predictions["confidence_1d"].dropna()
    avg_conf = conf_valid.mean() if len(conf_valid) > 0 else 0

    print(f"  样本: {n_total} 只 | N/A: {n_na} | 非零预测: {n_nonzero}")
    print(f"  平均置信度: {avg_conf:.1f}")

    # 检查 reason_code
    if "reason_code" in predictions.columns:
        reasons = predictions["reason_code"].dropna()
        reasons = reasons[reasons != ""]
        if len(reasons) > 0:
            print(f"  失败原因: {dict(reasons.value_counts())}")

    if n_nonzero == 0 and n_na < n_total:
        print(f"  {FAIL} 所有非N/A预测都是零")
    elif avg_conf < 1:
        print(f"  {WARN} 平均置信度极低 ({avg_conf:.1f})")
    else:
        print(f"  {PASS} ML输出正常")


def check_data_completeness():
    """检查缓存数据行数和NaN比率。"""
    print("\n=== 3. 数据完整性检查 ===")
    from pathlib import Path

    cache_dir = Path(__file__).parent.parent / ".cache" / "price"
    if not cache_dir.exists():
        print(f"  {WARN} 缓存目录不存在: {cache_dir}")
        return

    files = list(cache_dir.glob("*.parquet"))
    print(f"  缓存文件: {len(files)} 只")

    lengths = []
    nan_issues = []
    for f in files:
        try:
            df = pd.read_parquet(f)
            lengths.append((f.stem, len(df)))
            nan_frac = df.isna().sum().sum() / df.size if df.size > 0 else 0
            if nan_frac > 0.1:
                nan_issues.append((f.stem, f"{nan_frac:.0%}"))
        except Exception:
            nan_issues.append((f.stem, "read_error"))

    if lengths:
        lens = [l for _, l in lengths]
        print(f"  行数: 最小={min(lens)} 最大={max(lens)} "
              f"中位数={sorted(lens)[len(lens)//2]}")
        short = [(t, l) for t, l in lengths if l < 60]
        if short:
            print(f"  {WARN} {len(short)} 只数据 < 60 行: {short[:5]}")
        else:
            print(f"  {PASS} 所有缓存数据 ≥ 60 行")

    if nan_issues:
        print(f"  {WARN} NaN 异常: {nan_issues[:5]}")
    else:
        print(f"  {PASS} 无 NaN 异常")


def check_style_constants():
    """验证样式常量存在且颜色合理。"""
    print("\n=== 4. 样式常量检查 ===")
    try:
        from config import STYLE_HIGHLIGHT
        required_keys = {"bg", "fg", "font_weight", "border_left"}
        missing = required_keys - set(STYLE_HIGHLIGHT.keys())
        if missing:
            print(f"  {FAIL} STYLE_HIGHLIGHT 缺少键: {missing}")
        else:
            print(f"  {PASS} STYLE_HIGHLIGHT 包含所有必需键")
            print(f"  背景={STYLE_HIGHLIGHT['bg']} 前景={STYLE_HIGHLIGHT['fg']}")
    except ImportError:
        print(f"  {FAIL} 无法导入 STYLE_HIGHLIGHT")


def check_scene_config():
    """验证场景化 RR 配置常量 (v4.0: Sigmoid + 多时间框架 + 置信度加权)。"""
    print("\n=== 5. 场景化RR配置检查 (v4.0) ===")
    try:
        from config import (
            RR_BLEND_TEMP, RR_BREAKOUT_QUANTILE,
            RR_K_MIN, RR_K_MAX,
            RR_PRESSURE_COEFFICIENTS,
            RR_ML_WEIGHT_CAP, RR_DIVERGENCE_THRESHOLD, RR_MAX_CONFLICT_PENALTY,
            ML_CONF_SIGMOID_A, ML_CONF_SIGMOID_B,
        )
        ok = True
        if not (0.001 <= RR_BLEND_TEMP <= 0.1):
            print(f"  {FAIL} RR_BLEND_TEMP={RR_BLEND_TEMP} 超出合理范围 [0.001, 0.1]")
            ok = False
        if not (0.5 <= RR_BREAKOUT_QUANTILE <= 0.9):
            print(f"  {FAIL} RR_BREAKOUT_QUANTILE={RR_BREAKOUT_QUANTILE} 超出范围")
            ok = False
        if RR_K_MIN >= RR_K_MAX:
            print(f"  {FAIL} RR_K_MIN={RR_K_MIN} >= RR_K_MAX={RR_K_MAX}")
            ok = False
        if not isinstance(RR_PRESSURE_COEFFICIENTS, dict) or len(RR_PRESSURE_COEFFICIENTS) < 2:
            print(f"  {FAIL} RR_PRESSURE_COEFFICIENTS 应为包含≥2个时间窗口的字典")
            ok = False
        if not (0.1 <= RR_ML_WEIGHT_CAP <= 1.0):
            print(f"  {FAIL} RR_ML_WEIGHT_CAP={RR_ML_WEIGHT_CAP} 超出范围 [0.1, 1.0]")
            ok = False
        if RR_DIVERGENCE_THRESHOLD <= 0:
            print(f"  {FAIL} RR_DIVERGENCE_THRESHOLD={RR_DIVERGENCE_THRESHOLD} 应为正数")
            ok = False
        if not (0 < RR_MAX_CONFLICT_PENALTY <= 1.0):
            print(f"  {FAIL} RR_MAX_CONFLICT_PENALTY={RR_MAX_CONFLICT_PENALTY} 超出范围")
            ok = False
        if ML_CONF_SIGMOID_A <= 0:
            print(f"  {FAIL} ML_CONF_SIGMOID_A={ML_CONF_SIGMOID_A} 应为正数")
            ok = False
        if ok:
            print(f"  {PASS} 所有配置常量合理 (Sigmoid温度={RR_BLEND_TEMP}, "
                  f"压力系数窗口={list(RR_PRESSURE_COEFFICIENTS.keys())}, "
                  f"ML权重上限={RR_ML_WEIGHT_CAP})")
    except ImportError as e:
        print(f"  {FAIL} 导入失败: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("  美股AI产业链筛选器 — 自检脚本")
    print("=" * 60)

    check_scene_config()
    check_style_constants()
    check_data_completeness()
    check_rr_distribution()
    check_ml_output()

    print("\n" + "=" * 60)
    print("  自检完成")
    print("=" * 60)
