"""
机器学习预测模型 (ML Prediction Model) — v6.7 Panel Mode
- v6.7: 全样本面板训练 (single XGBoost, ticker_id+sector_id 作为 categorical)
- v6.7: 跨资产特征 (SPY/QQQ/IWM/VIX/TNX) 注入 build_features
- v6.7: Walk-forward 3-fold expanding-window CV (诊断 IC/dir_acc/hit)
- v6.7: Pickle 缓存 .cache/ml_models/ (24h TTL, key=hash(tickers, as_of_date, horizon))
- 失败时返回 N/A (NaN) + reason_code (与 v6.6 兼容)
"""

import hashlib
import logging
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from config import (
    ML_CONF_SIGMOID_A, ML_CONF_SIGMOID_B,
    ML_SAMPLE_DECAY_HALFLIFE, ML_SAMPLE_WEIGHT_FLOOR,
    ML_CROSS_SECTIONAL_DEMEAN, ML_REGIME_MEAN_WINDOW,
)
from scoring import compute_atr, compute_macd, compute_rsi, _col

logger = logging.getLogger(__name__)

# 每只股票面板行数上限：~5 trading years (1260 days)
# 样本权重半衰期=252天，5年前权重≈0.5^5=3%，裁掉不损失有效信息
# 108 股 × 1260 行 × 29 特征 × 8 bytes ≈ 32 MB，远低于 OOM 阈值
_MAX_PANEL_ROWS_PER_TICKER = 1260

try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    logger.info("XGBoost 不可用，将使用 Scikit-learn GradientBoosting")


# ============================================================
# 1. 特征工程
# ============================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    从单只股票的 OHLCV 数据中提取预测特征。
    返回特征 DataFrame (每行对应一个交易日)。
    """
    close = _col(df, "Close")
    high = _col(df, "High")
    low = _col(df, "Low")
    volume = _col(df, "Volume")
    if close.empty:
        return pd.DataFrame(index=df.index)

    features = pd.DataFrame(index=df.index)

    # 收益率
    features["ret_1d"] = close.pct_change(1)
    features["ret_3d"] = close.pct_change(3)
    features["ret_5d"] = close.pct_change(5)
    features["ret_10d"] = close.pct_change(10)
    features["ret_20d"] = close.pct_change(20)

    # 波动率
    features["volatility_5d"] = features["ret_1d"].rolling(5).std()
    features["volatility_20d"] = features["ret_1d"].rolling(20).std()

    # RSI
    features["rsi_14"] = compute_rsi(close, 14)
    features["rsi_7"] = compute_rsi(close, 7)

    # MACD
    macd = compute_macd(close)
    features["macd_hist"] = macd["histogram"]
    features["macd_line"] = macd["macd_line"]

    # 均线偏离度（只用 MA20，MA50 需要 50 行会大量浪费短数据集）
    ma20 = close.rolling(20).mean()
    features["ma20_deviation"] = (close - ma20) / ma20

    # 价格位置 (相对区间)
    high_20 = close.rolling(20).max()
    low_20 = close.rolling(20).min()
    range_20 = high_20 - low_20
    features["price_position_20d"] = (close - low_20) / range_20.replace(0, np.nan)

    # 成交量变化
    avg_vol = volume.rolling(20).mean()
    features["volume_ratio"] = volume / avg_vol.replace(0, np.nan)
    features["volume_change"] = volume.pct_change(1)

    # ATR 百分比
    atr = compute_atr(df, 14)
    features["atr_pct"] = atr / close.replace(0, np.nan)

    # 日内振幅
    features["intraday_range"] = (high - low) / close.replace(0, np.nan)

    # 跳空幅度
    open_col = _col(df, "Open")
    if not open_col.empty:
        features["gap"] = (open_col - close.shift(1)) / close.shift(1).replace(0, np.nan)
    else:
        features["gap"] = 0.0

    # 清除 inf 值 (除法产生的无穷大)
    features = features.replace([np.inf, -np.inf], np.nan)

    return features


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    构建预测目标：
    - target_1d: 次日收益率
    - target_5d: 未来 5 个交易日收益率（保留向后兼容）
    - target_7d: 未来 7 个交易日收益率（v6.0 新增，匹配 3-10 天波段持仓中位）
    """
    close = _col(df, "Close")
    targets = pd.DataFrame(index=df.index)
    targets["target_1d"] = close.pct_change(1).shift(-1)
    targets["target_5d"] = close.pct_change(5).shift(-5)
    targets["target_7d"] = close.pct_change(7).shift(-7)
    return targets


# ============================================================
# 1b. 跨资产特征 (v6.7)
# ============================================================

_CACHE_DIR_PRICE = Path(".cache/price")
_CACHE_DIR_ML = Path(".cache/ml_models")
_CROSS_ASSET_FILES = {
    "SPY": _CACHE_DIR_PRICE / "SPY.parquet",
    "QQQ": _CACHE_DIR_PRICE / "QQQ.parquet",
    "IWM": _CACHE_DIR_PRICE / "IWM.parquet",
    "VIX": _CACHE_DIR_PRICE / "_VIX.parquet",
    "TNX": _CACHE_DIR_PRICE / "_TNX.parquet",
}
_CROSS_ASSET_FEATURE_COLS = [
    "spy_ret_5d", "spy_ret_20d",
    "qqq_minus_spy_5d", "iwm_minus_spy_20d",
    "vix_level", "vix_chg_5d",
    "tnx_level", "tnx_chg_20d",
]


def _load_cross_asset_data(as_of_date: Optional[pd.Timestamp] = None) -> Dict[str, pd.DataFrame]:
    """加载 5 个跨资产 parquet 并按 as_of_date 切片（避免 lookahead）。"""
    out = {}
    for name, path in _CROSS_ASSET_FILES.items():
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index)
            if as_of_date is not None:
                df = df.loc[df.index <= as_of_date]
            out[name] = df
        except Exception as exc:
            logger.debug("加载跨资产 %s 失败: %s", name, exc)
    return out


def _build_cross_asset_features(
    date_index: pd.DatetimeIndex,
    ca: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """对给定 date_index（个股交易日）计算 8 个宏观/跨资产特征，对齐到 date_index。"""
    feats = pd.DataFrame(index=date_index, columns=_CROSS_ASSET_FEATURE_COLS, dtype=float)

    spy = ca.get("SPY")
    qqq = ca.get("QQQ")
    iwm = ca.get("IWM")
    vix = ca.get("VIX")
    tnx = ca.get("TNX")

    def _close(d):
        return d["Close"] if (d is not None and "Close" in d.columns) else pd.Series(dtype=float)

    spy_c = _close(spy)
    qqq_c = _close(qqq)
    iwm_c = _close(iwm)
    vix_c = _close(vix)
    tnx_c = _close(tnx)

    if not spy_c.empty:
        feats["spy_ret_5d"] = spy_c.pct_change(5).reindex(date_index, method="ffill")
        feats["spy_ret_20d"] = spy_c.pct_change(20).reindex(date_index, method="ffill")

    if not spy_c.empty and not qqq_c.empty:
        diff5 = qqq_c.pct_change(5) - spy_c.pct_change(5)
        feats["qqq_minus_spy_5d"] = diff5.reindex(date_index, method="ffill")

    if not spy_c.empty and not iwm_c.empty:
        diff20 = iwm_c.pct_change(20) - spy_c.pct_change(20)
        feats["iwm_minus_spy_20d"] = diff20.reindex(date_index, method="ffill")

    if not vix_c.empty:
        feats["vix_level"] = vix_c.reindex(date_index, method="ffill") / 100.0
        feats["vix_chg_5d"] = vix_c.pct_change(5).reindex(date_index, method="ffill")

    if not tnx_c.empty:
        feats["tnx_level"] = tnx_c.reindex(date_index, method="ffill") / 10.0
        feats["tnx_chg_20d"] = tnx_c.diff(20).reindex(date_index, method="ffill")

    return feats.replace([np.inf, -np.inf], np.nan)


# ============================================================
# 2. 模型训练与预测 (v6.7 Panel Mode)
# ============================================================


def _create_xgb_model(use_categorical: bool):
    """创建模型：XGBoost (优先, 支持 enable_categorical) 或 GradientBoosting 回退。"""
    if HAS_XGBOOST:
        return XGBRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
            tree_method="hist",
            enable_categorical=use_categorical,
        )
    return GradientBoostingRegressor(
        n_estimators=150, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42,
    )


def _ml_cache_path(tickers: List[str], as_of_date: pd.Timestamp, horizon: str) -> Path:
    # v6.8: 'conf-v2' salt — invalidates pre-fix caches that have uniform 14.2 confidence
    key = "|".join(sorted(tickers)) + f"|{as_of_date.strftime('%Y%m%d')}|{horizon}|conf-v2"
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    return _CACHE_DIR_ML / f"panel_{horizon}_{h}.pkl"


def _ml_cache_load(path: Path, ttl_hours: int = 24):
    if not path.exists():
        return None
    age = time.time() - path.stat().st_mtime
    if age > ttl_hours * 3600:
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _ml_cache_save(path: Path, obj):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        logger.debug("ML 缓存写入失败: %s", exc)


def _build_panel_dataset(
    tickers: List[str],
    history: Dict[str, pd.DataFrame],
    fundamentals_df: Optional[pd.DataFrame],
    as_of_date: Optional[pd.Timestamp],
) -> Tuple[pd.DataFrame, List[str], Dict[str, pd.Timestamp]]:
    """
    构建面板数据集：所有 ticker 的 (features + cross-asset + categorical + targets) 堆叠成单 DataFrame。

    Returns:
        panel_df: 含特征/类别/目标/日期/ticker 的长表
        feature_cols: 数值特征列名（不含 ticker_id/sector_id/targets）
        latest_dates: {ticker: 最新可用日期}
    """
    ca_data = _load_cross_asset_data(as_of_date)
    # sector 映射 (用 fundamentals industry/sector 字段；不存在则 "Unknown")
    sector_map: Dict[str, str] = {}
    if fundamentals_df is not None and len(fundamentals_df) > 0:
        for tk in tickers:
            if tk in fundamentals_df.index:
                row = fundamentals_df.loc[tk]
                sec = row.get("sector") if "sector" in row.index else None
                if not sec or pd.isna(sec):
                    sec = row.get("industry") if "industry" in row.index else None
                sector_map[tk] = str(sec) if sec and not pd.isna(sec) else "Unknown"
            else:
                sector_map[tk] = "Unknown"
    else:
        sector_map = {tk: "Unknown" for tk in tickers}

    rows = []
    feature_cols: List[str] = []
    latest_dates: Dict[str, pd.Timestamp] = {}

    for tk in tickers:
        df = history.get(tk)
        if df is None or len(df) < 60:
            continue
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        # Normalize index to tz-naive UTC to avoid tz-aware vs tz-naive comparison
        if df.index.tzinfo is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
        if as_of_date is not None:
            cmp_date = as_of_date
            if hasattr(cmp_date, "tzinfo") and cmp_date.tzinfo is not None:
                cmp_date = cmp_date.tz_convert("UTC").tz_localize(None)
            df = df.loc[df.index <= cmp_date]
        # 裁剪至最近 _MAX_PANEL_ROWS_PER_TICKER 行，避免超大历史缓存导致 OOM
        if len(df) > _MAX_PANEL_ROWS_PER_TICKER:
            df = df.iloc[-_MAX_PANEL_ROWS_PER_TICKER:]
        if len(df) < 60:
            continue

        feats = build_features(df)
        ca_feats = _build_cross_asset_features(df.index, ca_data)
        feats = feats.join(ca_feats)
        targets = build_targets(df)

        if not feature_cols:
            feature_cols = list(feats.columns)

        block = pd.concat([feats, targets], axis=1)
        block["ticker"] = tk
        block["sector"] = sector_map.get(tk, "Unknown")
        block["date"] = block.index
        rows.append(block.reset_index(drop=True))
        latest_dates[tk] = df.index[-1]

    if not rows:
        return pd.DataFrame(), feature_cols, latest_dates

    panel = pd.concat(rows, axis=0, ignore_index=True)
    return panel, feature_cols, latest_dates


def _compute_sample_weights(
    dates: pd.Series,
    as_of_date: pd.Timestamp,
    halflife: int = ML_SAMPLE_DECAY_HALFLIFE,
    floor: float = ML_SAMPLE_WEIGHT_FLOOR,
) -> np.ndarray:
    """
    v6.7.1 指数衰减样本权重: w_i = max(floor, 0.5 ** (days_ago / halflife))。
    近期样本主导训练，让模型自适应当前 regime。
    """
    days_ago = (pd.to_datetime(as_of_date) - pd.to_datetime(dates)).dt.days.values.astype(float)
    days_ago = np.clip(days_ago, 0, None)
    w = np.power(0.5, days_ago / max(halflife, 1))
    return np.clip(w, floor, 1.0)


def _cross_sectional_demean(
    panel_train: pd.DataFrame,
    target_col: str,
) -> Tuple[pd.Series, pd.Series]:
    """
    v6.7.1 横截面去均值: target_centered_i = target_i − date_mean(target)。
    返回 (centered_target, per_date_mean_lookup)。
    """
    grp = panel_train.groupby("date")[target_col]
    date_mean = grp.transform("mean")
    centered = panel_train[target_col] - date_mean
    return centered, date_mean


def _walk_forward_diagnostics(
    panel_train: pd.DataFrame,
    feature_cols: List[str],
    target_col: str,
    use_categorical: bool,
    signal_thr: float,
    n_splits: int = 3,
    as_of_date: Optional[pd.Timestamp] = None,
) -> Dict[str, float]:
    """3-fold expanding-window walk-forward CV，返回平均诊断 (dir_acc/IC/hit/slope)。"""
    panel_train = panel_train.sort_values("date").reset_index(drop=True)
    n = len(panel_train)
    if n < 200:
        return {"dir_acc": 0.5, "ic": 0.0, "hit": 0.0, "slope": 1.0, "n_folds": 0}

    cuts = [int(n * f) for f in (0.5, 0.7, 0.85, 1.0)]
    dir_accs, ics, hits, slopes = [], [], [], []

    cat_cols = ["ticker_cat", "sector_cat"] if use_categorical else []

    for i in range(n_splits):
        tr_end = cuts[i]
        va_end = cuts[i + 1]
        if va_end - tr_end < 30 or tr_end < 100:
            continue
        tr = panel_train.iloc[:tr_end]
        va = panel_train.iloc[tr_end:va_end]
        Xtr = tr[feature_cols + cat_cols]
        ytr = tr[target_col].values
        Xva = va[feature_cols + cat_cols]
        yva = va[target_col].values

        # v6.7.1 横截面去均值（每个日期内 demean） — 让模型只学相对排名
        if ML_CROSS_SECTIONAL_DEMEAN:
            tr_centered, _ = _cross_sectional_demean(tr, target_col)
            ytr = tr_centered.values

        # v6.7.1 指数衰减样本权重 — 用本 fold 训练截止日作 anchor
        if as_of_date is not None:
            anchor = pd.to_datetime(tr["date"].max())
        else:
            anchor = pd.to_datetime(tr["date"].max())
        sw = _compute_sample_weights(tr["date"], anchor)

        try:
            m = _create_xgb_model(use_categorical and HAS_XGBOOST)
            m.fit(Xtr, ytr, sample_weight=sw)
            pred = m.predict(Xva)
        except Exception as exc:
            logger.debug("CV fold %d failed: %s", i, exc)
            continue

        # 验证集对比时也将真实值去 fold 内的 date 均值（保持与训练一致）
        if ML_CROSS_SECTIONAL_DEMEAN:
            va_centered, _ = _cross_sectional_demean(va, target_col)
            yva = va_centered.values

        _, diag = _compute_confidence(pred, yva, signal_thr=signal_thr)
        dir_accs.append(diag["dir_acc"])
        ics.append(diag["ic"])
        hits.append(diag["hit"])
        slopes.append(diag["slope"])

    if not dir_accs:
        return {"dir_acc": 0.5, "ic": 0.0, "hit": 0.0, "slope": 1.0, "n_folds": 0}

    return {
        "dir_acc": float(np.mean(dir_accs)),
        "ic": float(np.mean(ics)),
        "hit": float(np.mean(hits)),
        "slope": float(np.mean(slopes)),
        "n_folds": len(dir_accs),
    }


class StockPredictor:
    """
    v6.7 面板预测器：单 XGBoost 在所有 ticker 堆叠的面板上训练；
    ticker_id / sector_id 作为 categorical 输入；注入 8 个跨资产特征。
    """

    def __init__(self):
        self.feature_cols: List[str] = []
        self.models: Dict[str, object] = {}  # horizon -> model
        self.diagnostics: Dict[str, Dict] = {}  # horizon -> CV diag

    def train_and_predict(
        self,
        price_data: Dict[str, pd.DataFrame],
        tickers: List[str],
        full_history: Optional[Dict[str, pd.DataFrame]] = None,
        fundamentals_df: Optional[pd.DataFrame] = None,
        as_of_date: Optional[pd.Timestamp] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        v6.7 面板训练：所有 ticker 一起训练单一 XGBoost (ticker_id/sector_id 作 categorical)。

        Args:
            price_data: 价格切片 (作为最近窗口)
            tickers: 要预测的代码列表
            full_history: 完整历史 (优先用作训练源)
            fundamentals_df: 基本面 (用于 sector_id 类别特征; 缺失时 sector=Unknown)
            as_of_date: 训练截止日 (回测用; 默认 history 最大日期)
            use_cache: 是否使用 24h 磁盘缓存

        Returns:
            DataFrame indexed by ticker，含 predicted_*/confidence_*/ci_*/r2_diag_*。
        """
        if full_history is None or len(full_history) == 0:
            full_history = price_data

        # 推导 as_of_date
        if as_of_date is None:
            try:
                def _to_naive(ts):
                    t = pd.to_datetime(ts)
                    if t.tzinfo is not None:
                        t = t.tz_convert("UTC").tz_localize(None)
                    return t
                latest = max(
                    _to_naive(df.index[-1])
                    for df in full_history.values()
                    if df is not None and len(df) > 0
                )
                as_of_date = latest
            except ValueError:
                as_of_date = pd.Timestamp.now().normalize()
        else:
            as_of_date = pd.to_datetime(as_of_date)

        # 缓存命中（key 含 tickers+date+all_horizons）
        cache_key = _ml_cache_path(tickers, as_of_date, "all")
        if use_cache:
            cached = _ml_cache_load(cache_key)
            if cached is not None and "predictions" in cached:
                logger.info("[ML缓存] 命中 %s", cache_key.name)
                return cached["predictions"]

        # 构建面板
        panel, feature_cols, latest_dates = _build_panel_dataset(
            tickers, full_history, fundamentals_df, as_of_date
        )
        self.feature_cols = feature_cols

        if panel.empty or len(panel) < 200:
            logger.warning("[ML面板] 训练数据不足 (rows=%d)，全部返回 N/A", len(panel))
            return pd.DataFrame(
                [_na_result(t, "panel_too_small") for t in tickers]
            ).set_index("ticker")

        # 类别特征 (XGBoost categorical)
        use_categorical = HAS_XGBOOST
        if use_categorical:
            panel["ticker_cat"] = panel["ticker"].astype("category")
            panel["sector_cat"] = panel["sector"].astype("category")
        # 数值特征 inf->nan->fill；目标列 inf->nan + 极值剪裁 (winsorize 至 ±50%)
        for c in feature_cols:
            panel[c] = panel[c].replace([np.inf, -np.inf], np.nan)
        for tcol in ("target_1d", "target_5d", "target_7d"):
            if tcol in panel.columns:
                panel[tcol] = panel[tcol].replace([np.inf, -np.inf], np.nan)
                # 剪除老历史中 split/数据故障导致的离群值
                panel[tcol] = panel[tcol].clip(lower=-0.5, upper=0.5)
        panel = panel.dropna(subset=feature_cols, how="all")

        # 极值剪裁数值特征 (避免 RSI 异常 / 老股 split 残留)
        for c in feature_cols:
            if c in ("rsi_14", "rsi_7"):
                panel[c] = panel[c].clip(0, 100)
            elif c.startswith("ret_") or c.startswith("spy_ret") or c.startswith("qqq_") or c.startswith("iwm_"):
                panel[c] = panel[c].clip(-0.5, 0.5)
            elif c == "vix_chg_5d":
                panel[c] = panel[c].clip(-2.0, 2.0)
            elif c == "volume_ratio":
                panel[c] = panel[c].clip(0, 10)
            elif c == "volume_change":
                panel[c] = panel[c].clip(-2, 5)
            elif c == "ma20_deviation":
                panel[c] = panel[c].clip(-0.5, 0.5)
            elif c == "macd_hist" or c == "macd_line":
                # 这两个是绝对价差 (与价格量级相关) — 用 z-score 转换避免被高价股主导
                pass

        # 用 0 填充剩余 NaN（避免 panel 因为某 ticker 早期数据空 NaN 全行被砍）
        panel[feature_cols] = panel[feature_cols].fillna(0.0)

        # 关键修复: macd_hist / macd_line 是价格绝对值 → 除以 close 转为相对量级
        # 否则 MSFT (低位起步 0.x) 与 NVDA (高位 100+) 的 MACD 在同一面板里完全不可比
        if "macd_hist" in panel.columns and "macd_line" in panel.columns:
            # 原 build_features 里 macd 是绝对价差。重新计算相对值
            # 这里没法直接拿 close，所以我们 z-score 它
            for c in ("macd_hist", "macd_line"):
                std = panel[c].std()
                if std > 1e-8:
                    panel[c] = panel[c].clip(panel[c].quantile(0.005), panel[c].quantile(0.995))
                    # 标准化到 ~unit 量级
                    panel[c] = (panel[c] - panel[c].mean()) / panel[c].std()

        results = {t: {"ticker": t} for t in tickers}
        z95 = 1.96

        for horizon, target_col, signal_thr in (
            ("1d", "target_1d", 0.01),
            ("5d", "target_5d", 0.02),
            ("7d", "target_7d", 0.025),
        ):
            # 训练集：剔除 target NaN/inf（即未来 N 天数据不足或异常）
            tr_mask = panel[target_col].apply(lambda v: pd.notna(v) and np.isfinite(v))
            train = panel.loc[tr_mask].copy()

            if len(train) < 200 or train[target_col].std() < 1e-8:
                # 全部 ticker 标 N/A 这个 horizon
                for t in tickers:
                    results[t][f"predicted_{horizon}"] = np.nan
                    results[t][f"confidence_{horizon}"] = np.nan
                    results[t][f"pred_{horizon}_std"] = np.nan
                    results[t][f"ci_{horizon}_lower_95"] = np.nan
                    results[t][f"ci_{horizon}_upper_95"] = np.nan
                    results[t][f"r2_diag_{horizon}"] = np.nan
                continue

            # Walk-forward CV 诊断（不影响最终模型）
            diag = _walk_forward_diagnostics(
                train, feature_cols, target_col, use_categorical, signal_thr,
                as_of_date=as_of_date,
            )
            self.diagnostics[horizon] = diag

            # Final fit on ALL训练样本
            cat_cols = ["ticker_cat", "sector_cat"] if use_categorical else []
            X_full = train[feature_cols + cat_cols]
            y_raw_full = train[target_col].values

            # v6.7.1 横截面去均值
            if ML_CROSS_SECTIONAL_DEMEAN:
                y_centered, _date_means = _cross_sectional_demean(train, target_col)
                y_full = y_centered.values
                # 估计当前 regime 的 panel mean（最近 N 日横截面均值的均值）
                recent_mask = train["date"] >= (
                    train["date"].max() - pd.Timedelta(days=ML_REGIME_MEAN_WINDOW * 1.5)
                )
                recent = train.loc[recent_mask]
                if len(recent) > 50:
                    regime_mean = float(recent.groupby("date")[target_col].mean().mean())
                else:
                    regime_mean = float(train[target_col].mean())
            else:
                y_full = y_raw_full
                regime_mean = 0.0

            # v6.7.1 指数衰减样本权重 — anchor = as_of_date
            sw_full = _compute_sample_weights(train["date"], as_of_date)

            model = _create_xgb_model(use_categorical)
            try:
                model.fit(X_full, y_full, sample_weight=sw_full)
            except TypeError:
                model.fit(X_full, y_full)
            self.models[horizon] = model

            # 残差 std (用最近 20% holdout 样本估计)
            split = int(len(train) * 0.8)
            X_ho = train.iloc[split:][feature_cols + cat_cols]
            y_ho = train.iloc[split:][target_col].values
            try:
                pred_ho_raw = model.predict(X_ho)
                # 还原回 absolute 量级再算残差
                pred_ho = pred_ho_raw + (regime_mean if ML_CROSS_SECTIONAL_DEMEAN else 0.0)
                resid_std = float(np.std(y_ho - pred_ho))
            except Exception:
                resid_std = 0.0

            # 计算 base 模型级置信度（CV 诊断）
            s_dir = _sigmoid(6.0 * (diag["dir_acc"] - 0.52))
            s_ic = _sigmoid(10.0 * diag["ic"])
            s_hit = float(np.clip(diag["hit"] / 0.55, 0.0, 1.0))
            p_calib = 1.0 - min(abs(1.0 - diag["slope"]) * 0.5, 0.4)
            base_confidence = float(np.clip(100.0 * s_dir * s_ic * s_hit * p_calib, 0.0, 100.0))

            # 验证集 R²（诊断）
            try:
                r2_val = max(model.score(X_ho, y_ho), 0.0)
            except Exception:
                r2_val = 0.0

            # ── Pass 1: 预测每只 ticker 最新一行 (先存 raw pred) ──
            ticker_preds: Dict[str, float] = {}
            for t in tickers:
                tk_rows = panel[(panel["ticker"] == t)]
                if tk_rows.empty:
                    results[t][f"predicted_{horizon}"] = np.nan
                    results[t][f"confidence_{horizon}"] = np.nan
                    results[t][f"pred_{horizon}_std"] = np.nan
                    results[t][f"ci_{horizon}_lower_95"] = np.nan
                    results[t][f"ci_{horizon}_upper_95"] = np.nan
                    results[t][f"r2_diag_{horizon}"] = np.nan
                    results[t]["reason_code"] = "no_history"
                    continue

                latest_row = tk_rows.sort_values("date").iloc[[-1]]
                X_latest = latest_row[feature_cols + cat_cols]
                try:
                    pred_centered = float(model.predict(X_latest)[0])
                    # v6.7.1 加回 regime mean → 还原为 absolute 预测涨幅
                    pred = pred_centered + regime_mean
                except Exception as exc:
                    logger.debug("predict %s %s failed: %s", t, horizon, exc)
                    pred = np.nan

                if not np.isfinite(pred):
                    results[t][f"predicted_{horizon}"] = np.nan
                    results[t][f"confidence_{horizon}"] = np.nan
                    results[t][f"pred_{horizon}_std"] = np.nan
                    results[t][f"ci_{horizon}_lower_95"] = np.nan
                    results[t][f"ci_{horizon}_upper_95"] = np.nan
                    results[t][f"r2_diag_{horizon}"] = np.nan
                else:
                    ticker_preds[t] = pred
                    results[t][f"predicted_{horizon}"] = round(pred * 100, 2)
                    results[t][f"pred_{horizon}_std"] = round(resid_std * 100, 4)
                    results[t][f"ci_{horizon}_lower_95"] = round((pred - z95 * resid_std) * 100, 2)
                    results[t][f"ci_{horizon}_upper_95"] = round((pred + z95 * resid_std) * 100, 2)
                    results[t][f"r2_diag_{horizon}"] = round(r2_val, 4)

            # ── Pass 2: per-ticker 置信度 (v6.8 修复 14.2 同质化问题) ──
            # 旧设计: confidence = base_confidence (CV 标量, 全 ticker 一致)
            # 新设计: confidence_i = base_confidence × per_ticker_scale
            #   per_ticker_scale ∈ [0.3, 2.5] 由两个独立信号决定，几何平均后乘 2:
            #     ① SNR  = |pred_i| / resid_std       (信噪比；预测幅度 vs 验证集残差)
            #     ② z_cs = (pred_i - median) / mad    (横截面强度；该股相对同期同侪)
            #   两个 sigmoid 通道几何平均 → 「方向强 ∧ 与众不同」才能拿到高 conf
            # 统计含义:
            #   conf=base   ← median 预测、SNR≈0.4 (随机水平)
            #   conf=base×2 ← 预测>1σ 残差 ∧ z_cs>1.5 (高 conviction signal)
            #   conf=base×0.4 ← 弱信号或与同侪一致 (无 alpha)
            if ticker_preds:
                pred_arr = np.array(list(ticker_preds.values()), dtype=float)
                cs_med = float(np.median(pred_arr))
                # MAD (中位数绝对离差) — 抗异常值的横截面尺度
                mad = float(np.median(np.abs(pred_arr - cs_med))) * 1.4826
                cs_scale = max(mad, float(np.std(pred_arr)) * 0.5, 1e-4)
                resid_floor = max(resid_std, 1e-4)
                for t, pred_val in ticker_preds.items():
                    snr = abs(pred_val) / resid_floor
                    z_cs = abs(pred_val - cs_med) / cs_scale
                    s_snr = _sigmoid(2.5 * (snr - 0.4))    # 0.5 at SNR=0.4
                    s_z = _sigmoid(1.5 * (z_cs - 0.3))     # 0.5 at z=0.3
                    per_ticker_scale = 2.0 * float(np.sqrt(s_snr * s_z))
                    conf_i = float(np.clip(base_confidence * per_ticker_scale, 0.0, 95.0))
                    results[t][f"confidence_{horizon}"] = round(conf_i, 2)

            # 7d 横向诊断字段（保持 v6.6 兼容）
            if horizon == "7d":
                for t in tickers:
                    results[t]["dir_acc_7d"] = round(diag["dir_acc"], 3)
                    results[t]["ic_7d"] = round(diag["ic"], 3)
                    results[t]["hit_at_signal_7d"] = round(diag["hit"], 3)
                    results[t]["calib_slope_7d"] = round(diag["slope"], 3)
                    results[t]["base_confidence_7d"] = round(base_confidence, 2)

        # 补齐字段，未训练成功的 ticker 标 reason_code
        for t in tickers:
            r = results[t]
            r.setdefault("reason_code", "" if t in latest_dates else "no_history")
            for h in ("1d", "5d", "7d"):
                for k in (f"predicted_{h}", f"confidence_{h}", f"pred_{h}_std",
                          f"ci_{h}_lower_95", f"ci_{h}_upper_95", f"r2_diag_{h}"):
                    r.setdefault(k, np.nan)
            for k in ("dir_acc_7d", "ic_7d", "hit_at_signal_7d", "calib_slope_7d"):
                r.setdefault(k, np.nan)

        out_df = pd.DataFrame(list(results.values())).set_index("ticker")

        # 保存缓存
        if use_cache:
            _ml_cache_save(cache_key, {"predictions": out_df, "as_of_date": as_of_date})
            logger.info("[ML缓存] 已写入 %s (%d ticker)", cache_key.name, len(out_df))

        return out_df


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + np.exp(-x))
    ex = np.exp(x)
    return ex / (1.0 + ex)


# ============================================================
# (v6.6 per-ticker StockPredictor 已被上方 v6.7 PanelPredictor 完全替代)
# ============================================================


def _compute_confidence(pred: np.ndarray, actual: np.ndarray, signal_thr: float = 0.01):
    """
    v6.0 4-分量置信度（不依赖 R²）。

    Args:
        pred:        验证集预测
        actual:      验证集真实
        signal_thr:  信号触发阈值（pred > +signal_thr 视为"敢用的看多信号"）
                     1d=1%，5d=2%，7d=2.5%（按持仓时间放大）

    Returns:
        (confidence_0_100, diag_dict)
    """
    n = len(pred)
    if n < 5 or np.std(actual) < 1e-8:
        return 0.0, {"dir_acc": 0.5, "ic": 0.0, "hit": 0.0, "slope": 1.0}

    def _sigmoid(x: float) -> float:
        if x >= 0:
            return 1.0 / (1.0 + np.exp(-x))
        ex = np.exp(x)
        return ex / (1.0 + ex)

    # 1) 方向命中率（基线 52%）
    dir_acc = float(np.mean(np.sign(pred) == np.sign(actual)))
    s_dir = _sigmoid(6.0 * (dir_acc - 0.52))

    # 2) 信息系数（Spearman 秩相关）
    if n >= 10:
        try:
            from scipy.stats import spearmanr
            ic_val, _ = spearmanr(pred, actual)
            ic = 0.0 if (ic_val is None or np.isnan(ic_val)) else float(ic_val)
        except Exception:
            # 退化为 Pearson
            ic = float(np.corrcoef(pred, actual)[0, 1]) if np.std(pred) > 1e-8 else 0.0
            if np.isnan(ic):
                ic = 0.0
    else:
        ic = 0.0
    s_ic = _sigmoid(10.0 * ic)

    # 3) 触发命中率：当 pred > +signal_thr 时，actual > 0 的比例
    mask_signal = pred > signal_thr
    if mask_signal.sum() >= 3:
        hit = float(np.mean(actual[mask_signal] > 0))
    else:
        # 无足够触发样本时，回退到方向命中率（轻惩罚）
        hit = max(dir_acc - 0.05, 0.0)
    s_hit = float(np.clip(hit / 0.55, 0.0, 1.0))

    # 4) 校准斜率：actual = α + slope × pred；理想 slope=1
    if np.std(pred) > 1e-8:
        slope = float(np.cov(pred, actual)[0, 1] / np.var(pred))
        if not np.isfinite(slope):
            slope = 1.0
    else:
        slope = 1.0
    p_calib = 1.0 - min(abs(1.0 - slope) * 0.5, 0.4)

    conf = 100.0 * s_dir * s_ic * s_hit * p_calib
    conf = float(np.clip(conf, 0.0, 100.0))

    return conf, {
        "dir_acc": dir_acc,
        "ic": ic,
        "hit": hit,
        "slope": slope,
        "s_dir": s_dir,
        "s_ic": s_ic,
        "s_hit": s_hit,
        "p_calib": p_calib,
    }


def _na_result(ticker: str, reason_code: str = "") -> Dict:
    """返回 N/A (NaN) 结果, 附失败原因。"""
    return {
        "ticker": ticker,
        "predicted_1d": np.nan,
        "predicted_5d": np.nan,
        "predicted_7d": np.nan,
        "confidence_1d": np.nan,
        "confidence_5d": np.nan,
        "confidence_7d": np.nan,
        "pred_1d_std": np.nan,
        "pred_5d_std": np.nan,
        "pred_7d_std": np.nan,
        "ci_1d_lower_95": np.nan,
        "ci_1d_upper_95": np.nan,
        "ci_5d_lower_95": np.nan,
        "ci_5d_upper_95": np.nan,
        "ci_7d_lower_95": np.nan,
        "ci_7d_upper_95": np.nan,
        "r2_diag_1d": np.nan,
        "r2_diag_5d": np.nan,
        "r2_diag_7d": np.nan,
        "dir_acc_7d": np.nan,
        "ic_7d": np.nan,
        "hit_at_signal_7d": np.nan,
        "calib_slope_7d": np.nan,
        "reason_code": reason_code,
    }


# ============================================================
# 3. 自检（合成场景验证）
# ============================================================

if __name__ == "__main__":
    """v6.0 conf 公式自检：4 个合成场景验证置信度区分力。"""
    rng = np.random.default_rng(42)
    n = 200

    def _scenario(noise_scale, sign_factor, slope_target, label):
        # actual ~ N(0, 1)
        actual = rng.normal(0, 1, n)
        # pred = sign_factor * slope_target * actual + noise
        pred = sign_factor * slope_target * actual + rng.normal(0, noise_scale, n)
        conf, diag = _compute_confidence(pred, actual, signal_thr=0.3)
        print(f"{label:14s}  dir_acc={diag['dir_acc']:.2f}  IC={diag['ic']:+.2f}  "
              f"hit={diag['hit']:.2f}  slope={diag['slope']:+.2f}  →  conf={conf:5.1f}")
        return conf

    print("=" * 80)
    print("v6.0 ML Confidence Self-Test (synthetic scenarios)")
    print("=" * 80)
    # noise_scale 越小信号越强；sign_factor=-1 表示反向预测
    c_high  = _scenario(noise_scale=0.6,  sign_factor=+1, slope_target=1.0, label="HIGH-quality")
    c_med   = _scenario(noise_scale=1.5,  sign_factor=+1, slope_target=1.0, label="MEDIUM")
    c_weak  = _scenario(noise_scale=3.0,  sign_factor=+1, slope_target=1.5, label="WEAK")
    c_neg   = _scenario(noise_scale=0.6,  sign_factor=-1, slope_target=1.0, label="BEARISH/wrong")
    print()
    print(f"Expected: HIGH ≥ 60, MEDIUM 25-65, WEAK ≤ 30, BEARISH ≤ 10")
    assert c_high  > c_med  > c_weak >= c_neg, "Confidence ordering violated!"
    assert c_high  >= 60, f"HIGH conf too low: {c_high:.1f}"
    assert c_neg   <= 10, f"BEARISH conf too high: {c_neg:.1f}"
    print("✅ All assertions passed.")
