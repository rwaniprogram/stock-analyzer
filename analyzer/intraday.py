# -*- coding: utf-8 -*-
"""장중 단기 예측: 최근 60일치 15분봉으로 '앞으로 1시간(15분봉 4개)' 방향을 예측.

대시보드에서 종목을 열 때 그 자리에서 실시간 계산합니다(수 초).
무료 시세는 15~20분 지연될 수 있어요."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATS = ["r1", "r2", "r4", "r8", "r26", "ma8_r", "ma26_r", "rsi", "vol_r", "tod", "from_open", "day_pos", "rng"]
STEPS = 4  # 15분 x 4 = 1시간


def fetch_bars(yf_ticker: str, interval: str = "15m", period: str = "60d") -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(yf_ticker, interval=interval, period=period, progress=False, auto_adjust=False, threads=False, timeout=8)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    return df[~df.index.duplicated(keep="last")]


def _features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["Close"]
    for n in (1, 2, 4, 8, 26):
        d[f"r{n}"] = c.pct_change(n)
    d["ma8_r"] = c / c.rolling(8).mean() - 1
    d["ma26_r"] = c / c.rolling(26).mean() - 1
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    d["vol_r"] = d["Volume"] / d["Volume"].rolling(26).mean().replace(0, np.nan)
    day = d.index.date
    d["tod"] = d.groupby(day).cumcount()
    day_open = d.groupby(day)["Open"].transform("first")
    d["from_open"] = c / day_open - 1
    hi, lo = d.groupby(day)["High"].cummax(), d.groupby(day)["Low"].cummin()
    d["day_pos"] = (c - lo) / (hi - lo).replace(0, np.nan)
    d["rng"] = (d["High"] - d["Low"]) / c
    d["y"] = c.shift(-STEPS) / c - 1
    return d.replace([np.inf, -np.inf], np.nan)


def predict_next_hour(bars: pd.DataFrame) -> dict:
    """반환: prob_up, exp_ret, accuracy(최근 20% 구간 적중률), last_time, last_price, bars(최근 2일)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    if bars is None or len(bars) < 300:
        return {}
    d = _features(bars)
    lab = d.dropna(subset=FEATS + ["y"])
    if len(lab) < 200:
        return {}
    cut = int(len(lab) * 0.8)
    args = dict(max_iter=120, learning_rate=0.05, max_leaf_nodes=7, l2_regularization=1.0, min_samples_leaf=30)
    clf = HistGradientBoostingClassifier(**args).fit(lab[FEATS].iloc[:cut], lab["y"].iloc[:cut] > 0)
    p_te = clf.predict_proba(lab[FEATS].iloc[cut:])[:, 1]
    y_te = lab["y"].iloc[cut:].values
    acc = float(((p_te > 0.5) == (y_te > 0)).mean())
    clf = HistGradientBoostingClassifier(**args).fit(lab[FEATS], lab["y"] > 0)
    reg = HistGradientBoostingRegressor(**args).fit(lab[FEATS], lab["y"])
    last = d.dropna(subset=FEATS).iloc[[-1]]
    return {"prob_up": float(clf.predict_proba(last[FEATS])[0, 1]), "exp_ret": float(reg.predict(last[FEATS])[0]),
            "accuracy": acc, "n_test": int(len(y_te)), "last_time": last.index[0],
            "last_price": float(last["Close"].iloc[0])}
