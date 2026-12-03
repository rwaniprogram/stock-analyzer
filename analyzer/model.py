# -*- coding: utf-8 -*-
"""차트 추세 분석, 과거 유사 국면 분석, 머신러닝 예측.

예측 방식
  1) 가격·거래량·지수 기반 기술적 지표로 '향후 N거래일 뒤 상승 확률'과 '예상 수익률'을 학습
     (전 종목 데이터를 합쳐 학습하는 공통 모델, 시장별로 분리)
  2) 최근 1년은 학습에서 빼고 검증해 '백테스트 적중률'을 함께 보고
  3) 모델 결과에 PER·PBR·영업이익 증가율(가치 점수)과 뉴스·공시 감성(뉴스 점수)을 가감해 최종 점수 산출
     (재무·뉴스는 과거 시점 데이터가 무료로 충분치 않아 학습이 아닌 보정 규칙으로 반영)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

FEATURES = ["ret_1", "ret_5", "ret_20", "ret_60", "ma5_r", "ma20_r", "ma60_r", "ma120_r",
            "rsi14", "macd_h", "bb_pct", "vol20", "vol_ratio", "hi52_r", "lo52_r",
            "idx_ret_5", "idx_ret_20", "idx_ma60_r"]


# ---------------------------------------------------------------- 지표
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def add_indicators(df: pd.DataFrame, idx: pd.DataFrame | None = None) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]
    for n in (5, 20, 60, 120):
        df[f"MA{n}"] = c.rolling(n).mean()
        df[f"ma{n}_r"] = c / df[f"MA{n}"] - 1
    for n in (1, 5, 20, 60):
        df[f"ret_{n}"] = c.pct_change(n)
    df["rsi14"] = rsi(c)
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    df["MACD"], df["MACD_signal"] = macd, macd.ewm(span=9).mean()
    df["macd_h"] = (macd - df["MACD_signal"]) / c
    std20 = c.rolling(20).std()
    df["BB_up"], df["BB_dn"] = df["MA20"] + 2 * std20, df["MA20"] - 2 * std20
    df["bb_pct"] = (c - df["BB_dn"]) / (df["BB_up"] - df["BB_dn"])
    df["vol20"] = df["ret_1"].rolling(20).std() * np.sqrt(252)
    if "Volume" in df:
        df["vol_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean().replace(0, np.nan)
    else:
        df["vol_ratio"] = 1.0
    df["hi52_r"] = c / c.rolling(252, min_periods=60).max() - 1
    df["lo52_r"] = c / c.rolling(252, min_periods=60).min() - 1
    if idx is not None and not idx.empty:
        ic = idx["Close"].reindex(df.index).ffill()
        df["idx_ret_5"], df["idx_ret_20"] = ic.pct_change(5), ic.pct_change(20)
        df["idx_ma60_r"] = ic / ic.rolling(60).mean() - 1
    else:
        df["idx_ret_5"] = df["idx_ret_20"] = df["idx_ma60_r"] = 0.0
    return df


# ---------------------------------------------------------------- 추세 요약
def trend_summary(df: pd.DataFrame) -> dict:
    """현재 추세를 사람이 읽을 수 있게 요약."""
    last = df.iloc[-1]
    c = last["Close"]
    ma = {n: last.get(f"MA{n}") for n in (5, 20, 60, 120)}
    slope20 = (df["MA20"].iloc[-1] / df["MA20"].iloc[-6] - 1) if len(df) > 25 else 0
    if all(pd.notna(v) for v in ma.values()) and ma[5] > ma[20] > ma[60] > ma[120] and slope20 > 0:
        trend = "강한 상승 추세 (정배열)"
    elif all(pd.notna(v) for v in ma.values()) and ma[5] < ma[20] < ma[60] < ma[120] and slope20 < 0:
        trend = "강한 하락 추세 (역배열)"
    elif pd.notna(ma[60]) and c > ma[60] and slope20 > 0:
        trend = "상승 추세"
    elif pd.notna(ma[60]) and c < ma[60] and slope20 < 0:
        trend = "하락 추세"
    else:
        trend = "횡보 / 방향 탐색"
    r = last["rsi14"]
    rsi_txt = "과매수 구간(조정 가능성)" if r >= 70 else "과매도 구간(반등 가능성)" if r <= 30 else "중립"
    macd_txt = "MACD 상승 신호" if last["MACD"] > last["MACD_signal"] else "MACD 하락 신호"
    recent = df.tail(60)
    return {
        "trend": trend, "rsi": float(r), "rsi_text": rsi_txt, "macd_text": macd_txt,
        "support": float(recent["Low"].min() if "Low" in recent else recent["Close"].min()),
        "resistance": float(recent["High"].max() if "High" in recent else recent["Close"].max()),
        "ret_1m": float(last["ret_20"]) if pd.notna(last["ret_20"]) else None,
        "ret_3m": float(last["ret_60"]) if pd.notna(last["ret_60"]) else None,
        "ret_1y": float(c / df["Close"].iloc[-252] - 1) if len(df) > 252 else None,
        "vol20": float(last["vol20"]) if pd.notna(last["vol20"]) else None,
    }


def similar_past_situations(df: pd.DataFrame, horizon: int = 20, k: int = 30) -> dict:
    """현재와 지표 상태가 비슷했던 과거 시점을 찾아, 그 뒤 실제로 어떻게 움직였는지 집계."""
    cols = ["ret_5", "ret_20", "ma20_r", "ma60_r", "rsi14", "bb_pct", "vol20", "hi52_r"]
    d = df[cols].dropna()
    fwd = df["Close"].shift(-horizon) / df["Close"] - 1
    hist = d.iloc[:-horizon] if len(d) > horizon else d.iloc[:0]
    if len(hist) < k * 3:
        return {}
    mu, sd = hist.mean(), hist.std().replace(0, 1)
    z = (hist - mu) / sd
    cur = (d.iloc[-1] - mu) / sd
    dist = np.sqrt(((z - cur) ** 2).sum(axis=1))
    # 붙어있는 날짜가 중복으로 뽑히지 않게 10일 간격 이상만 채택
    picked = []
    for t in dist.sort_values().index:
        if all(abs((t - p).days) > 10 for p in picked):
            picked.append(t)
        if len(picked) >= k:
            break
    outcomes = fwd.loc[picked].dropna()
    return {
        "horizon": horizon, "n": int(len(outcomes)),
        "up_ratio": float((outcomes > 0).mean()), "mean_ret": float(outcomes.mean()),
        "median_ret": float(outcomes.median()),
        "p10": float(outcomes.quantile(0.1)), "p90": float(outcomes.quantile(0.9)),
        "dates": [str(t.date()) for t in sorted(picked)[-8:]],
    }


# ---------------------------------------------------------------- 머신러닝
def make_dataset(frames: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    parts = []
    for code, df in frames.items():
        sub = df[FEATURES].copy()
        sub["target"] = df["Close"].shift(-horizon) / df["Close"] - 1
        sub["code"] = code
        parts.append(sub)
    data = pd.concat(parts)
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    return data


def train_and_predict(frames: dict[str, pd.DataFrame], horizon: int) -> tuple[dict, dict]:
    """시장 단위 공통 모델 학습. returns ({code: 예측}, 백테스트 통계)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    data = make_dataset(frames, horizon)
    labeled = data.dropna(subset=["target"])
    if len(labeled) < 500:
        return {}, {}
    dates = labeled.index.unique().sort_values()
    split = dates[-252] if len(dates) > 600 else dates[int(len(dates) * 0.7)]
    gap = dates[max(dates.get_loc(split) - horizon, 0)]  # 미래 정보 누수 방지
    train, test = labeled[labeled.index < gap], labeled[labeled.index >= split]

    clf_args = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0)
    clf = HistGradientBoostingClassifier(**clf_args).fit(train[FEATURES], train["target"] > 0)
    proba = clf.predict_proba(test[FEATURES])[:, 1]
    hit = float(((proba > 0.5) == (test["target"] > 0)).mean())
    base = float((test["target"] > 0).mean())
    conf = test[(proba > 0.6) | (proba < 0.4)]
    conf_p = proba[(proba > 0.6) | (proba < 0.4)]
    conf_hit = float(((conf_p > 0.5) == (conf["target"] > 0)).mean()) if len(conf) else None
    stats = {"horizon": horizon, "test_from": str(split.date()), "n_test": int(len(test)),
             "accuracy": hit, "base_up_rate": base, "confident_accuracy": conf_hit,
             "confident_share": float(len(conf) / max(len(test), 1))}

    # 전체 데이터로 재학습 후 최신 시점 예측
    clf = HistGradientBoostingClassifier(**clf_args).fit(labeled[FEATURES], labeled["target"] > 0)
    reg_args = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0)
    reg_mid = HistGradientBoostingRegressor(**reg_args).fit(labeled[FEATURES], labeled["target"])
    reg_lo = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, **reg_args).fit(labeled[FEATURES], labeled["target"])
    reg_hi = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, **reg_args).fit(labeled[FEATURES], labeled["target"])

    latest = data.groupby("code").tail(1)
    preds = {}
    X = latest[FEATURES]
    p_up, mid, lo, hi = clf.predict_proba(X)[:, 1], reg_mid.predict(X), reg_lo.predict(X), reg_hi.predict(X)
    for i, code in enumerate(latest["code"]):
        preds[code] = {"prob_up": float(p_up[i]), "exp_ret": float(mid[i]),
                       "ret_lo": float(min(lo[i], mid[i])), "ret_hi": float(max(hi[i], mid[i])),
                       "as_of": str(latest.index[i].date())}
    return preds, stats


# ---------------------------------------------------------------- 재무·뉴스 보정
def value_score(f: dict, market_per_median: float | None) -> float:
    """-1(고평가/실적악화) ~ +1(저평가/실적개선)."""
    s, n = 0.0, 0
    per, pbr, g = f.get("per"), f.get("pbr"), f.get("op_growth")
    if per and per > 0 and market_per_median:
        s += float(np.clip((market_per_median - per) / market_per_median, -1, 1)); n += 1
    elif per is not None and per <= 0:
        s -= 0.5; n += 1  # 적자
    if pbr and pbr > 0:
        s += float(np.clip((1.5 - pbr) / 1.5, -1, 1)) * 0.5; n += 1
    if g is not None:
        s += float(np.clip(g, -1, 1)); n += 1
    return s / n if n else 0.0


def combine(pred: dict, v_score: float, n_score: float) -> dict:
    """모델 확률에 가치·뉴스 점수를 소폭 반영해 최종 상승 확률과 의견을 만든다."""
    p = pred["prob_up"] + 0.05 * v_score + 0.07 * n_score
    p = float(np.clip(p, 0.02, 0.98))
    if p >= 0.62:
        view = "상승 우세"
    elif p >= 0.54:
        view = "약한 상승"
    elif p > 0.46:
        view = "중립"
    elif p > 0.38:
        view = "약한 하락"
    else:
        view = "하락 우세"
    return {**pred, "prob_final": p, "view": view, "value_score": v_score, "news_score": n_score}


# ================================================================ 단기(다음날) 예측
SHORT_EXTRA = ["gap", "range", "clo", "ret_2", "ret_3", "dow"]
OVN = ["us_ovn", "sox_ovn"]  # 국내 종목: 국내 장 마감 뒤 열린 미국장(나스닥·반도체) 등락률


def add_short_features(df: pd.DataFrame, ovn: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    """다음날 예측용 지표. ovn = {'us_ovn': 나스닥 일간수익률, 'sox_ovn': 반도체지수 일간수익률}.

    같은 날짜의 미국장은 국내 장 마감 뒤에 열리므로, 국내 d일 행에 미국 d일 수익률을 붙이면
    '다음날 국내장 시작 전에 이미 알 수 있는 정보'가 된다. 아직 안 열렸으면 0(정보 없음)."""
    df = df.copy()
    c = df["Close"]
    df["gap"] = df["Open"] / c.shift() - 1
    df["range"] = (df["High"] - df["Low"]) / c
    df["clo"] = (c - df["Low"]) / (df["High"] - df["Low"]).replace(0, np.nan)
    df["ret_2"], df["ret_3"] = c.pct_change(2), c.pct_change(3)
    df["dow"] = df.index.dayofweek
    for k in OVN:
        s = (ovn or {}).get(k)
        df[k] = s.reindex(df.index).fillna(0.0) if s is not None else 0.0
    df["y1"] = c.shift(-1) / c - 1
    df["y1_open"] = df["Open"].shift(-1) / c - 1
    return df


def _clf():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0)


def _reg():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0)


def _eval(proba, y):
    hit = float(((proba > 0.5) == (y > 0)).mean())
    sel = (proba > 0.6) | (proba < 0.4)
    conf = float(((proba[sel] > 0.5) == (y[sel] > 0)).mean()) if sel.any() else None
    return {"accuracy": hit, "base_up_rate": float((y > 0).mean()), "confident_accuracy": conf,
            "confident_share": float(sel.mean()), "n_test": int(len(y))}


def train_short(frames: dict[str, pd.DataFrame], use_ovn: bool) -> dict:
    """다음날 종가(·시가) 방향 모델. 반환: 모델, 피처목록, 백테스트, 종목별 최신 피처행."""
    feats = FEATURES + SHORT_EXTRA + (OVN if use_ovn else [])
    data = pd.concat([f.assign(code=c) for c, f in frames.items()])
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=feats)
    lab = data.dropna(subset=["y1"])
    if len(lab) < 500:
        return {}
    dates = lab.index.unique().sort_values()
    split = dates[-252] if len(dates) > 600 else dates[int(len(dates) * 0.7)]
    tr, te = lab[lab.index < split], lab[lab.index >= split]
    out = {"feats": feats, "use_ovn": use_ovn, "stats": {}, "models": {}}
    targets = ["y1", "y1_open"] if use_ovn else ["y1"]
    for t in targets:
        sub_tr, sub_te = tr.dropna(subset=[t]), te.dropna(subset=[t])
        m = _clf().fit(sub_tr[feats], sub_tr[t] > 0)
        out["stats"][t] = {**_eval(m.predict_proba(sub_te[feats])[:, 1], sub_te[t].values),
                           "test_from": str(split.date())}
        full = lab.dropna(subset=[t])
        out["models"][t] = {"clf": _clf().fit(full[feats], full[t] > 0),
                            "reg": _reg().fit(full[feats], full[t])}
    latest = data.groupby("code").tail(1)
    out["latest_X"] = latest[feats].assign(code=latest["code"].values, date=latest.index).set_index("code")
    return out


def predict_short(short: dict, X: pd.DataFrame) -> pd.DataFrame:
    """X(종목별 피처행)로 다음날 예측. columns: p_close, r_close, (p_open, r_open)."""
    res = pd.DataFrame(index=X.index)
    for t, key in (("y1", "close"), ("y1_open", "open")):
        if t in short.get("models", {}):
            m = short["models"][t]
            res[f"p_{key}"] = m["clf"].predict_proba(X[short["feats"]])[:, 1]
            res[f"r_{key}"] = m["reg"].predict(X[short["feats"]])
    return res


# ================================================================ 종합 의견
def verdict(p1: float | None, p5: float | None, p20: float | None, trend: str,
            v_score: float, n_score: float) -> dict:
    """여러 신호를 -100~+100 점수로 묶어 매수/관망/매도 의견과 이유를 만든다."""
    parts, reasons = 0.0, []
    for p, w, label in ((p1, 0.4, "내일"), (p5, 0.3, "1주"), (p20, 0.3, "1달")):
        if p is None:
            continue
        parts += w * (p - 0.5) * 200
        if abs(p - 0.5) >= 0.04:
            reasons.append(f"{label} {'상승' if p > 0.5 else '하락'} 가능성 우세")
    tr = 8 if "상승" in trend else -8 if "하락" in trend else 0
    if tr:
        reasons.append(f"차트 {trend}")
    vs, ns = 6 * v_score, 8 * n_score
    if abs(v_score) >= 0.25:
        reasons.append("저평가·실적 개선" if v_score > 0 else "고평가·실적 부진")
    if abs(n_score) >= 0.25:
        reasons.append("최근 뉴스 호재 많음" if n_score > 0 else "최근 뉴스 악재 많음")
    score = float(np.clip(parts + tr + vs + ns, -100, 100))
    if score >= 20:
        label, color = "적극 매수", "#d62728"
    elif score >= 8:
        label, color = "매수", "#ff6b6b"
    elif score > -8:
        label, color = "관망", "#888888"
    elif score > -20:
        label, color = "매도", "#5b8def"
    else:
        label, color = "적극 매도", "#1f4fbf"
    return {"score": score, "label": label, "color": color, "reasons": reasons[:4] or ["뚜렷한 신호 없음"]}
