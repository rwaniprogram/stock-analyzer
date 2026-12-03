# -*- coding: utf-8 -*-
"""매매 판단: 액션(매수/관망/매도), 권장 매수가·손절가·목표가, 성공 확률, 이유.

  최종 점수 = 펀더멘털 기본 점수(0~100) + 시장 요인 보정(최대 ±15)
  매수 차단: 현금흐름·실적 악화, 또는 '주가 하락 + 실적 추정치 하향'이 겹치면 매수 대신 관망
  성공 기준: 60영업일 안에 기본 목표가에 손절가보다 먼저 도달
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import fundamental as F

HOLD_DAYS = 60
STOP_ATR, MAX_LOSS = 2.5, 0.12  # 손절폭: ATR의 2.5배, 최대 12%
T1_R, T2_R = 1.0, 2.0           # 목표가: 손절폭(R)의 1배 / 2배


# ---------------------------------------------------------------- 가격 단위
def tick_round(price: float, market: str, down: bool = True) -> float:
    if market == "NASDAQ":
        return float(np.floor(price * 100) / 100 if down else np.ceil(price * 100) / 100)
    p = price
    tick = 1 if p < 2000 else 5 if p < 5000 else 10 if p < 20000 else 50 if p < 50000 \
        else 100 if p < 200000 else 500 if p < 500000 else 1000
    return float((np.floor if down else np.ceil)(p / tick) * tick)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def levels(df: pd.DataFrame, market: str, price: float | None = None) -> dict:
    """권장 매수가, 손절가, 1차·기본 목표가."""
    a = float(atr(df).iloc[-1])
    cur = float(price if price is not None else df["Close"].iloc[-1])
    low20 = float(df["Low"].tail(20).min())
    entry = tick_round(max(cur - 0.5 * a, low20, cur * 0.95), market, down=True)
    entry = min(entry, cur)
    stop = tick_round(max(entry - STOP_ATR * a, entry * (1 - MAX_LOSS)), market, down=True)
    r = entry - stop
    t1 = tick_round(entry + T1_R * r, market, down=False)
    t2 = tick_round(entry + T2_R * r, market, down=False)
    return {"current": cur, "entry": entry, "stop": stop, "target1": t1, "target2": t2,
            "atr": a, "r_pct": r / entry if entry > 0 else 0.0}


# ---------------------------------------------------------------- 성공 확률
def _simulate(df: pd.DataFrame, horizon: int = HOLD_DAYS) -> pd.DataFrame:
    """과거 각 날짜에 같은 규칙(손절 2.5ATR, 목표 1R·2R)으로 샀다면 결과가 어땠는지."""
    c, h, l = df["Close"].values, df["High"].values, df["Low"].values
    a = atr(df).values
    n = len(df)
    res = np.full((n, 2), np.nan)  # [기본목표 성공, 1차목표 성공]
    for i in range(20, n - horizon):
        if np.isnan(a[i]):
            continue
        e = c[i]
        s = max(e - STOP_ATR * a[i], e * (1 - MAX_LOSS))
        r = e - s
        t1, t2 = e + T1_R * r, e + T2_R * r
        hh, ll = h[i + 1:i + 1 + horizon], l[i + 1:i + 1 + horizon]
        stop_hit = np.argmax(ll <= s) if (ll <= s).any() else horizon + 1
        for j, t in enumerate((t2, t1)):
            tgt_hit = np.argmax(hh >= t) if (hh >= t).any() else horizon + 1
            res[i, j] = 1.0 if tgt_hit < stop_hit and tgt_hit <= horizon else 0.0
    return pd.DataFrame(res, index=df.index, columns=["win2", "win1"])


def success_probability(df_ind: pd.DataFrame, k: int = 120) -> dict:
    """현재와 차트 상태가 비슷했던 과거 날짜들의 실제 결과로 확률을 추정 (이 종목 자체 이력)."""
    sim = _simulate(df_ind)
    cols = ["ret_20", "ret_60", "ma60_r", "rsi14", "vol20", "hi52_r"]
    d = df_ind[cols].join(sim).dropna()
    if len(d) < 200:
        return {}
    base2, base1 = float(d["win2"].mean()), float(d["win1"].mean())
    cur = df_ind[cols].iloc[-1]
    if cur.isna().any():
        return {"p2": base2, "p1": base1, "base2": base2, "base1": base1, "n": int(len(d))}
    mu, sd = d[cols].mean(), d[cols].std().replace(0, 1)
    dist = np.sqrt((((d[cols] - mu) / sd - (cur - mu) / sd) ** 2).sum(axis=1))
    near = d.loc[dist.nsmallest(min(k, len(d))).index]
    # 표본이 적은 만큼 전체 평균 쪽으로 당겨서 과신을 줄임
    w = len(near) / (len(near) + 60)
    p2 = w * near["win2"].mean() + (1 - w) * base2
    p1 = w * near["win1"].mean() + (1 - w) * base1
    return {"p2": float(p2), "p1": float(p1), "base2": base2, "base1": base1, "n": int(len(near))}


# ---------------------------------------------------------------- 시장 요인 보정
def market_adjust(df_ind: pd.DataFrame, flow: dict | None, est_down: bool, est_txt: str) -> dict:
    """최대 ±15점. 수급, 추세, 추정치 변화, 변동성."""
    last = df_ind.iloc[-1]
    items = []
    # 수급: 외국인·기관 순매수(가능하면) 아니면 거래량 가중 가격 흐름(OBV)
    if flow and flow.get("net") is not None:
        v = 5 if flow["net"] > 0 else -5
        items.append(("수급", v, flow["text"]))
    else:
        obv = (np.sign(df_ind["Close"].diff()) * df_ind.get("Volume", 0)).fillna(0).cumsum()
        slope = obv.iloc[-1] - obv.iloc[-21] if len(obv) > 21 else 0
        items.append(("수급", 3 if slope > 0 else -3, "최근 20일 거래량 흐름 " + ("매수 우위" if slope > 0 else "매도 우위")))
    # 추세
    t = 0
    if pd.notna(last.get("ma60_r")) and pd.notna(last.get("ma120_r")):
        t = 4 if last["ma60_r"] > 0 and last["ma120_r"] > 0 else -4 if last["ma60_r"] < 0 and last["ma120_r"] < 0 else 0
    items.append(("추세", t, "주가가 60·120일 평균 " + ("위" if t > 0 else "아래" if t < 0 else "사이")))
    # 추정치 변화
    items.append(("실적 전망", -4 if est_down else 0, est_txt))
    # 변동성
    vol = last.get("vol20")
    vv = -3 if vol is not None and vol > 0.6 else 0
    items.append(("변동성", vv, f"연 변동성 {vol * 100:.0f}%" if vol is not None and pd.notna(vol) else "변동성 정보 없음"))
    total = float(np.clip(sum(v for _, v, _ in items), -15, 15))
    return {"total": total, "items": items}


# ---------------------------------------------------------------- 최종 판단
FLAG_TEXT = {
    "cash_negative": "영업현금흐름 적자",
    "cash_worse": "영업현금흐름이 1년 전보다 크게 감소",
    "earnings_worse": "영업이익이 1년 전보다 20% 넘게 감소",
    "operating_loss": "영업 적자",
}


def decide(fund: dict, adj: dict, prob: dict, df_ind: pd.DataFrame, est_down: bool) -> dict:
    score = float(np.clip(fund["score"] + adj["total"], 0, 100))
    last = df_ind.iloc[-1]
    price_down = pd.notna(last.get("ret_60")) and last["ret_60"] < -0.10
    blocks = [FLAG_TEXT[f] for f in fund["flags"] if f in FLAG_TEXT]
    if price_down and est_down:
        blocks.append("주가 하락과 실적 전망 하향이 겹침 (단순 저점 매수 금지)")
    p2 = prob.get("p2")
    ev_ok = p2 is not None and p2 * T2_R - (1 - p2) * 1.0 > 0  # 기대값 > 0 (손익비 2:1)

    if score >= 62 and fund["score"] >= 55 and not blocks and ev_ok:
        action = "매수"
    elif score < 40 or (blocks and price_down):
        action = "매도"
    else:
        action = "관망"

    if action == "매수":
        line = f"재무가 탄탄하고 지금 가격대가 손익비 2:1 이상이라 분할 매수를 고려할 만해요."
    elif action == "매도":
        line = "실적·현금흐름이 약하거나 하락 흐름이 이어져 보유 비중을 줄이는 게 나아 보여요."
    elif blocks:
        line = "매수 신호를 막았어요: " + blocks[0] + "."
    elif not ev_ok and score >= 62:
        line = "재무는 괜찮지만 지금 가격에서 성공 확률이 낮아 기다리는 게 나아요."
    else:
        line = "뚜렷한 매수·매도 근거가 부족해 지켜보는 구간이에요."
    return {"action": action, "score": score, "line": line, "blocks": blocks, "ev_ok": ev_ok,
            "price_down": bool(price_down)}


def key_reasons(fund: dict, m: dict, adj: dict, dec: dict, prob: dict) -> list[str]:
    """핵심 이유 2~3줄."""
    out = []
    parts = fund["parts"]
    best = max(parts, key=parts.get)
    worst = min(parts, key=parts.get)
    if fund["has_data"]:
        out.append(f"펀더멘털 {fund['score']:.0f}점: {best} 양호({parts[best]:.0f}), {worst} 약함({parts[worst]:.0f})")
    else:
        out.append("재무제표 데이터를 가져오지 못해 펀더멘털은 중립(50점)으로 봤어요")
    if dec["blocks"]:
        out.append("주의: " + ", ".join(dec["blocks"][:2]))
    else:
        g = m.get("op_yoy")
        if g is not None:
            out.append(f"최근 영업이익 전년 대비 {g * 100:+.0f}%, 영업현금흐름 {'흑자' if (m.get('ocf_ttm') or 0) > 0 else '적자'}")
    if prob.get("p2") is not None:
        out.append(f"비슷한 과거 국면에서 60영업일 내 기본 목표가 도달 {prob['p2'] * 100:.0f}% (평소 {prob['base2'] * 100:.0f}%)")
    return out[:3]
