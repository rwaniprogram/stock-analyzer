# -*- coding: utf-8 -*-
"""예측 기록장: 매일의 판단을 저장하고, 나중에 맞았는지·틀렸다면 왜인지 기록.

data/journal.csv 한 줄 = (기준일, 종목)의 판단 1건
  결과(result): 진행중 / 성공(기본 목표가) / 1차 목표 도달 / 실패(손절) / 만료
  원인(cause): 실패·만료 때 자동 추정 (시장 전체 하락, 변동성 급등, 실적 발표 영향, 종목 고유 요인)
  메모(memo): 사람이 적는 칸 (PC 실행 때 화면에서 저장 가능)
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

import config

PATH = config.DATA_DIR / "journal.csv"
COLS = ["date", "code", "name", "market", "action", "price", "entry", "stop", "target1", "target2",
        "prob", "fund_score", "score", "reasons", "result", "closed", "ret", "cause", "memo"]


def load() -> pd.DataFrame:
    try:
        df = pd.read_csv(PATH, dtype={"code": str})
        for c in COLS:
            if c not in df.columns:
                df[c] = np.nan
        return df[COLS]
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=COLS)


def save(df: pd.DataFrame):
    df.to_csv(PATH, index=False, encoding="utf-8-sig")


def record(rows: list[dict]):
    """같은 기준일·종목은 최신 판단으로 덮어씀. 이미 결과가 난 기록은 건드리지 않음."""
    df = load()
    new = pd.DataFrame(rows)
    if new.empty:
        return df
    new["result"] = "진행중"
    key = df["date"].astype(str) + "|" + df["code"].astype(str)
    nkey = new["date"].astype(str) + "|" + new["code"].astype(str)
    keep_memo = dict(zip(key, df["memo"]))
    df = df[~key.isin(nkey) | (df["result"] != "진행중")]
    new["memo"] = nkey.map(keep_memo)
    df = pd.concat([df, new[[c for c in COLS if c in new.columns]]], ignore_index=True)
    save(df)
    return df


def evaluate(prices: dict, indices: dict, funds: dict, horizon: int = 60) -> pd.DataFrame:
    """진행중 기록의 결과를 판정."""
    df = load()
    if df.empty:
        return df
    for i, r in df[df["result"] == "진행중"].iterrows():
        p = prices.get(str(r["code"]))
        if p is None:
            continue
        start = pd.Timestamp(r["date"])
        fut = p[p.index > start].head(horizon)
        if fut.empty:
            continue
        if r["action"] == "매수":
            hit_stop = fut.index[fut["Low"] <= r["stop"]]
            hit_t2 = fut.index[fut["High"] >= r["target2"]]
            hit_t1 = fut.index[fut["High"] >= r["target1"]]
            first_stop = hit_stop[0] if len(hit_stop) else None
            if len(hit_t2) and (first_stop is None or hit_t2[0] < first_stop):
                df.loc[i, ["result", "closed"]] = ["성공", str(hit_t2[0].date())]
                df.loc[i, "ret"] = r["target2"] / r["entry"] - 1
            elif first_stop is not None:
                res = "1차 목표 도달 후 손절" if len(hit_t1) and hit_t1[0] < first_stop else "실패(손절)"
                df.loc[i, ["result", "closed"]] = [res, str(first_stop.date())]
                df.loc[i, "ret"] = r["stop"] / r["entry"] - 1
            elif len(fut) >= horizon:
                df.loc[i, ["result", "closed"]] = ["만료", str(fut.index[-1].date())]
                df.loc[i, "ret"] = fut["Close"].iloc[-1] / r["entry"] - 1
            else:
                continue
        else:
            # 관망·매도는 20영업일 뒤 실제 흐름만 기록 (매도 = 하락했으면 적중)
            if len(fut) < 20:
                continue
            ret = fut["Close"].iloc[19] / r["price"] - 1
            if r["action"] == "매도":
                res = "적중(하락)" if ret < 0 else "빗나감(상승)"
            else:
                res = "관망 후 상승" if ret > 0.05 else "관망 후 하락" if ret < -0.05 else "관망(횡보)"
            df.loc[i, ["result", "closed", "ret"]] = [res, str(fut.index[19].date()), ret]
        if df.loc[i, "result"] in ("실패(손절)", "1차 목표 도달 후 손절", "만료", "빗나감(상승)"):
            df.loc[i, "cause"] = _guess_cause(r, fut, p, indices, funds)
    save(df)
    return df


def _guess_cause(r, fut: pd.DataFrame, p: pd.DataFrame, indices: dict, funds: dict) -> str:
    causes = []
    idx = indices.get("NASDAQ" if r["market"] == "NASDAQ" else r["market"])
    if idx is not None and not idx.empty:
        seg = idx["Close"][(idx.index > pd.Timestamp(r["date"])) & (idx.index <= fut.index[-1])]
        if len(seg) > 1 and seg.iloc[-1] / idx["Close"][idx.index <= pd.Timestamp(r["date"])].iloc[-1] - 1 < -0.05:
            causes.append("시장 전체 하락")
    before = p["Close"][p.index <= pd.Timestamp(r["date"])].pct_change().tail(20).std()
    after = fut["Close"].pct_change().std()
    if before and after and after > 1.5 * before:
        causes.append("변동성 급등")
    st = (funds.get(str(r["code"])) or {}).get("statements", {})
    new_q = [d for d in st.get("q", {}).get("op_income", {})
             if pd.Timestamp(r["date"]) < pd.Timestamp(d) + pd.Timedelta(days=45) <= fut.index[-1]]
    if new_q:
        causes.append("기간 중 실적 발표")
    return ", ".join(causes) or "종목 고유 요인(뉴스 확인 필요)"


def summary(df: pd.DataFrame) -> dict:
    buys = df[(df["action"] == "매수") & (df["result"] != "진행중")]
    if buys.empty:
        return {}
    win = buys["result"].eq("성공").mean()
    return {"n": int(len(buys)), "win_rate": float(win), "avg_ret": float(buys["ret"].mean())}
