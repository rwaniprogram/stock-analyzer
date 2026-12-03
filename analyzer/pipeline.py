# -*- coding: utf-8 -*-
"""전체 갱신(일일)과 장중 갱신 파이프라인. 결과는 data/ 폴더에 저장되고 대시보드가 읽습니다."""
from __future__ import annotations

import datetime as dt
import logging
import pickle

import numpy as np
import pandas as pd

import config
from . import data as D
from . import model as M
from . import news as N

log = logging.getLogger(__name__)

PRICES = config.DATA_DIR / "prices.pkl"
RESULTS = config.DATA_DIR / "results.pkl"
QUOTES = config.DATA_DIR / "quotes.pkl"
NEWS = config.DATA_DIR / "news.pkl"


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    tmp.replace(path)


def load(path, default=None):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:  # noqa: BLE001
        return default


def update_news(universe: pd.DataFrame) -> dict:
    out = {}
    for r in universe.itertuples():
        out[r.code] = N.collect(r.code, r.name, r.market)
        D.polite_sleep(0.2)
    save(out, NEWS)
    return out


def full_update(progress=print) -> dict:
    """시세·재무·뉴스 수집 후 분석과 예측을 모두 다시 계산."""
    progress("1/5 종목 목록 구성")
    universe = D.build_universe()

    progress("2/5 지수·종목 시세 수집")
    indices = {name: D.fetch_history(t) for name, t in config.INDICES.items()}
    idx_for = {"KOSPI": indices.get("KOSPI"), "KOSDAQ": indices.get("KOSDAQ"), "NASDAQ": indices.get("NASDAQ")}
    sox = D.fetch_history("^SOX")  # 필라델피아 반도체지수 (국내 반도체주 다음날 예측용)
    prices = {}
    for r in universe.itertuples():
        df = D.fetch_history(r.yf_ticker, r.code if r.market != "NASDAQ" else None)
        if len(df) > 150:
            prices[r.code] = df
        else:
            log.warning("시세 부족으로 제외: %s %s", r.code, r.name)
        D.polite_sleep(0.2)
    universe = universe[universe["code"].isin(prices)].reset_index(drop=True)
    save({"indices": indices, "prices": prices, "universe": universe, "sox": sox}, PRICES)

    progress("3/5 재무지표(PER·PBR·영업이익) 수집")
    kr_bulk = D.kr_fundamentals_bulk()
    funds = {}
    for r in universe.itertuples():
        f = D.fetch_fundamentals(r.yf_ticker)
        if r.market != "NASDAQ" and not kr_bulk.empty and r.code in kr_bulk.index:
            row = kr_bulk.loc[r.code]
            if row.get("per", 0) > 0:
                f["per"] = float(row["per"])
            if row.get("pbr", 0) > 0:
                f["pbr"] = float(row["pbr"])
        f["op_growth"] = D.op_income_growth(f.get("op_income_quarterly")) or D.op_income_growth(f.get("op_income_annual"))
        funds[r.code] = f
        D.polite_sleep(0.2)

    progress("4/5 뉴스·공시 수집")
    news = update_news(universe)

    progress("5/5 추세 분석 및 예측 모델 학습")
    frames = {c: M.add_indicators(df, idx_for.get(universe.set_index("code").loc[c, "market"]))
              for c, df in prices.items()}
    per_median = {}
    for mkt in ("KOSPI", "KOSDAQ", "NASDAQ"):
        pers = [funds[c].get("per") for c in universe.loc[universe.market == mkt, "code"]]
        pers = [p for p in pers if p and 0 < p < 200]
        per_median[mkt] = float(np.median(pers)) if pers else None

    predictions, backtests = {}, {}
    for h in config.HORIZONS:
        for mkt_group, mkts in (("KR", ("KOSPI", "KOSDAQ")), ("US", ("NASDAQ",))):
            codes = universe.loc[universe.market.isin(mkts), "code"]
            sub = {c: frames[c] for c in codes}
            if not sub:
                continue
            preds, stats = M.train_and_predict(sub, h)
            backtests[(mkt_group, h)] = stats
            for c, p in preds.items():
                mkt = universe.set_index("code").loc[c, "market"]
                v = M.value_score(funds.get(c, {}), per_median.get(mkt))
                s = N.news_sentiment(news.get(c, []))
                predictions[(c, h)] = M.combine(p, v, s)

    # ---- 다음날 예측 (국내는 간밤 미국장 등락을 함께 사용)
    ovn = {}
    if indices.get("NASDAQ") is not None and not indices["NASDAQ"].empty:
        ovn["us_ovn"] = indices["NASDAQ"]["Close"].pct_change()
    if sox is not None and not sox.empty:
        ovn["sox_ovn"] = sox["Close"].pct_change()
    short = {}
    mkt_of = universe.set_index("code")["market"]
    for grp, mkts, use_ovn in (("KR", ("KOSPI", "KOSDAQ"), True), ("US", ("NASDAQ",), False)):
        sub = {c: M.add_short_features(frames[c], ovn if use_ovn else None)
               for c in frames if mkt_of[c] in mkts}
        if not sub:
            continue
        sh = M.train_short(sub, use_ovn)
        if not sh:
            continue
        short[grp] = sh
        for t, st in sh["stats"].items():
            backtests[(grp, 1 if t == "y1" else "1open")] = {**st, "horizon": 1}
        pr = M.predict_short(sh, sh["latest_X"])
        for c, row in pr.iterrows():
            predictions[(c, 1)] = {k: float(v) for k, v in row.items()}

    analysis = {}
    for c, df in frames.items():
        analysis[c] = {"trend": M.trend_summary(df),
                       "similar": {h: M.similar_past_situations(df, h) for h in config.HORIZONS}}

    market_view = {}
    for name, idf in indices.items():
        if idf is not None and len(idf) > 150:
            fi = M.add_indicators(idf)
            market_view[name] = {"trend": M.trend_summary(fi),
                                 "similar": {h: M.similar_past_situations(fi, h) for h in config.HORIZONS}}

    results = {"updated": dt.datetime.now(), "universe": universe, "funds": funds,
               "predictions": predictions, "backtests": backtests, "analysis": analysis,
               "market_view": market_view, "per_median": per_median, "short": short}
    save(results, RESULTS)
    progress("완료")
    return results


def intraday_update() -> pd.DataFrame:
    """장중 최신가만 빠르게 갱신."""
    pr = load(PRICES)
    if not pr:
        return pd.DataFrame()
    tickers = list(config.INDICES.values()) + pr["universe"]["yf_ticker"].tolist()
    q = D.fetch_latest_quotes(tickers)
    if not q.empty:
        save({"updated": dt.datetime.now(), "quotes": q}, QUOTES)
    return q


_last_sync = {"t": 0.0}


def sync_remote(base_url: str, min_interval: int = 120):
    """클라우드 대시보드용: GitHub data 브랜치에서 결과 파일을 내려받는다."""
    import time
    import requests
    if time.time() - _last_sync["t"] < min_interval:
        return
    _last_sync["t"] = time.time()
    for path in (PRICES, RESULTS, QUOTES, NEWS):
        try:
            r = requests.get(f"{base_url.rstrip('/')}/{path.name}", timeout=30,
                             params={"t": int(time.time() // min_interval)})
            if r.status_code == 200 and r.content:
                tmp = path.with_suffix(".dl")
                tmp.write_bytes(r.content)
                tmp.replace(path)
        except Exception as e:  # noqa: BLE001
            log.warning("원격 데이터 동기화 실패 %s: %s", path.name, e)
