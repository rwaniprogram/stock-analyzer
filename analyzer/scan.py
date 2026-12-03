# -*- coding: utf-8 -*-
"""전 종목 스캔: 모든 종목의 매매 판단(액션·점수·매매가·성공확률)을 요약해 data/scan.pkl 에 저장.

  - 시세: yfinance 일괄 다운로드 (최근 2년 일봉)
  - 재무제표: 종목 수가 많아 매 실행마다 '가장 오래된 것부터' 일부만 새로 받고 나머지는 캐시 사용
              (분기 실적은 몇 달에 한 번 바뀌므로 며칠에 한 번 갱신이면 충분)
  - 판단 로직은 관심 종목과 똑같이 pipeline.plan_all 을 사용
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import pickle
import time

import numpy as np
import pandas as pd

import config
from . import data as D
from . import fundamental as F
from . import journal as J
from . import model as M
from . import pipeline as P
from . import universe as U

log = logging.getLogger(__name__)
SCAN = config.DATA_DIR / "scan.pkl"
CACHE = config.DATA_DIR / "fund_cache.pkl"   # GitHub Actions 캐시로 보관 (data 브랜치에는 올리지 않음)
REFRESH_MAX = int(os.environ.get("SCAN_STATEMENTS_MAX", "1500"))
FETCH_MINUTES = float(os.environ.get("SCAN_FETCH_MINUTES", "120"))
KEEP_INFO = ("per", "pbr", "market_cap", "sector", "currency")


def _download_prices(tickers: list[str], chunk: int = 150) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        try:
            data = yf.download(part, period="2y", interval="1d", group_by="ticker", auto_adjust=False,
                               progress=False, threads=True, timeout=20)
        except Exception as e:  # noqa: BLE001
            log.warning("시세 일괄 다운로드 실패 (%d~): %s", i, e)
            continue
        for t in part:
            try:
                sub = data[t] if len(part) > 1 else data
                sub = D._clean_ohlcv(sub.copy())
                if len(sub) >= 150:
                    out[t] = sub.astype("float32")
            except Exception:  # noqa: BLE001
                continue
        log.info("시세 %d/%d", min(i + chunk, len(tickers)), len(tickers))
        time.sleep(1)
    return out


def _fetch_one(t: str, market: str) -> dict:
    f = {k: v for k, v in D.fetch_fundamentals(t).items() if k in KEEP_INFO}
    # 요청 수를 줄이려고 분기 재무만 받고, 실적 추정치는 미국 종목만 받음
    f["statements"] = F.fetch_statements(t, annual=False, estimates=(market == "NASDAQ"))
    return f


def _refresh_fundamentals(listing: pd.DataFrame, cache: dict, have_price: set) -> dict:
    """재무가 없는 종목(시가총액 큰 순) → 오래된 종목 순으로 REFRESH_MAX개까지 천천히 받음.
    Yahoo가 요청 제한을 걸면 잠시 쉬었다가 다시 시도하고, 여러 번 막히면 다음 실행으로 넘김."""
    today = dt.date.today()
    lst = listing[listing["yf_ticker"].isin(have_price)].copy()
    def fetched(c):
        e = cache.get(c) or {}
        st = e.get("statements") or {}
        return e.get("_fetched", "0000-00-00") if (st.get("q") or st.get("a")) else "0000-00-00"
    lst["fetched"] = lst["code"].map(fetched)
    lst["cap"] = pd.to_numeric(lst.get("marcap"), errors="coerce").fillna(
        lst["code"].map(lambda c: cache.get(c, {}).get("market_cap"))).fillna(0)
    lst = lst[lst["fetched"] < str(today - dt.timedelta(days=5))]
    lst = lst.sort_values(["fetched", "cap"], ascending=[True, False]).head(REFRESH_MAX)
    log.info("재무제표 갱신 대상 %d종목 (캐시 %d종목)", len(lst), len(cache))
    start, backoffs, done = time.time(), 0, 0
    for r in lst.itertuples():
        if time.time() - start > FETCH_MINUTES * 60:
            log.warning("재무 갱신 시간 제한으로 중단 (%d/%d)", done, len(lst))
            break
        for attempt in range(2):
            D.RATE["limited"] = False
            f = _fetch_one(r.yf_ticker, r.market)
            if not D.RATE["limited"]:
                break
            backoffs += 1
            log.warning("요청 제한 감지, %d초 쉬었다가 재시도 (%d회째)", 90 * backoffs, backoffs)
            time.sleep(90 * backoffs)
        if D.RATE["limited"]:
            if backoffs >= 5:
                log.warning("요청 제한이 계속돼 이번 실행은 여기까지 (%d/%d)", done, len(lst))
                break
            continue
        f["_fetched"] = str(today)
        cache[r.code] = f
        done += 1
        if done % 100 == 0:
            log.info("재무 %d/%d", done, len(lst))
        time.sleep(0.4)
    log.info("재무 갱신 완료 %d종목", done)
    return cache


def run(progress=print) -> pd.DataFrame:
    progress("전 종목 목록")
    listing = U.build_listing()
    if listing.empty:
        listing = U.load_listing()
    progress(f"{len(listing)}종목 시세 수집")
    pr = P.load(P.PRICES) or {}
    indices = pr.get("indices") or {n: D.fetch_history(t) for n, t in config.INDICES.items()}
    prices = _download_prices(listing["yf_ticker"].tolist())
    progress(f"시세 {len(prices)}종목 확보, 재무제표 갱신")
    try:
        cache = pickle.load(open(CACHE, "rb"))
    except Exception:  # noqa: BLE001
        cache = {}
    cache = _refresh_fundamentals(listing, cache, set(prices))
    with open(CACHE, "wb") as f:
        pickle.dump(cache, f)

    progress("매매 판단 계산")
    lst = listing[listing["yf_ticker"].isin(prices)].copy()
    lst["watch"] = False
    px = {r.code: prices[r.yf_ticker].astype("float64") for r in lst.itertuples()}
    per_median = {}
    for mkt in ("KOSPI", "KOSDAQ", "NASDAQ"):
        pers = [cache.get(c, {}).get("per") for c in lst.loc[lst.market == mkt, "code"]]
        pers = [p for p in pers if p and 0 < p < 200]
        per_median[mkt] = float(np.median(pers)) if pers else None
    rows, journal_rows = [], []
    for k, r in enumerate(lst.itertuples(), 1):
        try:
            df = px[r.code]
            frame = M.add_indicators(df, indices.get(r.market))
            f = dict(cache.get(r.code, {}))
            pl = P.plan_all(pd.DataFrame([r._asdict()]), {r.code: df}, {r.code: frame}, {r.code: f},
                            per_median, flows=False).get(r.code)
            if not pl:
                continue
            c = df["Close"]
            lv = pl["levels"]
            rows.append({"code": r.code, "name": r.name, "market": r.market, "yf_ticker": r.yf_ticker,
                         "price": float(c.iloc[-1]), "chg": float(c.iloc[-1] / c.iloc[-2] - 1),
                         "action": pl["action"], "score": pl["score"], "fund": pl["fund"]["score"],
                         "has_fund": pl["fund"]["has_data"], "p2": pl["prob"].get("p2"),
                         "entry": lv["entry"], "stop": lv["stop"], "target1": lv["target1"], "target2": lv["target2"],
                         "blocked": bool(pl["blocks"]), "line": pl["line"], "as_of": pl["as_of"],
                         "market_cap": f.get("market_cap")})
            if pl["action"] == "매수":
                journal_rows.append({"date": pl["as_of"], "code": r.code, "name": r.name, "market": r.market,
                                     "action": "매수", "price": lv["current"], "entry": lv["entry"], "stop": lv["stop"],
                                     "target1": lv["target1"], "target2": lv["target2"], "prob": pl["prob"].get("p2"),
                                     "fund_score": pl["fund"]["score"], "score": pl["score"],
                                     "reasons": " / ".join(pl["reasons"])})
        except Exception:  # noqa: BLE001
            continue
        if k % 500 == 0:
            progress(f"판단 {k}/{len(lst)}")
    scan = pd.DataFrame(rows)
    P.save({"updated": dt.datetime.now(), "table": scan, "per_median": per_median}, SCAN)
    try:
        J.record(journal_rows)
        J.evaluate({c: d for c, d in px.items()}, indices, cache)
    except Exception:  # noqa: BLE001
        log.exception("스캔 기록 실패")
    progress(f"완료: {len(scan)}종목")
    return scan
