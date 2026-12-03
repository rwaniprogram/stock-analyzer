# -*- coding: utf-8 -*-
"""시세, 종목 목록, 재무지표(PER·PBR·영업이익) 수집.

API 키 없이 동작하도록 무료 소스를 쓰고, 한 소스가 실패하면 다음 소스로 넘어갑니다.
  - 시세: yfinance (국내 .KS/.KQ, 미국), 실패 시 FinanceDataReader
  - 종목 목록/시총: FinanceDataReader -> pykrx -> 내장 기본 목록
  - PER·PBR: pykrx(국내) -> yfinance
  - 영업이익: yfinance 손익계산서
"""
from __future__ import annotations

import datetime as dt
import logging
import time

import pandas as pd

import config

log = logging.getLogger(__name__)
RATE = {"limited": False}  # Yahoo가 요청 제한을 걸면 True (전 종목 스캔이 쉬었다 가도록)


def note_rate_limit(e: Exception):
    if "Too Many Requests" in str(e) or "Rate limited" in str(e):
        RATE["limited"] = True

# 외부 소스가 모두 실패할 때 쓰는 기본 목록 (시가총액 상위권 대표 종목)
FALLBACK_KOSPI = {
    "005930": "삼성전자", "000660": "SK하이닉스", "373220": "LG에너지솔루션",
    "207940": "삼성바이오로직스", "005380": "현대차", "000270": "기아",
    "068270": "셀트리온", "105560": "KB금융", "035420": "NAVER",
    "055550": "신한지주", "012330": "현대모비스", "005490": "POSCO홀딩스",
    "028260": "삼성물산", "035720": "카카오", "006400": "삼성SDI",
    "051910": "LG화학", "086790": "하나금융지주", "032830": "삼성생명",
    "012450": "한화에어로스페이스", "329180": "HD현대중공업",
}
FALLBACK_KOSDAQ = {
    "247540": "에코프로비엠", "086520": "에코프로", "196170": "알테오젠",
    "028300": "HLB", "263750": "펄어비스", "293490": "카카오게임즈",
    "277810": "레인보우로보틱스", "058470": "리노공업", "145020": "휴젤",
    "214150": "클래시스",
}
FALLBACK_NASDAQ = {
    "AAPL": "Apple", "MSFT": "Microsoft", "NVDA": "NVIDIA", "AMZN": "Amazon",
    "GOOGL": "Alphabet", "META": "Meta Platforms", "TSLA": "Tesla",
    "AVGO": "Broadcom", "COST": "Costco", "NFLX": "Netflix", "AMD": "AMD",
    "PEP": "PepsiCo", "ADBE": "Adobe", "CSCO": "Cisco", "TMUS": "T-Mobile US",
    "INTC": "Intel", "QCOM": "Qualcomm", "INTU": "Intuit", "AMGN": "Amgen",
    "TXN": "Texas Instruments",
}


# ---------------------------------------------------------------- 종목 목록
def _looks_like_top(out: dict, market: str) -> bool:
    """시총 상위 목록이 맞는지 간단 확인 (대표 대형주가 하나 이상 들어 있어야 함)."""
    ref = FALLBACK_KOSPI if market == "KOSPI" else FALLBACK_KOSDAQ
    return len(out) > 0 and len(set(out) & set(list(ref)[:5])) > 0


def _kr_listing(market: str, top_n: int) -> dict[str, str]:
    """시가총액 상위 top_n 종목 {코드: 이름}."""
    try:
        import FinanceDataReader as fdr
        df = fdr.StockListing(market)
        cap_col = next(c for c in ("Marcap", "MarketCap") if c in df.columns)
        code_col = next(c for c in ("Code", "Symbol") if c in df.columns)
        df[cap_col] = pd.to_numeric(df[cap_col], errors="coerce")
        df = df.dropna(subset=[cap_col]).sort_values(cap_col, ascending=False).head(top_n)
        out = dict(zip(df[code_col].astype(str).str.zfill(6), df["Name"]))
        if _looks_like_top(out, market):
            return out
        log.warning("FDR 시가총액 정보가 이상해서 다른 소스를 씁니다 (%s)", market)
    except Exception as e:  # noqa: BLE001
        log.warning("FDR 종목목록 실패(%s): %s", market, e)
    try:
        from pykrx import stock
        day = stock.get_nearest_business_day_in_a_week()
        cap = stock.get_market_cap(day, market=market).sort_values("시가총액", ascending=False)
        codes = cap.head(top_n).index.tolist()
        out = {c: stock.get_market_ticker_name(c) for c in codes}
        if _looks_like_top(out, market):
            return out
    except Exception as e:  # noqa: BLE001
        log.warning("pykrx 종목목록 실패(%s): %s", market, e)
    fb = FALLBACK_KOSPI if market == "KOSPI" else FALLBACK_KOSDAQ
    return dict(list(fb.items())[:top_n])


def build_universe() -> pd.DataFrame:
    """분석 대상 종목표: code, name, market, yf_ticker."""
    rows = []
    kospi = _kr_listing("KOSPI", config.TOP_N_KOSPI)
    kosdaq = _kr_listing("KOSDAQ", config.TOP_N_KOSDAQ)
    for code, name in kospi.items():
        rows.append((code, name, "KOSPI", f"{code}.KS"))
    for code, name in kosdaq.items():
        rows.append((code, name, "KOSDAQ", f"{code}.KQ"))

    known = {**FALLBACK_KOSPI, **FALLBACK_KOSDAQ, **kospi, **kosdaq}
    for code in config.WATCHLIST_KR:
        if code in kospi or code in kosdaq:
            continue
        mkt = "KOSDAQ" if code in FALLBACK_KOSDAQ else "KOSPI"
        rows.append((code, known.get(code, code), mkt, f"{code}.{'KQ' if mkt == 'KOSDAQ' else 'KS'}"))

    us = dict(list(FALLBACK_NASDAQ.items())[: config.TOP_N_NASDAQ])
    for t in config.WATCHLIST_US:
        us.setdefault(t, t)
    for t, name in us.items():
        rows.append((t, name, "NASDAQ", t))

    df = pd.DataFrame(rows, columns=["code", "name", "market", "yf_ticker"]).drop_duplicates("code")
    df["watch"] = df["code"].isin(config.WATCHLIST_KR + config.WATCHLIST_US)
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 시세
def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    keep = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    df = df[keep].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_history(yf_ticker: str, code: str | None = None, years: int = config.HISTORY_YEARS) -> pd.DataFrame:
    """일봉 OHLCV."""
    start = (dt.date.today() - dt.timedelta(days=365 * years + 30)).isoformat()
    try:
        import yfinance as yf
        df = _clean_ohlcv(yf.download(yf_ticker, start=start, progress=False, auto_adjust=False, threads=False))
        if len(df) > 50:
            return df
    except Exception as e:  # noqa: BLE001
        log.warning("yfinance 시세 실패 %s: %s", yf_ticker, e)
    try:
        import FinanceDataReader as fdr
        sym = code if code else yf_ticker
        if yf_ticker.startswith("^"):
            sym = {"^KS11": "KS11", "^KQ11": "KQ11", "^IXIC": "IXIC"}.get(yf_ticker, yf_ticker)
        return _clean_ohlcv(fdr.DataReader(sym, start))
    except Exception as e:  # noqa: BLE001
        log.warning("FDR 시세 실패 %s: %s", yf_ticker, e)
    return pd.DataFrame()


def fetch_latest_quotes(yf_tickers: list[str]) -> pd.DataFrame:
    """장중 최신가(무료 소스는 보통 15~20분 지연). index=ticker, cols=price, change_pct, time."""
    out = []
    try:
        import yfinance as yf
        data = yf.download(yf_tickers, period="5d", interval="5m", progress=False,
                           group_by="ticker", auto_adjust=False, threads=True, timeout=8)
        for t in yf_tickers:
            try:
                sub = data[t] if len(yf_tickers) > 1 else data
                if isinstance(sub.columns, pd.MultiIndex):
                    sub.columns = sub.columns.get_level_values(-1)
                sub = sub.dropna(subset=["Close"])
                if sub.empty:
                    continue
                last = sub.iloc[-1]
                day = sub.index[-1].date()
                prev_days = sub[[d.date() < day for d in sub.index]]
                prev_close = prev_days["Close"].iloc[-1] if len(prev_days) else sub["Open"].iloc[0]
                out.append({"ticker": t, "price": float(last["Close"]),
                            "change_pct": float(last["Close"] / prev_close - 1) * 100,
                            "time": sub.index[-1]})
            except Exception:  # noqa: BLE001
                continue
    except Exception as e:  # noqa: BLE001
        log.warning("장중 시세 실패: %s", e)
    return pd.DataFrame(out).set_index("ticker") if out else pd.DataFrame()


# ---------------------------------------------------------------- 재무지표
def kr_fundamentals_bulk() -> pd.DataFrame:
    """pykrx로 국내 전 종목 PER/PBR/EPS/BPS/DIV (index=6자리 코드)."""
    try:
        from pykrx import stock
        day = stock.get_nearest_business_day_in_a_week()
        df = stock.get_market_fundamental(day, market="ALL")
        return df.rename(columns={"PER": "per", "PBR": "pbr", "EPS": "eps", "BPS": "bps", "DIV": "div_yield"})
    except Exception as e:  # noqa: BLE001
        log.warning("pykrx 재무지표 실패: %s", e)
        return pd.DataFrame()


def fetch_fundamentals(yf_ticker: str) -> dict:
    """yfinance로 PER, PBR, 영업이익(최근 연간/분기), 시총, 업종."""
    res: dict = {}
    try:
        import yfinance as yf
        tk = yf.Ticker(yf_ticker)
        info = tk.info or {}
        res.update({
            "per": info.get("trailingPE"),
            "fwd_per": info.get("forwardPE"),
            "pbr": info.get("priceToBook"),
            "market_cap": info.get("marketCap"),
            "sector": info.get("sector"),
            "roe": info.get("returnOnEquity"),
            "op_margin": info.get("operatingMargins"),
            "currency": info.get("currency"),
        })
        # PER·PBR이 비어 있으면 주가 / EPS, 주가 / BPS 로 직접 계산 (국내 종목은 자주 비어 있음)
        price = info.get("currentPrice") or info.get("regularMarketPrice") or info.get("previousClose")
        eps, bps = info.get("trailingEps"), info.get("bookValue")
        if not res["per"] and price and eps:
            res["per"] = price / eps if eps > 0 else -1.0  # 음수 = 적자
        if not res["pbr"] and price and bps and bps > 0:
            res["pbr"] = price / bps
        for attr, key in (("income_stmt", "op_income_annual"), ("quarterly_income_stmt", "op_income_quarterly")):
            try:
                stmt = getattr(tk, attr)
                if stmt is not None and "Operating Income" in stmt.index:
                    s = stmt.loc["Operating Income"].dropna().sort_index()
                    res[key] = {str(k.date()): float(v) for k, v in s.items()}
            except Exception:  # noqa: BLE001
                pass
    except Exception as e:  # noqa: BLE001
        note_rate_limit(e)
        log.warning("yfinance 재무 실패 %s: %s", yf_ticker, e)
    return res


def op_income_growth(series: dict | None) -> float | None:
    """가장 최근 영업이익의 직전 대비 증가율."""
    if not series or len(series) < 2:
        return None
    vals = list(series.values())
    prev, last = vals[-2], vals[-1]
    if prev == 0:
        return None
    return (last - prev) / abs(prev)


def polite_sleep(sec: float = 0.3):
    time.sleep(sec)


def kr_investor_flow(code: str, days: int = 20) -> dict | None:
    """국내 종목 최근 20거래일 외국인+기관 순매수 금액 (pykrx). 실패하면 None."""
    try:
        from pykrx import stock
        end = dt.date.today()
        start = end - dt.timedelta(days=days * 2)
        df = stock.get_market_trading_value_by_date(start.strftime("%Y%m%d"), end.strftime("%Y%m%d"), code)
        if df is None or df.empty:
            return None
        df = df.tail(days)
        cols = [c for c in df.columns if c in ("기관합계", "외국인합계")]
        if not cols:
            return None
        net = float(df[cols].sum().sum())
        f = float(df["외국인합계"].sum()) if "외국인합계" in df else 0.0
        i = float(df["기관합계"].sum()) if "기관합계" in df else 0.0
        return {"net": net, "foreign": f, "inst": i,
                "text": f"최근 {len(df)}일 외국인 {f / 1e8:+,.0f}억 · 기관 {i / 1e8:+,.0f}억 순매수"}
    except Exception as e:  # noqa: BLE001
        log.info("수급 데이터 없음 %s: %s", code, e)
        return None
