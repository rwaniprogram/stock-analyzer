# -*- coding: utf-8 -*-
"""전 종목 목록: 코스피·코스닥 보통주(스팩·우선주·코넥스 제외) + 나스닥 상장 주식(ETF·워런트 등 제외)."""
from __future__ import annotations

import io
import logging

import pandas as pd
import requests

import config

log = logging.getLogger(__name__)
LISTING = config.DATA_DIR / "listing.csv"
COLS = ["code", "name", "market", "yf_ticker", "marcap"]


def kr_listing() -> pd.DataFrame:
    df = None
    try:
        import FinanceDataReader as fdr
        raw = fdr.StockListing("KRX")
        code_col = next(c for c in ("Code", "Symbol") if c in raw.columns)
        cap_col = next((c for c in ("Marcap", "MarketCap") if c in raw.columns), None)
        df = pd.DataFrame({"code": raw[code_col].astype(str).str.zfill(6), "name": raw["Name"],
                           "market": raw["Market"].astype(str),
                           "marcap": pd.to_numeric(raw[cap_col], errors="coerce") if cap_col else None})
        df["market"] = df["market"].str.replace("KOSDAQ GLOBAL", "KOSDAQ")
    except Exception as e:  # noqa: BLE001
        log.warning("FDR 전체 목록 실패: %s", e)
    if df is None or df.empty:
        try:
            from pykrx import stock
            day = stock.get_nearest_business_day_in_a_week()
            rows = []
            for mkt in ("KOSPI", "KOSDAQ"):
                for c in stock.get_market_ticker_list(day, market=mkt):
                    rows.append((c, stock.get_market_ticker_name(c), mkt, None))
            df = pd.DataFrame(rows, columns=["code", "name", "market", "marcap"])
        except Exception as e:  # noqa: BLE001
            log.warning("pykrx 전체 목록 실패: %s", e)
            return pd.DataFrame(columns=COLS)
    df = df[df["market"].isin(["KOSPI", "KOSDAQ"])]
    df = df[df["code"].str.fullmatch(r"\d{5}0")]                       # 보통주만 (우선주 코드는 0이 아님)
    df = df[~df["name"].str.contains("스팩|SPAC|리츠$|인프라$", regex=True)]
    df["yf_ticker"] = df["code"] + df["market"].map({"KOSPI": ".KS", "KOSDAQ": ".KQ"})
    return df[COLS]


def nasdaq_listing() -> pd.DataFrame:
    try:
        txt = requests.get("https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt", timeout=30,
                           headers={"User-Agent": "Mozilla/5.0"}).text
        raw = pd.read_csv(io.StringIO(txt), sep="|")
        raw = raw[raw["Symbol"].notna() & ~raw["Symbol"].astype(str).str.startswith("File Creation")]
        raw = raw[(raw["ETF"] == "N") & (raw["Test Issue"] == "N")]
        name = raw["Security Name"].astype(str)
        bad = name.str.contains(r"Warrant|Right|Unit|Preferred|Depositary Shares? Representing|Notes? due|Acquisition Corp",
                                case=False, regex=True)
        raw = raw[~bad]
        sym = raw["Symbol"].astype(str)
        clean = name.loc[raw.index].str.replace(r"\s*-\s*(Class [A-Z] )?(Common Stock|Ordinary Shares|American Depositary Shares).*$",
                                                "", regex=True)
        return pd.DataFrame({"code": sym, "name": clean, "market": "NASDAQ",
                             "yf_ticker": sym.str.replace(".", "-", regex=False), "marcap": None})[COLS]
    except Exception as e:  # noqa: BLE001
        log.warning("나스닥 목록 실패: %s", e)
    try:
        import FinanceDataReader as fdr
        raw = fdr.StockListing("NASDAQ")
        return pd.DataFrame({"code": raw["Symbol"], "name": raw["Name"], "market": "NASDAQ",
                             "yf_ticker": raw["Symbol"].str.replace(".", "-", regex=False), "marcap": None})[COLS]
    except Exception as e:  # noqa: BLE001
        log.warning("FDR 나스닥 목록 실패: %s", e)
        return pd.DataFrame(columns=COLS)


def build_listing(save: bool = True) -> pd.DataFrame:
    df = pd.concat([kr_listing(), nasdaq_listing()], ignore_index=True).drop_duplicates("code")
    if save and len(df) > 1000:
        df.to_csv(LISTING, index=False, encoding="utf-8-sig")
    return df


def load_listing() -> pd.DataFrame:
    try:
        return pd.read_csv(LISTING, dtype={"code": str})
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=COLS)
