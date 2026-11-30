# -*- coding: utf-8 -*-
"""뉴스·공시 수집과 호재/악재 점수화 (API 키 불필요).

  - 뉴스: Google 뉴스 RSS (국내는 한국어, 미국은 영어)
  - 공시: 국내는 DART 키가 있으면 OpenDART, 없으면 '공시' 키워드 뉴스로 대체
          미국은 SEC EDGAR 공시 피드(8-K, 10-Q, 10-K)
  - 감성: 단어 사전 기반 간단 점수 (-1 악재 ~ +1 호재)
"""
from __future__ import annotations

import datetime as dt
import logging
import urllib.parse

import requests

import config

log = logging.getLogger(__name__)
UA = {"User-Agent": "Mozilla/5.0 (stock-analyzer personal research tool)"}

POS_KO = ["상승", "급등", "호실적", "최대", "흑자", "증가", "개선", "수주", "계약", "신고가", "상향",
          "호재", "성장", "돌파", "강세", "매수", "승인", "출시", "확대", "반등", "어닝서프라이즈", "자사주"]
NEG_KO = ["하락", "급락", "적자", "감소", "부진", "악화", "손실", "하향", "약세", "매도", "리콜",
          "소송", "제재", "횡령", "배임", "유상증자", "신저가", "우려", "쇼크", "중단", "취소", "감자", "관리종목"]
POS_EN = ["surge", "soar", "beat", "record", "growth", "upgrade", "rally", "gain", "jump", "profit",
          "strong", "buy", "approval", "launch", "raise", "outperform", "bullish", "buyback"]
NEG_EN = ["fall", "drop", "plunge", "miss", "loss", "downgrade", "cut", "weak", "lawsuit", "probe",
          "recall", "sell", "decline", "slump", "bearish", "warning", "layoff", "fraud", "halt"]


def headline_score(title: str, lang: str) -> float:
    t = title.lower()
    pos, neg = (POS_KO, NEG_KO) if lang == "ko" else (POS_EN, NEG_EN)
    p = sum(w in t for w in pos)
    n = sum(w in t for w in neg)
    return 0.0 if p + n == 0 else (p - n) / (p + n)


def google_news(query: str, lang: str = "ko", limit: int = 15) -> list[dict]:
    import feedparser
    if lang == "ko":
        params = {"q": query, "hl": "ko", "gl": "KR", "ceid": "KR:ko"}
    else:
        params = {"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(params)
    items = []
    try:
        r = requests.get(url, headers=UA, timeout=15)
        feed = feedparser.parse(r.content)
        for e in feed.entries[:limit]:
            published = None
            if getattr(e, "published_parsed", None):
                published = dt.datetime(*e.published_parsed[:6])
            title = e.title
            items.append({"title": title, "link": e.link, "published": published,
                          "source": getattr(getattr(e, "source", None), "title", ""),
                          "type": "뉴스", "score": headline_score(title, lang)})
    except Exception as e:  # noqa: BLE001
        log.warning("뉴스 수집 실패 %s: %s", query, e)
    return items


def dart_disclosures(code: str, days: int = 30) -> list[dict]:
    if not config.DART_API_KEY:
        return []
    try:
        # 종목코드 -> 고유번호 매핑 없이도 corp_code 대신 stock_code 검색은 불가하므로 전체 목록을 필터
        end = dt.date.today()
        params = {"crtfc_key": config.DART_API_KEY, "bgn_de": (end - dt.timedelta(days=days)).strftime("%Y%m%d"),
                  "end_de": end.strftime("%Y%m%d"), "page_count": 100}
        r = requests.get("https://opendart.fss.or.kr/api/list.json", params=params, timeout=15).json()
        out = []
        for it in r.get("list", []):
            if it.get("stock_code") == code:
                out.append({"title": it["report_nm"], "type": "공시",
                            "link": f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={it['rcept_no']}",
                            "published": dt.datetime.strptime(it["rcept_dt"], "%Y%m%d"),
                            "source": "DART", "score": headline_score(it["report_nm"], "ko")})
        return out
    except Exception as e:  # noqa: BLE001
        log.warning("DART 실패 %s: %s", code, e)
        return []


def sec_filings(ticker: str, limit: int = 10) -> list[dict]:
    import feedparser
    url = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK="
           f"{ticker}&type=&dateb=&owner=include&count={limit}&output=atom")
    out = []
    try:
        r = requests.get(url, headers={"User-Agent": "stock-analyzer research admin@example.com"}, timeout=15)
        feed = feedparser.parse(r.content)
        for e in feed.entries[:limit]:
            title = e.title
            published = dt.datetime(*e.updated_parsed[:6]) if getattr(e, "updated_parsed", None) else None
            out.append({"title": title, "link": e.link, "published": published, "source": "SEC",
                        "type": "공시", "score": 0.0})
    except Exception as e:  # noqa: BLE001
        log.warning("SEC 실패 %s: %s", ticker, e)
    return out


def collect(code: str, name: str, market: str) -> list[dict]:
    if market == "NASDAQ":
        items = google_news(f"{name} stock", "en") + sec_filings(code)
    else:
        items = google_news(f"{name} 주가", "ko")
        disc = dart_disclosures(code)
        items += disc if disc else [dict(i, type="공시") for i in google_news(f"{name} 공시", "ko", 8)]
    items.sort(key=lambda x: x["published"] or dt.datetime.min, reverse=True)
    return items


def news_sentiment(items: list[dict], half_life_days: float = 3.0) -> float:
    """최근 기사일수록 가중치를 크게 준 평균 감성 점수 (-1~1)."""
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    num = den = 0.0
    for it in items:
        if it.get("published") is None:
            continue
        age = max((now - it["published"]).total_seconds() / 86400, 0)
        if age > 30:
            continue
        w = 0.5 ** (age / half_life_days)
        num += w * it["score"]
        den += w
    return num / den if den else 0.0
