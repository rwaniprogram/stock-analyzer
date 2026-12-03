# -*- coding: utf-8 -*-
"""주식 매수/매도 판단 대시보드 (심플 버전).  실행: streamlit run app.py"""
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from analyzer import data as D
from analyzer import intraday as I
from analyzer import journal as J
from analyzer import model as M
from analyzer import strategy as S
from analyzer import pipeline as P

st.set_page_config(page_title="주식 매매 판단", page_icon="📈", layout="centered")
UP, DOWN = "#f04452", "#3182f6"  # 한국식: 상승 빨강, 하락 파랑
KST, NY = ZoneInfo("Asia/Seoul"), ZoneInfo("America/New_York")


# ---------------------------------------------------------------- 공통
def secret(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:  # noqa: BLE001
        return default


DATA_URL = secret("DATA_URL")
APP_PASSWORD = secret("APP_PASSWORD")


def mtimes():
    return tuple(p.stat().st_mtime if p.exists() else 0 for p in (P.RESULTS, P.QUOTES, P.NEWS))


@st.cache_data(show_spinner=False)
def load_all(_key):
    return P.load(P.PRICES), P.load(P.RESULTS), P.load(P.QUOTES), P.load(P.NEWS, {})


@st.cache_data(ttl=300, show_spinner=False)
def live_quotes(tickers: tuple) -> pd.DataFrame:
    try:
        return D.fetch_latest_quotes(list(tickers))
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def next_hour(yf_ticker: str) -> dict:
    try:
        return I.predict_next_hour(I.fetch_bars(yf_ticker))
    except Exception:  # noqa: BLE001
        return {}


@st.fragment(run_every=120)
def auto_refresh():
    if DATA_URL:
        P.sync_remote(DATA_URL)
    if st.session_state.get("_mt") != mtimes():
        if "_mt" in st.session_state:
            st.rerun(scope="app")
        st.session_state["_mt"] = mtimes()


def pct(x, digits=1):
    return "-" if x is None or pd.isna(x) else f"{x * 100:+.{digits}f}%"


def money(x, market):
    if x is None or pd.isna(x):
        return "-"
    return f"{x:,.0f}원" if market in ("KOSPI", "KOSDAQ") else f"${x:,.2f}"


def arrow(r):
    return "▲" if r > 0 else "▼" if r < 0 else "-"


def color(r):
    return UP if r > 0 else DOWN if r < 0 else "#888"


def next_bday(d: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(d) + pd.offsets.BDay(1)


WEEK = "월화수목금토일"


def day_label(d) -> str:
    return f"{d.month}/{d.day}({WEEK[d.weekday()]})"


# ---------------------------------------------------------------- 로그인 / 데이터
if APP_PASSWORD and not st.session_state.get("auth"):
    st.markdown("### 📈 주식 매수·매도 판단")
    pw = st.text_input("비밀번호", type="password")
    if pw == APP_PASSWORD:
        st.session_state["auth"] = True
        st.rerun()
    elif pw:
        st.error("비밀번호가 달라요.")
    st.stop()

if DATA_URL:
    P.sync_remote(DATA_URL)
auto_refresh()
prices, results, quotes_file, news = load_all(mtimes())

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {font-family:'Noto Sans KR',sans-serif}
.block-container{padding-top:3.2rem;padding-left:1rem;padding-right:1rem;max-width:720px}
.nm{font-size:1.35rem;font-weight:800;letter-spacing:-.02em}.cd{font-size:.85rem;color:#8b95a1;margin-left:6px}
.px{font-size:2.1rem;font-weight:800;letter-spacing:-.03em;line-height:1.15}
.chg{font-size:.95rem;font-weight:600}.muted{color:#8b95a1;font-size:.82rem}
.card{background:var(--secondary-background-color,#f9fafb);border-radius:16px;padding:16px 18px;margin:10px 0}
.ct{font-size:.86rem;color:#6b7684;font-weight:600;margin-bottom:8px}
.badge{display:inline-block;font-size:1.5rem;font-weight:800;color:#fff;border-radius:12px;padding:6px 18px;margin-right:10px}
.line{font-size:1.02rem;font-weight:600;line-height:1.5;margin-top:10px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.cell{background:var(--background-color,#fff);border-radius:12px;padding:10px 12px}
.cell .k{font-size:.8rem;color:#6b7684}.cell .v{font-size:1.25rem;font-weight:800;letter-spacing:-.02em}.cell .s{font-size:.78rem}
.big{font-size:2.3rem;font-weight:800;letter-spacing:-.03em}
.bar{height:10px;border-radius:5px;background:#e5e8eb;overflow:hidden;margin:6px 0 10px}
.bar>div{height:100%;border-radius:5px}
.rs{margin:0;padding-left:1.1em;line-height:1.7}
.row{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid rgba(128,128,128,.12);font-size:.92rem}
.row:last-child{border-bottom:none}
</style>""", unsafe_allow_html=True)
if not results or not prices:
    if DATA_URL:
        st.info("아직 첫 데이터 갱신이 끝나지 않았어요. 잠시 뒤 다시 열어주세요.")
    else:
        st.info("아직 분석 데이터가 없어요. `update_once.bat` 을 실행하거나 아래 버튼을 누르세요. (5~15분)")
        if st.button("지금 전체 갱신"):
            with st.status("전체 갱신 중...", expanded=True):
                P.full_update(progress=st.write)
            st.cache_data.clear()
            st.rerun()
    st.stop()

uni = results["universe"]
preds = results["predictions"]
short = results.get("short", {})
tickers = tuple(list(config.INDICES.values()) + ["^SOX"] + uni["yf_ticker"].tolist())
q = live_quotes(tickers)
if q.empty and quotes_file:
    q = quotes_file["quotes"]


def quote(yf_ticker, fallback_df=None):
    if not q.empty and yf_ticker in q.index:
        return float(q.loc[yf_ticker, "price"]), float(q.loc[yf_ticker, "change_pct"]) / 100, q.loc[yf_ticker, "time"]
    if fallback_df is not None and len(fallback_df) > 1:
        c = fallback_df["Close"]
        return float(c.iloc[-1]), float(c.iloc[-1] / c.iloc[-2] - 1), c.index[-1]
    return None, None, None


# ---------------------------------------------------------------- 다음날 예측 (국내는 실시간 미국장 반영)
@st.cache_data(ttl=300, show_spinner=False)
def next_day_table(_key) -> tuple[pd.DataFrame, str]:
    frames, notes = [], []
    for grp, sh in short.items():
        X = sh["latest_X"].copy()
        note = ""
        if sh.get("use_ovn"):
            live_ok = False
            for tk, col in (("^IXIC", "us_ovn"), ("^SOX", "sox_ovn")):
                if not q.empty and tk in q.index:
                    t = pd.Timestamp(q.loc[tk, "time"])
                    t = t.tz_localize("UTC") if t.tzinfo is None else t
                    us_date = t.tz_convert(NY).date()
                    same = X["date"].dt.date == us_date
                    if same.any():
                        X.loc[same, col] = float(q.loc[tk, "change_pct"]) / 100
                        live_ok = True
            note = "간밤 미국장(나스닥·반도체) 등락 반영" if live_ok or (X["us_ovn"] != 0).any() else "미국장 열리기 전이라 미국장 정보 없이 예측"
        out = M.predict_short(sh, X)
        out["date"] = X["date"]
        frames.append(out)
        if note:
            notes.append(note)
    return (pd.concat(frames) if frames else pd.DataFrame()), " · ".join(notes)


nd, nd_note = next_day_table((results["updated"], len(q)))


def reliability(market, h):
    """백테스트에서 기준선보다 나았던 만큼만 그 예측을 믿는다 (0~1)."""
    s = results["backtests"].get(("US" if market == "NASDAQ" else "KR", h)) or {}
    if not s:
        return 0.0
    edge = s["accuracy"] - max(s["base_up_rate"], 1 - s["base_up_rate"])
    return float(np.clip(edge / 0.04, 0, 1))


def shrink(p, rel):
    return None if p is None else 0.5 + (p - 0.5) * rel


def signals(code, market):
    a = results["analysis"].get(code, {})
    trend = a.get("trend", {}).get("trend", "")
    p5, p20 = preds.get((code, 5)), preds.get((code, 20))
    p1 = float(nd.loc[code, "p_close"]) if code in nd.index else None
    v = (p5 or {}).get("value_score", 0.0)
    n = (p5 or {}).get("news_score", 0.0)
    ver = M.verdict(shrink(p1, reliability(market, 1)),
                    shrink(p5 and p5["prob_final"], reliability(market, 5)),
                    shrink(p20 and p20["prob_final"], reliability(market, 20)), trend, v, n)
    return ver, p1, p5, p20


# ---------------------------------------------------------------- 화면
plans = results.get("plans", {})
ACTION_COLOR = {"매수": UP, "관망": "#8b95a1", "매도": DOWN}


def won(x, market, sign=False):
    if x is None or pd.isna(x):
        return "-"
    if market == "NASDAQ":
        return f"{'+' if sign and x > 0 else ''}${x:,.2f}"
    return f"{'+' if sign and x > 0 else ''}{x:,.0f}원"


def stock_label(r):
    return f"{'★ ' if r.watch else ''}{r.name} · {r.code}"


# ---- 전 종목 목록 (검색용) + 전 종목 스캔 결과
from analyzer import universe as U  # noqa: E402

scan_obj = P.load(config.DATA_DIR / "scan.pkl") or {}
scan_tbl = scan_obj.get("table", pd.DataFrame())
listing = U.load_listing()
allst = pd.concat([uni[["code", "name", "market", "yf_ticker", "watch"]],
                   listing.assign(watch=False)[["code", "name", "market", "yf_ticker", "watch"]] if not listing.empty else None],
                  ignore_index=True).drop_duplicates("code")
allst["code"] = allst["code"].astype(str)
META = allst.set_index("code")


@st.cache_data(ttl=3600, show_spinner=False)
def live_history(yf_ticker: str, code: str) -> pd.DataFrame:
    from analyzer import data as D2
    return D2.fetch_history(yf_ticker, code if not yf_ticker[0].isalpha() or "." in yf_ticker else None)


def get_df(code):
    df_ = prices["prices"].get(code)
    if df_ is None:
        m_ = META.loc[code]
        df_ = live_history(m_["yf_ticker"], code)
    return df_


@st.cache_data(ttl=3600, show_spinner=False)
def live_plan(code: str) -> dict | None:
    """미리 계산된 판단이 없는 종목(전 종목 검색, 예전 데이터)은 그 자리에서 계산."""
    from analyzer import data as D2
    from analyzer import fundamental as F2
    try:
        m_ = META.loc[code]
        row = pd.DataFrame([{"code": code, "name": m_["name"], "market": m_["market"],
                             "yf_ticker": m_["yf_ticker"], "watch": bool(m_["watch"])}])
        df_ = get_df(code)
        if df_ is None or len(df_) < 150:
            return None
        idx_ = prices["indices"].get(m_["market"])
        frame = M.add_indicators(df_, idx_)
        f = dict(results["funds"].get(code, {}))
        if "statements" not in f:
            f.update({k: v for k, v in D2.fetch_fundamentals(m_["yf_ticker"]).items() if f.get(k) is None})
            f["statements"] = F2.fetch_statements(m_["yf_ticker"])
        pm = scan_obj.get("per_median") or results.get("per_median", {})
        return P.plan_all(row, {code: df_}, {code: frame}, {code: f}, pm).get(code)
    except Exception:  # noqa: BLE001
        return None


def stock_label(code):
    m_ = META.loc[code]
    return f"{'★ ' if m_['watch'] else ''}{m_['name']} · {code} · {m_['market']}"


codes = allst["code"].tolist()
labels = {c: stock_label(c) for c in codes}
if "code" not in st.session_state or st.session_state["code"] not in labels:
    st.session_state["code"] = next((r.code for r in uni.itertuples() if r.watch), uni["code"].iloc[0])

tab_stock, tab_list, tab_log = st.tabs(["종목", "관심·전체 종목", "예측 기록"])

# ======================================================== 관심·전체 종목 (토스 목록 스타일)
with tab_list:
    cells = []
    for name, tk in config.INDICES.items():
        price, chg, _ = quote(tk, prices["indices"].get(name))
        if price is None:
            continue
        cells.append(f"<div class='cell' style='flex:1'><div class='k'>{name}</div><div style='font-weight:800'>{price:,.2f}</div>"
                     f"<div class='chg' style='color:{color(chg)};font-size:.85rem'>{arrow(chg)} {abs(chg) * 100:.2f}%</div></div>")
    st.markdown("<div class='card' style='display:flex;gap:8px;padding:10px'>" + "".join(cells) + "</div>",
                unsafe_allow_html=True)
    group = st.segmented_control("보기", ["관심 종목", "주요 종목", "전체 종목"], default="관심 종목",
                                 label_visibility="collapsed", key="grp") or "관심 종목"
    sub = uni[uni["watch"]] if group == "관심 종목" else uni
    rows = []
    if group == "전체 종목":
        sub = uni.iloc[0:0]
        if scan_tbl.empty:
            st.info("전 종목 스캔 결과가 아직 없어요. 하루 두 번(18시·07시경) 자동으로 계산돼요. "
                    "그 전에도 '종목' 탭 검색창에서 아무 종목이나 검색하면 바로 분석돼요.")
        else:
            f1, f2 = st.columns(2)
            mk = f1.multiselect("시장", ["KOSPI", "KOSDAQ", "NASDAQ"], default=["KOSPI", "KOSDAQ", "NASDAQ"])
            acts = f2.multiselect("판단", ["매수", "관망", "매도"], default=["매수"])
            v = scan_tbl[scan_tbl["market"].isin(mk) & scan_tbl["action"].isin(acts)].sort_values("score", ascending=False)
            st.caption(f"{len(scan_tbl):,}종목 중 {len(v):,}종목 · 점수 높은 순 상위 300개 · "
                       f"스캔 {scan_obj['updated']:%m/%d %H:%M} (재무 데이터가 아직 없는 종목은 중립으로 계산)")
            for x in v.head(300).itertuples():
                rows.append({"code": x.code, "종목": x.name, "현재가": money(x.price, x.market),
                             "등락": f"{arrow(x.chg)}{abs(x.chg) * 100:.2f}%", "판단": x.action,
                             "성공확률": f"{x.p2 * 100:.0f}%" if pd.notna(x.p2) else "-",
                             "_s": x.score})
    for r in sub.itertuples():
        pl = plans.get(r.code, {})
        price, chg, _ = quote(r.yf_ticker, prices["prices"].get(r.code))
        rows.append({"code": r.code, "종목": r.name, "현재가": money(price, r.market),
                     "등락": f"{arrow(chg)}{abs(chg) * 100:.2f}%" if chg is not None else "-",
                     "판단": pl.get("action", "-"),
                     "성공확률": f"{pl['prob']['p2'] * 100:.0f}%" if pl.get("prob", {}).get("p2") is not None else "-"})
    tbl = pd.DataFrame(rows)
    if not tbl.empty:
        order = {"매수": 0, "관망": 1, "매도": 2}
        if "_s" in tbl.columns:
            tbl = tbl.drop(columns=["_s"]).reset_index(drop=True)
        else:
            tbl = tbl.sort_values("판단", key=lambda s: s.map(order).fillna(3)).reset_index(drop=True)

        def style_row(row):
            c = ACTION_COLOR.get(row["판단"], "#8b95a1")
            ch = UP if str(row["등락"]).startswith("▲") else DOWN if str(row["등락"]).startswith("▼") else "#333"
            return [f"color:{c};font-weight:700" if k == "판단" else f"color:{ch}" if k == "등락" else "" for k in row.index]

        ev = st.dataframe(tbl.drop(columns=["code"]).style.apply(style_row, axis=1), hide_index=True,
                          width="stretch", on_select="rerun", selection_mode="single-row", key="list",
                          height=min(36 * (len(tbl) + 1) + 4, 560))
        sel_now = (group, tuple(ev.selection.rows)) if ev else None
        if ev and ev.selection.rows and st.session_state.get("_last_sel") != sel_now:
            st.session_state["_last_sel"] = sel_now
            picked = tbl.loc[ev.selection.rows[0], "code"]
            if picked != st.session_state["code"]:
                st.session_state["code"] = picked
                st.session_state["pick"] = labels[picked]
                st.rerun()
        st.caption("종목을 누르면 '종목' 탭에 자세히 나와요.")

# ======================================================== 종목 (네이버증권 종목 화면 스타일)
with tab_stock:
    opts = list(labels.values())
    if st.session_state.get("pick") not in opts:
        st.session_state["pick"] = labels[st.session_state["code"]]
    choice = st.selectbox("종목 검색", opts, key="pick", label_visibility="collapsed")
    code = choice.split(" · ")[1]
    st.session_state["code"] = code
    _m = META.loc[code]
    from types import SimpleNamespace
    r = SimpleNamespace(code=code, name=_m["name"], market=_m["market"], yf_ticker=_m["yf_ticker"], watch=bool(_m["watch"]))
    with st.spinner("시세를 불러오는 중..."):
        df = get_df(code)
    if df is None or len(df) < 150:
        st.warning("이 종목은 시세 데이터가 부족해서(상장 직후 등) 분석할 수 없어요.")
        st.stop()
    pl = plans.get(code)
    if not pl:  # 미리 계산된 판단이 없으면 이 종목만 즉석에서 계산
        with st.spinner("이 종목의 재무제표를 불러와 매매 판단을 계산하는 중... (5~10초)"):
            pl = live_plan(code)
    if not q.empty and r.yf_ticker not in q.index:
        q1 = live_quotes((r.yf_ticker,))
        if not q1.empty:
            q = pd.concat([q, q1])
    price, chg, qtime = quote(r.yf_ticker, df)
    prev = price / (1 + chg) if price and chg is not None else None

    # --- 이름·현재가
    st.markdown(f"<span class='nm'>{r.name}</span><span class='cd'>{r.code} · {r.market}</span>", unsafe_allow_html=True)
    diff = price - prev if prev else 0
    st.markdown(f"<div class='px'>{won(price, r.market)}</div>"
                f"<div class='chg' style='color:{color(chg or 0)}'>전일대비 {arrow(chg or 0)} {won(abs(diff), r.market)} "
                f"({(chg or 0) * 100:+.2f}%)</div>", unsafe_allow_html=True)

    if not pl:
        st.info("이 종목의 재무 데이터를 가져오지 못해 매매 판단을 계산하지 못했어요. "
                "잠시 뒤 다시 열거나, PC 버전이라면 update_once.bat 으로 전체 갱신을 한 번 실행해 주세요.")
    else:
        lv = S.levels(df, r.market, price)  # 실시간 가격 기준으로 매매가 재계산
        act = pl["action"]
        ac = ACTION_COLOR[act]

        # 1. 액션
        st.markdown(f"""<div class='card'><div class='ct'>지금 판단 · 기준일 {pl['as_of']}</div>
<span class='badge' style='background:{ac}'>{act}</span><span class='muted'>종합 {pl['score']:.0f}점 / 100</span>
<div class='line'>{pl['line']}</div></div>""", unsafe_allow_html=True)

        # 2. 매수가·매도가
        def pc(x):
            v = x / lv["current"] - 1
            return f"<span style='color:{color(v)}'>현재가 대비 {v * 100:+.1f}%</span>"
        head = "매수한다면" if act != "매도" else "보유 중이라면 (매도 기준)"
        st.markdown(f"""<div class='card'><div class='ct'>{head}</div><div class='grid'>
<div class='cell'><div class='k'>권장 매수가</div><div class='v'>{won(lv['entry'], r.market)} 이하</div><div class='s'>{pc(lv['entry'])}</div></div>
<div class='cell'><div class='k'>손절가</div><div class='v' style='color:{DOWN}'>{won(lv['stop'], r.market)}</div><div class='s'>매수가 대비 {(lv['stop'] / lv['entry'] - 1) * 100:+.1f}%</div></div>
<div class='cell'><div class='k'>1차 목표 매도가</div><div class='v' style='color:{UP}'>{won(lv['target1'], r.market)}</div><div class='s'>매수가 대비 {(lv['target1'] / lv['entry'] - 1) * 100:+.1f}%</div></div>
<div class='cell'><div class='k'>기본 목표 매도가</div><div class='v' style='color:{UP}'>{won(lv['target2'], r.market)}</div><div class='s'>매수가 대비 {(lv['target2'] / lv['entry'] - 1) * 100:+.1f}%</div></div>
</div><div class='muted' style='margin-top:8px'>손절폭은 최근 변동폭(ATR)의 2.5배(최대 12%), 목표가는 손절폭의 1배·2배예요.</div></div>""",
                    unsafe_allow_html=True)

        # 3. 성공 확률
        pr = pl["prob"]
        if pr.get("p2") is not None:
            p2 = pr["p2"]
            bar_c = UP if p2 >= 0.4 else "#ffb31a" if p2 >= 0.33 else DOWN
            st.markdown(f"""<div class='card'><div class='ct'>성공 확률</div>
<span class='big' style='color:{bar_c}'>{p2 * 100:.0f}%</span>
<div class='bar'><div style='width:{p2 * 100:.0f}%;background:{bar_c}'></div></div>
<div style='font-size:.92rem'><b>성공 기준</b>: {S.HOLD_DAYS}영업일 안에 기본 목표가 {won(lv['target2'], r.market)}에 도달 (그 전에 손절가 {won(lv['stop'], r.market)}에 닿으면 실패)</div>
<div class='muted' style='margin-top:6px'>1차 목표가 도달 확률 {pr['p1'] * 100:.0f}% · 이 종목의 평소 확률 {pr['base2'] * 100:.0f}% · 손익비 2:1이라 33%를 넘어야 기대수익이 플러스예요</div></div>""",
                        unsafe_allow_html=True)

        # 4. 이유
        st.markdown("<div class='card'><div class='ct'>이유</div><ul class='rs'>" +
                    "".join(f"<li>{x}</li>" for x in pl["reasons"]) + "</ul></div>", unsafe_allow_html=True)
        with st.expander("상세 근거 보기"):
            m, fd = pl["metrics"], pl["fund"]
            st.markdown("**① 펀더멘털 (기본 점수 %.0f점)**" % fd["score"])
            for k, v in fd["parts"].items():
                st.markdown(f"<div class='row'><span>{k}</span><span>{v:.0f}점</span></div>", unsafe_allow_html=True)
            f = results["funds"].get(code, {})
            _per, _pbr = f.get("per") or pl.get("per"), f.get("pbr") or pl.get("pbr")

            def big(x):
                if x is None or pd.isna(x):
                    return "-"
                return f"{x / 1e8:,.0f}억원" if r.market != "NASDAQ" else f"${x / 1e9:,.2f}B"
            facts = [("매출 성장(전년 대비)", pct(m.get("rev_yoy"))), ("영업이익 성장(전년 대비)", pct(m.get("op_yoy"))),
                     ("영업이익률", pct(m.get("op_margin"))), ("ROE", pct(m.get("roe"))),
                     ("영업현금흐름(최근 4분기)", big(m.get("ocf_ttm"))), ("잉여현금흐름(최근 4분기)", big(m.get("fcf_ttm"))),
                     ("부채비율(부채/자본)", f"{m['debt_to_equity'] * 100:.0f}%" if m.get("debt_to_equity") is not None else "-"),
                     ("유동비율", f"{m['current_ratio'] * 100:.0f}%" if m.get("current_ratio") is not None else "-"),
                     ("PER", f"{_per:.1f}" if _per and _per > 0 else "적자" if _per else "-"),
                     ("PBR", f"{_pbr:.2f}" if _pbr else "-"),
                     ("사용한 최근 결산", m.get("last_period") or "-")]
            st.markdown("".join(f"<div class='row'><span class='muted'>{k}</span><span>{v}</span></div>" for k, v in facts),
                        unsafe_allow_html=True)
            st.markdown("**② 수급·실적 추세 (보정 %+.0f점)**" % pl["adjust"]["total"])
            st.markdown("".join(f"<div class='row'><span>{k}</span><span>{v:+d}점 · <span class='muted'>{t}</span></span></div>"
                                for k, v, t in pl["adjust"]["items"]), unsafe_allow_html=True)
            st.markdown("**③ 리스크**")
            risks = list(pl["blocks"]) or ["매수 차단 조건 없음"]
            vol = results["analysis"].get(code, {}).get("trend", {}).get("vol20")
            if vol:
                risks.append(f"연 변동성 {vol * 100:.0f}% · 손절 시 예상 손실 {(lv['stop'] / lv['entry'] - 1) * 100:.1f}%")
            st.markdown("\n".join(f"- {x}" for x in risks))
            st.caption("재무 데이터는 결산 후 공시가 끝났을 시점(분기 45일·연간 90일)이 지난 것만 사용해요. "
                       "증권사 목표주가·테마·뉴스 분위기는 매수 근거로 쓰지 않아요.")

    # --- 차트 (매매가 선 표시)
    per = st.segmented_control("기간", ["1개월", "3개월", "1년", "5년"], default="3개월",
                               label_visibility="collapsed", key="per") or "3개월"
    n = {"1개월": 22, "3개월": 66, "1년": 250, "5년": 1300}[per]
    c = df["Close"].tail(n)
    up_ = c.iloc[-1] >= c.iloc[0]
    fig = go.Figure(go.Scatter(x=c.index, y=c.values, mode="lines", line=dict(color=UP if up_ else DOWN, width=2),
                               fill="tozeroy", fillcolor="rgba(240,68,82,.06)" if up_ else "rgba(49,130,246,.06)",
                               hovertemplate="%{x|%Y-%m-%d}<br>%{y:,.0f}<extra></extra>"))
    if pl:
        for y, name, col in ((lv["target2"], "기본 목표", UP), (lv["target1"], "1차 목표", UP),
                             (lv["entry"], "권장 매수", "#333"), (lv["stop"], "손절", DOWN)):
            fig.add_hline(y=y, line=dict(color=col, width=1, dash="dot"), annotation_text=name,
                          annotation_position="right", annotation_font_size=10, annotation_font_color=col)
    lo_ = min(c.min(), lv["stop"] if pl else c.min()) * 0.98
    hi_ = max(c.max(), lv["target2"] if pl else c.max()) * 1.02
    fig.update_layout(height=260, margin=dict(l=0, r=60, t=6, b=0), showlegend=False,
                      xaxis=dict(fixedrange=True, showgrid=False), yaxis=dict(fixedrange=True, range=[lo_, hi_], side="left",
                                                                            gridcolor="rgba(128,128,128,.12)"))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # --- 기존 단기 예측 (참고용)
    with st.expander("참고: 단기 예측 (1시간·다음 거래일)"):
        ver, p1, p5, p20 = signals(code, r.market)
        nh = next_hour(r.yf_ticker)
        items = []
        if nh:
            items.append(("다음 1시간", nh["exp_ret"], nh["prob_up"], f"적중률 {nh['accuracy'] * 100:.0f}%"))
        if code in nd.index:
            row = nd.loc[code]
            bt1 = results["backtests"].get(("US" if r.market == "NASDAQ" else "KR", 1)) or {}
            items.append((f"{day_label(next_bday(row['date']))} 종가", row["r_close"], row["p_close"],
                          f"적중률 {bt1['accuracy'] * 100:.0f}%" if bt1 else ""))
            if "p_open" in nd.columns and not pd.isna(row.get("p_open")):
                bto = results["backtests"].get(("KR", "1open")) or {}
                items.append((f"{day_label(next_bday(row['date']))} 시초가", row["r_open"], row["p_open"],
                              f"적중률 {bto['accuracy'] * 100:.0f}%" if bto else ""))
        st.markdown("".join(f"<div class='row'><span>{h}</span><span style='color:{color(rr)}'>{arrow(rr)} {abs(rr) * 100:.1f}% "
                            f"<span class='muted'>(상승확률 {pp * 100:.0f}%, {s})</span></span></div>"
                            for h, rr, pp, s in items) or "데이터 없음", unsafe_allow_html=True)
        if nd_note:
            st.caption(nd_note)

    # --- 이 종목 예측 기록
    jdf = J.load()
    mine = jdf[jdf["code"].astype(str) == code].sort_values("date", ascending=False).head(10)
    if not mine.empty:
        with st.expander(f"이 종목 예측 기록 ({len(mine)}건)"):
            show = mine[["date", "action", "entry", "result", "ret", "cause"]].rename(columns={
                "date": "기준일", "action": "판단", "entry": "매수가", "result": "결과", "ret": "수익률", "cause": "원인"})
            show["수익률"] = show["수익률"].map(lambda x: pct(x) if pd.notna(x) else "")
            st.dataframe(show, hide_index=True, width="stretch")

# ======================================================== 예측 기록
with tab_log:
    jdf = J.load()
    jdf = jdf[jdf["code"].astype(str).isin(codes)]  # 현재 분석 대상 종목만
    if jdf.empty:
        st.info("아직 기록이 없어요. 전체 갱신이 돌 때마다 그날의 판단이 쌓여요.")
    else:
        sm = J.summary(jdf)
        done = jdf[jdf["result"] != "진행중"]
        st.markdown(f"""<div class='card' style='display:flex;gap:8px;padding:10px'>
<div class='cell' style='flex:1'><div class='k'>전체 기록</div><div class='v'>{len(jdf)}건</div></div>
<div class='cell' style='flex:1'><div class='k'>결과 나온 매수</div><div class='v'>{sm.get('n', 0)}건</div></div>
<div class='cell' style='flex:1'><div class='k'>매수 성공률</div><div class='v'>{f"{sm['win_rate'] * 100:.0f}%" if sm else "-"}</div></div>
</div>""", unsafe_allow_html=True)
        only_fail = st.toggle("틀린 것만 보기")
        view = jdf.copy()
        if only_fail:
            view = view[view["result"].isin(["실패(손절)", "1차 목표 도달 후 손절", "만료", "빗나감(상승)"])]
        view = view.sort_values("date", ascending=False)
        cols_ = ["date", "name", "action", "entry", "stop", "target2", "prob", "result", "ret", "cause", "memo"]
        shown = view[cols_].rename(columns={"date": "기준일", "name": "종목", "action": "판단", "entry": "매수가",
                                            "stop": "손절가", "target2": "목표가", "prob": "성공확률", "result": "결과",
                                            "ret": "수익률", "cause": "자동 추정 원인", "memo": "메모"})
        for col_ in ("매수가", "손절가", "목표가"):
            shown[col_] = [won(v, mk) for v, mk in zip(view[{"매수가": "entry", "손절가": "stop", "목표가": "target2"}[col_]], view["market"])]
        shown["성공확률"] = shown["성공확률"].map(lambda x: f"{x * 100:.0f}%" if pd.notna(x) else "")
        shown["수익률"] = shown["수익률"].map(lambda x: pct(x) if pd.notna(x) else "")
        edited = st.data_editor(shown, hide_index=True, width="stretch", disabled=[c for c in shown.columns if c != "메모"],
                                key="journal_edit")
        if DATA_URL:
            st.caption("클라우드에서는 메모가 저장되지 않아요. PC 버전에서 메모를 남기면 data/journal.csv 에 저장돼요.")
        elif st.button("메모 저장"):
            full = J.load()
            memo = dict(zip(view["date"].astype(str) + "|" + view["code"].astype(str), edited["메모"]))
            k = full["date"].astype(str) + "|" + full["code"].astype(str)
            full["memo"] = [memo.get(x, m) for x, m in zip(k, full["memo"])]
            J.save(full)
            st.success("저장했어요.")
        st.caption("매수 판단은 60영업일 안에 기본 목표가 도달이면 성공, 손절가가 먼저면 실패예요. "
                   "관망·매도는 20영업일 뒤 실제 흐름을 기록해요.")

st.caption(f"분석 {results['updated']:%m/%d %H:%M} · 시세는 15~20분 지연될 수 있어요 · "
           "⚠️ 투자 판단의 참고용이며 수익을 보장하지 않아요.")
