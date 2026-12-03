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
from analyzer import model as M
from analyzer import pipeline as P

st.set_page_config(page_title="주식 매수·매도 판단", page_icon="📈", layout="centered")
UP, DOWN = "#d62728", "#1f77b4"  # 한국식: 상승 빨강, 하락 파랑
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
.block-container{padding-top:2rem;padding-left:1rem;padding-right:1rem;max-width:760px}
.card{border-radius:14px;padding:14px 16px;margin:6px 0;border:1px solid rgba(128,128,128,.25)}
.verdict{font-size:2rem;font-weight:800;line-height:1.1}
.small{font-size:.85rem;opacity:.75}
.tile{border-radius:12px;padding:10px 12px;border:1px solid rgba(128,128,128,.25);text-align:center;height:100%}
.tile .h{font-size:.8rem;opacity:.7}.tile .v{font-size:1.35rem;font-weight:700}.tile .s{font-size:.78rem;opacity:.75}
@media (max-width:640px){[data-testid="stHorizontalBlock"]{flex-wrap:nowrap !important;gap:.4rem !important}
 [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{min-width:0 !important;width:auto !important;flex:1 1 0 !important}
 .tile .v{font-size:1.1rem}.verdict{font-size:1.7rem}}
</style>""", unsafe_allow_html=True)
st.markdown("### 📈 주식 매수·매도 판단")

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


# ---------------------------------------------------------------- 시장 요약
cols = st.columns(3)
for col, (name, tk) in zip(cols, config.INDICES.items()):
    price, chg, _ = quote(tk, prices["indices"].get(name))
    if price is None:
        continue
    col.markdown(f"<div class='tile'><div class='h'>{name}</div><div class='v'>{price:,.0f}</div>"
                 f"<div class='s' style='color:{color(chg)}'>{arrow(chg)} {abs(chg) * 100:.2f}%</div></div>",
                 unsafe_allow_html=True)

# ---------------------------------------------------------------- 종목 목록
st.write("")
group = st.segmented_control("보기", ["관심 종목", "국내", "미국"], default="관심 종목",
                             label_visibility="collapsed") or "관심 종목"
sub = uni[uni["watch"]] if group == "관심 종목" else uni[uni.market.isin(["KOSPI", "KOSDAQ"])] if group == "국내" else uni[uni.market == "NASDAQ"]

rows = []
for r in sub.itertuples():
    ver, p1, _, _ = signals(r.code, r.market)
    price, chg, _ = quote(r.yf_ticker, prices["prices"].get(r.code))
    r1 = float(nd.loc[r.code, "r_close"]) if r.code in nd.index else None
    rows.append({"code": r.code, "종목": r.name, "의견": ver["label"],
                 "다음날": f"{arrow(r1)}{abs(r1) * 100:.1f}% ({p1 * 100:.0f}%)" if r1 is not None else "-",
                 "현재가": money(price, r.market),
                 "오늘": f"{arrow(chg)}{abs(chg) * 100:.1f}%" if chg is not None else "-",
                 "_score": ver["score"]})
tbl = pd.DataFrame(rows)
if tbl.empty:
    st.info("종목이 없어요. config.py 의 관심 종목을 확인하세요.")
    st.stop()
tbl = tbl.sort_values("_score", ascending=False).reset_index(drop=True)


def style_row(row):
    c = {"적극 매수": UP, "매수": UP, "매도": DOWN, "적극 매도": DOWN}.get(row["의견"], "#888")
    return [f"color:{c};font-weight:700" if k == "의견" else "" for k in row.index]


ev = st.dataframe(tbl.drop(columns=["code", "_score"]).style.apply(style_row, axis=1), hide_index=True,
                  width="stretch", on_select="rerun", selection_mode="single-row",
                  height=min(36 * (len(tbl) + 1) + 4, 420))
st.caption("종목을 누르면 아래에 자세히 나와요. '다음날' 괄호 안은 상승 확률이에요.")

sel = ev.selection.rows[0] if ev and ev.selection.rows else 0
code = tbl.loc[sel, "code"]
r = next(x for x in uni.itertuples() if x.code == code)

# ---------------------------------------------------------------- 종목 상세
st.divider()
ver, p1, p5, p20 = signals(code, r.market)
df = prices["prices"][code]
price, chg, qtime = quote(r.yf_ticker, df)
st.markdown(f"#### {r.name} <span class='small'>{r.code} · {r.market}</span>", unsafe_allow_html=True)
st.markdown(f"<span style='font-size:1.5rem;font-weight:700'>{money(price, r.market)}</span> "
            f"<span style='color:{color(chg)}'>{arrow(chg)} {abs(chg) * 100:.2f}%</span>", unsafe_allow_html=True)

bar = int((ver["score"] + 100) / 2)
st.markdown(f"""<div class='card'>
<div class='small'>종합 의견</div>
<div class='verdict' style='color:{ver['color']}'>{ver['label']}</div>
<div style='height:8px;border-radius:4px;margin:10px 0 6px;background:linear-gradient(90deg,{DOWN},#ccc,{UP});position:relative'>
<div style='position:absolute;left:calc({bar}% - 6px);top:-4px;width:12px;height:16px;border-radius:3px;background:#222;border:2px solid #fff'></div></div>
<div class='small' style='display:flex;justify-content:space-between'><span>매도</span><span>관망</span><span>매수</span></div>
<div style='margin-top:8px'>{'<br>'.join('· ' + x for x in ver['reasons'])}</div>
</div>""", unsafe_allow_html=True)

# 예측 타일 3개: 1시간 / 내일 / 1주
with st.spinner("장중 1시간 예측 계산 중..."):
    nh = next_hour(r.yf_ticker)
last_date = df.index[-1]
tiles = []
if nh:
    tiles.append(("다음 1시간", nh["exp_ret"], nh["prob_up"], f"적중률 {nh['accuracy'] * 100:.0f}%"))
else:
    tiles.append(("다음 1시간", None, None, "장중 데이터 없음"))
if code in nd.index:
    row = nd.loc[code]
    bt1 = results["backtests"].get(("US" if r.market == "NASDAQ" else "KR", 1)) or {}
    tiles.append((f"{day_label(next_bday(row['date']))} 종가", row["r_close"], row["p_close"],
                  f"적중률 {bt1['accuracy'] * 100:.0f}%" if bt1 else "다음 거래일"))
if p5:
    bt5 = results["backtests"].get(("US" if r.market == "NASDAQ" else "KR", 5)) or {}
    tiles.append(("1주일 뒤", p5["exp_ret"], p5["prob_final"], f"적중률 {bt5['accuracy'] * 100:.0f}%" if bt5 else "5거래일"))
tc = st.columns(len(tiles))
for col, (h, rr, pp, s) in zip(tc, tiles):
    if rr is None:
        col.markdown(f"<div class='tile'><div class='h'>{h}</div><div class='v'>-</div><div class='s'>{s}</div></div>",
                     unsafe_allow_html=True)
        continue
    col.markdown(f"<div class='tile'><div class='h'>{h}</div><div class='v' style='color:{color(rr)}'>{arrow(rr)} {abs(rr) * 100:.1f}%</div>"
                 f"<div class='s'>상승확률 {pp * 100:.0f}%<br>{s}</div></div>", unsafe_allow_html=True)
if code in nd.index and "p_open" in nd.columns and not pd.isna(nd.loc[code, "p_open"]):
    ro, po = nd.loc[code, "r_open"], nd.loc[code, "p_open"]
    st.caption(f"{day_label(next_bday(nd.loc[code, 'date']))} 시초가 예상: {arrow(ro)} {abs(ro) * 100:.1f}% (상승확률 {po * 100:.0f}%) · {nd_note}")

# 차트: 최근 3개월 + 앞으로 5일 예상
c = df["Close"].tail(65)
fig = go.Figure()
fig.add_trace(go.Scatter(x=c.index, y=c.values, mode="lines", line=dict(color="#444", width=2), name="종가"))
if price is not None and qtime is not None and pd.Timestamp(qtime).date() > c.index[-1].date():
    c = pd.concat([c, pd.Series([price], index=[pd.Timestamp(pd.Timestamp(qtime).date())])])
    fig.add_trace(go.Scatter(x=c.index[-2:], y=c.values[-2:], mode="lines", line=dict(color="#444", width=2, dash="dot"), name="오늘(실시간)"))
if p5:
    fut = pd.bdate_range(c.index[-1], periods=6)
    base = c.iloc[-1]
    mid = [base * (1 + p5["exp_ret"] * i / 5) for i in range(6)]
    lo = [base * (1 + p5["ret_lo"] * i / 5) for i in range(6)]
    hi = [base * (1 + p5["ret_hi"] * i / 5) for i in range(6)]
    fig.add_trace(go.Scatter(x=list(fut) + list(fut[::-1]), y=hi + lo[::-1], fill="toself", mode="lines",
                             line=dict(width=0), fillcolor="rgba(255,165,0,.18)", name="예상 범위", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fut, y=mid, mode="lines", line=dict(color="orange", dash="dash", width=2), name="예상"))
fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                  xaxis=dict(fixedrange=True), yaxis=dict(fixedrange=True, side="right"))
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

with st.expander("근거 자세히 보기"):
    f = results["funds"].get(code, {})
    a = results["analysis"].get(code, {})
    t = a.get("trend", {})
    per = f"{f['per']:.1f}" if f.get("per") and f["per"] > 0 else ("적자" if f.get("per") else "-")
    pbr = f"{f['pbr']:.2f}" if f.get("pbr") else "-"
    st.markdown(f"- 차트: **{t.get('trend', '-')}**, {t.get('macd_text', '')}, RSI {t.get('rsi', 0):.0f} ({t.get('rsi_text', '')})\n"
                f"- 수익률: 1개월 {pct(t.get('ret_1m'))}, 3개월 {pct(t.get('ret_3m'))}, 1년 {pct(t.get('ret_1y'))}\n"
                f"- PER {per} · PBR {pbr} · 최근 영업이익 증감 {pct(f.get('op_growth'))}")
    s20 = a.get("similar", {}).get(20)
    if s20:
        st.markdown(f"- 지금과 비슷했던 과거 {s20['n']}번: 1달 뒤 {s20['up_ratio'] * 100:.0f}%가 올랐고 평균 {pct(s20['mean_ret'])}")
    st.markdown("**최근 뉴스·공시**")
    for it in news.get(code, [])[:6]:
        mood = "🔴" if it["score"] > 0 else "🔵" if it["score"] < 0 else "⚪"
        st.markdown(f"{mood} [{it['title']}]({it['link']})")

with st.expander("모델 적중률 (최근 1년 검증)"):
    rows = []
    names = {1: "내일 종가", "1open": "내일 시초가", 5: "1주일", 20: "1달"}
    for (grp, h), s in sorted(results["backtests"].items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if not s:
            continue
        rows.append({"시장": "국내" if grp == "KR" else "미국", "예측": names.get(h, h),
                     "적중률": f"{s['accuracy'] * 100:.1f}%",
                     "확신할 때": f"{s['confident_accuracy'] * 100:.1f}%" if s.get("confident_accuracy") else "-",
                     "기준선": f"{max(s['base_up_rate'], 1 - s['base_up_rate']) * 100:.1f}%"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("기준선 = 무조건 많이 나온 쪽(상승 또는 하락)만 찍었을 때의 적중률. '확신할 때' = 상승확률 60% 이상 또는 40% 이하일 때.")

st.caption(f"분석 {results['updated']:%m/%d %H:%M} · 시세는 15~20분 지연될 수 있어요 · "
           "⚠️ 예측은 확률이며 수익을 보장하지 않아요. 투자 판단은 본인 책임이에요.")
