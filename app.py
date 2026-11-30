# -*- coding: utf-8 -*-
"""주식 분석·예측 대시보드.  실행: streamlit run app.py"""
import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config
from analyzer import model as M
from analyzer import pipeline as P

st.set_page_config(page_title="주식 분석·예측", page_icon="📈", layout="wide")

UP, DOWN = "#d62728", "#1f77b4"  # 한국식: 상승 빨강, 하락 파랑


def mtimes():
    return tuple(p.stat().st_mtime if p.exists() else 0 for p in (P.RESULTS, P.QUOTES, P.NEWS))


@st.cache_data(show_spinner=False)
def load_all(_key):
    return P.load(P.PRICES), P.load(P.RESULTS), P.load(P.QUOTES), P.load(P.NEWS, {})


@st.fragment(run_every=60)
def auto_refresh():
    """데이터 파일이 갱신되면 화면을 자동으로 새로 그림."""
    if DATA_URL:
        P.sync_remote(DATA_URL)
    if st.session_state.get("_mt") != mtimes():
        if "_mt" in st.session_state:
            st.rerun(scope="app")
        st.session_state["_mt"] = mtimes()


def pct(x, digits=1):
    return "-" if x is None or pd.isna(x) else f"{x * 100:+.{digits}f}%"


def fmt_price(x, market):
    if x is None or pd.isna(x):
        return "-"
    return f"{x:,.0f}원" if market in ("KOSPI", "KOSDAQ") else f"${x:,.2f}"


def big_num(x, market):
    if x is None or pd.isna(x):
        return "-"
    if market in ("KOSPI", "KOSDAQ"):
        return f"{x / 1e8:,.0f}억원"
    return f"${x / 1e9:,.2f}B"


def price_chart(df, title, pred_by_h=None, market="KOSPI", days=250, height=520):
    d = M.add_indicators(df).tail(days)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d["Open"], high=d["High"], low=d["Low"], close=d["Close"],
                                 increasing_line_color=UP, decreasing_line_color=DOWN, name="가격"), 1, 1)
    for n, color in ((5, "#ff9f1c"), (20, "#2ca02c"), (60, "#9467bd"), (120, "#7f7f7f")):
        fig.add_trace(go.Scatter(x=d.index, y=d[f"MA{n}"], name=f"MA{n}", line=dict(width=1, color=color)), 1, 1)
    if pred_by_h:
        last_date, last_close = d.index[-1], d["Close"].iloc[-1]
        for h, p in sorted(pred_by_h.items()):
            future = pd.bdate_range(last_date, periods=h + 1)
            frac = [i / h for i in range(h + 1)]
            mid = [last_close * (1 + p["exp_ret"] * f) for f in frac]
            lo = [last_close * (1 + p["ret_lo"] * f) for f in frac]
            hi = [last_close * (1 + p["ret_hi"] * f) for f in frac]
            fig.add_trace(go.Scatter(x=list(future) + list(future[::-1]), y=hi + lo[::-1], fill="toself", mode="lines",
                                     fillcolor="rgba(255,165,0,0.15)", line=dict(width=0),
                                     name=f"{h}일 예상범위(10~90%)", hoverinfo="skip"), 1, 1)
            fig.add_trace(go.Scatter(x=future, y=mid, mode="lines", name=f"{h}일 예상경로", line=dict(dash="dash", color="orange")), 1, 1)
    if "Volume" in d:
        colors = [UP if c >= o else DOWN for c, o in zip(d["Close"], d["Open"])]
        fig.add_trace(go.Bar(x=d.index, y=d["Volume"], marker_color=colors, name="거래량", showlegend=False), 2, 1)
    fig.update_layout(title=title, height=height, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", yanchor="top", y=-0.06, x=0, font=dict(size=10)))
    return fig


def similar_text(s):
    if not s:
        return "데이터 부족"
    return (f"지표가 지금과 비슷했던 과거 {s['n']}번의 경우, {s['horizon']}거래일 뒤 "
            f"**{s['up_ratio'] * 100:.0f}%** 가 올랐고 평균 {pct(s['mean_ret'])} "
            f"(하위10% {pct(s['p10'])} ~ 상위10% {pct(s['p90'])}) 움직였어요.")


# ======================================================================
def secret(key, default=""):
    try:
        return st.secrets.get(key, default)
    except Exception:  # noqa: BLE001  (secrets.toml 이 없는 PC 실행)
        return default


DATA_URL = secret("DATA_URL")      # 클라우드: GitHub data 브랜치 주소
APP_PASSWORD = secret("APP_PASSWORD")

if APP_PASSWORD and not st.session_state.get("auth"):
    st.title("📈 주식 분석·예측")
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
prices, results, quotes, news = load_all(mtimes())

st.markdown("""<style>
.block-container{padding-top:2.2rem;padding-left:1rem;padding-right:1rem}
@media (max-width: 640px){
  [data-testid="stHorizontalBlock"]{flex-wrap:wrap !important;gap:0.5rem !important}
  [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"]{
     min-width:calc(33% - 0.5rem) !important;flex:1 1 calc(33% - 0.5rem) !important;width:auto !important}
  [data-testid="stMetricValue"]{font-size:1.3rem !important}
}
</style>""", unsafe_allow_html=True)
st.markdown("### 📈 주식 분석·예측")
page = st.segmented_control("메뉴", ["시장 개요", "종목 분석", "예측 랭킹", "모델 신뢰도"],
                            default="시장 개요", label_visibility="collapsed") or "시장 개요"
info = []
if results:
    info.append(f"분석 {results['updated']:%m-%d %H:%M}")
if quotes:
    info.append(f"시세 {quotes['updated']:%m-%d %H:%M} (무료 시세 15~20분 지연)")
st.caption(" · ".join(info) + "  ·  ⚠️ 예측은 확률이며 수익을 보장하지 않아요. 참고용으로만 쓰세요.")

if not DATA_URL:
    with st.sidebar:
        if st.button("지금 전체 갱신", help="시세·재무·뉴스 수집 후 예측을 다시 계산합니다 (수 분 소요)"):
            with st.status("전체 갱신 중...", expanded=True) as stt:
                P.full_update(progress=st.write)
                stt.update(label="갱신 완료", state="complete")
            st.cache_data.clear()
            st.rerun()

if not results or not prices:
    if DATA_URL:
        st.info("아직 첫 데이터 갱신이 끝나지 않았어요. GitHub Actions 실행이 끝나면 자동으로 나타나요.")
    else:
        st.info("아직 분석 데이터가 없어요. 왼쪽 사이드바의 **지금 전체 갱신** 버튼을 누르거나 `update_once.bat` 을 실행하세요. (처음엔 5~15분 걸려요)")
    st.stop()

uni = results["universe"]
preds = results["predictions"]
q = quotes["quotes"] if quotes else pd.DataFrame()


def live_price(row):
    if not q.empty and row.yf_ticker in q.index:
        return q.loc[row.yf_ticker, "price"], q.loc[row.yf_ticker, "change_pct"]
    df = prices["prices"][row.code]
    return df["Close"].iloc[-1], (df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1) * 100


def ranking_table(h):
    rows = []
    for r in uni.itertuples():
        p = preds.get((r.code, h))
        if not p:
            continue
        price, chg = live_price(r)
        f = results["funds"].get(r.code, {})
        rows.append({"시장": r.market, "종목": r.name, "코드": r.code, "관심": "★" if r.watch else "",
                     "현재가": fmt_price(price, r.market), "등락(%)": round(chg, 2),
                     "추세": results["analysis"][r.code]["trend"]["trend"], "의견": p["view"],
                     "상승확률(%)": round(p["prob_final"] * 100, 1), "예상수익률(%)": round(p["exp_ret"] * 100, 2),
                     "PER": f.get("per"), "PBR": f.get("pbr"),
                     "뉴스점수": round(p["news_score"], 2), "가치점수": round(p["value_score"], 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- 시장 개요
if page == "시장 개요":
    st.header("시장 개요")
    cols = st.columns(len(config.INDICES))
    for col, (name, tkr) in zip(cols, config.INDICES.items()):
        idf = prices["indices"].get(name)
        if idf is None or idf.empty:
            col.metric(name, "-")
            continue
        if not q.empty and tkr in q.index:
            val, chg = q.loc[tkr, "price"], q.loc[tkr, "change_pct"]
        else:
            val, chg = idf["Close"].iloc[-1], (idf["Close"].iloc[-1] / idf["Close"].iloc[-2] - 1) * 100
        col.metric(name, f"{val:,.2f}", f"{chg:+.2f}%", delta_color="inverse")
        mv = results["market_view"].get(name)
        if mv:
            col.caption(f"{mv['trend']['trend']} · RSI {mv['trend']['rsi']:.0f} ({mv['trend']['rsi_text']})")
    for name in config.INDICES:
        idf = prices["indices"].get(name)
        mv = results["market_view"].get(name)
        if idf is None or idf.empty or not mv:
            continue
        with st.expander(f"{name} 상세", expanded=(name == "KOSPI")):
            st.plotly_chart(config={"displayModeBar": False}, figure_or_data=price_chart(idf, name), width="stretch")
            t = mv["trend"]
            st.markdown(f"- 현재 추세: **{t['trend']}**, {t['macd_text']}, RSI {t['rsi']:.0f} ({t['rsi_text']})\n"
                        f"- 수익률: 1개월 {pct(t['ret_1m'])}, 3개월 {pct(t['ret_3m'])}, 1년 {pct(t['ret_1y'])}\n"
                        f"- 최근 60일 지지선 {t['support']:,.2f} / 저항선 {t['resistance']:,.2f}")
            for h in config.HORIZONS:
                st.markdown(f"- **과거 유사 국면({h}일)**: " + similar_text(mv["similar"].get(h)))
    st.subheader("오늘 많이 움직인 종목")
    tb = ranking_table(config.HORIZONS[0])
    if not tb.empty:
        c1, c2 = st.columns(2)
        c1.markdown("**상승률 상위**")
        c1.dataframe(tb.nlargest(10, "등락(%)")[["시장", "종목", "현재가", "등락(%)", "의견"]], hide_index=True)
        c2.markdown("**하락률 상위**")
        c2.dataframe(tb.nsmallest(10, "등락(%)")[["시장", "종목", "현재가", "등락(%)", "의견"]], hide_index=True)

# ---------------------------------------------------------------------- 종목 분석
elif page == "종목 분석":
    labels = {f"{'★ ' if r.watch else ''}{r.name} ({r.code}, {r.market})": r.code for r in uni.itertuples()}
    sel = st.selectbox("종목 선택", list(labels))
    code = labels[sel]
    row = uni.set_index("code").loc[code]
    r = next(x for x in uni.itertuples() if x.code == code)
    df = prices["prices"][code]
    a = results["analysis"][code]
    f = results["funds"].get(code, {})
    price, chg = live_price(r)

    c = st.columns(6)
    c[0].metric("현재가", fmt_price(price, row.market), f"{chg:+.2f}%", delta_color="inverse")
    c[1].metric("PER", f"{f['per']:.1f}" if f.get("per") else "-")
    c[2].metric("PBR", f"{f['pbr']:.2f}" if f.get("pbr") else "-")
    c[3].metric("영업이익 증감", pct(f.get("op_growth")))
    c[4].metric("시가총액", big_num(f.get("market_cap"), row.market))
    c[5].metric("업종", f.get("sector") or "-")

    pred_h = {h: preds[(code, h)] for h in config.HORIZONS if (code, h) in preds}
    st.plotly_chart(config={"displayModeBar": False}, figure_or_data=price_chart(df, row["name"], pred_h, row.market), width="stretch")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("예측")
        for h, p in pred_h.items():
            st.markdown(f"**{h}거래일 뒤: {p['view']}**  (최종 상승확률 {p['prob_final'] * 100:.0f}%)")
            st.progress(p["prob_final"])
            st.caption(f"모델 확률 {p['prob_up'] * 100:.0f}% · 예상 {pct(p['exp_ret'])} "
                       f"(범위 {pct(p['ret_lo'])} ~ {pct(p['ret_hi'])}) · "
                       f"가치점수 {p['value_score']:+.2f} · 뉴스점수 {p['news_score']:+.2f}")
        st.subheader("과거에는 어떻게 움직였나")
        t = a["trend"]
        st.markdown(f"- 현재 추세: **{t['trend']}**, {t['macd_text']}, RSI {t['rsi']:.0f} ({t['rsi_text']})\n"
                    f"- 수익률: 1개월 {pct(t['ret_1m'])}, 3개월 {pct(t['ret_3m'])}, 1년 {pct(t['ret_1y'])} · 연 변동성 {pct(t['vol20'], 0)}\n"
                    f"- 최근 60일 지지선 {fmt_price(t['support'], row.market)} / 저항선 {fmt_price(t['resistance'], row.market)}")
        for h in config.HORIZONS:
            s = a["similar"].get(h)
            st.markdown(f"- **유사 국면({h}일)**: " + similar_text(s))
            if s:
                st.caption("비슷했던 최근 시점: " + ", ".join(s["dates"]))
        oi = f.get("op_income_quarterly") or f.get("op_income_annual")
        if oi:
            st.subheader("영업이익 추이")
            st.bar_chart(pd.Series(oi, name="영업이익"))
    with right:
        st.subheader("변동 사유: 뉴스·공시")
        items = news.get(code, [])
        if not items:
            st.caption("수집된 뉴스가 없어요.")
        for it in items[:20]:
            mood = "🔴 호재" if it["score"] > 0 else "🔵 악재" if it["score"] < 0 else "⚪"
            when = it["published"].strftime("%m-%d %H:%M") if it.get("published") else ""
            st.markdown(f"{mood} [{it['type']}] [{it['title']}]({it['link']})  \n"
                        f"<small>{it.get('source', '')} {when}</small>", unsafe_allow_html=True)

# ---------------------------------------------------------------------- 예측 랭킹
elif page == "예측 랭킹":
    st.header("예측 랭킹")
    h = st.radio("예측 기간(거래일)", config.HORIZONS, horizontal=True)
    mk = st.multiselect("시장", ["KOSPI", "KOSDAQ", "NASDAQ"], default=["KOSPI", "KOSDAQ", "NASDAQ"])
    only_watch = st.checkbox("관심 종목만")
    tb = ranking_table(h)
    if not tb.empty:
        tb = tb[tb["시장"].isin(mk)]
        if only_watch:
            tb = tb[tb["관심"] == "★"]
        st.dataframe(tb.sort_values("상승확률(%)", ascending=False), hide_index=True, width="stretch",
                     column_config={"상승확률(%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})
    st.caption("상승확률 = 차트 모델 확률 + 가치점수×5%p + 뉴스점수×7%p 보정. 50% 근처는 방향성이 뚜렷하지 않다는 뜻이에요.")

# ---------------------------------------------------------------------- 모델 신뢰도
else:
    st.header("모델 신뢰도 (백테스트)")
    st.markdown("최근 약 1년은 학습에 쓰지 않고 남겨둔 뒤, 그 기간을 얼마나 맞혔는지 측정한 결과예요. "
                "**기준선**(그 기간에 그냥 '오른다'고만 찍었을 때의 비율)보다 높아야 의미가 있어요.")
    rows = []
    for (grp, h), s in results["backtests"].items():
        if not s:
            continue
        rows.append({"시장": "국내" if grp == "KR" else "미국", "기간(일)": h, "검증 시작": s["test_from"],
                     "샘플수": s["n_test"], "적중률(%)": round(s["accuracy"] * 100, 1),
                     "기준선(%)": round(max(s["base_up_rate"], 1 - s["base_up_rate"]) * 100, 1),
                     "확신 구간 적중률(%)": round(s["confident_accuracy"] * 100, 1) if s["confident_accuracy"] else None,
                     "확신 구간 비중(%)": round(s["confident_share"] * 100, 1)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("확신 구간 = 모델 확률이 60% 이상 또는 40% 이하였던 경우.")
