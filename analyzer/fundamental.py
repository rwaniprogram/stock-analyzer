# -*- coding: utf-8 -*-
"""펀더멘털(재무제표) 수집과 점수화.

원칙
  - 재무제표·매출·이익·현금흐름·재정상태가 '기본 점수'
  - 기준일(as_of) 이전에 공시가 끝났을 날짜까지만 사용 (미래 공시 섞임 방지)
      분기 결산 후 45일, 연간 결산 후 90일이 지나야 '확정 데이터'로 취급
  - 애널리스트 목표가, 테마, 뉴스 감정은 점수에 쓰지 않음
"""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

Q_LAG, A_LAG = 45, 90  # 결산일 -> 공시 완료로 보는 지연일

ROWS = {
    "revenue": ["Total Revenue", "Operating Revenue"],
    "op_income": ["Operating Income", "Total Operating Income As Reported"],
    "net_income": ["Net Income", "Net Income Common Stockholders"],
    "ocf": ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    "fcf": ["Free Cash Flow"],
    "capex": ["Capital Expenditure"],
    "debt": ["Total Debt"],
    "equity": ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"],
    "cur_assets": ["Current Assets"],
    "cur_liab": ["Current Liabilities"],
    "cash": ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"],
}


def _pick(stmt: pd.DataFrame | None, names: list[str]) -> dict:
    if stmt is None or stmt.empty:
        return {}
    for n in names:
        if n in stmt.index:
            s = stmt.loc[n].dropna()
            return {str(pd.Timestamp(k).date()): float(v) for k, v in s.items()}
    return {}


def fetch_statements(yf_ticker: str, annual: bool = True, estimates: bool = True) -> dict:
    """{'q': {항목: {결산일: 값}}, 'a': {...}, 'estimates': {...}}"""
    out = {"q": {}, "a": {}, "estimates": {}}
    try:
        import yfinance as yf
        tk = yf.Ticker(yf_ticker)
        srcs = {"q": [tk.quarterly_income_stmt, tk.quarterly_cashflow, tk.quarterly_balance_sheet]}
        if annual:
            srcs["a"] = [tk.income_stmt, tk.cashflow, tk.balance_sheet]
        for freq, stmts in srcs.items():
            for key, names in ROWS.items():
                for st in stmts:
                    vals = _pick(st, names)
                    if vals:
                        out[freq][key] = vals
                        break
        # 실적 추정치 변화 (목표주가가 아님). 미국 종목 위주로 제공되고 국내는 대부분 비어 있음
        if not estimates:
            return out
        try:
            rev = tk.eps_revisions
            if rev is not None and not rev.empty and "0q" in rev.index:
                r = rev.loc["0q"]
                out["estimates"]["up30"] = float(r.get("upLast30days", np.nan))
                out["estimates"]["down30"] = float(r.get("downLast30days", np.nan))
        except Exception:  # noqa: BLE001
            pass
        try:
            tr = tk.eps_trend
            if tr is not None and not tr.empty and "0y" in tr.index:
                r = tr.loc["0y"]
                cur, ago = r.get("current"), r.get("30daysAgo")
                if cur and ago:
                    out["estimates"]["eps_chg30"] = float(cur / ago - 1) if ago else None
        except Exception:  # noqa: BLE001
            pass
    except Exception as e:  # noqa: BLE001
        from .data import note_rate_limit
        note_rate_limit(e)
        log.warning("재무제표 수집 실패 %s: %s", yf_ticker, e)
    return out


def as_of_view(stmts: dict, as_of: dt.date) -> dict:
    """기준일에 이미 공시됐을 결산분만 남긴다."""
    view = {}
    for freq, lag in (("q", Q_LAG), ("a", A_LAG)):
        view[freq] = {}
        for key, vals in stmts.get(freq, {}).items():
            ok = {d: v for d, v in vals.items()
                  if dt.date.fromisoformat(d) + dt.timedelta(days=lag) <= as_of}
            if ok:
                view[freq][key] = dict(sorted(ok.items()))
    view["estimates"] = stmts.get("estimates", {})
    return view


# ---------------------------------------------------------------- 지표 계산
def _last(vals: dict, n: int = 1):
    v = list(vals.values())
    return v[-n:] if len(v) >= n else None


def _yoy_quarter(vals: dict) -> float | None:
    """최근 분기 vs 1년 전 같은 분기."""
    if not vals:
        return None
    items = sorted((dt.date.fromisoformat(d), v) for d, v in vals.items())
    last_d, last_v = items[-1]
    for d, v in items[:-1]:
        if abs((last_d - d).days - 365) <= 20 and v:
            return (last_v - v) / abs(v)
    return None


def _yoy_annual(vals: dict) -> float | None:
    v = _last(vals, 2)
    if not v or not v[0]:
        return None
    return (v[1] - v[0]) / abs(v[0])


def _ttm(vals: dict) -> float | None:
    v = _last(vals, 4)
    return float(sum(v)) if v else None


def metrics(view: dict) -> dict:
    q, a = view.get("q", {}), view.get("a", {})
    m = {}
    m["rev_yoy"] = _yoy_quarter(q.get("revenue", {}))
    if m["rev_yoy"] is None:
        m["rev_yoy"] = _yoy_annual(a.get("revenue", {}))
    m["op_yoy"] = _yoy_quarter(q.get("op_income", {}))
    if m["op_yoy"] is None:
        m["op_yoy"] = _yoy_annual(a.get("op_income", {}))
    m["op_yoy_annual"] = _yoy_annual(a.get("op_income", {}))

    def ttm_or_annual(key):
        v = _ttm(q.get(key, {}))
        if v is None and a.get(key):
            v = list(a[key].values())[-1]
        return v

    rev, op, ni = ttm_or_annual("revenue"), ttm_or_annual("op_income"), ttm_or_annual("net_income")
    ocf, fcf = ttm_or_annual("ocf"), ttm_or_annual("fcf")
    m.update({"rev_ttm": rev, "op_ttm": op, "ni_ttm": ni, "ocf_ttm": ocf, "fcf_ttm": fcf})
    m["op_margin"] = op / rev if op is not None and rev else None
    m["ocf_to_ni"] = ocf / ni if ocf is not None and ni and ni > 0 else None
    m["ocf_yoy"] = _yoy_quarter(q.get("ocf", {}))
    if m["ocf_yoy"] is None:
        m["ocf_yoy"] = _yoy_annual(a.get("ocf", {}))

    def latest(key):
        src = q.get(key) or a.get(key) or {}
        return list(src.values())[-1] if src else None

    debt, eq = latest("debt"), latest("equity")
    ca, cl = latest("cur_assets"), latest("cur_liab")
    m["debt_to_equity"] = debt / eq if debt is not None and eq and eq > 0 else None
    m["current_ratio"] = ca / cl if ca and cl else None
    m["roe"] = ni / eq if ni is not None and eq and eq > 0 else None
    m["equity"] = eq
    # 최근 분기 영업이익이 전 분기·전년 동기 모두 감소했는지 (국내 추정치 대용)
    opq = list(q.get("op_income", {}).values())
    m["op_qoq"] = (opq[-1] - opq[-2]) / abs(opq[-2]) if len(opq) >= 2 and opq[-2] else None
    m["last_period"] = max([d for f in ("q", "a") for k in view.get(f, {}).values() for d in k] or [None]) \
        if any(view.get(f) for f in ("q", "a")) else None
    m["estimates"] = view.get("estimates", {})
    return m


# ---------------------------------------------------------------- 점수
def _lin(x, lo, hi):
    """x가 lo 이하면 0, hi 이상이면 100."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return float(np.clip((x - lo) / (hi - lo) * 100, 0, 100))


def _avg(vals, default=50.0):
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else default


def fundamental_score(m: dict, per: float | None, pbr: float | None, per_median: float | None) -> dict:
    """0~100 기본 점수와 항목별 점수, 경고 플래그."""
    growth = _avg([_lin(m.get("rev_yoy"), -0.10, 0.20), _lin(m.get("op_yoy"), -0.30, 0.40)])
    profit = _avg([_lin(m.get("op_margin"), 0.0, 0.20), _lin(m.get("roe"), 0.0, 0.20)])
    cash = _avg([
        100.0 if (m.get("ocf_ttm") or 0) > 0 else 0.0 if m.get("ocf_ttm") is not None else None,
        100.0 if (m.get("fcf_ttm") or 0) > 0 else 20.0 if m.get("fcf_ttm") is not None else None,
        _lin(m.get("ocf_to_ni"), 0.3, 1.2),
        _lin(m.get("ocf_yoy"), -0.40, 0.30),
    ])
    de, cr = m.get("debt_to_equity"), m.get("current_ratio")
    stable = _avg([100 - _lin(de, 0.3, 2.0) if de is not None else None, _lin(cr, 0.8, 2.0)])
    val_parts = []
    if per is not None:
        if per <= 0:
            val_parts.append(0.0)
        elif per_median:
            val_parts.append(_lin(-per / per_median, -2.0, -0.6))
    if pbr and pbr > 0:
        val_parts.append(_lin(-pbr, -4.0, -0.8))
    value = _avg(val_parts)
    parts = {"성장성": growth, "수익성": profit, "현금흐름": cash, "재무안정성": stable, "밸류에이션": value}
    weights = {"성장성": 0.25, "수익성": 0.20, "현금흐름": 0.25, "재무안정성": 0.15, "밸류에이션": 0.15}
    score = sum(parts[k] * w for k, w in weights.items())
    has_data = any(m.get(k) is not None for k in ("rev_ttm", "op_ttm", "ocf_ttm"))

    flags = []
    ocf, ocf_yoy, op_yoy = m.get("ocf_ttm"), m.get("ocf_yoy"), m.get("op_yoy")
    if ocf is not None and ocf < 0:
        flags.append("cash_negative")
    if ocf_yoy is not None and ocf_yoy < -0.30 and (op_yoy is None or op_yoy < 0):
        flags.append("cash_worse")
    if op_yoy is not None and op_yoy < -0.20:
        flags.append("earnings_worse")
    if m.get("op_ttm") is not None and m["op_ttm"] < 0:
        flags.append("operating_loss")
    return {"score": float(score) if has_data else 50.0, "parts": parts, "flags": flags, "has_data": has_data}


def estimate_down(m: dict) -> tuple[bool, str]:
    """실적 추정치 하향 여부. 추정치가 없으면(국내 대부분) 최근 분기 실적 추세로 대체."""
    est = m.get("estimates") or {}
    if est.get("eps_chg30") is not None:
        return est["eps_chg30"] < -0.02, f"최근 30일 EPS 추정치 {est['eps_chg30'] * 100:+.1f}%"
    up, dn = est.get("up30"), est.get("down30")
    if up is not None and dn is not None and not (np.isnan(up) or np.isnan(dn)) and up + dn > 0:
        return dn > up, f"최근 30일 추정치 상향 {up:.0f}건 / 하향 {dn:.0f}건"
    qoq, yoy = m.get("op_qoq"), m.get("op_yoy")
    if qoq is not None and yoy is not None:
        return (qoq < 0 and yoy < 0), "추정치 데이터 없음 → 최근 분기 영업이익 추세로 대체"
    return False, "추정치 데이터 없음"
