"""
main_analysis.py
================
논문 최종 분석 (주 분석 = V4: 다음날 시가 진입 + 시장별 지수 + 배당 처리 일치).

이전 분석과 달라진 점
  1. 주 분석 기준을 실제 거래 가능한 V4로 통일한다. 기존 방식(종가 진입·코스피·배당 포함)은 보조 분석.
  2. 가격을 한 번만 받아 모든 표를 계산한다 → 표본 수가 하나로 통일된다.
  3. 통계 방식을 하나로 통일한다.
       - 평균(차이): 종목 × 날짜 이중 군집 표준오차 (20·40거래일은 종목 × 달)
       - 중앙값(차이): 날짜 단위 군집 부트스트랩 (20·40거래일은 달 단위), 1,000회, p값도 부트스트랩으로 계산
       - 다중검정: 위 부트스트랩 p값에 Benjamini-Hochberg(5%)
  4. 가격 충격을 상승·하락으로 나눈다 (이벤트 5종).
  5. 고변동성 급락 후 반등을 기간별·연도별·연도 하나씩 제외로 직접 확인한다.
  6. (수정) 이벤트 − 평범한 날 차이에서 평범한 날의 추정 오차도 함께 반영한다.
     평균: 두 집단을 합친 표본의 종목×날짜 이중 군집 표준오차
     중앙값: 같은 날짜(달) 묶음을 두 집단에 똑같이 다시 뽑는 부트스트랩

사용법 (Colab, paper_analysis.py와 같은 폴더):
    import main_analysis as ma
    res = ma.run_main(outcome_df)        # 결과는 main_outputs/ 폴더
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import stats

import paper_analysis as pa   # 폰트·색상·전처리

CFG = {
    "horizons": [1, 3, 5, 10, 20, 40],
    "main_h": 5,
    "compare_h": [5, 20, 40],
    "cost": 0.0030,
    "cost_grid": [0.0010, 0.0020, 0.0030, 0.0050],
    "min_n": 30,
    "min_n_grid": [20, 30, 50],
    "bh_q": 0.05,
    "n_boot": 1000,
    "seed": 2026,
    "exclude_window": 5,
    "split_frac": 0.7,
    "oos_min_test": 10,
    "wf_start_year": 2018,
    "index_kospi": "^KS11",
    "index_kosdaq": "^KQ11",
    "out_dir": "main_outputs",
}

# 주 분석은 V4. 나머지는 보조(가정 변경) 분석.
SPECS = {
    "V4": dict(adjusted=False, next_open=True, by_market=True, label="주 분석: 다음날 시가·시장별 지수·배당 일치"),
    "V0": dict(adjusted=True, next_open=False, by_market=False, label="기존 방식: 종가 진입·코스피·배당 포함"),
    "V1": dict(adjusted=True, next_open=True, by_market=False, label="다음날 시가만 적용"),
    "V2": dict(adjusted=True, next_open=False, by_market=True, label="시장별 지수만 적용"),
    "V3": dict(adjusted=False, next_open=False, by_market=False, label="배당 일치만 적용"),
}
MAIN = "V4"

BASE_EVENTS = ["volume_spike", "price_shock_up", "price_shock_down", "breakout", "sharp_drop_rebound"]
EV_KO = {"volume_spike": "거래량 급증", "price_shock_up": "상승 가격 충격", "price_shock_down": "하락 가격 충격",
         "breakout": "신고가 돌파", "sharp_drop_rebound": "급락 후 반등", "price_shock": "가격 충격(방향 미상)"}
REG_KO = {"ALL": "전체", "bull": "상승", "neutral": "중립", "bear": "하락", "high_volatility": "고변동성"}
REG_ORDER = ["ALL", "bull", "neutral", "bear", "high_volatility"]


# ---------------------------------------------------------------------------
# 자료 다운로드
# ---------------------------------------------------------------------------
def _dl(symbols, start, end):
    import yfinance as yf
    d = yf.download(list(symbols), start=start, end=end, auto_adjust=False, progress=False,
                    group_by="column", threads=True)
    out = {}
    for f in ["Open", "Close", "Adj Close"]:
        x = d[f] if isinstance(d.columns, pd.MultiIndex) else d[[f]].rename(columns={f: symbols[0]})
        x.index = pd.to_datetime(x.index).tz_localize(None).normalize()
        out[f] = x.sort_index()
    return out


def download_all(tickers, start, end):
    """종목별 시가·종가(분할만 반영)·수정종가(분할+배당)와 소속 시장(KS=코스피, KQ=코스닥)."""
    tickers = sorted(set(map(str, tickers)))
    frames = {"Open": [], "Close": [], "Adj Close": []}
    market = {}
    explicit = [t for t in tickers if "." in t]
    if explicit:
        d = _dl(explicit, start, end)
        for f in frames:
            frames[f].append(d[f])
        for t in explicit:
            market[t] = "KQ" if t.upper().endswith(".KQ") else "KS"
    remaining = [t for t in tickers if "." not in t]
    for suf in [".KS", ".KQ"]:
        if not remaining:
            break
        syms = [t.zfill(6) + suf for t in remaining]
        d = _dl(syms, start, end)
        got = [s for s in syms if s in d["Close"].columns and d["Close"][s].notna().sum() > 20]
        back = {s: next(t for t in remaining if t.zfill(6) == s.split(".")[0]) for s in got}
        for f in frames:
            frames[f].append(d[f][got].rename(columns=back))
        for s, t in back.items():
            market[t] = suf[1:]
        remaining = [t for t in remaining if t not in back.values()]
    px = {f: pd.concat(v, axis=1) for f, v in frames.items()}
    px = {f: v.loc[:, ~v.columns.duplicated()].sort_index() for f, v in px.items()}
    if remaining:
        print(f"   [안내] 가격을 못 받은 종목 {len(remaining)}개: {remaining[:10]}")
    return px, market


# ---------------------------------------------------------------------------
# 초과수익
# ---------------------------------------------------------------------------
def forward_excess(px, idx, market, h, *, adjusted, next_open, by_market,
                   kospi="^KS11", kosdaq="^KQ11", **_):
    """행 = 신호일 t, 열 = 종목. 다음날 시가 진입이면 t+1 시가에 사서 t+h 종가에 판다."""
    C = (px["Adj Close"] if adjusted else px["Close"]).ffill(limit=3)
    if next_open:
        ratio = (px["Adj Close"] / px["Close"]) if adjusted else 1.0
        O = (px["Open"] * ratio).ffill(limit=3)
        entry, exit_ = O.shift(-1), C.shift(-h)
    else:
        entry, exit_ = C, C.shift(-h)
    r = exit_ / entry - 1

    def idx_ret(sym):
        Ic = idx["Close"][sym].reindex(C.index).ffill(limit=3)
        if next_open:
            Io = idx["Open"][sym].reindex(C.index).ffill(limit=3)
            return Ic.shift(-h) / Io.shift(-1) - 1
        return Ic.shift(-h) / Ic - 1

    out = r.sub(idx_ret(kospi), axis=0)
    if by_market:
        cols_kq = [c for c in r.columns if market.get(c) == "KQ"]
        if cols_kq:
            out[cols_kq] = r[cols_kq].sub(idx_ret(kosdaq), axis=0)
    return out


def _lookup(frame, dates, tickers):
    ri = frame.index.get_indexer(pd.to_datetime(dates))
    ci = frame.columns.get_indexer(pd.Series(tickers).astype(str))
    out = np.full(len(ri), np.nan)
    ok = (ri >= 0) & (ci >= 0)
    out[ok] = frame.values[ri[ok], ci[ok]]
    return out


def _event_mask(index, columns, ev, window):
    """이벤트 당일과 그 이후 window 거래일 = True (기준선에서 제외). 이전 날은 빼지 않는다(미래정보 방지)."""
    ri = index.get_indexer(pd.to_datetime(ev["date"]))
    ci = columns.get_indexer(ev["ticker"].astype(str))
    ok = (ri >= 0) & (ci >= 0)
    arr = np.zeros((len(index), len(columns)), dtype=bool)
    arr[ri[ok], ci[ok]] = True
    m = pd.DataFrame(arr, index=index, columns=columns)
    return m.astype(float).rolling(window + 1, min_periods=1).max().astype(bool)


def _date_regime(ev, index):
    s = ev.groupby("date")["regime"].agg(lambda x: x.mode().iloc[0])
    return s.reindex(index).ffill().bfill()


# ---------------------------------------------------------------------------
# 통계 (모든 표에 같은 방식)
# ---------------------------------------------------------------------------
def twoway_se(x, g1, g2):
    """평균의 표준오차, 이중 군집 (Cameron, Gelbach & Miller, 2011)."""
    e = np.asarray(x, float) - np.mean(x)
    n = len(e)

    def v(groups):
        _, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
        s = np.bincount(inv, weights=e)
        G = len(s)
        return (G / max(G - 1, 1)) * np.sum(s ** 2) / n ** 2

    g12 = np.char.add(np.asarray(g1).astype(str), np.char.add("|", np.asarray(g2).astype(str)))
    var = v(g1) + v(g2) - v(g12)
    if var <= 0:
        var = max(v(g1), v(g2))
    return float(np.sqrt(var))


def boot_medians(x, clusters, n_boot, rng, chunk=50):
    """군집 단위 부트스트랩으로 중앙값을 n_boot번 다시 계산 (가중 중앙값으로 빠르게)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 5:
        return np.full(n_boot, np.nan)
    _, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    G = inv.max() + 1
    o = np.argsort(x, kind="stable")
    xs, inv_s = x[o], inv[o]
    out = np.empty(n_boot)
    p = np.full(G, 1.0 / G)
    for s in range(0, n_boot, chunk):
        k = min(chunk, n_boot - s)
        cnt = rng.multinomial(G, p, size=k)
        W = cnt[:, inv_s]
        cw = np.cumsum(W, axis=1)
        half = cw[:, -1] / 2.0
        pos = (cw < half[:, None]).sum(axis=1)
        out[s:s + k] = xs[np.minimum(pos, n - 1)]
    return out


def _clusters(dates, h):
    d = pd.to_datetime(pd.Series(dates))
    return (d.dt.to_period("M").astype(str) if h > 5 else d.dt.strftime("%Y-%m-%d")).values


def describe(x, dates, tickers, h, rng, n_boot, base_mean=0.0, base_median=0.0):
    """평균·중앙값과 신뢰구간. base_*를 주면 '이벤트 − 기준선' 차이를 검정한다(기준선은 고정값)."""
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    x, dates, tickers = x[ok], np.asarray(dates)[ok], np.asarray(tickers)[ok]
    n = len(x)
    r = {"N": n}
    if n < 5:
        return r
    cl = _clusters(dates, h)
    se = twoway_se(x, cl, tickers)
    m = x.mean() - base_mean
    r.update({"mean": x.mean(), "diff_mean": m, "mean_lo": m - 1.96 * se, "mean_hi": m + 1.96 * se,
              "t": m / se if se > 0 else np.nan,
              "p_mean": 2 * stats.norm.sf(abs(m / se)) if se > 0 else np.nan})
    b = boot_medians(x, cl, n_boot, rng) - base_median
    med = np.median(x) - base_median
    p_med = 2 * min((b <= 0).mean(), (b >= 0).mean())
    r.update({"median": np.median(x), "diff_median": med, "median_lo": np.nanquantile(b, 0.025),
              "median_hi": np.nanquantile(b, 0.975), "p_median": max(p_med, 1.0 / n_boot),
              "hit": (x > 0).mean(), "std": x.std(ddof=1), "n_dates": len(np.unique(dates))})
    return r


# ---------------------------------------------------------------------------
# 이벤트 − 평범한 날: 두 집단의 불확실성을 함께 반영하는 추론
# ---------------------------------------------------------------------------
def _wmed_boot(x, idx, cnt, chunk=20):
    """군집 가중치(cnt: n_boot × G)를 적용한 가중 중앙값을 반복마다 계산. 뽑힌 군집이 없으면 NaN."""
    x = np.asarray(x, float)
    n = len(x)
    B = cnt.shape[0]
    out = np.full(B, np.nan)
    if n == 0:
        return out
    o = np.argsort(x, kind="stable")
    xs, is_ = x[o], np.asarray(idx)[o]
    for s in range(0, B, chunk):
        W = cnt[s:s + chunk][:, is_]
        cw = np.cumsum(W, axis=1, dtype=np.int64)
        tot = cw[:, -1]
        pos = (cw < (tot / 2.0)[:, None]).sum(axis=1)
        med = xs[np.minimum(pos, n - 1)]
        med[tot == 0] = np.nan
        out[s:s + len(med)] = med
    return out


def _twoway_var_codes(psi, g1, g2, n2):
    """영향함수 psi의 이중 군집 분산 (g1·g2는 정수 코드)."""
    def v(codes):
        s = np.bincount(codes, weights=psi)
        G = int((np.bincount(codes) > 0).sum())
        return (G / max(G - 1, 1)) * np.sum(s ** 2)
    g12 = g1.astype(np.int64) * int(n2) + g2.astype(np.int64)
    _, g12 = np.unique(g12, return_inverse=True)
    var = v(g1) + v(g2) - v(g12)
    if var <= 0:
        var = max(v(g1), v(g2))
    return var


def base_pack(xb, db, tb, ev_dates, ev_tickers, h, rng, n_boot):
    """평범한 날 표본을 준비하고, 이벤트와 함께 쓸 군집 재표본 가중치를 한 번 뽑는다."""
    xb = np.asarray(xb, float)
    ok = ~np.isnan(xb)
    xb, db, tb = xb[ok], np.asarray(db)[ok], np.asarray(tb)[ok]
    cb = np.asarray(_clusters(db, h)).astype(str)
    ce = np.asarray(_clusters(ev_dates, h)).astype(str) if len(ev_dates) else np.array([], str)
    labels = np.unique(np.concatenate([cb, ce]))
    tl = np.unique(np.concatenate([tb.astype(str), np.asarray(ev_tickers).astype(str)]))
    G = len(labels)
    cnt = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(np.int32)
    ib = np.searchsorted(labels, cb)
    itb = np.searchsorted(tl, tb.astype(str))
    return {"x": xb, "ib": ib, "itb": itb, "labels": labels, "tl": tl, "cnt": cnt,
            "boot_med": _wmed_boot(xb, ib, cnt), "mean": xb.mean(), "median": np.median(xb),
            "hit": (xb > 0).mean(), "N": len(xb)}


def describe_vs_base(x, dates, tickers, pack, h):
    """이벤트 − 평범한 날. 평균 차이: 두 집단을 합친 종목×날짜 이중 군집 표준오차.
    중앙값 차이: 같은 날짜(달) 묶음을 두 집단에 똑같이 다시 뽑는 부트스트랩."""
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    x, dates, tickers = x[ok], np.asarray(dates)[ok], np.asarray(tickers)[ok]
    n = len(x)
    r = {"N": n}
    if n < 5:
        return r
    ie = np.searchsorted(pack["labels"], np.asarray(_clusters(dates, h)).astype(str))
    ite = np.searchsorted(pack["tl"], tickers.astype(str))
    xb = pack["x"]
    psi = np.concatenate([(x - x.mean()) / n, -(xb - pack["mean"]) / len(xb)])
    var = _twoway_var_codes(psi, np.concatenate([ie, pack["ib"]]), np.concatenate([ite, pack["itb"]]),
                            len(pack["tl"]))
    se = float(np.sqrt(var))
    m = x.mean() - pack["mean"]
    r.update({"mean": x.mean(), "diff_mean": m, "mean_lo": m - 1.96 * se, "mean_hi": m + 1.96 * se,
              "t": m / se if se > 0 else np.nan,
              "p_mean": 2 * stats.norm.sf(abs(m / se)) if se > 0 else np.nan})
    b = _wmed_boot(x, ie, pack["cnt"]) - pack["boot_med"]
    b = b[~np.isnan(b)]
    med = np.median(x) - pack["median"]
    nb = max(len(b), 1)
    p_med = 2 * min((b <= 0).mean(), (b >= 0).mean()) if len(b) else np.nan
    r.update({"median": np.median(x), "diff_median": med,
              "median_lo": np.quantile(b, 0.025) if len(b) else np.nan,
              "median_hi": np.quantile(b, 0.975) if len(b) else np.nan,
              "p_median": max(p_med, 1.0 / nb) if len(b) else np.nan,
              "hit": (x > 0).mean(), "std": x.std(ddof=1), "n_dates": len(np.unique(dates))})
    return r


def bh_adjust(p):
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    m = ok.sum()
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out


def dist_stats(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    q = np.quantile(x, [0.01, 0.25, 0.5, 0.75, 0.99])
    return {"N": len(x), "mean": x.mean(), "median": q[2], "hit": (x > 0).mean(), "skew": stats.skew(x),
            "p01": q[0], "p25": q[1], "p75": q[3], "p99": q[4], "mean_ex_top1pct": x[x < q[4]].mean()}


# ---------------------------------------------------------------------------
# 이벤트 준비
# ---------------------------------------------------------------------------
def split_price_shock(ev, px):
    """가격 충격을 이벤트 당일 수익률 부호로 상승/하락으로 나눈다."""
    R = px["Adj Close"].pct_change(fill_method=None)
    ret = _lookup(R, ev["date"], ev["ticker"])

    def fix(s, r):
        parts = s.split("+")
        if "price_shock" in parts:
            tag = "price_shock_up" if r > 0 else ("price_shock_down" if r < 0 else "price_shock")
            parts = [tag if p == "price_shock" else p for p in parts]
        return "+".join(sorted(parts))

    ev = ev.copy()
    ev["event_orig"] = ev["event"]
    ev["event"] = [fix(s, r) for s, r in zip(ev["event"], ret)]
    ev["ret_t"] = ret
    return ev


def groups_of(ev):
    """비교 그룹: 전체 이벤트 + 이벤트별 '포함' 그룹."""
    toks = ev["event"].str.split("+")
    g = {"전체 이벤트": np.ones(len(ev), bool)}
    for e in BASE_EVENTS:
        g[f"{EV_KO[e]} 포함"] = toks.apply(lambda t: e in t).values
    return g


# ---------------------------------------------------------------------------
# 분석 단위
# ---------------------------------------------------------------------------
def compare_baseline(ev, F, mask, reg_by_date, h, rng, cfg, group_filter=None, regimes=REG_ORDER):
    """이벤트 − 평범한 날 (국면별). F: 해당 사양·보유기간의 초과수익 프레임."""
    v = _lookup(F, ev["date"], ev["ticker"])
    B = F.where(~mask)
    long = B.stack().rename("v").reset_index()
    long.columns = ["date", "ticker", "v"]
    long = long.dropna(subset=["v"])
    long["regime"] = reg_by_date.reindex(long["date"]).values
    rows = []
    groups = groups_of(ev)
    for rg in regimes:
        sel_r = np.ones(len(ev), bool) if rg == "ALL" else (ev["regime"].values == rg)
        base = long if rg == "ALL" else long[long["regime"] == rg]
        if len(base) == 0:
            continue
        okv = sel_r & ~np.isnan(v)
        pack = base_pack(base["v"].values, base["date"].values, base["ticker"].values,
                         ev["date"].values[okv], ev["ticker"].values[okv], h, rng, cfg["n_boot"])
        bmean, bmed, bhit = pack["mean"], pack["median"], pack["hit"]
        for gname, gmask in groups.items():
            if group_filter and (gname, rg) not in group_filter and gname not in group_filter:
                continue
            s = sel_r & gmask
            if s.sum() < cfg["min_n"]:
                continue
            d = describe_vs_base(v[s], ev["date"].values[s], ev["ticker"].values[s], pack, h)
            if d["N"] < cfg["min_n"]:
                continue
            d.update({"horizon_d": h, "regime": rg, "group": gname, "base_mean": bmean, "base_median": bmed,
                      "base_hit": bhit, "base_N": pack["N"]})
            rows.append(d)
    return pd.DataFrame(rows), v, long


def stage_table(ev, h, rng, cfg):
    """조합별(국면별) 이벤트 자체 초과수익의 중앙값 판정. 1단계: 유의(BH) / 신뢰구간>0, 2단계: 하한−비용>0."""
    rows = []
    col = f"r{h}"
    for rg in REG_ORDER:
        d0 = ev if rg == "ALL" else ev[ev["regime"] == rg]
        for combo, g in d0.groupby("event"):
            g = g.dropna(subset=[col])
            if len(g) < min(cfg["min_n_grid"]):
                rows.append({"regime": rg, "event": combo, "N": len(g)})
                continue
            d = describe(g[col].values, g["date"].values, g["ticker"].values, h, rng, cfg["n_boot"])
            d.update({"regime": rg, "event": combo})
            rows.append(d)
    t = pd.DataFrame(rows)
    t["eligible"] = t["N"] >= cfg["min_n"]
    t["p_bh"] = np.nan
    for rg, idx in t.groupby("regime").groups.items():
        sub = t.loc[idx]
        t.loc[idx, "p_bh"] = bh_adjust(np.where(sub["eligible"], sub["p_median"], np.nan))
    c = cfg["cost"]
    t["stage1_bh"] = t["eligible"] & (t["p_bh"] < cfg["bh_q"]) & (t["median"] > 0)
    t["stage1_ci"] = t["eligible"] & (t["median_lo"] > 0)
    t["stage2"] = t["eligible"] & (t["median_lo"] - c > 0)
    t["net_median"] = t["median"] - c
    return t


def stage_counts(t, cfg, min_n=None):
    min_n = cfg["min_n"] if min_n is None else min_n
    rows = []
    for rg in REG_ORDER:
        s = t[(t["regime"] == rg) & (t["N"] >= min_n)].copy()
        if s.empty:
            continue
        pbh = bh_adjust(s["p_median"].values)
        rows.append({"regime": rg, "min_n": min_n, "n_eligible": len(s),
                     "stage1_bh": int(((pbh < cfg["bh_q"]) & (s["median"] > 0)).sum()),
                     "stage1_ci": int((s["median_lo"] > 0).sum()),
                     "stage2": int((s["median_lo"] - cfg["cost"] > 0).sum())})
    return pd.DataFrame(rows)


def cost_sensitivity(t, cfg):
    rows = []
    for rg in REG_ORDER:
        s = t[(t["regime"] == rg) & t["eligible"]]
        for c in cfg["cost_grid"]:
            rows.append({"regime": rg, "cost": c, "median_over_cost": int((s["median"] - c > 0).sum()),
                         "ci_lo_over_cost": int((s["median_lo"] - c > 0).sum())})
    return pd.DataFrame(rows)


def oos_split(ev, h, cfg):
    col = f"r{h}"
    d = ev.dropna(subset=[col])
    split = d["date"].sort_values().iloc[int(len(d) * cfg["split_frac"])]
    ins, oos = d[d["date"] < split], d[d["date"] >= split]
    rows = []
    for rg in REG_ORDER:
        a = ins if rg == "ALL" else ins[ins["regime"] == rg]
        b = oos if rg == "ALL" else oos[oos["regime"] == rg]
        ga, gb = a.groupby("event")[col], b.groupby("event")[col]
        for combo in set(ga.groups) & set(gb.groups):
            xa, xb = ga.get_group(combo), gb.get_group(combo)
            if len(xa) >= cfg["min_n"] and len(xb) >= cfg["oos_min_test"]:
                rows.append({"regime": rg, "event": combo, "N_is": len(xa), "N_oos": len(xb),
                             "median_is": xa.median(), "median_oos": xb.median()})
    t = pd.DataFrame(rows)
    info = {"split_date": split, "n_pairs": len(t)}
    if len(t) >= 5:
        rho, p = stats.spearmanr(t["median_is"], t["median_oos"])
        top = t[t["median_is"] >= t["median_is"].quantile(0.8)]
        passed = t[t["median_is"] - cfg["cost"] > 0]
        info.update({"rho": rho, "p": p, "top20_n": len(top),
                     "top20_median_is_avg": top["median_is"].mean(), "top20_median_oos_avg": top["median_oos"].mean(),
                     "pass_is": len(passed), "pass_both": int((passed["median_oos"] - cfg["cost"] > 0).sum())})
    return t, info


def walk_forward(ev, h, cfg):
    col = f"r{h}"
    d = ev.dropna(subset=[col]).copy()
    d["year"] = d["date"].dt.year
    rows = []
    for y in range(cfg["wf_start_year"], d["year"].max() + 1):
        tr, te = d[d["year"] < y], d[d["year"] == y]
        recs = []
        for rg in REG_ORDER:
            a = tr if rg == "ALL" else tr[tr["regime"] == rg]
            b = te if rg == "ALL" else te[te["regime"] == rg]
            ga, gb = a.groupby("event")[col], b.groupby("event")[col]
            for combo in set(ga.groups) & set(gb.groups):
                xa, xb = ga.get_group(combo), gb.get_group(combo)
                if len(xa) >= cfg["min_n"] and len(xb) >= cfg["oos_min_test"]:
                    recs.append((rg, combo, xa.median(), xb.median()))
        if len(recs) < 5:
            continue
        r = pd.DataFrame(recs, columns=["regime", "event", "m_tr", "m_te"])
        rho, p = stats.spearmanr(r["m_tr"], r["m_te"])
        sel = r[r["m_tr"] - cfg["cost"] > 0]
        rows.append({"year": y, "n_pairs": len(r), "rho": rho, "p": p, "n_selected": len(sel),
                     "selected_test_median_avg": sel["m_te"].mean() if len(sel) else np.nan})
    return pd.DataFrame(rows)


def h2_checks(ev, F, mask, reg_by_date, h, rng, cfg):
    """핵심 결과(고변동성 국면의 급락 후 반등)를 기간·연도·연도 제외로 직접 확인."""
    v = _lookup(F, ev["date"], ev["ticker"])
    B = F.where(~mask)
    long = B.stack().rename("v").reset_index()
    long.columns = ["date", "ticker", "v"]
    long = long.dropna(subset=["v"])
    long["regime"] = reg_by_date.reindex(long["date"]).values
    base = long[long["regime"] == "high_volatility"]
    sel = (ev["regime"].values == "high_volatility") & ev["event"].str.contains("sharp_drop_rebound").values & ~np.isnan(v)
    e = ev[sel].assign(v=v[sel])
    e["year"] = e["date"].dt.year
    base = base.assign(year=pd.to_datetime(base["date"]).dt.year)
    rows = []

    def add(label, ee, bb):
        if len(ee) < 5 or len(bb) == 0:
            return
        pk = base_pack(bb["v"].values, bb["date"].values, bb["ticker"].values,
                       ee["date"].values, ee["ticker"].values, h, rng, cfg["n_boot"])
        d = describe_vs_base(ee["v"].values, ee["date"].values, ee["ticker"].values, pk, h)
        d.update({"check": label, "base_mean": bb["v"].mean(), "base_median": bb["v"].median()})
        rows.append(d)

    add("전체", e, base)
    d_all = ev.dropna(subset=[f"r{h}"])          # 6.1절 표본외 분할과 같은 기준(이벤트 수 70%)
    split = d_all["date"].sort_values().iloc[int(len(d_all) * cfg["split_frac"])]
    add(f"앞 구간(~{split.date()})", e[e["date"] < split], base[base["date"] < split])
    add(f"뒤 구간({split.date()}~)", e[e["date"] >= split], base[base["date"] >= split])
    for y in sorted(e["year"].unique()):
        add(f"{y}년만", e[e["year"] == y], base[base["year"] == y])
    for y in sorted(e["year"].unique()):
        add(f"{y}년 제외", e[e["year"] != y], base[base["year"] != y])
    t = pd.DataFrame(rows)
    conc = e.groupby("date").size().sort_values(ascending=False)
    info = {"n_events": len(e), "n_dates": len(conc),
            "top5_dates_share": conc.head(5).sum() / max(len(e), 1),
            "top_dates": ", ".join(f"{d.date()}({n})" for d, n in conc.head(5).items()),
            "by_year_counts": e["year"].value_counts().sort_index().to_dict()}
    return t, info


def path_table(ev, horizons):
    rows = []
    for rg in REG_ORDER:
        g = ev if rg == "ALL" else ev[ev["regime"] == rg]
        for h in horizons:
            x = g[f"r{h}"].dropna()
            if len(x) >= 30:
                rows.append({"regime": rg, "horizon_d": h, "N": len(x), "mean": x.mean(), "median": x.median()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------
def fig_path(pt, path):
    import matplotlib.pyplot as plt
    colors = {"bull": pa.PALETTE[1], "neutral": pa.PALETTE[3], "bear": pa.PALETTE[0],
              "high_volatility": pa.PALETTE[2], "ALL": pa.INK2}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=200)
    for ax, col, lab in [(axes[0], "mean", "평균"), (axes[1], "median", "중앙값")]:
        for rg in ["bull", "neutral", "bear", "high_volatility", "ALL"]:
            g = pt[pt["regime"] == rg].sort_values("horizon_d")
            if g.empty:
                continue
            ax.plot(g["horizon_d"], g[col] * 100, color=colors[rg], linewidth=2.4 if rg == "ALL" else 1.8,
                    linestyle=(0, (4, 2)) if rg == "ALL" else "-", marker="o", markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.8, label=REG_KO[rg])
        ax.axhline(0, color=pa.INK2, linewidth=0.8)
        ax.set_xticks(sorted(pt["horizon_d"].unique()))
        ax.set_xlabel("이벤트 후 경과 거래일", fontsize=9, color=pa.INK)
        ax.set_title(f"{lab} 누적 초과수익 (%)", fontsize=9.5, color=pa.INK, loc="left")
        pa._style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.01, 0.89), ncol=len(l))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _combo_ko(s):
    return " + ".join(EV_KO.get(x, x) for x in s.split("+"))


def fig_cost(t, cfg, path):
    import matplotlib.pyplot as plt
    e = t[(t["regime"] == "ALL") & t["eligible"]].sort_values("median")
    if e.empty:
        return
    n = len(e)
    y = np.arange(n)
    x, lo, hi = e["median"].values * 100, e["median_lo"].values * 100, e["median_hi"].values * 100
    fig, ax = plt.subplots(figsize=(7.4, 0.32 * n + 1.4), dpi=200)
    ax.hlines(y, lo, hi, color="#86b6ef", linewidth=2)
    ax.scatter(x, y, s=22, color=pa.PALETTE[0], zorder=3, edgecolor="white", linewidth=0.8)
    c = cfg["cost"] * 100
    ax.axvline(0, color=pa.INK2, linewidth=0.8)
    ax.axvline(c, color=pa.PALETTE[1], linewidth=1.3, linestyle="--", label=f"왕복 거래비용 {c:.2f}%")
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{_combo_ko(ev)} ({nn:,}건)" for ev, nn in zip(e["event"], e["N"])], fontsize=8)
    ax.set_xlabel(f"{cfg['main_h']}거래일 초과수익 중앙값 (%), 95% 신뢰구간", fontsize=9, color=pa.INK)
    pa._style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.8, n - 0.2)
    big = e["N"].values >= 100
    xmin = min((lo[big] if big.any() else lo).min(), 0)
    xmax = max((hi[big] if big.any() else hi).max(), c)
    pad = 0.15 * (xmax - xmin)
    xmin, xmax = xmin - pad, xmax + pad
    ax.set_xlim(xmin, xmax)
    for yi, l_, h_ in zip(y, lo, hi):
        if l_ < xmin:
            ax.annotate("", xy=(xmin, yi), xytext=(xmin + 0.06 * (xmax - xmin), yi),
                        arrowprops=dict(arrowstyle="->", color="#86b6ef", lw=1.5))
        if h_ > xmax:
            ax.annotate("", xy=(xmax, yi), xytext=(xmax - 0.06 * (xmax - xmin), yi),
                        arrowprops=dict(arrowstyle="->", color="#86b6ef", lw=1.5))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def run_main(src, cfg: dict = CFG, px=None, market=None, idx=None) -> dict:
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    ko_font = pa._setup_font()

    print("1/8 이벤트 불러오기·중복 제거...")
    raw = pa._load(src)
    ev, cols, info = pa.prepare(raw, pa.CONFIG)
    ev = ev[["date", "ticker", "event", "regime"]].copy()
    print(f"   원자료 {info['n_raw']:,}건 → 중복 제거 후 {info['n_dedup']:,}건, 종목 {info['n_tickers']}개")

    start = (ev["date"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end = (ev["date"].max() + pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    if px is None:
        print(f"2/8 주가 다운로드 (종목 {ev['ticker'].nunique()}개, 1~3분)...")
        px, market = download_all(ev["ticker"].unique(), start, end)
    if idx is None:
        idx = _dl([cfg["index_kospi"], cfg["index_kosdaq"]], start, end)
    n_kq = sum(1 for v in market.values() if v == "KQ")
    print(f"   종목 {px['Close'].shape[1]}개 (코스피 {len(market) - n_kq}, 코스닥 {n_kq}), 거래일 {px['Close'].shape[0]:,}일")

    print("3/8 가격 충격을 상승/하락으로 분리...")
    ev = split_price_shock(ev, px)
    n_up = int(ev["event"].str.contains("price_shock_up").sum())
    n_dn = int(ev["event"].str.contains("price_shock_down").sum())
    n_unk = int(ev["event"].str.split("+").apply(lambda t: "price_shock" in t).sum())
    print(f"   상승 가격 충격 포함 {n_up:,}건, 하락 가격 충격 포함 {n_dn:,}건, 방향 미상 {n_unk}건")

    print("4/8 초과수익 계산 (주 분석 V4 + 보조 V0~V3)...")
    frames = {}
    for s, opts in SPECS.items():
        hs = cfg["horizons"] if s == MAIN else cfg["compare_h"]
        for h in hs:
            frames[(s, h)] = forward_excess(px, idx, market, h, kospi=cfg["index_kospi"], kosdaq=cfg["index_kosdaq"], **opts)
    for h in cfg["horizons"]:
        ev[f"r{h}"] = _lookup(frames[(MAIN, h)], ev["date"], ev["ticker"])
    ev.to_csv(f"{od}/events_main.csv", index=False, encoding="utf-8-sig")

    last = px["Close"].index.max()
    miss = ev[ev[f"r{cfg['main_h']}"].isna()]
    near_end = int((miss["date"] > last - pd.tseries.offsets.BDay(cfg["main_h"] + 3)).sum())
    no_px = int((~miss["ticker"].isin(px["Close"].columns)).sum())
    n_main = int(ev[f"r{cfg['main_h']}"].notna().sum())
    sample = {"n_raw": info["n_raw"], "n_dedup": info["n_dedup"], "n_main_5d": n_main,
              "missing_5d": len(miss), "missing_near_end": near_end, "missing_no_price": no_px,
              "missing_other": len(miss) - near_end - no_px,
              "n_tickers": px["Close"].shape[1], "n_kospi": len(market) - n_kq, "n_kosdaq": n_kq,
              "date_min": str(ev["date"].min().date()), "date_max": str(ev["date"].max().date()),
              "n_price_shock_up": n_up, "n_price_shock_down": n_dn, "n_price_shock_unknown": n_unk}
    for h in cfg["horizons"]:
        sample[f"N_{h}d"] = int(ev[f"r{h}"].notna().sum())
    regime_counts = ev["regime"].value_counts().to_dict()

    mask = _event_mask(px["Close"].index, px["Close"].columns, ev, cfg["exclude_window"])
    reg_by_date = _date_regime(ev, px["Close"].index)
    h0 = cfg["main_h"]

    print("5/8 기술통계·분포·국면별 결과 (주 분석)...")
    single = ev[~ev["event"].str.contains(r"\+")]
    t_desc = []
    for e in BASE_EVENTS:
        x = single.loc[single["event"] == e, f"r{h0}"].dropna()
        if len(x):
            t_desc.append({"event": EV_KO[e], "N": len(x), "mean": x.mean(), "median": x.median(),
                           "hit": (x > 0).mean(), "std": x.std(ddof=1)})
    t_desc = pd.DataFrame(t_desc)
    t_reg = []
    for e in BASE_EVENTS:
        for rg in REG_ORDER[1:]:
            x = single.loc[(single["event"] == e) & (single["regime"] == rg), f"r{h0}"].dropna()
            if len(x):
                t_reg.append({"event": EV_KO[e], "regime": REG_KO[rg], "N": len(x), "mean": x.mean(), "median": x.median()})
    t_reg = pd.DataFrame(t_reg)
    t_hz = []
    for e in BASE_EVENTS:
        for h in cfg["horizons"]:
            x = single.loc[single["event"] == e, f"r{h}"].dropna()
            if len(x):
                t_hz.append({"event": EV_KO[e], "horizon_d": h, "N": len(x), "mean": x.mean(), "median": x.median()})
    t_hz = pd.DataFrame(t_hz)

    print("6/8 이벤트 − 평범한 날 비교 (주 분석 + 보조 사양, 시간이 조금 걸립니다)...")
    comp_rows, dist_rows = [], []
    for s in SPECS:
        for h in cfg["compare_h"]:
            regimes = REG_ORDER if (s == MAIN or h == h0) else ["ALL"]
            t, v, long = compare_baseline(ev, frames[(s, h)], mask, reg_by_date, h, rng, cfg, regimes=regimes)
            t.insert(0, "spec", s)
            comp_rows.append(t)
            if h == h0:
                for lab, arr in [("이벤트 전체", v), ("평범한 날", long["v"].values)]:
                    d = dist_stats(arr)
                    d.update({"spec": s, "sample": lab})
                    dist_rows.append(d)
        print(f"   {s} 완료 ({SPECS[s]['label']})")
    T_cmp = pd.concat(comp_rows, ignore_index=True)
    T_dist = pd.DataFrame(dist_rows)

    print("7/8 비용 판정·표본외 검증·핵심 결과 직접 확인...")
    t_stage = stage_table(ev, h0, rng, cfg)
    t_cost = cost_sensitivity(t_stage, cfg)
    t_minn = pd.concat([stage_counts(t_stage, cfg, m) for m in cfg["min_n_grid"]], ignore_index=True)
    t_oos, oos_info = oos_split(ev, h0, cfg)
    t_wf = walk_forward(ev, h0, cfg)
    t_h2, h2_info = h2_checks(ev, frames[(MAIN, h0)], mask, reg_by_date, h0, rng, cfg)
    pt = path_table(ev, cfg["horizons"])

    print("8/8 표·그림·요약 저장...")
    T_cmp.to_csv(f"{od}/T_compare_baseline.csv", index=False, encoding="utf-8-sig")
    T_dist.to_csv(f"{od}/T_distribution.csv", index=False, encoding="utf-8-sig")
    t_desc.to_csv(f"{od}/T_descriptive_single.csv", index=False, encoding="utf-8-sig")
    t_reg.to_csv(f"{od}/T_regime_single.csv", index=False, encoding="utf-8-sig")
    t_hz.to_csv(f"{od}/T_horizon_single.csv", index=False, encoding="utf-8-sig")
    t_stage.to_csv(f"{od}/T_stage_combos.csv", index=False, encoding="utf-8-sig")
    t_cost.to_csv(f"{od}/T_cost_sensitivity.csv", index=False, encoding="utf-8-sig")
    t_minn.to_csv(f"{od}/T_min_n_sensitivity.csv", index=False, encoding="utf-8-sig")
    t_oos.to_csv(f"{od}/T_oos_split.csv", index=False, encoding="utf-8-sig")
    t_wf.to_csv(f"{od}/T_walk_forward.csv", index=False, encoding="utf-8-sig")
    t_h2.to_csv(f"{od}/T_h2_checks.csv", index=False, encoding="utf-8-sig")
    pt.to_csv(f"{od}/T_path.csv", index=False, encoding="utf-8-sig")
    if ko_font:
        fig_path(pt, f"{od}/fig1_path.png")
        fig_cost(t_stage, cfg, f"{od}/fig2_cost.png")
    else:
        print("   [안내] 한글 폰트가 없어 그림을 건너뜁니다 (셀 1단계 폰트 설치 확인).")

    s = summary(cfg, sample, regime_counts, t_desc, t_reg, t_hz, T_cmp, T_dist, t_stage, t_cost, t_minn,
                oos_info, t_wf, t_h2, h2_info)
    with open(f"{od}/summary_main.md", "w", encoding="utf-8") as f:
        f.write(s)
    print("\n" + s)
    return {"events": ev, "compare": T_cmp, "stage": t_stage, "h2": t_h2, "sample": sample}


# ---------------------------------------------------------------------------
# 요약
# ---------------------------------------------------------------------------
def _p(x, d=2):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:+.{d}f}"


def _sig(lo, hi):
    return "†" if (lo > 0 or hi < 0) else ""


def summary(cfg, sample, regime_counts, t_desc, t_reg, t_hz, T, D, t_stage, t_cost, t_minn, oos, t_wf, t_h2, h2) -> str:
    h0 = cfg["main_h"]
    L = ["# 최종 분석 요약 (주 분석 = V4: 다음날 시가 진입·시장별 지수·배당 일치)\n",
         "표기: 단위 %, 차이는 %p. [ ]는 95% 신뢰구간. †는 신뢰구간이 0을 포함하지 않음(유의).",
         "평균(차이)은 종목×날짜 이중 군집(20·40일은 종목×달), 중앙값(차이)은 날짜(달) 군집 부트스트랩 "
         f"{cfg['n_boot']}회. 이벤트 − 평범한 날 차이는 두 집단을 함께 재표본(평균: 합친 표본의 이중 군집, 중앙값: 같은 날짜 묶음을 두 집단에 동시에 재추출).\n"]

    L.append("## 1. 표본")
    s = sample
    L.append(f"- 기간 {s['date_min']} ~ {s['date_max']}, 종목 {s['n_tickers']}개 (코스피 {s['n_kospi']}, 코스닥 {s['n_kosdaq']})")
    L.append(f"- 원자료 {s['n_raw']:,}건 → 중복 제거 {s['n_dedup']:,}건 → 주 분석 5일 수익률 계산 가능 {s['n_main_5d']:,}건")
    L.append(f"- 5일 수익률 결측 {s['missing_5d']}건 (표본 끝부분 {s['missing_near_end']}, 가격 없음 {s['missing_no_price']}, 기타 {s['missing_other']})")
    L.append("- 보유기간별 표본: " + ", ".join(f"{h}일 {s[f'N_{h}d']:,}" for h in cfg["horizons"]))
    L.append(f"- 가격 충격 분리: 상승 포함 {s['n_price_shock_up']:,}건, 하락 포함 {s['n_price_shock_down']:,}건, 방향 미상 {s['n_price_shock_unknown']}건")
    L.append("- 국면별 이벤트 수: " + ", ".join(f"{REG_KO.get(k, k)} {v:,}" for k, v in regime_counts.items()))

    L.append(f"\n## 2. 단독 이벤트의 {h0}거래일 초과수익 (이벤트 자체, 0 기준)")
    for r in t_desc.itertuples():
        L.append(f"- {r.event}: N={r.N:,}, 평균 {_p(r.mean)}, 중앙값 {_p(r.median)}, 상승비율 {r.hit:.1%}, 표준편차 {_p(r.std)}")
    L.append("\n보유기간별 (평균 / 중앙값):")
    for e, g in t_hz.groupby("event", sort=False):
        L.append(f"- {e}: " + ", ".join(f"{int(r.horizon_d)}일 {_p(r.mean)}/{_p(r.median)}" for r in g.itertuples()))
    L.append("\n국면별 평균 (건수):")
    for e, g in t_reg.groupby("event", sort=False):
        L.append(f"- {e}: " + ", ".join(f"{r.regime} {_p(r.mean)} ({r.N:,})" for r in g.itertuples()))

    L.append(f"\n## 3. {h0}거래일 분포")
    for r in D[D["spec"] == MAIN].itertuples():
        L.append(f"- {r.sample}: N={r.N:,}, 평균 {_p(r.mean)}, 중앙값 {_p(r.median)}, 왜도 {r.skew:.2f}, "
                 f"하위1% {_p(r.p01, 1)}, 상위1% {_p(r.p99, 1)}, 상위1% 제외 평균 {_p(r.mean_ex_top1pct)}, 상승비율 {r.hit:.1%}")

    def line(r):
        return (f"N={r.N:,}: 평균차 {_p(r.diff_mean)} [{_p(r.mean_lo)}, {_p(r.mean_hi)}]{_sig(r.mean_lo, r.mean_hi)} t={r.t:.2f} | "
                f"중앙값차 {_p(r.diff_median)} [{_p(r.median_lo)}, {_p(r.median_hi)}]{_sig(r.median_lo, r.median_hi)} | "
                f"상승비율 {r.hit:.1%} vs {r.base_hit:.1%} (기준선 평균 {_p(r.base_mean)}, 중앙값 {_p(r.base_median)})")

    M = T[T["spec"] == MAIN]
    L.append(f"\n## 4. 이벤트 − 평범한 날 (주 분석, {h0}거래일)")
    for rg in REG_ORDER:
        g = M[(M["horizon_d"] == h0) & (M["regime"] == rg)]
        if g.empty:
            continue
        L.append(f"\n**{REG_KO[rg]}**")
        for r in g.itertuples():
            L.append(f"- {r.group} " + line(r))
    for h in [x for x in cfg["compare_h"] if x != h0]:
        L.append(f"\n## 4-{h}. 이벤트 − 평범한 날 (주 분석, {h}거래일, 전체 국면)")
        for r in M[(M["horizon_d"] == h) & (M["regime"] == "ALL")].itertuples():
            L.append(f"- {r.group} " + line(r))
        g = M[(M["horizon_d"] == h) & (M["regime"] == "high_volatility") & (M["group"] == "급락 후 반등 포함")]
        for r in g.itertuples():
            L.append(f"- [고변동성] {r.group} " + line(r))

    L.append(f"\n## 5. 비용 판정 (조합별 {h0}거래일 중앙값, 비용 {cfg['cost'] * 100:.2f}%)")
    for r in t_minn[t_minn["min_n"] == cfg["min_n"]].itertuples():
        L.append(f"- {REG_KO[r.regime]}: 표본 {cfg['min_n']}건 이상 {r.n_eligible}개 / 1단계(BH) {r.stage1_bh} / "
                 f"1단계(신뢰구간>0) {r.stage1_ci} / 2단계(하한−비용>0) {r.stage2}")
    top = t_stage[t_stage["eligible"]].sort_values("median", ascending=False).head(8)
    L.append("\n중앙값 상위 조합:")
    for r in top.itertuples():
        L.append(f"- {_combo_ko(r.event)} [{REG_KO[r.regime]}] N={r.N:,}: 중앙값 {_p(r.median)} [{_p(r.median_lo)}, {_p(r.median_hi)}], "
                 f"BH p={r.p_bh:.3f}, 2단계 {'통과' if r.stage2 else '미통과'}")
    L.append("\n비용 민감도 (전체 국면, 중앙값>비용 / 하한>비용 조합 수):")
    for r in t_cost[t_cost["regime"] == "ALL"].itertuples():
        L.append(f"- 비용 {r.cost * 100:.1f}%: {r.median_over_cost} / {r.ci_lo_over_cost}")
    L.append("\n최소 표본 민감도 (2단계 통과 수, 국면별):")
    for m, g in t_minn.groupby("min_n"):
        L.append(f"- {m}건: " + ", ".join(f"{REG_KO[r.regime]} {r.stage2}" for r in g.itertuples()))

    L.append("\n## 6. 표본외 검증")
    if "rho" in oos:
        L.append(f"- 분할일 {oos['split_date'].date()} (날짜순 이벤트 수의 70% 지점), 비교 조합×국면 {oos['n_pairs']}개, 순위상관 ρ={oos['rho']:.3f} (p={oos['p']:.3f})")
        L.append(f"- 앞 구간 상위 20% 조합({oos['top20_n']}개)의 중앙값 평균: 앞 {_p(oos['top20_median_is_avg'])} → 뒤 {_p(oos['top20_median_oos_avg'])}")
        L.append(f"- 앞 구간 중앙값이 비용을 넘은 조합 {oos['pass_is']}개 중 뒤 구간에서도 넘은 조합 {oos['pass_both']}개")
    else:
        L.append(f"- 비교 가능한 조합이 부족함 ({oos['n_pairs']}개)")
    if len(t_wf):
        L.append(f"- 연도별 반복 {len(t_wf)}회: 순위상관 평균 {t_wf['rho'].mean():.3f}, 유의(p<0.05) {int((t_wf['p'] < 0.05).sum())}회, 양(+)인 해 {int((t_wf['rho'] > 0).sum())}회")
        for r in t_wf.itertuples():
            L.append(f"  - {r.year}: ρ={r.rho:.2f} (p={r.p:.2f}), 조합 {r.n_pairs}개, 선택 {r.n_selected}개 → 그해 중앙값 평균 {_p(r.selected_test_median_avg)}")

    L.append("\n## 7. 핵심 결과 직접 확인: 고변동성 국면의 급락 후 반등 (주 분석, 평범한 날 대비)")
    L.append(f"- 이벤트 {h2['n_events']:,}건, 발생일 {h2['n_dates']}일, 상위 5일 비중 {h2['top5_dates_share']:.1%} ({h2['top_dates']})")
    L.append("- 연도별 건수: " + ", ".join(f"{k} {v}" for k, v in h2["by_year_counts"].items()))
    for r in t_h2.itertuples():
        L.append(f"- {r.check} " + (f"N={r.N:,}: 평균차 {_p(r.diff_mean)} [{_p(r.mean_lo)}, {_p(r.mean_hi)}]{_sig(r.mean_lo, r.mean_hi)} | "
                                     f"중앙값차 {_p(r.diff_median)} [{_p(r.median_lo)}, {_p(r.median_hi)}]{_sig(r.median_lo, r.median_hi)}"
                                     if r.N >= 5 and not np.isnan(r.diff_mean) else f"N={r.N}"))

    L.append(f"\n## 8. 보조 분석: 가정별 이벤트 − 평범한 날 ({h0}거래일, 평균차 / 중앙값차)")
    keys = [("전체 이벤트", "ALL"), ("거래량 급증 포함", "ALL"), ("상승 가격 충격 포함", "ALL"), ("하락 가격 충격 포함", "ALL"),
            ("신고가 돌파 포함", "ALL"), ("급락 후 반등 포함", "ALL"),
            ("급락 후 반등 포함", "high_volatility"), ("신고가 돌파 포함", "bear")]
    for gname, rg in keys:
        cells = []
        for s in SPECS:
            r = T[(T["spec"] == s) & (T["horizon_d"] == h0) & (T["group"] == gname) & (T["regime"] == rg)]
            if r.empty:
                cells.append(f"{s} -")
                continue
            r = r.iloc[0]
            cells.append(f"{s} {_p(r.diff_mean)}{_sig(r.mean_lo, r.mean_hi)} / {_p(r.diff_median)}{_sig(r.median_lo, r.median_hi)}")
        L.append(f"- {gname} [{REG_KO[rg]}]: " + " | ".join(cells))
    L.append("\n사양 설명: " + "; ".join(f"{k} = {v['label']}" for k, v in SPECS.items()))
    for h in [x for x in cfg["compare_h"] if x != h0]:
        L.append(f"\n{h}거래일 전체 이벤트 평균차: " + " | ".join(
            f"{s} " + (lambda r: f"{_p(r.diff_mean)} [{_p(r.mean_lo)}, {_p(r.mean_hi)}]" if r is not None else "-")(
                next(iter(T[(T['spec'] == s) & (T['horizon_d'] == h) & (T['group'] == '전체 이벤트') & (T['regime'] == 'ALL')].itertuples()), None))
            for s in SPECS))
    return "\n".join(L) + "\n"
