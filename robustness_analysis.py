"""
robustness_analysis.py
======================
외부 피드백에 따른 강건성 분석. 핵심 결과(이벤트 vs 평범한 날)가 다음 가정을 바꿔도 유지되는지 본다.

  V0 원래 방식      : 수정주가(배당 포함), 코스피 지수, 신호일 종가 진입
  V1 다음날 시가 진입 : 신호를 종가로 확인한 뒤 다음 거래일 시가에 산다 (실제로 체결 가능한 가격)
  V2 시장별 지수     : 코스피 종목은 코스피, 코스닥 종목은 코스닥 지수와 비교
  V3 배당 처리 일치   : 종목도 배당 미반영 가격(분할만 반영)을 써서 가격지수와 정의를 맞춤
  V4 모두 적용       : V1 + V2 + V3 (가장 보수적)

추가 출력
  - 수익률 분포의 왜도·분위수, 상위 1% 제외 평균 (양의 왜도를 이 데이터로 직접 확인)
  - 종목·날짜 이중 군집 표준오차(Cameron, Gelbach & Miller, 2011)로 평균 차이 재검정
  - 57,903건 중 5일 수익률을 계산하지 못한 이벤트의 원인

사용법 (Colab, paper_analysis.py · baseline_analysis.py와 같은 폴더):
    from robustness_analysis import run_robustness
    out = run_robustness(outcome_df)
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import stats

import paper_analysis as pa
import baseline_analysis as bl

ROB_CFG = {
    "horizons": [5, 20, 40],
    "exclude_window": 5,
    "n_boot": 300,
    "seed": 11,
    "out_dir": "paper_outputs",
    "index_kospi": "^KS11",
    "index_kosdaq": "^KQ11",
}


# ---------------------------------------------------------------------------
# 자료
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
    """종목별 Open/Close/AdjClose와 소속 시장(KS/KQ)을 받는다. 열 이름은 outcome_df의 종목코드."""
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
    px = {f: v.loc[:, ~v.columns.duplicated()] for f, v in px.items()}
    if remaining:
        print(f"[안내] 가격을 못 받은 종목 {len(remaining)}개: {remaining[:10]}")
    return px, market


# ---------------------------------------------------------------------------
# 초과수익 정의 (변형별)
# ---------------------------------------------------------------------------
def forward_excess(px, idx, market, h, *, adjusted=True, next_open=False, by_market=False,
                   kospi="^KS11", kosdaq="^KQ11"):
    """날짜 t 신호에 대한 h일 초과수익 프레임 (행 = 신호일 t)."""
    C = (px["Adj Close"] if adjusted else px["Close"]).ffill(limit=3)
    if next_open:
        # 배당 조정 비율을 시가에도 똑같이 적용해 수정 시가를 만든다
        ratio = (px["Adj Close"] / px["Close"]) if adjusted else 1.0
        O = (px["Open"] * ratio).ffill(limit=3)
        entry = O.shift(-1)                 # t+1 시가
        exit_ = C.shift(-h)                 # t+h 종가
    else:
        entry, exit_ = C, C.shift(-h)
    r = exit_ / entry - 1

    def idx_ret(sym):
        Ic = idx["Close"][sym].reindex(C.index).ffill(limit=3)
        if next_open:
            Io = idx["Open"][sym].reindex(C.index).ffill(limit=3)
            return Ic.shift(-h) / Io.shift(-1) - 1
        return Ic.shift(-h) / Ic - 1

    ks = idx_ret(kospi)
    if by_market:
        kq = idx_ret(kosdaq)
        cols_kq = [c for c in r.columns if market.get(c) == "KQ"]
        out = r.sub(ks, axis=0)
        if cols_kq:
            out[cols_kq] = r[cols_kq].sub(kq, axis=0)
        return out
    return r.sub(ks, axis=0)


VARIANTS = {
    "V0 원래 방식": dict(adjusted=True, next_open=False, by_market=False),
    "V1 다음날 시가 진입": dict(adjusted=True, next_open=True, by_market=False),
    "V2 시장별 지수": dict(adjusted=True, next_open=False, by_market=True),
    "V3 배당 처리 일치": dict(adjusted=False, next_open=False, by_market=False),
    "V4 모두 적용": dict(adjusted=False, next_open=True, by_market=True),
}


# ---------------------------------------------------------------------------
# 통계
# ---------------------------------------------------------------------------
def twoway_cluster_se(e: np.ndarray, g1: np.ndarray, g2: np.ndarray) -> float:
    """평균의 표준오차, 두 방향 군집(Cameron, Gelbach & Miller, 2011). e는 평균에서 뺀 잔차."""
    n = len(e)

    def v(groups):
        codes, inv = np.unique(groups, return_inverse=True)
        s = np.bincount(inv, weights=e)
        G = len(codes)
        return (G / max(G - 1, 1)) * np.sum(s ** 2) / n ** 2

    g12 = np.char.add(np.asarray(g1).astype(str), np.char.add("|", np.asarray(g2).astype(str)))
    var = v(g1) + v(g2) - v(g12)
    if var <= 0:   # 음수 분산이 나오면 큰 쪽 한 방향만 사용 (CGM 권고)
        var = max(v(g1), v(g2))
    return float(np.sqrt(var))


def dist_stats(x: np.ndarray) -> dict:
    q = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    cut = np.quantile(x, 0.99)
    return {"N": len(x), "mean": x.mean(), "median": q[3], "hit": (x > 0).mean(), "std": x.std(ddof=1),
            "skew": stats.skew(x), "p01": q[0], "p05": q[1], "p25": q[2], "p75": q[4], "p95": q[5], "p99": q[6],
            "mean_ex_top1pct": x[x < cut].mean()}


def compare_variant(ev, F, mask, reg_by_date, h, cfg, rng):
    ev_v = bl._lookup(F, ev["date"], ev["ticker"])
    evh = ev.assign(v=ev_v).dropna(subset=["v"])
    B = F.where(~mask)
    long = B.stack().rename("v").reset_index()
    long.columns = ["date", "ticker", "v"]
    long = long[(long["date"] >= ev["date"].min()) & (long["date"] <= ev["date"].max())]
    long["regime"] = long["date"].map(reg_by_date)
    groups = [("전체 이벤트", "ALL", evh)]
    for t in sorted({p for e in evh["event"] for p in e.split("+")}):
        groups.append((f"{t} 포함", "ALL", evh[evh["event"].str.split("+").apply(lambda p: t in p)]))
    hv = evh[(evh["regime"] == "high_volatility") & evh["event"].str.contains("sharp_drop_rebound")]
    bb = evh[(evh["regime"] == "bear") & evh["event"].str.contains("breakout")]
    groups += [("sharp_drop_rebound 포함", "high_volatility", hv), ("breakout 포함", "bear", bb)]
    rows = []
    for name, rg, g in groups:
        if len(g) < 30:
            continue
        base = long if rg == "ALL" else long[long["regime"] == rg]
        bmean, bmed, bhit = base["v"].mean(), base["v"].median(), (base["v"] > 0).mean()
        x = g["v"].values
        dcl = g["date"].dt.to_period("M").astype(str).values if h > 5 else g["date"].values.astype(str)
        se2 = twoway_cluster_se(x - x.mean(), dcl, g["ticker"].values)
        # 중앙값 차이: 날짜(월) 블록 부트스트랩
        codes, inv = np.unique(dcl, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        xs = x[order]
        bnd = np.r_[0, np.cumsum(np.bincount(inv))]
        meds = [np.median(np.concatenate([xs[bnd[k]:bnd[k + 1]] for k in rng.integers(0, len(codes), len(codes))]))
                for _ in range(cfg["n_boot"])]
        rows.append({"horizon_d": h, "regime": rg, "group": name, "N": len(x),
                     "event_mean": x.mean(), "base_mean": bmean, "diff_mean": x.mean() - bmean,
                     "diff_mean_lo_2way": x.mean() - bmean - 1.96 * se2, "diff_mean_hi_2way": x.mean() - bmean + 1.96 * se2,
                     "t_2way": (x.mean() - bmean) / se2 if se2 > 0 else np.nan,
                     "event_median": np.median(x), "base_median": bmed, "diff_median": np.median(x) - bmed,
                     "diff_median_lo": np.quantile(meds, 0.025) - bmed, "diff_median_hi": np.quantile(meds, 0.975) - bmed,
                     "event_hit": (x > 0).mean(), "base_hit": bhit})
    return pd.DataFrame(rows), evh, long


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def run_robustness(src, cfg: dict = ROB_CFG, px=None, market=None, idx=None) -> dict:
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    raw = pa._load(src)
    ev, cols, info = pa.prepare(raw, pa.CONFIG)
    start = (ev["date"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end = (ev["date"].max() + pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(cfg["seed"])

    if px is None:
        print(f"1/4 종목 {ev['ticker'].nunique()}개 시가·종가 다운로드 중 (1~3분)...")
        px, market = download_all(ev["ticker"].unique(), start, end)
    if idx is None:
        idx = _dl([cfg["index_kospi"], cfg["index_kosdaq"]], start, end)
    n_kq = sum(1 for v in market.values() if v == "KQ")
    print(f"   종목 {px['Close'].shape[1]}개 (코스피 {len(market) - n_kq}, 코스닥 {n_kq}), 거래일 {px['Close'].shape[0]:,}일")

    # 5일 수익률을 못 구한 이벤트의 원인
    r5 = raw[cols["horizons"][5]] if 5 in cols["horizons"] else None
    miss = ev[ev["r5"].isna()] if "r5" in ev else ev.iloc[0:0]
    last_day = px["Close"].index.max()
    tail = int((miss["date"] > (last_day - pd.tseries.offsets.BDay(7))).sum())
    nopx = int((~miss["ticker"].isin(px["Close"].columns)).sum())
    miss_info = {"n_events": len(ev), "n_missing_r5": len(miss), "near_end": tail, "no_price": nopx,
                 "other": len(miss) - tail - nopx}

    print("2/4 변형별 초과수익 계산...")
    mask = bl._event_mask(px["Close"].index, px["Close"].columns, ev, cfg["exclude_window"])
    reg = bl._date_regime(ev, px["Close"].index)
    rows, dist_rows = [], []
    for vname, opts in VARIANTS.items():
        for h in cfg["horizons"]:
            F = forward_excess(px, idx, market, h, kospi=cfg["index_kospi"], kosdaq=cfg["index_kosdaq"], **opts)
            t, evh, long = compare_variant(ev, F, mask, reg, h, cfg, rng)
            t.insert(0, "variant", vname)
            rows.append(t)
            if h == 5:
                for lab, arr in [("이벤트 전체", evh["v"].values), ("평범한 날", long["v"].dropna().values)]:
                    d = dist_stats(arr)
                    d.update({"variant": vname, "sample": lab})
                    dist_rows.append(d)
        print(f"   {vname} 완료")
    T = pd.concat(rows, ignore_index=True)
    D = pd.DataFrame(dist_rows)
    T.to_csv(f"{od}/table11_robustness.csv", index=False, encoding="utf-8-sig")
    D.to_csv(f"{od}/table12_distribution.csv", index=False, encoding="utf-8-sig")

    print("3/4 요약 작성...")
    s = summary(T, D, miss_info, market)
    with open(f"{od}/summary_robustness.md", "w", encoding="utf-8") as f:
        f.write(s)
    print("4/4 완료\n")
    print(s)
    return {"table": T, "dist": D, "missing": miss_info}


def _pp(x):
    return f"{x * 100:+.3f}"


def summary(T, D, miss, market) -> str:
    L = ["# 강건성 분석 요약\n"]
    L.append(f"- 종목 시장 구분: 코스피 {sum(v == 'KS' for v in market.values())}개, 코스닥 {sum(v == 'KQ' for v in market.values())}개")
    L.append(f"- 5일 수익률 결측 이벤트: {miss['n_missing_r5']}건 / 전체 {miss['n_events']:,}건 "
             f"(표본 마지막 7거래일 이내 {miss['near_end']}건, 가격 없음 {miss['no_price']}건, 기타 {miss['other']}건)")
    L.append("")
    L.append("## 5거래일: 변형별 이벤트 − 평범한 날 (평균 차이는 종목·날짜 이중 군집 95% CI)")
    for v, g in T[(T.horizon_d == 5)].groupby("variant", sort=False):
        L.append(f"\n**{v}**")
        for r in g.itertuples():
            L.append(f"- {r.group} [{r.regime}] N={r.N:,}: 평균 {_pp(r.event_mean)}% vs {_pp(r.base_mean)}% → 차이 {_pp(r.diff_mean)}%p "
                     f"[{_pp(r.diff_mean_lo_2way)}, {_pp(r.diff_mean_hi_2way)}] t={r.t_2way:.2f} | 중앙값 차이 {_pp(r.diff_median)}%p "
                     f"[{_pp(r.diff_median_lo)}, {_pp(r.diff_median_hi)}] | 상승비율 {r.event_hit:.1%} vs {r.base_hit:.1%}")
    L.append("\n## 20·40거래일: 전체 이벤트의 평균 차이 (월 단위 × 종목 이중 군집)")
    for v, g in T[(T.horizon_d > 5) & (T.group == "전체 이벤트")].groupby("variant", sort=False):
        L.append(f"- {v}: " + " / ".join(f"{int(r.horizon_d)}일 {_pp(r.diff_mean)}%p [{_pp(r.diff_mean_lo_2way)}, {_pp(r.diff_mean_hi_2way)}], "
                                          f"중앙값 차이 {_pp(r.diff_median)}%p" for r in g.itertuples()))
    L.append("\n## 5거래일 수익률 분포 (양의 왜도 직접 확인)")
    for r in D.itertuples():
        L.append(f"- {r.variant} | {r.sample}: N={r.N:,}, 평균 {_pp(r.mean)}%, 중앙값 {_pp(r.median)}%, 왜도 {r.skew:.2f}, "
                 f"분위수 1/5/25/75/95/99% = {_pp(r.p01)}/{_pp(r.p05)}/{_pp(r.p25)}/{_pp(r.p75)}/{_pp(r.p95)}/{_pp(r.p99)}%, "
                 f"상위 1% 제외 평균 {_pp(r.mean_ex_top1pct)}%")
    return "\n".join(L) + "\n"
