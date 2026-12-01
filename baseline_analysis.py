"""
baseline_analysis.py
====================
기준선(비교군) 분석: 이벤트가 난 날의 초과수익이, 같은 종목들의 '이벤트가 없는 날'보다 나은가?

왜 필요한가
- 개별 주식은 원래 중앙값 수익률이 시장(지수)보다 낮은 경향이 있다(Bessembinder, 2018).
- 따라서 "이벤트 후 중앙값이 마이너스"는 이벤트 때문인지, 원래 주식이 다 그런지 구분해야 한다.

하는 일
1) yfinance로 이벤트 종목들의 일별 주가와 지수(코스피, KODEX200)를 받는다.
2) research_engine이 초과수익을 어떻게 계산했는지 여러 정의를 시험해, outcome_df 값과 가장 잘 맞는 정의를 자동으로 고른다.
   (같은 정의로 이벤트일·비이벤트일을 모두 계산해야 공정한 비교가 된다.)
3) 같은 종목에서 이벤트 전후 5거래일을 뺀 날들을 기준선으로 삼아, 이벤트 유형·국면별로 평균·중앙값·상승비율을 비교한다.

출력 (paper_outputs/)
    table9_baseline_match.csv     초과수익 정의별 outcome_df와의 일치도
    table10_event_vs_baseline.csv 이벤트 vs 기준선 비교 (유형 × 국면 × 보유기간)
    fig4_event_vs_baseline.png    5거래일 기준 이벤트 − 기준선 차이 (평균·중앙값, 95% 신뢰구간)
    summary_baseline.md           본문 작성용 요약

사용법 (Colab, paper_analysis.py와 같은 폴더):
    from baseline_analysis import run_baseline
    out = run_baseline(outcome_df)
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd

import paper_analysis as pa

BASE_CFG = {
    "benchmarks": ["^KS11", "069500.KS"],   # 코스피 지수, KODEX200
    "exclude_window": 5,                     # 이벤트 당일과 이후 N거래일은 기준선에서 제외
    "main_horizon": 5,
    "n_boot": 500,
    "seed": 7,
    "out_dir": "paper_outputs",
}


# ---------------------------------------------------------------------------
# 가격 다운로드
# ---------------------------------------------------------------------------
def _yf_download(symbols, start, end):
    import yfinance as yf
    data = yf.download(symbols, start=start, end=end, auto_adjust=False, progress=False,
                       group_by="column", threads=True)
    if data is None or len(data) == 0:
        return pd.DataFrame(), pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        close, adj = data["Close"], data["Adj Close"]
    else:   # 종목 1개일 때
        close = data[["Close"]].rename(columns={"Close": symbols[0]})
        adj = data[["Adj Close"]].rename(columns={"Adj Close": symbols[0]})
    return close, adj


def download_prices(tickers, start, end):
    """outcome_df의 종목코드(접미사 있음/없음 모두)를 yfinance 기호로 맞춰 내려받는다.
    반환: {'close': DataFrame, 'adj': DataFrame} (열 이름 = outcome_df의 원래 종목코드)"""
    tickers = sorted(set(map(str, tickers)))
    sym = {}
    bare = []
    for t in tickers:
        if "." in t:
            sym[t] = t
        else:
            bare.append(t)
    close_parts, adj_parts = [], []
    if sym:
        c, a = _yf_download(list(sym.values()), start, end)
        close_parts.append(c.rename(columns={v: k for k, v in sym.items()}))
        adj_parts.append(a.rename(columns={v: k for k, v in sym.items()}))
    remaining = bare
    for suffix in [".KS", ".KQ"]:
        if not remaining:
            break
        syms = [t.zfill(6) + suffix for t in remaining]
        c, a = _yf_download(syms, start, end)
        got = [s for s in syms if s in c.columns and c[s].notna().sum() > 20]
        back = {s: s.split(".")[0] for s in got}
        close_parts.append(c[got].rename(columns=back))
        adj_parts.append(a[got].rename(columns=back))
        got_bare = set(back.values())
        remaining = [t for t in remaining if t.zfill(6) not in got_bare]
    close = pd.concat(close_parts, axis=1) if close_parts else pd.DataFrame()
    adj = pd.concat(adj_parts, axis=1) if adj_parts else pd.DataFrame()
    # bare 코드가 0으로 채워져 바뀐 경우 원래 표기로 되돌림
    rename = {t.zfill(6): t for t in bare}
    close, adj = close.rename(columns=rename), adj.rename(columns=rename)
    close = close.loc[:, ~close.columns.duplicated()]
    adj = adj.loc[:, ~adj.columns.duplicated()]
    if remaining:
        print(f"[안내] 가격을 못 받은 종목 {len(remaining)}개 (상장폐지·코드 변경 등): {remaining[:10]}")
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    adj.index = pd.to_datetime(adj.index).tz_localize(None).normalize()
    return {"close": close.sort_index(), "adj": adj.sort_index()}


def download_benchmarks(symbols, start, end):
    c, a = _yf_download(list(symbols), start, end)
    for f in (c, a):
        f.index = pd.to_datetime(f.index).tz_localize(None).normalize()
    return {"close": c.sort_index(), "adj": a.sort_index()}


# ---------------------------------------------------------------------------
# 초과수익 정의와 일치도
# ---------------------------------------------------------------------------
def excess_frame(P: pd.DataFrame, B: pd.Series, h: int, kind: str = "simple", offset: int = 0) -> pd.DataFrame:
    """날짜 t의 h일 초과수익. offset=0: t 종가 진입, offset=1: t+1 종가 진입."""
    P = P.ffill(limit=3)
    B = B.reindex(P.index).ffill(limit=3)
    P0, P1 = P.shift(-offset), P.shift(-(offset + h))
    B0, B1 = B.shift(-offset), B.shift(-(offset + h))
    if kind == "log":
        return np.log(P1 / P0).sub(np.log(B1 / B0), axis=0)
    return (P1 / P0 - 1).sub(B1 / B0 - 1, axis=0)


def _lookup(frame: pd.DataFrame, dates: pd.Series, tickers: pd.Series) -> np.ndarray:
    ri = frame.index.get_indexer(pd.to_datetime(dates))
    ci = frame.columns.get_indexer(tickers.astype(str))
    out = np.full(len(ri), np.nan)
    ok = (ri >= 0) & (ci >= 0)
    out[ok] = frame.values[ri[ok], ci[ok]]
    return out


def match_definition(ev: pd.DataFrame, prices: dict, bench: dict, h: int = 5) -> pd.DataFrame:
    """outcome_df의 h일 초과수익과 가장 잘 맞는 계산 정의를 찾는다."""
    target = ev[f"r{h}"].values
    rows = []
    for pk in ["adj", "close"]:
        for bsym in bench["close"].columns:
            for kind in ["simple", "log"]:
                for off in [0, 1]:
                    B = bench[pk][bsym] if bsym in bench[pk] else bench["close"][bsym]
                    f = excess_frame(prices[pk], B, h, kind, off)
                    v = _lookup(f, ev["date"], ev["ticker"])
                    ok = ~np.isnan(v) & ~np.isnan(target)
                    if ok.sum() < 30:
                        continue
                    d = np.abs(v[ok] - target[ok])
                    rows.append({"price": pk, "benchmark": bsym, "formula": kind, "entry_offset": off,
                                 "n_matched": int(ok.sum()), "coverage": ok.mean(),
                                 "corr": np.corrcoef(v[ok], target[ok])[0, 1],
                                 "share_within_0.1pp": (d < 0.001).mean(),
                                 "median_abs_diff_pp": np.median(d) * 100})
    t = pd.DataFrame(rows)
    if t.empty:
        raise RuntimeError("가격 데이터와 이벤트를 하나도 맞추지 못했습니다. 종목코드 형식을 확인하세요.")
    return t.sort_values(["share_within_0.1pp", "corr"], ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 기준선 비교
# ---------------------------------------------------------------------------
def _event_mask(index, columns, ev: pd.DataFrame, window: int) -> pd.DataFrame:
    ri = index.get_indexer(pd.to_datetime(ev["date"]))
    ci = columns.get_indexer(ev["ticker"].astype(str))
    ok = (ri >= 0) & (ci >= 0)
    arr = np.zeros((len(index), len(columns)), dtype=bool)
    arr[ri[ok], ci[ok]] = True
    m = pd.DataFrame(arr, index=index, columns=columns)
    # 이벤트 당일과 그 '이후' window 거래일만 제외한다(과거 정보만 사용).
    # 이벤트 '이전' 날까지 빼면 "앞으로 이벤트(신고가·급등 등)가 없을 날"만 남아 기준선이 미래정보로 낮아진다.
    return m.astype(float).rolling(window + 1, min_periods=1).max().astype(bool)


def _date_regime(ev_all: pd.DataFrame, index) -> pd.Series:
    s = ev_all.groupby("date")["regime"].agg(lambda x: x.mode().iloc[0])
    return s.reindex(index).ffill().bfill()


def _cluster_mean_ci(x, clusters):
    t = pa.clustered_t(x, clusters)
    if np.isnan(t) or t == 0:
        return np.nan, np.nan, np.nan
    se = abs(x.mean() / t)
    return x.mean() - 1.96 * se, x.mean() + 1.96 * se, t


def compare(ev: pd.DataFrame, frames: dict, base_mask: pd.DataFrame, regime_by_date: pd.Series,
            cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    single_types = sorted({p for e in ev["event"] for p in e.split("+")})
    regimes = ["ALL"] + sorted(r for r in ev["regime"].unique() if r != "ALL")
    for h, F in frames.items():
        ev_v = _lookup(F, ev["date"], ev["ticker"])
        evh = ev.assign(v=ev_v).dropna(subset=["v"])
        B = F.where(~base_mask)
        long = B.stack().rename("v").reset_index()
        long.columns = ["date", "ticker", "v"]
        long["regime"] = long["date"].map(regime_by_date)
        long = long[(long["date"] >= ev["date"].min()) & (long["date"] <= ev["date"].max())]
        for rg in regimes:
            base = long if rg == "ALL" else long[long["regime"] == rg]
            if len(base) < 100:
                continue
            bmean, bmed, bhit = base["v"].mean(), base["v"].median(), (base["v"] > 0).mean()
            groups = [("전체 이벤트", evh)] + [(t, evh[evh["event"].str.split("+").apply(lambda p: t in p)])
                                            for t in single_types]
            for name, g in groups:
                if rg != "ALL":
                    g = g[g["regime"] == rg]
                if len(g) < 30:
                    continue
                x, cl = g["v"].values, g["date"].values
                lo, hi, t = _cluster_mean_ci(x - bmean, cl)
                codes, inv = np.unique(cl, return_inverse=True)
                order = np.argsort(inv, kind="stable")
                xs = x[order]
                bounds = np.r_[0, np.cumsum(np.bincount(inv))]
                meds = []
                for _ in range(cfg["n_boot"]):
                    pick = rng.integers(0, len(codes), size=len(codes))
                    meds.append(np.median(np.concatenate([xs[bounds[k]:bounds[k + 1]] for k in pick])))
                mlo, mhi = np.quantile(meds, [0.025, 0.975])
                rows.append({
                    "horizon_d": h, "regime": rg, "group": name, "N_event": len(x), "N_base": len(base),
                    "event_mean": x.mean(), "base_mean": bmean, "diff_mean": x.mean() - bmean,
                    "diff_mean_ci_lo": lo, "diff_mean_ci_hi": hi, "t_diff_mean": t,
                    "event_median": np.median(x), "base_median": bmed, "diff_median": np.median(x) - bmed,
                    "diff_median_ci_lo": mlo - bmed, "diff_median_ci_hi": mhi - bmed,
                    "event_hit": (x > 0).mean(), "base_hit": bhit,
                })
    return pd.DataFrame(rows)


def fig_event_vs_baseline(t: pd.DataFrame, h: int, path: str, ko: bool):
    import matplotlib.pyplot as plt
    d = t[(t["horizon_d"] == h) & (t["regime"] == "ALL")].copy()
    if d.empty:
        return
    d = d.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.6, 0.55 * len(d) + 1.6), dpi=200)
    off = 0.14
    ax.hlines(y + off, d["diff_mean_ci_lo"] * 100, d["diff_mean_ci_hi"] * 100, color=pa.PALETTE[0], alpha=0.45, linewidth=2)
    ax.scatter(d["diff_mean"] * 100, y + off, s=26, color=pa.PALETTE[0], zorder=3, edgecolor="white", linewidth=0.8,
               label="평균 차이" if ko else "Mean difference")
    ax.hlines(y - off, d["diff_median_ci_lo"] * 100, d["diff_median_ci_hi"] * 100, color=pa.PALETTE[1], alpha=0.45, linewidth=2)
    ax.scatter(d["diff_median"] * 100, y - off, s=26, color=pa.PALETTE[1], zorder=3, edgecolor="white", linewidth=0.8,
               marker="D", label="중앙값 차이" if ko else "Median difference")
    ax.axvline(0, color=pa.INK2, linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g} (N={n:,})" for g, n in zip(d["group"], d["N_event"])], fontsize=8.5)
    ax.set_xlabel(f"이벤트 - 기준선, {h}거래일 초과수익 (%p), 95% 신뢰구간" if ko
                  else f"Event minus baseline, {h}-day excess return (pp), 95% CI", fontsize=9, color=pa.INK)
    ax.set_title("그림 4. 이벤트가 없는 날 대비 초과수익 차이" if ko else "Fig. 4 Event vs. non-event baseline",
                 fontsize=10, color=pa.INK, loc="left", pad=22)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    pa._style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def run_baseline(src, cfg: dict = BASE_CFG, prices: dict | None = None, bench: dict | None = None) -> dict:
    od = cfg["out_dir"]
    os.makedirs(od, exist_ok=True)
    raw = pa._load(src)
    ev, cols, info = pa.prepare(raw, pa.CONFIG)
    horizons = sorted(cols["horizons"].keys())
    h = cfg["main_horizon"] if cfg["main_horizon"] in horizons else horizons[0]
    start = (ev["date"].min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end = (ev["date"].max() + pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    ko = pa._setup_font()

    if prices is None:
        print(f"1/4 종목 {ev['ticker'].nunique()}개 주가 다운로드 중 (1~3분)...")
        prices = download_prices(ev["ticker"].unique(), start, end)
    if bench is None:
        bench = download_benchmarks(cfg["benchmarks"], start, end)
    print(f"   받은 종목 {prices['adj'].shape[1]}개, 거래일 {prices['adj'].shape[0]:,}일")

    print("2/4 초과수익 정의 맞추기...")
    m = match_definition(ev, prices, bench, h)
    m.to_csv(f"{od}/table9_baseline_match.csv", index=False, encoding="utf-8-sig")
    best = m.iloc[0]
    print(f"   선택: 가격={best['price']}, 지수={best['benchmark']}, 계산={best['formula']}, 진입 t+{best['entry_offset']} "
          f"| 상관 {best['corr']:.3f}, 0.1%p 이내 일치 {best['share_within_0.1pp']:.1%}")
    if best["corr"] < 0.9:
        print("   [주의] 일치도가 낮습니다. research_engine의 초과수익 정의를 확인해야 비교가 공정합니다.")

    print("3/4 기준선 비교 (이벤트 당일·이후 %d거래일 제외)..." % cfg["exclude_window"])
    P = prices[best["price"]]
    Bser = bench[best["price"]][best["benchmark"]] if best["benchmark"] in bench[best["price"]] else bench["close"][best["benchmark"]]
    frames = {hh: excess_frame(P, Bser, hh, best["formula"], int(best["entry_offset"])) for hh in horizons}
    mask = _event_mask(P.index, P.columns, ev, cfg["exclude_window"])
    reg = _date_regime(ev, P.index)
    t = compare(ev, frames, mask, reg, cfg)
    t.to_csv(f"{od}/table10_event_vs_baseline.csv", index=False, encoding="utf-8-sig")

    print("4/4 그림·요약...")
    fig_event_vs_baseline(t, h, f"{od}/fig4_event_vs_baseline.png", ko)
    s = summary_text(t, best, h, cfg)
    with open(f"{od}/summary_baseline.md", "w", encoding="utf-8") as f:
        f.write(s)
    print(s)
    return {"match": m, "compare": t}


def summary_text(t, best, h, cfg) -> str:
    L = ["# 기준선(이벤트 없는 날) 비교 요약\n"]
    L.append(f"- 초과수익 정의: 가격={best['price']}, 지수={best['benchmark']}, {best['formula']}, 진입 t+{int(best['entry_offset'])} "
             f"(outcome_df와 상관 {best['corr']:.3f}, 0.1%p 이내 일치 {best['share_within_0.1pp']:.1%})")
    L.append(f"- 기준선: 같은 종목에서 이벤트 당일과 이후 {cfg['exclude_window']}거래일을 뺀 모든 날(미래정보 미사용)")
    L.append("")
    for rg in ["ALL"] + sorted(r for r in t["regime"].unique() if r != "ALL"):
        d = t[(t["horizon_d"] == h) & (t["regime"] == rg)]
        if d.empty:
            continue
        b = d.iloc[0]
        L.append(f"## {rg} ({h}거래일) — 기준선 평균 {b['base_mean'] * 100:+.3f}%, 중앙값 {b['base_median'] * 100:+.3f}%, "
                 f"상승비율 {b['base_hit']:.1%}")
        for r in d.itertuples():
            sig_m = "유의" if (r.diff_mean_ci_lo > 0 or r.diff_mean_ci_hi < 0) else "유의X"
            sig_d = "유의" if (r.diff_median_ci_lo > 0 or r.diff_median_ci_hi < 0) else "유의X"
            L.append(f"- {r.group} (N={r.N_event:,}): 평균 {r.event_mean * 100:+.3f}% (차이 {r.diff_mean * 100:+.3f}%p, "
                     f"[{r.diff_mean_ci_lo * 100:+.3f}, {r.diff_mean_ci_hi * 100:+.3f}], {sig_m}) | "
                     f"중앙값 {r.event_median * 100:+.3f}% (차이 {r.diff_median * 100:+.3f}%p, "
                     f"[{r.diff_median_ci_lo * 100:+.3f}, {r.diff_median_ci_hi * 100:+.3f}], {sig_d}) | "
                     f"상승비율 {r.event_hit:.1%} vs {r.base_hit:.1%}")
        L.append("")
    L.append("## 해석 시 주의")
    L.append("- 기준선의 표본오차는 이벤트 쪽보다 훨씬 작아 신뢰구간 계산에서 고정값으로 취급했다.")
    L.append("- 기준선은 날짜가 겹치는 보유기간을 매일 새로 시작하므로 관측치끼리 독립이 아니다(기술통계로만 사용).")
    L.append("- 이벤트 쪽 값도 같은 정의로 다시 계산한 값이라 outcome_df 원래 값과 소수점 차이가 있을 수 있다.")
    return "\n".join(L) + "\n"
