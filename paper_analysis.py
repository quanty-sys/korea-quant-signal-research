"""
paper_analysis.py
=================
논문용 이벤트 분석 스크립트 (Colab 한 번 실행 → 표·그림·요약 일괄 생성)

입력: 이벤트 1건 = 1행인 outcome_df (research_engine가 만드는 이벤트 결과 테이블)
출력: paper_outputs/ 폴더
    table1_group_stats_{h}d.csv   조합 × 국면별 N, 평균, 중앙값, 신뢰구간, 검정, 4단계 판정
    table2_cost_sensitivity.csv   거래비용 c × 안전마진 m 별 통과 조합 수
    table3_horizon_summary.csv    보유기간별 요약
    table4_min_n_sensitivity.csv  최소 표본 기준별 요약
    table5_oos.csv                기간 분할 표본외 검증
    table6_walk_forward.csv       연도별 롤링(walk-forward) 검증
    table7_quality_bins.csv       품질점수 구간별 성과 (컬럼이 있을 때만)
    fig1_median_vs_cost.png       조합별 중앙값 + 신뢰구간과 비용선
    fig2_car_path.png             보유기간별 평균 누적 초과수익(국면별)
    fig3_quality_bins.png         품질점수 구간별 평균 미래수익 (컬럼이 있을 때만)
    summary.md                    본문 작성용 핵심 수치 요약

사용법 (Colab):
    from paper_analysis import run_all
    run_all("outcome_df.csv")                 # 또는 run_all(outcome_df)

컬럼 이름이 자동으로 안 잡히면 아래 CONFIG["cols"]에 직접 적는다.
먼저 describe_columns(df)를 돌려 어떤 컬럼이 어떻게 잡히는지 확인할 것.

수익률 단위: 기본은 '소수'(0.01 = 1%)로 가정. 이미 % 단위면 CONFIG["returns_in_percent"]=True.
"""

from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
CONFIG = {
    # 컬럼 이름 직접 지정 (None이면 자동 탐지)
    "cols": {
        "date": None,          # 이벤트 발생일
        "ticker": None,        # 종목코드
        "event": None,         # 이벤트 유형 (복합은 "a+b" 형식)
        "regime": None,        # 시장국면 (없으면 전부 ALL)
        "quality": None,       # 품질점수 (없으면 그림3 생략)
        # 보유기간별 초과수익 컬럼: {보유일수: 컬럼명}. None이면 자동 탐지
        "horizons": None,
    },
    "returns_in_percent": False,   # 수익률이 이미 % 단위면 True

    # 기본 분석값 (근거는 논문 4.11 참고)
    "main_horizon": 5,             # 기본 보유기간 5거래일
    "cost": 0.0030,                # 왕복 거래비용 c = 0.30%
    "margin": 0.00125,             # 운영 안전마진 m = 0.125% (운영 기준)
    "min_n": 30,                   # 최소 표본 (경험칙 n >= 30)
    "bh_q": 0.05,                  # Benjamini-Hochberg q
    "bh_q_alt": 0.10,              # 병기용 q
    "hlz_t": 3.0,                  # Harvey-Liu-Zhu 기준
    "n_boot": 1000,                # 부트스트랩 반복 (Lyon-Barber-Tsai 관행: 1,000회 이상)
    "seed": 42,

    # 관측치 중첩 처리: 같은 종목(+같은 이벤트)에서 N거래일 이내 재발생 제외
    "dedup_days": 5,
    "dedup_by": "ticker_event",    # "ticker_event" 또는 "ticker"(더 엄격)

    # 민감도 분석 격자
    "cost_grid": [0.0010, 0.0020, 0.0030, 0.0050],
    "margin_grid": [0.0, 0.00125, 0.0025],
    "min_n_grid": [20, 30, 50],

    # 표본외 검증: 분할일 (None이면 전체 기간의 70% 지점)
    "split_date": None,
    "wf_min_train_years": 3,       # 롤링 검증 최소 학습 기간(년)

    "out_dir": "paper_outputs",
}

# ---------------------------------------------------------------------------
# 컬럼 자동 탐지
# ---------------------------------------------------------------------------
_CANDIDATES = {
    "date": ["date", "event_date", "dt", "trade_date", "signal_date", "날짜"],
    "ticker": ["ticker", "code", "symbol", "stock", "종목", "종목코드"],
    "event": ["event_types", "event_type", "event", "combo", "event_combo", "이벤트"],
    "regime": ["regime", "market_regime", "regime_at_event", "entry_regime", "국면"],
    "quality": ["quality_score", "quality", "eqs", "score", "품질점수"],
}
_HORIZON_PAT = re.compile(
    r"^(?:fwd_|forward_|future_|post_)?(?:excess|ex|abn|abnormal|alpha|car|ar|ret|return)?_?"
    r"(?:ret_|return_)?(\d{1,2})\s*d?$|"
    r"^(?:excess|ex|abn|abnormal|alpha|car|fwd|forward|future)_?(?:ret|return)?_?(\d{1,2})\s*d?$|"
    r"^(?:excess|ex|abn|abnormal|alpha|car|fwd|forward|future|ret|return)_(?:ret|return|excess)?_?(\d{1,2})_?d(?:ay|ays)?$",
    re.IGNORECASE,
)


def _find_col(df: pd.DataFrame, key: str):
    lower = {c.lower(): c for c in df.columns}
    for cand in _CANDIDATES[key]:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _find_horizons(df: pd.DataFrame) -> dict:
    """'excess_5d', 'fwd_ret_5d', 'alpha_5', 'ret5d' 같은 컬럼을 {5: 컬럼명}으로 묶는다.
    초과수익(excess/abn/alpha/car) 컬럼이 있으면 그쪽을 우선한다."""
    found = {}
    priority = {}
    for c in df.columns:
        name = str(c).strip()
        m = re.search(r"(\d{1,2})\s*d(?:ay|ays)?\b|_(\d{1,2})$|(\d{1,2})$", name, re.IGNORECASE)
        if not m:
            continue
        low = name.lower()
        keywords = ["excess", "abn", "alpha", "car", "fwd", "forward", "future", "ret", "return"]
        if not any(k in low for k in keywords):
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        h = int(next(g for g in m.groups() if g))
        if h < 1 or h > 60:
            continue
        p = 2 if any(k in low for k in ["excess", "abn", "alpha", "car"]) else 1
        if h not in found or p > priority[h]:
            found[h] = c
            priority[h] = p
    return dict(sorted(found.items()))


def resolve_columns(df: pd.DataFrame, cfg: dict = CONFIG) -> dict:
    cols = dict(cfg["cols"])
    for key in ["date", "ticker", "event", "regime", "quality"]:
        if cols.get(key) is None:
            cols[key] = _find_col(df, key)
    if not cols.get("horizons"):
        cols["horizons"] = _find_horizons(df)
    return cols


def describe_columns(df: pd.DataFrame, cfg: dict = CONFIG) -> dict:
    """자동 탐지 결과를 출력. 결과가 틀리면 CONFIG['cols']에 직접 적으면 된다."""
    cols = resolve_columns(df, cfg)
    print("=== outcome_df 컬럼 탐지 결과 ===")
    print(f"행 수: {len(df):,}   컬럼 수: {df.shape[1]}")
    for k in ["date", "ticker", "event", "regime", "quality"]:
        print(f"  {k:8s} -> {cols[k]}")
    print(f"  horizons -> {cols['horizons']}")
    missing = [k for k in ["date", "ticker", "event"] if cols[k] is None]
    if missing or not cols["horizons"]:
        print("\n[주의] 필수 컬럼을 못 찾았습니다:", missing or "", "" if cols["horizons"] else "(보유기간별 수익률)")
        print("전체 컬럼 목록:", list(df.columns))
    if cols["horizons"]:
        h0 = list(cols["horizons"].values())[0]
        v = df[h0].dropna()
        print(f"\n수익률 단위 확인 ({h0}): 중앙값 {v.median():.5f}, 절대값 95% 분위 {v.abs().quantile(0.95):.5f}")
        print("  -> 절대값 95% 분위가 1보다 크면 % 단위일 가능성이 큽니다 (CONFIG['returns_in_percent']=True).")
    return cols


# ---------------------------------------------------------------------------
# 전처리
# ---------------------------------------------------------------------------
def prepare(df: pd.DataFrame, cfg: dict = CONFIG) -> tuple[pd.DataFrame, dict, dict]:
    cols = resolve_columns(df, cfg)
    for k in ["date", "ticker", "event"]:
        if cols[k] is None:
            raise ValueError(f"'{k}' 컬럼을 찾지 못했습니다. describe_columns(df)로 확인 후 CONFIG['cols']['{k}']를 지정하세요.")
    if not cols["horizons"]:
        raise ValueError("보유기간별 수익률 컬럼을 찾지 못했습니다. CONFIG['cols']['horizons'] = {5: '컬럼명', ...} 로 지정하세요.")

    out = pd.DataFrame({
        "date": pd.to_datetime(df[cols["date"]]).dt.normalize(),
        "ticker": df[cols["ticker"]].astype(str),
        "event": df[cols["event"]].astype(str).map(_normalize_event),
        "regime": df[cols["regime"]].astype(str) if cols["regime"] else "ALL",
    })
    if cols["quality"]:
        out["quality"] = pd.to_numeric(df[cols["quality"]], errors="coerce")
    scale = 0.01 if cfg["returns_in_percent"] else 1.0
    for h, c in cols["horizons"].items():
        out[f"r{h}"] = pd.to_numeric(df[c], errors="coerce") * scale
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)

    info = {"n_raw": len(out)}
    out = dedup_overlaps(out, cfg)
    info["n_dedup"] = len(out)
    info["date_min"], info["date_max"] = out["date"].min(), out["date"].max()
    info["n_tickers"] = out["ticker"].nunique()
    return out, cols, info


def _normalize_event(s: str) -> str:
    """복합 이벤트 표기를 정렬된 'a+b' 형식으로 통일 (조회키와 동일 형식)."""
    parts = [p.strip() for p in re.split(r"[+,|&/]", s) if p.strip()]
    return "+".join(sorted(parts)) if parts else s


def dedup_overlaps(df: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    """같은 종목(+같은 이벤트)에서 dedup_days 거래일 이내 재발생한 이벤트를 제외.
    거래일 간격은 영업일(주말 제외) 기준 근사치다(공휴일 미반영)."""
    gap = cfg["dedup_days"]
    if gap <= 0:
        return df
    keys = ["ticker", "event"] if cfg["dedup_by"] == "ticker_event" else ["ticker"]
    keep = np.ones(len(df), dtype=bool)
    d = df["date"].values.astype("datetime64[D]")
    for _, idx in df.groupby(keys, sort=False).indices.items():
        idx = np.sort(idx)
        idx = idx[np.argsort(d[idx], kind="stable")]
        last = None
        for i in idx:
            if last is not None and np.busday_count(last, d[i]) < gap:
                keep[i] = False
            else:
                last = d[i]
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 통계
# ---------------------------------------------------------------------------
def clustered_t(x: np.ndarray, clusters: np.ndarray) -> float:
    """평균이 0인지에 대한 t값. 날짜 군집 표준오차(Petersen, 2009)."""
    n = len(x)
    if n < 3:
        return np.nan
    mu = x.mean()
    e = x - mu
    codes, inv = np.unique(clusters, return_inverse=True)
    g = len(codes)
    if g < 2:
        return np.nan
    s = np.bincount(inv, weights=e)
    var = (g / (g - 1)) * np.sum(s ** 2) / n ** 2
    return mu / np.sqrt(var) if var > 0 else np.nan


def cluster_bootstrap_median_ci(x: np.ndarray, clusters: np.ndarray, n_boot: int, rng,
                                alpha: float = 0.05) -> tuple[float, float]:
    """날짜 단위로 재표본하는 부트스트랩(같은 날 이벤트 간 상관 반영)으로 중앙값의 95% 신뢰구간."""
    if len(x) < 5:
        return (np.nan, np.nan)
    codes, inv = np.unique(clusters, return_inverse=True)
    g = len(codes)
    order = np.argsort(inv, kind="stable")
    xs = x[order]
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=g))]
    meds = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, g, size=g)
        sample = np.concatenate([xs[bounds[k]:bounds[k + 1]] for k in pick])
        meds[b] = np.median(sample)
    return tuple(np.quantile(meds, [alpha / 2, 1 - alpha / 2]))


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg(1995) 보정 p값. NaN은 그대로 둔다."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out


def group_stats(df: pd.DataFrame, h: int, cfg: dict = CONFIG, include_overall: bool = True,
                n_boot: int | None = None) -> pd.DataFrame:
    """조합 × 국면별 통계표 (표 1)."""
    col = f"r{h}"
    rng = np.random.default_rng(cfg["seed"])
    n_boot = cfg["n_boot"] if n_boot is None else n_boot
    d = df[["date", "event", "regime", col]].dropna()
    frames = [d]
    if include_overall and d["regime"].nunique() > 1:
        frames.append(d.assign(regime="ALL"))
    d = pd.concat(frames, ignore_index=True)

    rows = []
    for (ev, rg), g in d.groupby(["event", "regime"], sort=True):
        x = g[col].values.astype(float)
        cl = g["date"].values
        n = len(x)
        row = {
            "event": ev, "regime": rg, "n_types": ev.count("+") + 1, "N": n,
            "n_dates": len(np.unique(cl)),
            "mean": x.mean(), "median": np.median(x), "std": x.std(ddof=1) if n > 1 else np.nan,
            "pct_positive": (x > 0).mean(),
        }
        if n >= 5:
            row["t_clustered"] = clustered_t(x, cl)
            try:
                row["p_wilcoxon"] = stats.wilcoxon(x, alternative="two-sided").pvalue
            except ValueError:
                row["p_wilcoxon"] = np.nan
            k = int((x > 0).sum())
            row["p_sign"] = stats.binomtest(k, n, 0.5).pvalue
            lo, hi = cluster_bootstrap_median_ci(x, cl, n_boot, rng)
        else:
            row.update({"t_clustered": np.nan, "p_wilcoxon": np.nan, "p_sign": np.nan})
            lo, hi = np.nan, np.nan
        row["median_ci_lo"], row["median_ci_hi"] = lo, hi
        rows.append(row)
    t = pd.DataFrame(rows)
    return classify(t, cfg)


def classify(t: pd.DataFrame, cfg: dict = CONFIG, cost: float | None = None,
             margin: float | None = None, min_n: int | None = None) -> pd.DataFrame:
    """실효성 4단계 중 1~3단계 판정. 4단계(표본외)는 oos_test에서 다룬다.
    BH 보정의 검정군(family)은 국면별로 나눈다(ALL과 개별 국면은 같은 관측치를 공유하므로)."""
    c = cfg["cost"] if cost is None else cost
    m = cfg["margin"] if margin is None else margin
    mn = cfg["min_n"] if min_n is None else min_n
    t = t.copy()
    t["eligible"] = t["N"] >= mn
    t["p_bh"] = np.nan
    for rg, idx in t.groupby("regime").groups.items():
        sub = t.loc[idx]
        p = np.where(sub["eligible"], sub["p_wilcoxon"], np.nan)
        t.loc[idx, "p_bh"] = bh_adjust(p)
    t["stage1_sig"] = t["eligible"] & (t["p_bh"] < cfg["bh_q"]) & (t["median"] > 0)
    t["stage1_sig_q10"] = t["eligible"] & (t["p_bh"] < cfg["bh_q_alt"]) & (t["median"] > 0)
    t["stage1_ci"] = t["eligible"] & (t["median_ci_lo"] > 0)
    t["hlz_t3"] = t["eligible"] & (t["t_clustered"] >= cfg["hlz_t"])
    t["net_after_cost"] = t["median"] - c
    t["stage2_point"] = t["eligible"] & (t["net_after_cost"] > 0)
    t["stage2_ci"] = t["eligible"] & (t["median_ci_lo"] - c > 0)
    t["net_after_margin"] = t["median"] - c - m
    t["stage3_point"] = t["eligible"] & (t["net_after_margin"] > 0)
    t["stage3_ci"] = t["eligible"] & (t["median_ci_lo"] - c - m > 0)
    t["verdict"] = np.select(
        [~t["eligible"], t["stage3_ci"], t["stage2_ci"], t["stage1_sig"]],
        ["판단보류(표본부족)", "3단계 통과", "2단계 통과", "1단계만 통과"],
        default="유의하지 않음",
    )
    return t


# ---------------------------------------------------------------------------
# 민감도·표본외
# ---------------------------------------------------------------------------
def cost_sensitivity(t: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    rows = []
    for c in cfg["cost_grid"]:
        for m in cfg["margin_grid"]:
            k = classify(t, cfg, cost=c, margin=m)
            for rg, g in k.groupby("regime"):
                rows.append({
                    "cost_pct": c * 100, "margin_pct": m * 100, "regime": rg,
                    "n_eligible": int(g["eligible"].sum()),
                    "stage2_point": int(g["stage2_point"].sum()), "stage2_ci": int(g["stage2_ci"].sum()),
                    "stage3_point": int(g["stage3_point"].sum()), "stage3_ci": int(g["stage3_ci"].sum()),
                })
    return pd.DataFrame(rows)


def min_n_sensitivity(t: pd.DataFrame, cfg: dict = CONFIG) -> pd.DataFrame:
    rows = []
    for mn in cfg["min_n_grid"]:
        k = classify(t, cfg, min_n=mn)
        for rg, g in k.groupby("regime"):
            rows.append({"min_n": mn, "regime": rg, "n_eligible": int(g["eligible"].sum()),
                         "stage1_sig": int(g["stage1_sig"].sum()), "stage2_ci": int(g["stage2_ci"].sum()),
                         "stage3_point": int(g["stage3_point"].sum()), "stage3_ci": int(g["stage3_ci"].sum())})
    return pd.DataFrame(rows)


def horizon_summary(df: pd.DataFrame, horizons: list[int], cfg: dict = CONFIG) -> tuple[pd.DataFrame, dict]:
    rows, tables = [], {}
    for h in horizons:
        t = group_stats(df, h, cfg, n_boot=max(200, cfg["n_boot"] // 5))
        tables[h] = t
        for rg, g in t.groupby("regime"):
            e = g[g["eligible"]]
            rows.append({"horizon_d": h, "regime": rg, "n_eligible": len(e),
                         "median_of_medians_pct": e["median"].median() * 100 if len(e) else np.nan,
                         "stage1_sig": int(e["stage1_sig"].sum()), "stage2_ci": int(e["stage2_ci"].sum()),
                         "stage3_point": int(e["stage3_point"].sum())})
    return pd.DataFrame(rows), tables


def oos_test(df: pd.DataFrame, h: int, cfg: dict = CONFIG) -> tuple[pd.DataFrame, dict]:
    """기간 분할: 앞 구간에서 조합별 중앙값을 추정하고, 같은 조합이 뒤 구간에서도 유지되는지 확인."""
    split = pd.Timestamp(cfg["split_date"]) if cfg["split_date"] else df["date"].quantile(0.7)
    ins, oos = df[df["date"] < split], df[df["date"] >= split]
    ti = group_stats(ins, h, cfg, n_boot=max(200, cfg["n_boot"] // 5))
    to = group_stats(oos, h, cfg, n_boot=max(200, cfg["n_boot"] // 5))
    keep = ["event", "regime", "N", "median", "median_ci_lo", "median_ci_hi", "stage3_point"]
    mg = ti[keep].merge(to[keep], on=["event", "regime"], suffixes=("_is", "_oos"))
    mg = mg[(mg["N_is"] >= cfg["min_n"]) & (mg["N_oos"] >= max(10, cfg["min_n"] // 3))]
    info = {"split_date": split.date(), "n_pairs": len(mg)}
    if len(mg) >= 5:
        rho, p = stats.spearmanr(mg["median_is"], mg["median_oos"])
        info.update({"spearman_rho": rho, "spearman_p": p})
        top = mg.sort_values("median_is", ascending=False).head(max(1, len(mg) // 5))
        info["top20pct_is_median_pct"] = top["median_is"].median() * 100
        info["top20pct_oos_median_pct"] = top["median_oos"].median() * 100
    sel = mg[mg["stage3_point_is"]]
    info["n_selected_is"] = len(sel)
    info["n_selected_still_pass_oos"] = int((sel["median_oos"] - cfg["cost"] - cfg["margin"] > 0).sum())
    return mg.sort_values("median_is", ascending=False), info


def walk_forward(df: pd.DataFrame, h: int, cfg: dict = CONFIG) -> pd.DataFrame:
    """연도별 롤링: 해당 연도 이전 전체로 추정 → 그 연도에서 검증. 조합 순위가 유지되는지 본다."""
    years = sorted(df["date"].dt.year.unique())
    start = years[0] + cfg["wf_min_train_years"]
    col = f"r{h}"
    rows = []
    for y in [y for y in years if y >= start]:
        tr = df[df["date"].dt.year < y].groupby(["event", "regime"])[col].agg(["median", "count"])
        te = df[df["date"].dt.year == y].groupby(["event", "regime"])[col].agg(["median", "count"])
        mg = tr.join(te, lsuffix="_tr", rsuffix="_te", how="inner")
        mg = mg[(mg["count_tr"] >= cfg["min_n"]) & (mg["count_te"] >= 10)]
        if len(mg) < 5:
            continue
        rho, p = stats.spearmanr(mg["median_tr"], mg["median_te"])
        sel = mg[mg["median_tr"] - cfg["cost"] - cfg["margin"] > 0]
        rows.append({"test_year": y, "n_groups": len(mg), "spearman_rho": rho, "p": p,
                     "n_selected": len(sel),
                     "selected_test_median_pct": sel["median_te"].median() * 100 if len(sel) else np.nan})
    return pd.DataFrame(rows)


def quality_bins(df: pd.DataFrame, h: int, cfg: dict = CONFIG, n_bins: int = 5) -> tuple[pd.DataFrame, dict]:
    col = f"r{h}"
    d = df[["quality", col]].dropna()
    if d["quality"].nunique() < n_bins:
        n_bins = max(2, d["quality"].nunique())
    d["bin"] = pd.qcut(d["quality"].rank(method="first"), n_bins, labels=False) + 1
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for b, g in d.groupby("bin"):
        x = g[col].values
        boots = [rng.choice(x, len(x)).mean() for _ in range(500)]
        rows.append({"bin": int(b), "q_min": g["quality"].min(), "q_max": g["quality"].max(), "N": len(x),
                     "mean": x.mean(), "median": np.median(x),
                     "mean_ci_lo": np.quantile(boots, 0.025), "mean_ci_hi": np.quantile(boots, 0.975)})
    t = pd.DataFrame(rows)
    rho_obs, p_obs = stats.spearmanr(d["quality"], d[col])
    rho_bin, _ = stats.spearmanr(t["bin"], t["mean"])
    diffs = np.diff(t["mean"].values)
    info = {"spearman_obs": rho_obs, "spearman_obs_p": p_obs, "spearman_bins": rho_bin,
            "monotone_increasing": bool(np.all(diffs > 0)), "top_minus_bottom_pct": (t["mean"].iloc[-1] - t["mean"].iloc[0]) * 100}
    return t, info


# ---------------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------------
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # 범주 1~4번 (선 그래프 인접색 색각이상 검증된 순서)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _setup_font():
    import matplotlib
    from matplotlib import font_manager
    for name in ["NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK SC", "Malgun Gothic", "AppleGothic"]:
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = name
            matplotlib.rcParams["axes.unicode_minus"] = False
            return True
    return False


def _style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _regime_colors(regimes):
    rs = [r for r in regimes if r != "ALL"]
    colors = {r: PALETTE[i] if i < len(PALETTE) else "#9a9893" for i, r in enumerate(sorted(rs))}
    colors["ALL"] = INK2
    return colors


def fig_median_vs_cost(t: pd.DataFrame, cfg: dict, path: str, ko: bool):
    import matplotlib.pyplot as plt
    regime_view = "ALL" if (t["regime"] == "ALL").any() else t["regime"].iloc[0]
    e = t[(t["eligible"]) & (t["regime"] == regime_view)].sort_values("median")
    if e.empty:
        return
    n = len(e)
    fig, ax = plt.subplots(figsize=(7.0, max(3.0, 0.22 * n + 1.2)), dpi=200)
    y = np.arange(n)
    x = e["median"].values * 100
    lo, hi = e["median_ci_lo"].values * 100, e["median_ci_hi"].values * 100
    ax.hlines(y, lo, hi, color="#86b6ef", linewidth=2)
    ax.scatter(x, y, s=22, color=PALETTE[0], zorder=3, edgecolor="white", linewidth=0.8)
    c, m = cfg["cost"] * 100, cfg["margin"] * 100
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.axvline(c, color=PALETTE[1], linewidth=1.2, linestyle="--",
               label=("거래비용 c" if ko else "cost c") + f" = {c:.2f}%")
    ax.axvline(c + m, color=PALETTE[1], linewidth=1.2, linestyle=":",
               label=("c + 안전마진 m" if ko else "c + margin m") + f" = {c + m:.3f}%")
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              borderaxespad=0.2, handlelength=2.2)
    ax.set_yticks(y)
    labels = [f"{ev} (N={nn})" for ev, nn in zip(e["event"], e["N"])]
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlabel(f"{cfg['main_horizon']}거래일 초과수익 중앙값 (%), 95% 신뢰구간" if ko
                  else f"Median {cfg['main_horizon']}-day excess return (%), 95% CI", fontsize=9, color=INK)
    title = (f"그림 1. 이벤트 조합별 중앙값과 거래비용 기준 ({regime_view}, N ≥ {cfg['min_n']})" if ko
             else f"Fig. 1 Median by event combination vs. cost ({regime_view}, N ≥ {cfg['min_n']})")
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=24)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.8, n + 0.8)
    # 표본이 아주 작은 조합의 넓은 신뢰구간이 축을 늘려 나머지를 뭉개지 않도록, 표본 100건 이상 조합 기준으로 축을 잡고
    # 그 밖으로 나가는 구간은 잘라서 화살표로 표시한다.
    big = e["N"] >= 100
    ref_lo = np.nanmin(lo[big.values]) if big.any() else np.nanmin(lo)
    ref_hi = np.nanmax(hi[big.values]) if big.any() else np.nanmax(hi)
    pad = 0.15 * (max(ref_hi, c + m) - min(ref_lo, 0))
    xmin, xmax = min(ref_lo, 0) - pad, max(ref_hi, c + m) + pad
    ax.set_xlim(xmin, xmax)
    for yi, l, hh in zip(y, lo, hi):
        if l < xmin:
            ax.annotate("", xy=(xmin, yi), xytext=(xmin + 0.06 * (xmax - xmin), yi),
                        arrowprops=dict(arrowstyle="->", color="#86b6ef", lw=1.5))
        if hh > xmax:
            ax.annotate("", xy=(xmax, yi), xytext=(xmax - 0.06 * (xmax - xmin), yi),
                        arrowprops=dict(arrowstyle="->", color="#86b6ef", lw=1.5))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def car_path_table(df: pd.DataFrame, horizons: list[int], cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    groups = [("ALL", df)] + [(r, g) for r, g in df.groupby("regime")] if df["regime"].nunique() > 1 else [("ALL", df)]
    for rg, g in groups:
        for h in horizons:
            x = g[f"r{h}"].dropna().values
            if len(x) < 5:
                continue
            boots = [rng.choice(x, len(x)).mean() for _ in range(300)]
            rows.append({"regime": rg, "horizon_d": h, "N": len(x), "mean_pct": x.mean() * 100,
                         "median_pct": np.median(x) * 100,
                         "ci_lo_pct": np.quantile(boots, 0.025) * 100, "ci_hi_pct": np.quantile(boots, 0.975) * 100})
    return pd.DataFrame(rows)


def fig_car_path(path_t: pd.DataFrame, path: str, ko: bool):
    """왼쪽: 평균, 오른쪽: 중앙값. 평균과 중앙값이 반대로 움직이면 소수 대박 종목이 평균을 끌어올리는 구조(양의 왜도)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), dpi=200)
    colors = _regime_colors(path_t["regime"].unique())
    order = [r for r in sorted(path_t["regime"].unique()) if r != "ALL"] + ["ALL"]
    for ax, col, ylab in [(axes[0], "mean_pct", "평균" if ko else "Mean"),
                          (axes[1], "median_pct", "중앙값" if ko else "Median")]:
        for rg in order:
            g = path_t[path_t["regime"] == rg].sort_values("horizon_d")
            if g.empty:
                continue
            lw = 2.4 if rg == "ALL" else 1.8
            ls = (0, (4, 2)) if rg == "ALL" else "-"
            if col == "mean_pct" and rg == "ALL":
                ax.fill_between(g["horizon_d"], g["ci_lo_pct"], g["ci_hi_pct"], color=colors[rg], alpha=0.12, linewidth=0)
            ax.plot(g["horizon_d"], g[col], color=colors[rg], linewidth=lw, linestyle=ls, marker="o", markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.8, label=("전체" if ko else "All") if rg == "ALL" else rg)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_xticks(sorted(path_t["horizon_d"].unique()))
        ax.set_xlabel("이벤트 후 경과 거래일" if ko else "Trading days after event", fontsize=9, color=INK)
        ax.set_title(f"{ylab} 누적 초과수익 (%)" if ko else f"{ylab} cumulative excess return (%)",
                     fontsize=9.5, color=INK, loc="left")
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.01, 0.86),
               ncol=len(labels))
    fig.suptitle("그림 2. 이벤트 이후 누적 초과수익 경로: 평균 vs 중앙값 (국면별, 음영은 전체 평균의 95% 신뢰구간)" if ko
                 else "Fig. 2 Cumulative excess return after events: mean vs. median", fontsize=10.5, color=INK,
                 x=0.01, ha="left", y=0.99)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def mean_based_table(df: pd.DataFrame, horizons: list[int], cfg: dict = CONFIG) -> pd.DataFrame:
    """평균 기준 실효성 판정. 모든 이벤트를 분산 매수하는 전략의 기대수익은 평균을 따른다.
    보유기간이 겹치는 문제를 줄이려고 군집을 날짜가 아닌 달(40일은 분기) 단위로 잡는다."""
    rows = []
    frames = [df] + ([df.assign(regime="ALL")] if df["regime"].nunique() > 1 else [])
    d0 = pd.concat(frames, ignore_index=True)
    for h in horizons:
        col = f"r{h}"
        d = d0[["date", "event", "regime", col]].dropna()
        cl_all = d["date"].dt.to_period("Q" if h > 20 else "M").astype(str).values
        for (ev, rg), idx in d.groupby(["event", "regime"]).indices.items():
            x, cl = d[col].values[idx], cl_all[idx]
            n = len(x)
            t = clustered_t(x, cl) if n >= 5 else np.nan
            se = abs(x.mean() / t) if (not np.isnan(t) and t != 0) else np.nan
            rows.append({"horizon_d": h, "event": ev, "regime": rg, "N": n, "mean": x.mean(),
                         "t_clustered": t, "mean_ci_lo": x.mean() - 1.96 * se, "mean_ci_hi": x.mean() + 1.96 * se,
                         "p": 2 * stats.norm.sf(abs(t)) if not np.isnan(t) else np.nan,
                         "median": np.median(x), "skew": stats.skew(x) if n > 2 else np.nan})
    t = pd.DataFrame(rows)
    t["eligible"] = t["N"] >= cfg["min_n"]
    t["p_bh"] = np.nan
    for _, idx in t.groupby(["horizon_d", "regime"]).groups.items():
        sub = t.loc[idx]
        t.loc[idx, "p_bh"] = bh_adjust(np.where(sub["eligible"], sub["p"], np.nan))
    c, m = cfg["cost"], cfg["margin"]
    t["stage1"] = t["eligible"] & (t["p_bh"] < cfg["bh_q"]) & (t["mean"] > 0)
    t["stage2_point"] = t["eligible"] & (t["mean"] - c > 0)
    t["stage2_ci"] = t["eligible"] & (t["mean_ci_lo"] - c > 0)
    t["stage3_ci"] = t["eligible"] & (t["mean_ci_lo"] - c - m > 0)
    return t


def fig_quality(qt: pd.DataFrame, h: int, path: str, ko: bool):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=200)
    x = qt["bin"].values
    ax.bar(x, qt["mean"] * 100, width=0.55, color=PALETTE[0], edgecolor="white", linewidth=2)
    ax.errorbar(x, qt["mean"] * 100, yerr=[(qt["mean"] - qt["mean_ci_lo"]) * 100, (qt["mean_ci_hi"] - qt["mean"]) * 100],
                fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    ax.axhline(0, color=INK2, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Q{b}" for b in x])
    ax.set_xlabel("품질점수 5분위 (Q1 낮음 → Q5 높음)" if ko else "Quality score quintile (low → high)", fontsize=9, color=INK)
    ax.set_ylabel(f"{h}거래일 평균 초과수익 (%)" if ko else f"Mean {h}-day excess return (%)", fontsize=9, color=INK)
    ax.set_title("그림 3. 품질점수 구간별 미래 초과수익" if ko else "Fig. 3 Future excess return by quality score",
                 fontsize=10, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def _load(src) -> pd.DataFrame:
    if isinstance(src, pd.DataFrame):
        return src
    s = str(src)
    if s.endswith(".parquet"):
        return pd.read_parquet(s)
    if s.endswith((".pkl", ".pickle")):
        return pd.read_pickle(s)
    if s.endswith(".xlsx"):
        return pd.read_excel(s)
    return pd.read_csv(s)


def _pct(x):
    return "—" if pd.isna(x) else f"{x * 100:.3f}%"


def run_all(src, cfg: dict = CONFIG) -> dict:
    os.makedirs(cfg["out_dir"], exist_ok=True)
    od = cfg["out_dir"]
    raw = _load(src)
    df, cols, info = prepare(raw, cfg)
    horizons = sorted(cols["horizons"].keys())
    h = cfg["main_horizon"] if cfg["main_horizon"] in horizons else horizons[0]
    if h != cfg["main_horizon"]:
        print(f"[주의] {cfg['main_horizon']}일 컬럼이 없어 {h}일을 기본 보유기간으로 씁니다.")
        cfg = {**cfg, "main_horizon": h}
    ko = _setup_font()
    if not ko:
        print("[안내] 한글 폰트가 없어 그림 라벨을 영어로 씁니다. Colab: !apt-get -qq install fonts-nanum 후 런타임 재시작.")

    print(f"이벤트 {info['n_raw']:,}건 → 중첩 제거 후 {info['n_dedup']:,}건, 종목 {info['n_tickers']}개, "
          f"{info['date_min'].date()} ~ {info['date_max'].date()}")
    print("1/6 조합별 통계(표 1) 계산 중...")
    t1 = group_stats(df, h, cfg)
    t1.to_csv(f"{od}/table1_group_stats_{h}d.csv", index=False, encoding="utf-8-sig")

    print("2/6 거래비용·최소표본 민감도...")
    t2 = cost_sensitivity(t1, cfg)
    t2.to_csv(f"{od}/table2_cost_sensitivity.csv", index=False, encoding="utf-8-sig")
    t4 = min_n_sensitivity(t1, cfg)
    t4.to_csv(f"{od}/table4_min_n_sensitivity.csv", index=False, encoding="utf-8-sig")

    print("3/6 보유기간별 요약...")
    t3, _ = horizon_summary(df, horizons, cfg)
    t3.to_csv(f"{od}/table3_horizon_summary.csv", index=False, encoding="utf-8-sig")

    print("4/6 표본외 검증(기간 분할 + 연도별 롤링)...")
    t5, oos_info = oos_test(df, h, cfg)
    t5.to_csv(f"{od}/table5_oos.csv", index=False, encoding="utf-8-sig")
    t6 = walk_forward(df, h, cfg)
    t6.to_csv(f"{od}/table6_walk_forward.csv", index=False, encoding="utf-8-sig")

    print("5/6 품질점수 검증...")
    q_info = None
    if "quality" in df.columns and df["quality"].notna().sum() > 50:
        t7, q_info = quality_bins(df, h, cfg)
        t7.to_csv(f"{od}/table7_quality_bins.csv", index=False, encoding="utf-8-sig")
        fig_quality(t7, h, f"{od}/fig3_quality_bins.png", ko)

    print("6/6 그림 생성...")
    fig_median_vs_cost(t1, cfg, f"{od}/fig1_median_vs_cost.png", ko)
    path_t = car_path_table(df, horizons, cfg)
    path_t.to_csv(f"{od}/fig2_car_path_data.csv", index=False, encoding="utf-8-sig")
    fig_car_path(path_t, f"{od}/fig2_car_path.png", ko)

    t8 = mean_based_table(df, horizons, cfg)
    t8.to_csv(f"{od}/table8_mean_based.csv", index=False, encoding="utf-8-sig")

    summary = write_summary(df, info, cols, cfg, t1, t2, t3, t5, oos_info, t6, q_info, path_t)
    summary += mean_summary(t8, cfg)
    with open(f"{od}/summary.md", "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"\n완료. 결과 폴더: {os.path.abspath(od)}")
    print(summary)
    return {"df": df, "table1": t1, "table2": t2, "table3": t3, "table5": t5, "table6": t6,
            "oos_info": oos_info, "quality_info": q_info, "path": path_t}


def mean_summary(t8: pd.DataFrame, cfg: dict) -> str:
    L = ["\n## 평균 기준 판정 (모든 이벤트를 분산 매수하는 전략 관점, 월 단위 군집 표준오차)"]
    for rg in ["ALL"] + sorted(r for r in t8["regime"].unique() if r != "ALL"):
        d = t8[(t8["regime"] == rg) & t8["eligible"]]
        if d.empty:
            continue
        parts = []
        for h, g in d.groupby("horizon_d"):
            parts.append(f"{h}일: 1단계 {int(g['stage1'].sum())}/{len(g)}, 비용차감 점추정>0 {int(g['stage2_point'].sum())}, "
                         f"CI하한−c>0 {int(g['stage2_ci'].sum())}, CI하한−c−m>0 {int(g['stage3_ci'].sum())}")
        L.append(f"- **{rg}**: " + " / ".join(parts))
    d = t8[(t8["regime"] == "ALL") & t8["eligible"] & t8["stage2_ci"]]
    if len(d):
        L.append("\n비용 차감 후에도 평균 신뢰구간 하한이 0보다 큰 조합(ALL):")
        for r in d.sort_values(["horizon_d", "mean"], ascending=[True, False]).itertuples():
            L.append(f"- {r.horizon_d}일 {r.event} N={r.N} 평균 {r.mean * 100:.3f}% [{r.mean_ci_lo * 100:.3f}, "
                     f"{r.mean_ci_hi * 100:.3f}] t={r.t_clustered:.2f} 중앙값 {r.median * 100:.3f}% 왜도 {r.skew:.2f}")
    a = t8[(t8["regime"] == "ALL") & t8["eligible"]]
    L.append(f"\n- 평균 > 0 이면서 중앙값 < 0 인 (조합×보유기간) 비율: "
             f"{((a['mean'] > 0) & (a['median'] < 0)).mean():.1%} (양의 왜도: 소수 대박이 평균을 끌어올림)")
    return "\n".join(L) + "\n"


def write_summary(df, info, cols, cfg, t1, t2, t3, t5, oos_info, t6, q_info, path_t) -> str:
    h = cfg["main_horizon"]
    L = []
    L.append("# 분석 결과 요약 (논문 작성용)\n")
    L.append("## 데이터")
    L.append(f"- 기간: {info['date_min'].date()} ~ {info['date_max'].date()}, 종목 {info['n_tickers']}개")
    L.append(f"- 이벤트: 원자료 {info['n_raw']:,}건 → 같은 {'종목·이벤트' if cfg['dedup_by'] == 'ticker_event' else '종목'}에서 "
             f"{cfg['dedup_days']}거래일 이내 재발생 제외 후 {info['n_dedup']:,}건")
    reg = df["regime"].value_counts()
    L.append("- 국면별 이벤트 수: " + ", ".join(f"{k} {v:,}건" for k, v in reg.items()))
    L.append(f"- 사용한 보유기간 컬럼: {cols['horizons']}")
    L.append("")
    L.append(f"## 실효성 판정 ({h}거래일, c = {cfg['cost'] * 100:.2f}%, m = {cfg['margin'] * 100:.3f}%, 최소 표본 {cfg['min_n']})")
    for rg, g in t1.groupby("regime"):
        e = g[g["eligible"]]
        L.append(f"- **{rg}**: 조합 {len(g)}개 중 표본 기준 충족 {len(e)}개 / "
                 f"1단계(BH q={cfg['bh_q']}, 양의 중앙값) {int(e['stage1_sig'].sum())}개 / "
                 f"1단계(부트스트랩 CI>0) {int(e['stage1_ci'].sum())}개 / "
                 f"2단계(CI 하한−c>0) {int(e['stage2_ci'].sum())}개 / "
                 f"3단계 점추정 {int(e['stage3_point'].sum())}개, CI 기준 {int(e['stage3_ci'].sum())}개 / "
                 f"t ≥ {cfg['hlz_t']} {int(e['hlz_t3'].sum())}개")
    e = t1[t1["eligible"]].sort_values("median", ascending=False).head(5)
    L.append("\n상위 5개 조합(중앙값 기준):")
    for _, r in e.iterrows():
        L.append(f"- {r['event']} | {r['regime']} | N={r['N']} | 중앙값 {_pct(r['median'])} "
                 f"[{_pct(r['median_ci_lo'])}, {_pct(r['median_ci_hi'])}] | BH p={r['p_bh']:.3f} | {r['verdict']}")
    L.append("")
    L.append("## 거래비용 민감도 (3단계 점추정 통과 조합 수, 전체 국면 합산 아님: ALL 기준)")
    sub = t2[t2["regime"] == ("ALL" if (t2["regime"] == "ALL").any() else t2["regime"].iloc[0])]
    piv = sub.pivot_table(index="cost_pct", columns="margin_pct", values="stage3_point")
    L.append(piv.to_string())
    L.append("")
    L.append("## 보유기간별 (ALL)")
    s3 = t3[t3["regime"] == ("ALL" if (t3["regime"] == "ALL").any() else t3["regime"].iloc[0])]
    L.append(s3.to_string(index=False))
    L.append("")
    L.append("## 표본외 검증")
    L.append(f"- 분할일 {oos_info['split_date']}, 비교 가능 조합 {oos_info['n_pairs']}개")
    if "spearman_rho" in oos_info:
        L.append(f"- 앞·뒤 구간 조합별 중앙값의 순위상관 ρ = {oos_info['spearman_rho']:.3f} (p = {oos_info['spearman_p']:.3f})")
        L.append(f"- 앞 구간 상위 20% 조합: 앞 구간 중앙값 {oos_info['top20pct_is_median_pct']:.3f}% → "
                 f"뒤 구간 {oos_info['top20pct_oos_median_pct']:.3f}%")
    L.append(f"- 앞 구간 3단계 통과 {oos_info['n_selected_is']}개 중 뒤 구간에서도 통과 {oos_info['n_selected_still_pass_oos']}개")
    if len(t6):
        L.append(f"- 연도별 롤링 검증 {len(t6)}개 연도, 순위상관 평균 {t6['spearman_rho'].mean():.3f}, "
                 f"양(+)인 연도 {int((t6['spearman_rho'] > 0).sum())}개")
    L.append("")
    L.append("## 가격 경로 (정보 유입 vs 가격 압력 판단 근거)")
    for rg, g in path_t.groupby("regime"):
        g = g.sort_values("horizon_d")
        L.append(f"- {rg}: " + ", ".join(f"{int(r.horizon_d)}일 {r.mean_pct:+.3f}%" for r in g.itertuples()))
    L.append("  (초과수익이 길어질수록 유지·확대되면 정보 유입, 줄거나 부호가 바뀌면 일시적 가격 압력으로 해석)")
    if q_info:
        L.append("")
        L.append("## 품질점수")
        L.append(f"- 관측치 단위 순위상관 ρ = {q_info['spearman_obs']:.3f} (p = {q_info['spearman_obs_p']:.3f}), "
                 f"5분위 단조 증가 여부: {'예' if q_info['monotone_increasing'] else '아니오'}, "
                 f"Q5−Q1 평균 차이 {q_info['top_minus_bottom_pct']:.3f}%p")
    L.append("")
    L.append("## 해석 시 주의")
    L.append("- 거래일 간격은 영업일(주말 제외) 근사치이며 공휴일은 반영하지 않았다.")
    L.append("- 부트스트랩은 날짜 단위 재표본(같은 날 이벤트 간 상관 반영)이다.")
    L.append("- BH 보정의 검정군은 국면별로 나눴다. 'ALL'은 개별 국면과 관측치를 공유한다.")
    L.append("- 비모수 검정은 Wilcoxon 부호순위·부호검정이다. Corrado(1989) 순위검정은 종목별 일별 초과수익 시계열이 있어야 하므로 이 스크립트에는 없다.")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# 검증용 가짜 데이터 (실제 분석에는 쓰지 않음)
# ---------------------------------------------------------------------------
def make_synthetic(n_tickers: int = 200, years: int = 10, seed: int = 0) -> pd.DataFrame:
    """스크립트가 끝까지 도는지 확인하는 용도. 알려진 효과를 심어 두고 결과가 그 방향인지 본다."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=250 * years)
    regime_by_date = np.where(np.sin(np.arange(len(dates)) / 180) > -0.2, "bull", "bear")
    types = ["volume_spike", "price_shock", "breakout", "sharp_drop_rebound"]
    effect = {"volume_spike": 0.0015, "price_shock": -0.0010, "breakout": 0.0005, "sharp_drop_rebound": 0.0035}
    rows = []
    for _ in range(int(n_tickers * years * 12)):
        i = rng.integers(0, len(dates))
        k = rng.choice([1, 1, 1, 2, 2, 3])
        ev = sorted(rng.choice(types, size=k, replace=False))
        mu5 = sum(effect[e] for e in ev) + (0.001 if regime_by_date[i] == "bull" else -0.001)
        daily = rng.normal(0, 0.02, size=20) + mu5 / 5
        # 가격압력형(급락 후 반등)은 5일 이후 일부 되돌림
        if "sharp_drop_rebound" in ev:
            daily[5:] -= 0.0004
        cum = np.cumsum(daily)
        q = 40 + rng.normal(0, 15)
        rows.append({
            "date": dates[i], "ticker": f"{rng.integers(0, n_tickers):06d}", "event_types": "+".join(ev),
            "regime": regime_by_date[i], "quality_score": q,
            "excess_1d": cum[0], "excess_3d": cum[2], "excess_5d": cum[4], "excess_10d": cum[9], "excess_20d": cum[19],
        })
    return pd.DataFrame(rows)


def _in_notebook() -> bool:
    import sys
    return "ipykernel" in sys.modules or "google.colab" in sys.modules


if __name__ == "__main__" and not _in_notebook():
    # 터미널에서 실행할 때만 동작: python paper_analysis.py outcome_df.csv
    # Colab/Jupyter에서는 아래처럼 직접 호출한다:
    #   df = pd.read_csv("outcome_df.csv"); describe_columns(df); res = run_all(df)
    import sys
    if len(sys.argv) > 1 and sys.argv[1] != "--synthetic":
        run_all(sys.argv[1])
    else:
        print("[테스트] 가짜 데이터로 실행합니다.")
        run_all(make_synthetic())
