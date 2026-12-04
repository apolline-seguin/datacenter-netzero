"""Modelling: decomposition, scenario projections, levers and sensitivity analysis.

Core identity (per company, per year)
-------------------------------------
    Scope 2 (market-based) = E  x  I_eff  x  k

    E      electricity consumed (MWh)                      -> demand / AI growth
    I_eff  = sum_r s_r * I_r  electricity-weighted grid     -> LOCATION (s_r) and
           carbon intensity of the grids it runs on            GRID MIX (I_r)
    k      = MB / LB, share of grid emissions not cancelled -> CLEAN POWER CONTRACTS
           by clean-power contracts and certificates

The research question "location, grid mix or contracts?" is answered three ways:
1. Historical LMDI decomposition of the change in Scope 2 (what drove the past).
2. Scenario projections to 2040 compared with each company's target (the gap).
3. Lever analysis + Monte Carlo variance decomposition (what drives the future).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config as C
import data_processing as dp

log = logging.getLogger(__name__)
EPS = 1e-12


# ---------------------------------------------------------------------------
# 1. Historical decomposition (LMDI-I, additive, chain-linked year by year)
# ---------------------------------------------------------------------------
def _logmean(a, b):
    a, b = np.maximum(a, EPS), np.maximum(b, EPS)
    return np.where(np.isclose(a, b), a, (a - b) / (np.log(a) - np.log(b)))


def _lmdi_lb(E0, E1, s0, s1, I0, I1):
    """Decompose LB = E * sum(s_r * I_r) into activity, location-mix and grid effects."""
    v0, v1 = E0 * s0 * I0, E1 * s1 * I1
    both = (s0 > 0) & (s1 > 0)
    L = _logmean(v1[both], v0[both])
    act = np.sum(L * np.log(E1 / E0))
    loc = np.sum(L * np.log(s1[both] / s0[both]))
    grid = np.sum(L * np.log(I1[both] / I0[both]))
    # Ang & Liu (2007) zero-value rule: a site that opens (or closes) is a pure
    # location-mix effect equal to its full emissions (or minus them).
    loc += v1[(s0 == 0) & (s1 > 0)].sum() - v0[(s0 > 0) & (s1 == 0)].sum()
    return act, loc, grid


def decompose_company(ctx: dict, company: str) -> pd.DataFrame:
    """Year-on-year LMDI of market-based Scope 2 for one company.

    Step A: modelled LB change split into activity / location-mix / grid effects
            (regional weights x regional grid intensity).
    Step B: reported change split into an LB-driven part and a contract part
            (MB = LB * k).  The LB-driven part is allocated across step-A effects
            in proportion; any difference between reported and modelled LB
            change is kept as an explicit 'model residual'.
    """
    raw, ci_wide, panel = ctx["raw"], ctx["ci_wide"], ctx["panel"]
    p = panel[(panel.company == company) & panel.electricity_mwh.notna()].set_index("year")
    years = sorted(p.index)
    rows = []
    for y0, y1 in zip(years[:-1], years[1:]):
        w0 = dp.location_weights(raw, company, y0).set_index("grid_region")["weight"]
        w1 = dp.location_weights(raw, company, y1).set_index("grid_region")["weight"]
        regions = w0.index.union(w1.index)
        s0, s1 = w0.reindex(regions, fill_value=0).values, w1.reindex(regions, fill_value=0).values
        row0, row1 = ci_wide.loc[min(y0, ci_wide.index.max())], ci_wide.loc[min(y1, ci_wide.index.max())]
        I0 = np.array([row0.get(r, row0["WORLD"]) for r in regions])
        I1 = np.array([row1.get(r, row1["WORLD"]) for r in regions])
        E0, E1 = p.loc[y0, "electricity_mwh"], p.loc[y1, "electricity_mwh"]
        act, loc, grid = _lmdi_lb(E0, E1, s0, s1, I0, I1)
        d_lb_model = act + loc + grid

        lb0, lb1 = p.loc[y0, "lb_t"], p.loc[y1, "lb_t"]
        resid = (lb1 - lb0) - d_lb_model
        base = {"company": company, "period": f"{y0}-{y1}", "y0": y0, "y1": y1}
        # (i) location-based Scope 2: physical emissions of the grids used
        rows.append({**base, "metric": "location-based", "demand_growth": act, "location_mix": loc,
                     "grid_mix": grid, "clean_contracts": 0.0, "model_residual": resid,
                     "total_change": lb1 - lb0})
        # (ii) market-based Scope 2: what the company reports after contracts
        mb0, mb1 = p.loc[y0, "mb_t"], p.loc[y1, "mb_t"]
        if pd.notna(mb0) and pd.notna(mb1):
            L = _logmean(mb1, mb0)
            lb_part = float(L * np.log(lb1 / lb0))
            contract = float(L * np.log((mb1 / lb1) / (mb0 / lb0)))
            scale = lb_part / (lb1 - lb0) if lb1 != lb0 else 0.0
            rows.append({**base, "metric": "market-based", "demand_growth": act * scale,
                         "location_mix": loc * scale, "grid_mix": grid * scale,
                         "clean_contracts": contract, "model_residual": resid * scale,
                         "total_change": mb1 - mb0})
    return pd.DataFrame(rows)


def decompose_all(ctx: dict) -> pd.DataFrame:
    out = []
    for comp in C.COMPANIES:
        d = decompose_company(ctx, comp)
        if not d.empty:
            out.append(d)
    return pd.concat(out, ignore_index=True)


def summarise_decomposition(dec: pd.DataFrame) -> pd.DataFrame:
    effects = ["demand_growth", "location_mix", "grid_mix", "clean_contracts", "model_residual"]
    g = dec.groupby(["company", "metric"]).agg(first=("y0", "min"), last=("y1", "max"),
                                               **{e: (e, "sum") for e in effects + ["total_change"]})
    return g.reset_index()


# ---------------------------------------------------------------------------
# 2. Base year
# ---------------------------------------------------------------------------
def base_year_state(ctx: dict, company: str) -> dict:
    """Company state in PROJ_START (2025), filling disclosure gaps transparently."""
    p = ctx["panel"][ctx["panel"].company == company].set_index("year")
    p = p[p.electricity_mwh.notna()]
    last = p.index.max()
    r = p.loc[last]
    flags = []
    catch_up = (1 + C.CATCH_UP_GROWTH) ** (C.PROJ_START - last)
    if last < C.PROJ_START:
        flags.append(f"{last} data rolled forward to {C.PROJ_START} at +{C.CATCH_UP_GROWTH:.0%}/yr")

    E = r.electricity_mwh * catch_up
    lb = r.lb_t * catch_up
    s1, mb, s3 = r.scope1_t, r.mb_t, r.scope3_t
    if company == "Google" and pd.isna(mb):
        s1 = C.GOOGLE_SCOPE1_SHARE_OF_TOTAL * r.total_mb_t
        mb = r.total_mb_t - r.scope3_t - s1
        flags.append("Scope 1 and market-based Scope 2 derived from total - Scope 3 (fill exact values)")
    s1 *= catch_up ** 0.3
    s3 *= catch_up ** 0.4
    mb *= catch_up

    # recent electricity growth (for the hyperscaler premium)
    if len(p) >= 2:
        y0 = min(y for y in p.index if y >= last - 3)
        recent = (p.loc[last, "electricity_mwh"] / p.loc[y0, "electricity_mwh"]) ** (1 / (last - y0)) - 1
    else:
        recent = C.FALLBACK_RECENT_GROWTH
        flags.append(f"no electricity history: recent growth set to {recent:.0%}")

    # scope 3 elasticity calibrated on history when both series exist
    h = p.dropna(subset=["scope3_t"])
    if len(h) >= 3 and h.electricity_mwh.iloc[-1] != h.electricity_mwh.iloc[0]:
        eps3 = np.log(h.scope3_t.iloc[-1] / h.scope3_t.iloc[0]) / np.log(h.electricity_mwh.iloc[-1] / h.electricity_mwh.iloc[0])
    else:
        eps3 = C.SCOPE3_ELASTICITY_FALLBACK

    weights = dp.location_weights(ctx["raw"], company, C.PROJ_START)
    return {"company": company, "E0": E, "LB0": lb, "MB0": mb, "S1_0": s1, "S3_0": s3,
            "k0": mb / lb, "recent_growth": recent, "eps3": float(eps3),
            "weights": weights, "calibration": ctx["calibration"].get(company, 1.0), "flags": flags}


# ---------------------------------------------------------------------------
# 3. Projections
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {"demand_case": "Base", "growth_scale": 1.0, "grid_case": "Current trends",
                  "grid_multiplier": None, "new_load_clean_share": 0.0, "new_load_dirty_share": 0.0,
                  "cfe_realism": C.CFE_REALISM}


def _growth_path(state: dict, params: dict, years: np.ndarray) -> np.ndarray:
    case = C.DEMAND_CASES[params["demand_case"]]
    premium0 = C.PREMIUM_PERSISTENCE * max(state["recent_growth"] - C.MARKET_RECENT_CAGR, 0.0)
    g = []
    for t in years:
        base = case["2025_2030"] if t <= 2030 else case["2030_2035"] if t <= 2035 else case["2030_2035"] * C.POST_2035_FACTOR
        fade = max(0.0, 1 - (t - C.PROJ_START) / (C.PREMIUM_FADE_YEAR - C.PROJ_START))
        g.append(params["growth_scale"] * (base + premium0 * fade))
    return np.array(g)


def _grid_decline(ctx: dict, region: str, params: dict) -> float:
    d = ctx["trends"].get(region, ctx["trends"].get("WORLD", 0.01))
    if params.get("grid_multiplier") is not None:
        return min(d * params["grid_multiplier"], 0.5)
    spec = C.GRID_CASES[params["grid_case"]]
    if "trend_multiplier" in spec:
        return d * spec["trend_multiplier"]
    acc = 1 - spec["target_share_of_2025_by_2035"] ** (1 / (2035 - C.PROJ_START))
    return max(d, acc)


def _region_intensity(ctx, region, years, params):
    row = ctx["ci_wide"].loc[min(C.PROJ_START, ctx["ci_wide"].index.max())]
    i0 = row.get(region, row["WORLD"])
    d = _grid_decline(ctx, region, params)
    return i0 * (1 - d) ** (years - C.PROJ_START)


def project(ctx: dict, company: str, params: dict | None = None, state: dict | None = None) -> pd.DataFrame:
    """Project electricity and emissions from PROJ_START to PROJ_END."""
    prm = {**DEFAULT_PARAMS, **(params or {})}
    st = state or base_year_state(ctx, company)
    years = np.arange(C.PROJ_START, C.PROJ_END + 1)

    g = _growth_path(st, prm, years)
    g[0] = 0.0
    E = st["E0"] * np.cumprod(1 + g)

    w = st["weights"]
    I_regions = np.array([_region_intensity(ctx, r, years, prm) for r in w["grid_region"]])
    I_existing = (w["weight"].values[:, None] * I_regions).sum(axis=0)
    I_clean = _region_intensity(ctx, C.CLEAN_REGION, years, prm)
    I_dirty = _region_intensity(ctx, C.DIRTY_REGION, years, prm)
    xc, xd = prm["new_load_clean_share"], prm["new_load_dirty_share"]
    dE = E - st["E0"]
    I_new = xc * I_clean + xd * I_dirty + (1 - xc - xd) * I_existing
    # anchor on the reported base-year intensity
    anchor = (st["LB0"] / st["E0"]) / I_existing[0]
    I_eff = anchor * (st["E0"] * I_existing + dE * I_new) / E
    LB = E * I_eff

    MB_annual = LB * st["k0"]
    cfe0, cfe_t = C.CFE_START[company], C.CFE_TARGET_2030[company]
    ramp = np.clip((years - C.PROJ_START) / (2030 - C.PROJ_START), 0, 1)
    cfe = cfe0 + (cfe_t - cfe0) * prm["cfe_realism"] * ramp
    MB_hourly = LB * (1 - cfe)

    ratio = E / st["E0"]
    S1 = st["S1_0"] * ratio ** C.SCOPE1_ELASTICITY[company]
    S3 = st["S3_0"] * ratio ** st["eps3"]
    return pd.DataFrame({
        "company": company, "year": years, "electricity_twh": E / 1e6, "growth": g,
        "grid_intensity": I_eff, "scope2_lb_t": LB, "scope2_mb_annual_t": MB_annual,
        "cfe_hourly": cfe, "scope2_mb_hourly_t": MB_hourly, "scope1_t": S1, "scope3_t": S3,
        "total_annual_t": S1 + MB_annual + S3, "total_hourly_t": S1 + MB_hourly + S3,
    })


def scenario_grid(ctx: dict, states: dict) -> pd.DataFrame:
    """All companies x demand cases x grid cases."""
    out = []
    for comp in C.COMPANIES:
        for dcase in C.DEMAND_CASES:
            for gcase in C.GRID_CASES:
                df = project(ctx, comp, {"demand_case": dcase, "grid_case": gcase}, states[comp])
                df["demand_case"], df["grid_case"] = dcase, gcase
                out.append(df)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------
# 4. Targets: gap between projected and required emissions
# ---------------------------------------------------------------------------
METRIC_MAP = {"total_mb_t": ("total_annual_t", "total_hourly_t"),
              "scope12_mb_t": ("_s12_annual", "_s12_hourly"),
              "scope3_t": ("scope3_t", "scope3_t")}


def target_gaps(ctx: dict, states: dict) -> pd.DataFrame:
    t = ctx["raw"]["targets"]
    t = t[t.metric != "cfe_hourly_pct"].copy()
    rows = []
    for _, r in t.iterrows():
        proj = project(ctx, r.company, None, states[r.company])
        proj["_s12_annual"] = proj.scope1_t + proj.scope2_mb_annual_t
        proj["_s12_hourly"] = proj.scope1_t + proj.scope2_mb_hourly_t
        yr = min(int(r.target_year), C.PROJ_END)
        p = proj.set_index("year").loc[yr]
        required = r.base_value_t * (1 - r.reduction_vs_base)
        col_a, col_h = METRIC_MAP[r.metric]
        rows.append({"company": r.company, "target": r.target_name, "target_year": yr,
                     "required_t": required, "projected_annual_matching_t": p[col_a],
                     "projected_hourly_matching_t": p[col_h],
                     "gap_annual_t": p[col_a] - required, "gap_hourly_t": p[col_h] - required,
                     "base_status": r.status})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Levers (one-at-a-time) and Monte Carlo variance decomposition
# ---------------------------------------------------------------------------
def lever_analysis(ctx: dict, states: dict, year: int = C.EVAL_YEAR) -> pd.DataFrame:
    rows = []
    for comp in C.COMPANIES:
        base = project(ctx, comp, None, states[comp]).set_index("year").loc[year]
        for name, override in C.LEVERS.items():
            p = project(ctx, comp, override, states[comp]).set_index("year").loc[year]
            rows.append({"company": comp, "lever": name, "year": year,
                         "base_scope2_hourly_t": base.scope2_mb_hourly_t,
                         "delta_scope2_hourly_t": p.scope2_mb_hourly_t - base.scope2_mb_hourly_t,
                         "delta_scope2_lb_t": p.scope2_lb_t - base.scope2_lb_t,
                         "delta_total_hourly_t": p.total_hourly_t - base.total_hourly_t})
    return pd.DataFrame(rows)


DRIVER_LABELS = {"growth_scale": "Demand growth (AI)", "grid_multiplier": "Grid mix",
                 "new_load_clean_share": "Location of new load", "cfe_realism": "Clean power contracts"}


def monte_carlo(ctx: dict, states: dict, n: int = C.N_SIMULATIONS, year: int = C.EVAL_YEAR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample uncertain drivers, project, and attribute output variance to each driver.

    Two measures: squared standardised regression coefficients (linear, sums to R^2)
    and first-order Sobol-type indices estimated by binning (Var(E[Y|X]) / Var(Y)).
    """
    rng = np.random.default_rng(C.RANDOM_SEED)
    samples, importance = [], []
    for comp in C.COMPANIES:
        X = {k: rng.uniform(lo, hi, n) for k, (lo, hi) in C.MC_RANGES.items()}
        y_s2, y_tot, y_lb = np.empty(n), np.empty(n), np.empty(n)
        for i in range(n):
            prm = {k: X[k][i] for k in X}
            p = project(ctx, comp, prm, states[comp])
            r = p[p.year == year].iloc[0]
            y_s2[i], y_tot[i], y_lb[i] = r.scope2_mb_hourly_t, r.total_hourly_t, r.scope2_lb_t
        df = pd.DataFrame(X).assign(company=comp, scope2_lb_t=y_lb, scope2_hourly_t=y_s2, total_hourly_t=y_tot)
        samples.append(df)
        for target in ["scope2_lb_t", "scope2_hourly_t", "total_hourly_t"]:
            y = df[target].values
            Z = np.column_stack([(df[k] - df[k].mean()) / df[k].std() for k in X])
            yz = (y - y.mean()) / y.std()
            beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(n), Z]), yz, rcond=None)
            src2 = beta[1:] ** 2
            r2 = 1 - np.sum((yz - np.column_stack([np.ones(n), Z]) @ beta) ** 2) / np.sum(yz ** 2)
            for j, k in enumerate(X):
                bins = pd.qcut(df[k], 20, labels=False, duplicates="drop")
                s1 = df.groupby(bins)[target].mean().var(ddof=0) / np.var(y)
                importance.append({"company": comp, "output": target, "driver": DRIVER_LABELS[k],
                                   "src_squared": src2[j], "first_order_index": s1,
                                   "share_of_explained_pct": 100 * src2[j] / src2.sum(), "r2_linear": r2})
    return pd.concat(samples, ignore_index=True), pd.DataFrame(importance)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(ctx: dict, n_sims: int = C.N_SIMULATIONS) -> dict:
    states = {c: base_year_state(ctx, c) for c in C.COMPANIES}
    for c, s in states.items():
        for f in s["flags"]:
            log.warning("%s: %s", c, f)
    dec = decompose_all(ctx)
    res = {
        "states": states,
        "decomposition": dec,
        "decomposition_summary": summarise_decomposition(dec),
        "base_projection": pd.concat([project(ctx, c, None, states[c]) for c in C.COMPANIES], ignore_index=True),
        "scenarios": scenario_grid(ctx, states),
        "targets": target_gaps(ctx, states),
        "levers": lever_analysis(ctx, states),
    }
    res["mc_samples"], res["mc_importance"] = monte_carlo(ctx, states, n=n_sims)
    return res
