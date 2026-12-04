"""Data ingestion, cleaning and feature engineering.

Inputs
------
* data/raw/company_annual.csv      company-level disclosures (Scope 1/2/3, electricity)
* data/raw/sites.csv               asset-level disclosures (Meta 2020-24, Microsoft FY25)
* data/raw/microsoft_regions.csv   Microsoft electricity by world region, FY20-FY25
* data/raw/egrid_subregions.csv    US EPA eGRID2023 emission rates by grid subregion
* data/raw/location_assumptions.csv  site weights where companies do not disclose (Google, Amazon)
* data/raw/targets.csv             climate targets
* data/external/owid-energy-data.csv  Ember/OWID grid carbon intensity by country (auto-downloaded)

Main outputs
------------
* grid intensity panel (region x year, tCO2e/MWh) incl. US eGRID subregions
* company panel (company x year) with electricity, effective grid intensity,
  location-based and market-based Scope 2, and the contract factor k = MB/LB
* site-level validation table for Meta (model vs reported Scope 2)
"""
from __future__ import annotations

import logging
import urllib.request

import numpy as np
import pandas as pd

import config as C

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Raw loaders
# ---------------------------------------------------------------------------
def download_owid(force: bool = False) -> None:
    """Download the OWID energy dataset (grid carbon intensity from Ember) once."""
    C.EXTERNAL.mkdir(parents=True, exist_ok=True)
    if C.OWID_FILE.exists() and not force:
        log.info("OWID energy data already present: %s", C.OWID_FILE.name)
        return
    log.info("Downloading OWID energy data from %s", C.OWID_URL)
    try:
        urllib.request.urlretrieve(C.OWID_URL, C.OWID_FILE)
    except Exception as exc:  # pragma: no cover - network dependent
        raise RuntimeError(
            f"Could not download {C.OWID_URL}. Download it manually and save it as "
            f"{C.OWID_FILE}. Original error: {exc}") from exc


def load_raw() -> dict[str, pd.DataFrame]:
    """Read every raw CSV into a dict of DataFrames."""
    raw = {
        "annual": pd.read_csv(C.RAW / "company_annual.csv"),
        "sites": pd.read_csv(C.RAW / "sites.csv"),
        "ms_regions": pd.read_csv(C.RAW / "microsoft_regions.csv"),
        "egrid": pd.read_csv(C.RAW / "egrid_subregions.csv"),
        "assumptions": pd.read_csv(C.RAW / "location_assumptions.csv"),
        "targets": pd.read_csv(C.RAW / "targets.csv"),
    }
    raw["owid"] = pd.read_csv(
        C.OWID_FILE,
        usecols=["country", "year", "iso_code", "carbon_intensity_elec",
                 "low_carbon_share_elec", "electricity_generation"])
    for name, df in raw.items():
        log.info("Loaded %-12s %6d rows", name, len(df))
    return raw


# ---------------------------------------------------------------------------
# 2. Grid carbon intensity panel
# ---------------------------------------------------------------------------
def build_grid_intensity(owid: pd.DataFrame, egrid: pd.DataFrame) -> pd.DataFrame:
    """Return a long panel: grid_region, year, ci_t_per_mwh, source.

    * Countries: OWID `carbon_intensity_elec` (gCO2e/kWh == kgCO2e/MWh), /1000 -> t/MWh.
    * US subregions ("US-XXXX"): eGRID2023 rate, moved through time with the
      national US trend (ratio to the US value in the eGRID base year).
    """
    df = owid.dropna(subset=["carbon_intensity_elec"]).copy()
    df.loc[df["country"] == "World", "iso_code"] = "WORLD"
    df = df[df["iso_code"].notna() & (df["year"] >= 2000)]
    df = df[(df["iso_code"].str.len() == 3) | df["iso_code"].eq("WORLD")]
    df["grid_region"] = df["iso_code"]
    countries = df.assign(ci_t_per_mwh=df["carbon_intensity_elec"] / 1000,
                          source="OWID/Ember")[["grid_region", "year", "ci_t_per_mwh", "source"]]

    usa = countries[countries["grid_region"] == "USA"].set_index("year")["ci_t_per_mwh"]
    us_ratio = usa / usa.loc[C.EGRID_BASE_YEAR]
    rows = []
    for _, r in egrid.iterrows():
        base = r["co2e_lb_per_mwh"] * C.LB_PER_MWH_TO_T
        for year, ratio in us_ratio.items():
            rows.append(("US-" + r["egrid_subregion"], year, base * ratio, "eGRID2023 x US trend"))
    us_sub = pd.DataFrame(rows, columns=countries.columns)

    panel = pd.concat([countries, us_sub], ignore_index=True)
    log.info("Grid panel: %d regions, years %d-%d", panel["grid_region"].nunique(),
             panel["year"].min(), panel["year"].max())
    return panel


def ci_lookup(panel: pd.DataFrame) -> pd.DataFrame:
    """Wide table (year x region) with forward/back fill, for fast lookups."""
    wide = panel.pivot_table(index="year", columns="grid_region", values="ci_t_per_mwh")
    return wide.sort_index().ffill().bfill()


def grid_trends(panel: pd.DataFrame) -> pd.Series:
    """Annual relative decline rate of grid intensity per region (log-linear fit).

    Positive value = intensity falls by that share each year. US subregions use the
    national US rate (eGRID is a single year). Rising regions are floored at
    MIN_ANNUAL_DECLINE so the model never extrapolates a dirtier grid by default.
    """
    lo, hi = C.TREND_WINDOW
    rates = {}
    for region, g in panel[(panel["year"] >= lo) & (panel["year"] <= hi)].groupby("grid_region"):
        g = g[g["ci_t_per_mwh"] > 0]
        if len(g) < 5:
            continue
        slope = np.polyfit(g["year"], np.log(g["ci_t_per_mwh"]), 1)[0]
        rates[region] = max(-np.expm1(slope), C.MIN_ANNUAL_DECLINE)
    rates = pd.Series(rates, name="annual_decline")
    us_rate = rates.get("USA", 0.02)
    for region in panel["grid_region"].unique():
        if region.startswith("US-"):
            rates[region] = us_rate
    return rates


# ---------------------------------------------------------------------------
# 3. Location weights: where does each company consume electricity?
# ---------------------------------------------------------------------------
def location_weights(raw: dict, company: str, year: int) -> pd.DataFrame:
    """Share of the company's electricity consumed on each grid region.

    Meta      : disclosed site-level electricity for that year (asset level).
    Microsoft : disclosed electricity by world region for that year, split
                inside each region using FY25 owned-datacentre site shares.
    Google,
    Amazon    : not disclosed -> assumption weights (location_assumptions.csv).
    """
    sites = raw["sites"]
    if company == "Meta":
        s = sites[(sites["company"] == "Meta") & (sites["year"] == min(year, sites.loc[sites.company == "Meta", "year"].max()))]
        w = s.groupby("grid_region")["electricity_mwh"].sum()
    elif company == "Microsoft":
        reg = raw["ms_regions"]
        reg = reg[reg["year"] == min(year, reg["year"].max())].set_index("ms_region")["electricity_mwh"]
        ms_sites = sites[sites["company"] == "Microsoft"]
        within = ms_sites.groupby(["ms_region", "grid_region"])["electricity_mwh"].sum()
        within = within / within.groupby(level=0).transform("sum")
        w = (within * reg.reindex(within.index.get_level_values(0)).values).groupby(level=1).sum()
    else:
        a = raw["assumptions"]
        w = a[a["company"] == company].groupby("grid_region")["weight"].sum()
    w = w / w.sum()
    return w.rename("weight").rename_axis("grid_region").reset_index()


def effective_intensity(weights: pd.DataFrame, ci_wide: pd.DataFrame, year: int) -> float:
    """Electricity-weighted grid intensity (tCO2e/MWh) for a set of locations."""
    yr = min(max(year, ci_wide.index.min()), ci_wide.index.max())
    row = ci_wide.loc[yr]
    missing = set(weights["grid_region"]) - set(row.index)
    if missing:
        log.warning("No grid intensity for %s -> using WORLD average", sorted(missing))
    ci = weights["grid_region"].map(lambda r: row.get(r, row["WORLD"]))
    return float((weights["weight"] * ci).sum())


# ---------------------------------------------------------------------------
# 4. Validation: can grid data reproduce Meta's reported site-level Scope 2?
# ---------------------------------------------------------------------------
def validate_meta_sites(raw: dict, ci_wide: pd.DataFrame) -> pd.DataFrame:
    s = raw["sites"]
    s = s[(s["company"] == "Meta") & s["scope2_lb_reported_t"].notna() & (s["electricity_mwh"] > 0)].copy()
    s["ci_model"] = [ci_wide.loc[min(y, ci_wide.index.max()), r] for r, y in zip(s["grid_region"], s["year"])]
    s["lb_model_t"] = s["electricity_mwh"] * s["ci_model"]
    s["ci_reported"] = s["scope2_lb_reported_t"] / s["electricity_mwh"]
    s["error_pct"] = 100 * (s["lb_model_t"] / s["scope2_lb_reported_t"] - 1)
    return s


def validation_metrics(val: pd.DataFrame) -> dict:
    y, yhat = val["scope2_lb_reported_t"], val["lb_model_t"]
    ss_res = ((y - yhat) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    by_year = val.groupby("year")[["scope2_lb_reported_t", "lb_model_t"]].sum()
    return {
        "n_site_years": int(len(val)),
        "r2_site_level": float(1 - ss_res / ss_tot),
        "median_abs_error_pct": float(val["error_pct"].abs().median()),
        "portfolio_error_pct_by_year": (100 * (by_year["lb_model_t"] / by_year["scope2_lb_reported_t"] - 1)).round(1).to_dict(),
    }


# ---------------------------------------------------------------------------
# 5. Company panel
# ---------------------------------------------------------------------------
def build_company_panel(raw: dict, ci_wide: pd.DataFrame) -> pd.DataFrame:
    """One row per company-year with modelled and reported quantities.

    Columns
    -------
    electricity_mwh   reported, or implied for Amazon (= reported LB Scope 2 / modelled intensity)
    ci_model          electricity-weighted grid intensity from the location weights
    ci_reported       reported LB Scope 2 / electricity (when both exist)
    lb_t              location-based Scope 2 (reported if available, else modelled)
    mb_t              market-based Scope 2 (reported)
    k_contract        mb_t / lb_t : share of grid emissions NOT cancelled by contracts
    """
    a = raw["annual"].copy()
    rows = []
    for _, r in a.iterrows():
        comp, year = r["company"], int(r["year"])
        w = location_weights(raw, comp, year)
        ci = effective_intensity(w, ci_wide, year)
        elec = r["electricity_mwh"]
        elec_source = "reported"
        if pd.isna(elec) and pd.notna(r["scope2_lb_t"]):
            elec = r["scope2_lb_t"] / ci
            elec_source = "implied from LB Scope 2"
        lb_rep = r["scope2_lb_t"]
        lb = lb_rep if pd.notna(lb_rep) else (elec * ci if pd.notna(elec) else np.nan)
        rows.append({
            "company": comp, "year": year, "electricity_mwh": elec, "electricity_source": elec_source,
            "ci_model": ci, "ci_reported": lb_rep / elec if pd.notna(lb_rep) and pd.notna(elec) else np.nan,
            "lb_t": lb, "lb_source": "reported" if pd.notna(lb_rep) else "modelled",
            "mb_t": r["scope2_mb_t"], "scope1_t": r["scope1_t"], "scope3_t": r["scope3_t"],
            "total_mb_t": r["total_mb_t"], "cfe_hourly_pct": r["cfe_hourly_pct"], "status": r["status"],
        })
    panel = pd.DataFrame(rows)
    panel["k_contract"] = panel["mb_t"] / panel["lb_t"]
    panel["accounting_gap_t"] = panel["lb_t"] - panel["mb_t"]
    return panel.sort_values(["company", "year"]).reset_index(drop=True)


def calibration_factors(panel: pd.DataFrame) -> pd.Series:
    """Ratio reported/modelled intensity in the latest year with both (1.0 if none).

    Used to anchor projections on reported levels while keeping modelled dynamics.
    """
    out = {}
    for comp, g in panel.groupby("company"):
        g = g.dropna(subset=["ci_reported"])
        g = g[g["electricity_source"] == "reported"]
        out[comp] = float(g.iloc[-1]["ci_reported"] / g.iloc[-1]["ci_model"]) if len(g) else 1.0
    return pd.Series(out, name="calibration")


def run(download: bool = True) -> dict:
    """Full data-processing step. Returns everything the model needs."""
    if download:
        download_owid()
    raw = load_raw()
    grid = build_grid_intensity(raw["owid"], raw["egrid"])
    ci_wide = ci_lookup(grid)
    trends = grid_trends(grid)
    panel = build_company_panel(raw, ci_wide)
    val = validate_meta_sites(raw, ci_wide)
    C.PROCESSED.mkdir(parents=True, exist_ok=True)
    grid.to_csv(C.PROCESSED / "grid_intensity_panel.csv", index=False)
    panel.to_csv(C.PROCESSED / "company_panel.csv", index=False)
    return {"raw": raw, "grid": grid, "ci_wide": ci_wide, "trends": trends,
            "panel": panel, "validation": val, "validation_metrics": validation_metrics(val),
            "calibration": calibration_factors(panel)}
