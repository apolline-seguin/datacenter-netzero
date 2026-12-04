# Can Big Tech reach net zero while AI electricity demand soars?

**Research question.** Can Google, Microsoft, Meta and Amazon reach their net-zero targets while their data-centre electricity use is rising? And what does it depend on: **location**, **grid mix**, or **clean power contracts**?

Course project, *Research and Emerging Topics in Data Science: Climate Risks* (AIDAMS, Fall 2026). Team role: **Sustainability Consultant**.

**Team:** Apolline Seguin, Juliette Guilloux-Pinard, Alix Bauret, Maya Finkelshtein

---

## 1. Quick start

```bash
# Option A - pixi (recommended in the course)
pixi install
pixi run run          # full analysis (about 20 s)
pixi run test         # unit tests
pixi run notebook     # opens Jupyter for the notebook and the lab

# Option B - plain pip
pip install -r requirements.txt
python main.py                 # downloads grid data the first time
python main.py --n-sims 300    # faster Monte Carlo for quick checks
python main.py --no-download   # reuse cached grid data
```

Everything (tables and figures) is regenerated in `outputs/`. Nothing is edited by hand after the run.

**Notebook version.** `notebooks/PROJECT_DataCenters_NetZero.ipynb` runs the same analysis with explanations and interpretations after each step. It reads the data from `data/raw/`. Open it from the `notebooks/` folder and use *Kernel → Restart & Run All*. It gives the same results as `main.py`.

---

## 2. Repository structure

```
datacenter-netzero/
├── main.py                 single entry point: runs the whole analysis
├── config.py               every assumption and scenario parameter in one place
├── data_processing.py      ingestion, cleaning, grid-intensity panel, validation
├── model.py                LMDI decomposition, projections, targets, levers, Monte Carlo
├── visualization.py        the 7 figures used in the paper and slides
├── tests/test_model.py     unit tests (LMDI exactness)
├── notebooks/
│   └── PROJECT_DataCenters_NetZero.ipynb   the same analysis, explained step by step
├── data/
│   ├── raw/                hand-collected data from company reports (versioned, with sources)
│   ├── external/           downloaded automatically (git-ignored)
│   └── processed/          intermediate files (git-ignored)
├── outputs/
│   ├── tables/             CSV results + run_summary.json
│   └── figures/            PNG figures
├── pixi.toml / requirements.txt
└── README.md
```

---

## 3. Input data

| File | What | Source | How obtained |
|---|---|---|---|
| `data/raw/company_annual.csv` | Electricity (MWh), Scope 1, Scope 2 location- and market-based, Scope 3, totals per company-year | Meta 2025 Environmental Data Index; Microsoft 2026 Environmental Data Fact Sheet; Google 2026 Environmental Report (partial); Amazon 2025 Sustainability Report + GHG assurance statement | Typed from the PDFs; `source` column holds the URL of each row |
| `data/raw/sites.csv` | **Asset-level** electricity and reported Scope 2 per data centre: Meta 2020-2024 (18 sites + leased), Microsoft FY2025 (29 owned sites) | Same reports | Typed from the site tables |
| `data/raw/microsoft_regions.csv` | Microsoft electricity by world region, FY20-FY25 | Microsoft fact sheet, Table 13 | Typed |
| `data/raw/egrid_subregions.csv` | US grid emission rates (lb CO2e/MWh) for 27 eGRID subregions | US EPA eGRID2023 summary tables | Typed from epa.gov/egrid/summary-data |
| `data/raw/location_assumptions.csv` | Where Google and Amazon consume electricity (relative weights) | **Assumption** based on public data-centre / AWS region lists | Built by the team; tested in sensitivity |
| `data/raw/targets.csv` | Climate targets (base year, target year, reduction) | Company sustainability pages / SBTi | Typed |
| `data/raw/grid_carbon_intensity.csv` | Grid carbon intensity per country, 2000-2025 (copy of the OWID/Ember columns used, read by the notebook) | Our World in Data, from Ember | Extracted from the OWID energy dataset |
| `data/external/owid-energy-data.csv` | Grid carbon intensity (gCO2e/kWh) per country, 2000-2025 | Our World in Data, from Ember | **Downloaded automatically** from GitHub |

### Known data gaps (and how the code handles them)

* **Google** does not publish site electricity, and we have not yet typed its full GHG table. Its location-based Scope 2 is **modelled** (electricity × grid intensity of its data-centre regions). Its Scope 1 and market-based Scope 2 are **derived** from total − Scope 3 (flagged `partly_derived`). → *TODO: copy the exact figures from the data tables at the end of the Google 2026 Environmental Report.*
* **Amazon** does not disclose electricity. It is **implied** from reported location-based Scope 2 ÷ modelled grid intensity (≈ 68 TWh in 2025, whole company).
* **Meta** has not yet published 2025 data; 2024 is rolled forward one year at +20 %.
* Hourly carbon-free-energy (CFE) shares are only disclosed by Google (65 % in 2025); the starting values for the others are assumptions in `config.py`.

All of these are printed as warnings when the code runs.

---

## 4. Method

**Identity.** For each company and year

```
Scope 2 (market-based) = E × I_eff × k
    E      electricity consumed (MWh)                     → demand / AI growth
    I_eff  = Σ_r s_r · I_r                                → LOCATION (s_r) × GRID MIX (I_r)
    k      = market-based / location-based Scope 2        → CLEAN POWER CONTRACTS
```

1. **Grid-intensity panel.** Country intensities from Ember/OWID; US data centres use the eGRID2023 subregion rate moved through time with the national US trend.
2. **Validation.** Model = site electricity × grid intensity, compared with Meta's *reported* site-level Scope 2 (91 site-years). Result: **R² = 0.93**, median absolute error 9 %, portfolio error under 3 % in 2023-24.
3. **Historical decomposition (LMDI-I, chain-linked).** The change in Scope 2 is split into demand growth, location mix, grid mix and clean contracts (+ an explicit model residual). New sites are handled with the Ang & Liu (2007) zero-value rule.
4. **Projections 2025-2040.**
   * Demand: IEA *Energy and AI* cases (Headwinds / Base / Lift-Off), plus a company-specific growth premium that fades by 2030.
   * Grid: regional log-linear trends 2015-2025 (Current trends), half speed (Stalled), or −75 % by 2035 (Accelerated).
   * New load can be sited on a clean grid (Sweden) or a carbon-heavy grid (Malaysia).
   * Contracts: *annual matching* (today's reporting) vs *hourly matching* (24/7 CFE).
   * Scope 3 scales with electricity using an elasticity **calibrated on each company's history**.
5. **Target gap.** Projected emissions vs each target in its target year.
6. **Levers.** One-at-a-time changes in 2030 (efficiency, siting, grid, contracts).
7. **Monte Carlo (3,000 draws per company).** The four drivers are sampled together; variance is attributed with squared standardised regression coefficients (linear R² ≥ 0.92) and cross-checked with first-order binned indices.

---

## 5. Outputs

| Figure | Message |
|---|---|
| `fig1_history_and_accounting_gap.png` | Electricity is surging; reported (market-based) Scope 2 hides most grid emissions |
| `fig2_validation_meta_sites.png` | The grid-intensity model reproduces reported site emissions |
| `fig3_decomposition.png` | Past Scope 2 growth = demand; grid decarbonisation offset only a little; Microsoft's 2025 jump = it stopped using unbundled RECs |
| `fig4_projections.png` | Location-based vs hourly- vs annual-matched Scope 2 to 2040, scenario band |
| `fig5_target_gaps.png` | Projected emissions vs targets |
| `fig6_levers.png` | Which lever moves 2030 Scope 2 the most |
| `fig7_variance_drivers.png` | Answer to the research question: share of 2030 uncertainty explained by each driver |

Key tables: `target_gaps.csv`, `decomposition_summary.csv`, `levers_2030.csv`, `monte_carlo_importance.csv`, `projection_scenarios.csv`.

---

## 6. Changing assumptions

Every assumption lives in `config.py` (scenario growth rates, grid cases, CFE starting points and targets, lever definitions, Monte Carlo ranges). Change a value and re-run `python main.py`. To add newly published data, add a row to the matching CSV in `data/raw/` with its source URL.

## 7. Limitations

* Annual averages only: no hourly grid data, so "hourly matching" is modelled through a CFE share, not simulated hour by hour.
* Grid intensities from Ember are life-cycle based; eGRID rates are combustion based. The validation shows the impact is small for US sites, larger for very clean grids (Sweden).
* Google and Amazon location weights are assumptions; Amazon's electricity covers the whole company (warehouses included).
* Scope 3 is linked to electricity growth through one elasticity: a simplification of construction and hardware emissions.

## 8. References

* IEA (2025), *Energy and AI*; IEA (2026), *Key Questions on Energy and AI*.
* US EPA, eGRID2023 summary tables (rev. 2, June 2025).
* Ember / Our World in Data, energy dataset (github.com/owid/energy-data).
* Ang, B.W. & Liu, N. (2007), Handling zero values in the LMDI decomposition approach, *Energy Policy* 35(1).
* Google 2026 Environmental Report; Microsoft 2026 Environmental Sustainability Report and Data Fact Sheet; Meta 2025 Sustainability Report and Environmental Data Index; Amazon 2025 Sustainability Report.
