"""Central configuration: paths, scenario definitions and model parameters.

Every number that is an assumption (not data) lives here, so the team can
change it in one place and re-run `python main.py`.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
EXTERNAL = ROOT / "data" / "external"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"

OWID_URL = "https://raw.githubusercontent.com/owid/energy-data/master/owid-energy-data.csv"
OWID_FILE = EXTERNAL / "owid-energy-data.csv"

COMPANIES = ["Google", "Microsoft", "Meta", "Amazon"]
# Categorical colours in fixed order (colour-blind-safe palette), same as the notebook
COMPANY_COLORS = {"Google": "#2a78d6", "Microsoft": "#eb6834",
                  "Meta": "#1baf7a", "Amazon": "#eda100"}
DRIVER_COLORS = {"Demand growth (AI)": "#2a78d6", "Location of new load": "#eb6834",
                 "Grid mix": "#1baf7a", "Clean power contracts": "#eda100"}

# --------------------------------------------------------------------------
# Grid data
# --------------------------------------------------------------------------
LB_PER_MWH_TO_T = 0.45359237 / 1000      # lb/MWh -> tCO2e/MWh
EGRID_BASE_YEAR = 2023                   # eGRID2023 summary tables
TREND_WINDOW = (2015, 2025)              # years used to fit grid decarbonisation trends

# --------------------------------------------------------------------------
# Projection horizon and base year
# --------------------------------------------------------------------------
PROJ_START = 2025
PROJ_END = 2040

# Base-year values used when a company has not yet published 2025 data
# (Meta publishes later in the year). Growth from the last reported year is
# applied to bring every company to PROJ_START.
CATCH_UP_GROWTH = 0.20

# --------------------------------------------------------------------------
# Electricity-demand scenarios (IEA "Energy and AI" cases)
# Global data-centre demand: ~485 TWh (2025) -> ~945 TWh (2030, Base)
# -> ~1,200 TWh (2035, Base); 2035 range 700 (Headwinds) - 1,700 (Lift-Off).
# Hyperscalers grow faster than the market: their recent excess growth
# decays linearly to zero by PREMIUM_FADE_YEAR.
# --------------------------------------------------------------------------
IEA_DC_TWH = {"2025": 485, "2030_base": 945, "2035_base": 1200,
              "2035_headwinds": 700, "2035_liftoff": 1700}
MARKET_RECENT_CAGR = (485 / 360) ** (1 / 2) - 1   # 2023 -> 2025 global DC demand
PREMIUM_FADE_YEAR = 2030
PREMIUM_PERSISTENCE = 0.5                         # half of the recent excess growth carries over
POST_2035_FACTOR = 0.5                            # growth after 2035 = half the 2030-35 rate

DEMAND_CASES = {
    "Headwinds": {"2025_2030": (700 / 485) ** 0.1 - 1, "2030_2035": (700 / 485) ** 0.1 - 1},
    "Base": {"2025_2030": (945 / 485) ** 0.2 - 1, "2030_2035": (1200 / 945) ** 0.2 - 1},
    "Lift-Off": {"2025_2030": (1700 / 485) ** 0.1 - 1, "2030_2035": (1700 / 485) ** 0.1 - 1},
}

# --------------------------------------------------------------------------
# Grid-decarbonisation scenarios: multiplier on each region's historical
# annual decline rate, or a fixed target.
# --------------------------------------------------------------------------
GRID_CASES = {
    "Stalled": {"trend_multiplier": 0.5},          # new gas plants built for data centres
    "Current trends": {"trend_multiplier": 1.0},
    "Accelerated": {"target_share_of_2025_by_2035": 0.25},  # grids cut intensity by 75% by 2035
}
MIN_ANNUAL_DECLINE = 0.0   # regions whose intensity rose are held flat, not extrapolated upward

# --------------------------------------------------------------------------
# Clean-power contract (accounting) regimes
#   annual  : status quo GHG Protocol annual matching (MB = LB * k, k held at last value)
#   hourly  : hourly matching on the same grid (MB = LB * (1 - CFE_t))
# --------------------------------------------------------------------------
CFE_START = {"Google": 0.65, "Microsoft": 0.50, "Meta": 0.50, "Amazon": 0.45}   # only Google's is disclosed
CFE_TARGET_2030 = {"Google": 1.00, "Microsoft": 1.00, "Meta": 0.80, "Amazon": 0.70}
CFE_REALISM = 0.6          # share of the gap to the CFE target actually closed by 2030 (base case)

# --------------------------------------------------------------------------
# Scope 1 and Scope 3 links to electricity growth (elasticities)
# Scope 3 elasticity is calibrated from history where possible (see model.py);
# the value below is the fallback.
# --------------------------------------------------------------------------
SCOPE1_ELASTICITY = {"Google": 0.3, "Microsoft": 0.3, "Meta": 0.3,
                     "Amazon": 0.1}   # Amazon's Scope 1 is mostly its delivery fleet
SCOPE3_ELASTICITY_FALLBACK = 0.4
FALLBACK_RECENT_GROWTH = 0.25   # recent electricity CAGR when a company has no series (Amazon)

# Google publishes Scope 1 as "<1% of total". Until the exact figures are typed into
# company_annual.csv, Scope 1 and market-based Scope 2 are DERIVED from total - Scope 3.
GOOGLE_SCOPE1_SHARE_OF_TOTAL = 0.008

# --------------------------------------------------------------------------
# Lever definitions (used for the tornado / lever chart)
# --------------------------------------------------------------------------
CLEAN_REGION = "SWE"            # low-carbon siting option (Nordic hydro / nuclear grid)
DIRTY_REGION = "MYS"            # carbon-heavy siting option (Malaysia / Johor data-centre boom)
LEVERS = {
    "Efficiency: -25% electricity growth": {"growth_scale": 0.75},
    "Siting: 30% of new load on clean grids": {"new_load_clean_share": 0.30},
    "Siting: 30% of new load in Malaysia": {"new_load_dirty_share": 0.30},
    "Grid: accelerated decarbonisation": {"grid_case": "Accelerated"},
    "Grid: stalled decarbonisation": {"grid_case": "Stalled"},
    "Contracts: full 24/7 CFE target met": {"cfe_realism": 1.0},
    "Contracts: no CFE progress": {"cfe_realism": 0.0},
}

# --------------------------------------------------------------------------
# Monte Carlo sensitivity (which driver matters most?)
# --------------------------------------------------------------------------
N_SIMULATIONS = 3000
RANDOM_SEED = 42
MC_RANGES = {
    "growth_scale": (0.5, 1.5),          # electricity growth vs Base case
    "grid_multiplier": (0.0, 2.5),       # speed of grid decarbonisation vs trend
    "new_load_clean_share": (0.0, 0.5),  # siting of new load
    "cfe_realism": (0.0, 1.0),           # delivery of clean contracts
}
EVAL_YEAR = 2030
