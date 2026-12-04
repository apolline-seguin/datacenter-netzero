"""Single entry point: reproduces every table and figure of the project.

Usage
-----
    python main.py                 # full run (downloads grid data the first time)
    python main.py --no-download   # use the cached grid data in data/external
    python main.py --n-sims 500    # faster Monte Carlo for quick tests
"""
from __future__ import annotations

import argparse
import json
import logging
import time

import config as C
import data_processing
import model
import visualization


def save_tables(ctx: dict, res: dict) -> None:
    C.TABLES.mkdir(parents=True, exist_ok=True)
    tables = {
        "company_panel.csv": ctx["panel"],
        "validation_meta_sites.csv": ctx["validation"],
        "decomposition_yearly.csv": res["decomposition"],
        "decomposition_summary.csv": res["decomposition_summary"],
        "projection_base.csv": res["base_projection"],
        "projection_scenarios.csv": res["scenarios"],
        "target_gaps.csv": res["targets"],
        "levers_2030.csv": res["levers"],
        "monte_carlo_importance.csv": res["mc_importance"],
    }
    for name, df in tables.items():
        df.to_csv(C.TABLES / name, index=False)
    states = {c: {k: v for k, v in s.items() if k != "weights"} for c, s in res["states"].items()}
    with open(C.TABLES / "run_summary.json", "w") as f:
        json.dump({"validation": ctx["validation_metrics"], "base_year_states": states},
                  f, indent=2, default=float)


def headline(ctx: dict, res: dict) -> None:
    v = ctx["validation_metrics"]
    print("\n=== HEADLINE RESULTS ===")
    print(f"Validation (Meta sites): R2={v['r2_site_level']:.2f}, median |error|={v['median_abs_error_pct']:.1f}%")
    b = res["base_projection"]
    for comp in C.COMPANIES:
        p = b[b.company == comp].set_index("year")
        print(f"{comp:<10} electricity {p.loc[2025, 'electricity_twh']:6.1f} -> {p.loc[2030, 'electricity_twh']:6.1f} TWh (2030) | "
              f"LB Scope 2 {p.loc[2030, 'scope2_lb_t'] / 1e6:5.1f} Mt | hourly-matched {p.loc[2030, 'scope2_mb_hourly_t'] / 1e6:5.1f} Mt")
    imp = res["mc_importance"]
    top = imp[imp.output == "scope2_hourly_t"].sort_values("share_of_explained_pct").groupby("company").tail(1)
    for r in top.itertuples():
        print(f"{r.company:<10} main driver of 2030 Scope 2: {r.driver} ({r.share_of_explained_pct:.0f}% of variance)")
    print(f"\nTables  -> {C.TABLES}\nFigures -> {C.FIGURES}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-download", action="store_true", help="do not download grid data")
    ap.add_argument("--n-sims", type=int, default=C.N_SIMULATIONS, help="Monte Carlo draws per company")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    t0 = time.time()
    print("1/4 Data processing ...")
    ctx = data_processing.run(download=not args.no_download)
    print("2/4 Modelling (decomposition, projections, levers, Monte Carlo) ...")
    res = model.run(ctx, n_sims=args.n_sims)
    print("3/4 Saving tables ...")
    save_tables(ctx, res)
    print("4/4 Drawing figures ...")
    visualization.run(ctx, res)
    headline(ctx, res)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
