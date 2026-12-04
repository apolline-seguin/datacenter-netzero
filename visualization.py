"""Figures for the paper and the slides (PNG, 200 dpi, saved in outputs/figures)."""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402

log = logging.getLogger(__name__)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DECOMP_COLORS = {"demand_growth": C.DRIVER_COLORS["Demand growth (AI)"],
                 "location_mix": C.DRIVER_COLORS["Location of new load"],
                 "grid_mix": C.DRIVER_COLORS["Grid mix"],
                 "clean_contracts": C.DRIVER_COLORS["Clean power contracts"],
                 "model_residual": "#b5b3ad"}
DECOMP_LABELS = {"demand_growth": "Demand growth", "location_mix": "Location mix",
                 "grid_mix": "Grid mix", "clean_contracts": "Clean power contracts",
                 "model_residual": "Model residual"}


def _style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.edgecolor": GRID, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _save(fig, name):
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    path = C.FIGURES / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved %s", path.name)
    return path


def _mt(x, _=None):
    return f"{x / 1e6:,.0f}"


# ---------------------------------------------------------------------------
def fig_history(panel: pd.DataFrame):
    """Electricity growth and the location- vs market-based gap."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for comp in C.COMPANIES:
        g = panel[(panel.company == comp) & (panel.electricity_source == "reported")]
        if len(g):
            a1.plot(g.year, g.electricity_mwh / 1e6, marker="o", ms=4, lw=2, color=C.COMPANY_COLORS[comp])
            a1.annotate(comp, (g.year.iloc[-1], g.electricity_mwh.iloc[-1] / 1e6), xytext=(5, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=8)
    a1.set_title("Electricity use is surging (TWh)")
    a1.set_xlim(2019.5, 2026.5)
    a1.set_ylabel("TWh")

    latest = panel.dropna(subset=["lb_t", "mb_t"]).groupby("company").tail(1)
    x = np.arange(len(latest))
    a2.bar(x - 0.2, latest.lb_t, 0.38, color="#52514e", label="Location-based (grid reality)")
    a2.bar(x + 0.2, latest.mb_t, 0.38, color=[C.COMPANY_COLORS[c] for c in latest.company],
           label="Market-based (after contracts)")
    for xi, (lb, mb) in enumerate(zip(latest.lb_t, latest.mb_t)):
        a2.text(xi - 0.2, lb, f"{lb / 1e6:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        a2.text(xi + 0.2, mb, f"{mb / 1e6:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    a2.set_xticks(x, [f"{c}\n{y}" for c, y in zip(latest.company, latest.year)])
    a2.yaxis.set_major_formatter(_mt)
    a2.set_ylabel("MtCO2e")
    a2.set_title("Scope 2: grid emissions vs reported emissions")
    a2.legend(loc="upper right", fontsize=8)
    a2.set_ylim(0, latest.lb_t.max() * 1.15)
    return _save(fig, "fig1_history_and_accounting_gap.png")


def fig_validation(val: pd.DataFrame, metrics: dict):
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.scatter(val.scope2_lb_reported_t / 1e3, val.lb_model_t / 1e3, s=28,
               color=C.COMPANY_COLORS["Meta"], edgecolor="white", linewidth=0.8)
    lim = max(val.scope2_lb_reported_t.max(), val.lb_model_t.max()) / 1e3 * 1.05
    ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Reported location-based Scope 2 (ktCO2e)")
    ax.set_ylabel("Modelled = electricity x grid intensity (ktCO2e)")
    ax.set_title("Validation on Meta's 18 data centres, 2020-24")
    ax.text(0.04, 0.95, f"R² = {metrics['r2_site_level']:.2f}\nmedian |error| = "
            f"{metrics['median_abs_error_pct']:.0f}%\nn = {metrics['n_site_years']} site-years",
            transform=ax.transAxes, va="top", fontsize=8, color=INK)
    return _save(fig, "fig2_validation_meta_sites.png")


def fig_decomposition(summary: pd.DataFrame):
    effects = list(DECOMP_COLORS)
    rows = summary.sort_values(["company", "metric"])
    # drop rows that are ~0 (e.g. Meta market-based: 100% annually matched, MB < 0.01 Mt)
    small = rows[[*effects, "total_change"]].abs().max(axis=1) < 5e4
    dropped = rows[small]
    rows = rows[~small]
    labels = [f"{r.company} {r.metric.split('-')[0]}-based\n{r.first}-{r.last}" for r in rows.itertuples()]
    fig, ax = plt.subplots(figsize=(9, 0.75 * len(rows) + 1.2))
    y = np.arange(len(rows))[::-1]
    for yi, (_, r) in zip(y, rows.iterrows()):
        pos = neg = 0.0
        for e in effects:
            v = r[e]
            left = pos if v >= 0 else neg + v
            ax.barh(yi, abs(v), left=left, color=DECOMP_COLORS[e], height=0.6, edgecolor="white", linewidth=1)
            pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
        ax.plot(r.total_change, yi, marker="D", color=INK, ms=5)
    ax.set_yticks(y, labels)
    pos_ext = rows[effects].clip(lower=0).sum(axis=1).max()
    neg_ext = rows[effects].clip(upper=0).sum(axis=1).min()
    ax.set_xlim(neg_ext * 1.15, pos_ext * 1.08)
    if len(dropped):
        ax.text(1, 1.01, "Not shown (change < 0.05 Mt): " + ", ".join(dropped.company + " " + dropped.metric),
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e6:+.1f}")
    ax.set_xlabel("Change in Scope 2 emissions (MtCO2e); diamond = net change")
    ax.set_title("What drove Scope 2 emissions? (LMDI decomposition)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=DECOMP_COLORS[e]) for e in effects]
    ax.legend(handles, [DECOMP_LABELS[e] for e in effects], ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), fontsize=8)
    return _save(fig, "fig3_decomposition.png")


def fig_projections(base: pd.DataFrame, scen: pd.DataFrame):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=False)
    for ax, comp in zip(axes, C.COMPANIES):
        b = base[base.company == comp]
        s = scen[scen.company == comp].groupby("year").scope2_lb_t.agg(["min", "max"])
        col = C.COMPANY_COLORS[comp]
        ax.fill_between(s.index, s["min"], s["max"], color=col, alpha=0.15, lw=0,
                        label="Location-based, all scenarios")
        ax.plot(b.year, b.scope2_lb_t, color=col, lw=2, label="Location-based (base)")
        ax.plot(b.year, b.scope2_mb_hourly_t, color=INK, lw=2, label="Hourly-matched")
        ax.plot(b.year, b.scope2_mb_annual_t, color=INK2, lw=1.5, ls="--", label="Annual-matched (reported style)")
        ax.set_title(comp)
        ax.yaxis.set_major_formatter(_mt)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Scope 2, MtCO2e")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Scope 2 projections 2025-2040 (base: IEA Base demand, current grid trends)", fontweight="bold", y=1.04)
    return _save(fig, "fig4_projections.png")


def fig_targets(gaps: pd.DataFrame):
    g = gaps.copy()
    g["label"] = g.company + ": " + g.target + " (" + g.target_year.astype(str) + ")"
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(g) + 1.2))
    y = np.arange(len(g))[::-1]
    ax.barh(y + 0.18, g.projected_hourly_matching_t, 0.34, color=[C.COMPANY_COLORS[c] for c in g.company],
            label="Projected (hourly matching)")
    ax.barh(y - 0.18, g.required_t, 0.34, color="#b5b3ad", label="Required by target")
    ax.set_xscale("symlog", linthresh=1e5)
    ax.set_yticks(y, g.label, fontsize=8)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e6:g}")
    ax.set_xlabel("MtCO2e (symmetric log scale)")
    ax.set_title("Projected emissions vs targets, base scenario")
    for yi, req, proj in zip(y, g.required_t, g.projected_hourly_matching_t):
        ax.text(max(proj, 1) * 1.1, yi + 0.18, f"{proj / 1e6:.1f} Mt", va="center", fontsize=7, color=INK)
        ax.text(max(req, 1) * 1.1 if req > 0 else 2e3, yi - 0.18,
                f"{req / 1e6:.2f} Mt" if req > 0 else "0 (net zero)", va="center", fontsize=7, color=INK2)
    ax.set_xlim(0, g.projected_hourly_matching_t.max() * 4)
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1, -0.32), ncol=2)
    return _save(fig, "fig5_target_gaps.png")


def fig_levers(levers: pd.DataFrame):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    order = levers.groupby("lever").delta_scope2_hourly_t.apply(lambda s: s.abs().mean()).sort_values().index
    for ax, comp in zip(axes, C.COMPANIES):
        d = levers[levers.company == comp].set_index("lever").reindex(order)
        colors = [C.COMPANY_COLORS[comp] if v < 0 else "#b5b3ad" for v in d.delta_scope2_hourly_t]
        ax.barh(range(len(d)), d.delta_scope2_hourly_t, color=colors, height=0.6)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(comp)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e6:+.0f}")
    axes[0].set_yticks(range(len(order)), order, fontsize=8)
    fig.supxlabel("Change in 2030 hourly-matched Scope 2 vs base (MtCO2e)", fontsize=9)
    fig.suptitle("Which lever moves 2030 Scope 2 the most? (one lever at a time)", fontweight="bold", y=1.04)
    return _save(fig, "fig6_levers.png")


def fig_drivers(imp: pd.DataFrame):
    outputs = {"scope2_lb_t": "Location-based Scope 2\n(physical grid emissions)",
               "scope2_hourly_t": "Hourly-matched Scope 2\n(after clean contracts)",
               "total_hourly_t": "Total emissions\n(Scope 1+2+3)"}
    drivers = list(C.DRIVER_COLORS)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (out, title) in zip(axes, outputs.items()):
        d = imp[imp.output == out].pivot(index="company", columns="driver", values="share_of_explained_pct")
        d = d.reindex(C.COMPANIES)[drivers]
        left = np.zeros(len(d))
        for drv in drivers:
            ax.barh(range(len(d)), d[drv], left=left, color=C.DRIVER_COLORS[drv], height=0.6,
                    edgecolor="white", linewidth=1.5, label=drv)
            for i, v in enumerate(d[drv]):
                if v >= 12:
                    ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8, color=INK)
            left += d[drv].values
        ax.set_title(title)
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
    axes[0].set_yticks(range(len(C.COMPANIES)), C.COMPANIES)
    axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8)
    fig.suptitle(f"What does {C.EVAL_YEAR} depend on? Share of Monte Carlo variance explained by each driver",
                 fontweight="bold", y=1.08)
    return _save(fig, "fig7_variance_drivers.png")


def run(ctx: dict, res: dict) -> list:
    _style()
    return [
        fig_history(ctx["panel"]),
        fig_validation(ctx["validation"], ctx["validation_metrics"]),
        fig_decomposition(res["decomposition_summary"]),
        fig_projections(res["base_projection"], res["scenarios"]),
        fig_targets(res["targets"]),
        fig_levers(res["levers"]),
        fig_drivers(res["mc_importance"]),
    ]
