"""How the unadjusted ultimate claim cost changes over time (training data).

A copy of initial_cost_by_year.py with UltimateIncurredClaimCost (the target)
in place of InitialIncurredCalimsCost. Claims are grouped by the year of
DateReported, as in that script, so the two sets of outputs line up year for year.

Outputs:
  * exploration_code/ultimate_cost_by_year.csv: year, number of claims, average
    (mean) unadjusted UltimateIncurredClaimCost, and that average divided by the
    1988 average (ratio_to_1988, the "standardized" cost; 1988 = 1)
  * exploration_code/ultimate_cost_growth_summary.csv: two geometric means over
    the years 1989-2005 (1988 is left out because its ratio is 1 by construction,
    and 2006 because it is a partial year):
      - geomean_ratio_to_1988: geometric mean of ratio_to_1988, the typical
        level of the yearly average relative to 1988
      - geomean_annual_growth_factor: geometric mean of the year-over-year
        ratios (each year's average / the previous year's), the average annual
        growth factor. It equals (avg 2005 / avg 1988) ** (1 / 17).
  * exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_<year>.png:
    one kernel density plot per year, log10 x-axis, with the year's average
    marked. All years share the same x- and y-axis so they can be compared.

Run from anywhere:  python exploration_code/ultimate_cost_by_year.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, gmean

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
TRAIN_CSV = PROJECT_DIR / "input_data" / "train.csv"
VISUALS_DIR = CODE_DIR / "exploration_visuals" / "ultimate_cost_by_year"
SUMMARY_CSV = CODE_DIR / "ultimate_cost_by_year.csv"
GROWTH_CSV = CODE_DIR / "ultimate_cost_growth_summary.csv"
VISUALS_REL = "exploration_code/exploration_visuals/ultimate_cost_by_year"

COST = "UltimateIncurredClaimCost"
GRID_POINTS = 512
BASE_YEAR = 1988
GEOMEAN_YEARS = range(1989, 2006)  # 1989-2005 inclusive


def main() -> None:
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TRAIN_CSV, usecols=["DateReported", COST])
    df["year"] = pd.to_datetime(df["DateReported"], utc=True).dt.year
    df["log_cost"] = np.log10(df[COST])

    summary = (
        df.groupby("year")[COST]
        .agg(n_claims="size", average_ultimate_cost="mean")
        .reset_index()
    )
    base_average = summary.loc[summary["year"] == BASE_YEAR, "average_ultimate_cost"].item()
    summary["ratio_to_1988"] = summary["average_ultimate_cost"] / base_average
    summary["plot"] = [f"{VISUALS_REL}/ultimate_cost_{y}.png" for y in summary["year"]]
    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.4f")

    by_year = summary.set_index("year")
    years = list(GEOMEAN_YEARS)
    ratios = by_year.loc[years, "ratio_to_1988"]
    year_over_year = (by_year["average_ultimate_cost"]
                      / by_year["average_ultimate_cost"].shift(1)).loc[years]
    growth = pd.DataFrame([
        {"metric": "geomean_ratio_to_1988", "value": gmean(ratios),
         "years": f"{years[0]}-{years[-1]}", "n_values": len(ratios)},
        {"metric": "geomean_annual_growth_factor", "value": gmean(year_over_year),
         "years": f"{years[0]}-{years[-1]}", "n_values": len(year_over_year)},
    ])
    growth.to_csv(GROWTH_CSV, index=False, float_format="%.6f")

    # Common axes: the x grid spans all years; the y limit is the tallest density.
    lo, hi = df["log_cost"].min(), df["log_cost"].max()
    pad = 0.02 * (hi - lo)
    grid = np.linspace(lo - pad, hi + pad, GRID_POINTS)
    densities = {
        year: gaussian_kde(group["log_cost"].to_numpy())(grid)
        for year, group in df.groupby("year")
    }
    y_max = 1.05 * max(d.max() for d in densities.values())

    for row in summary.itertuples():
        density = densities[row.year]
        fig, ax = plt.subplots(figsize=(5, 3.2), dpi=120)
        ax.plot(grid, density, color="#2f6db5", linewidth=1.6)
        ax.fill_between(grid, density, color="#2f6db5", alpha=0.25)
        mean_x = np.log10(row.average_ultimate_cost)
        ax.axvline(mean_x, color="#c0392b", linestyle="--", linewidth=1.2)
        ax.text(mean_x, 0.97 * y_max, f" average = {row.average_ultimate_cost:,.0f}",
                color="#c0392b", fontsize=8, va="top")
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0, y_max)
        ax.set_xlabel(f"log10({COST})")
        ax.set_ylabel("Density")
        ax.set_title(f"Ultimate claim cost, reported {row.year} (n={row.n_claims:,})",
                     fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(VISUALS_DIR / f"ultimate_cost_{row.year}.png")
        plt.close(fig)

    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {GROWTH_CSV}")
    print(growth.to_string(index=False))
    print(f"Wrote {len(summary)} plots to {VISUALS_DIR}")


if __name__ == "__main__":
    main()
