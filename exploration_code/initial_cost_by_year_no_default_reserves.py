"""How the unadjusted initial claim cost changes over time (training data),
with the standard reserves (default initial estimates) removed.

A copy of initial_cost_by_year.py. The only change to the analysis: a claim
is dropped before anything is computed if its InitialIncurredCalimsCost
equals a standard reserve (low or high) in use in its DateReported year.
The yearly reserve schedule is imported from standard_reserves_by_year.py
(RESERVE_SCHEDULE there, documented in standard_reserves_by_year.md), so the
two analyses always use the same defaults. Every output gets the suffix
_no_default_reserves, so the original script's outputs are left untouched.

Claims are grouped by the year of DateReported, the year the initial estimate
is assumed to be made (the same assumption as engineer_features_v1.py).

Outputs:
  * exploration_code/initial_cost_by_year_no_default_reserves.csv: year,
    number of claims kept, number of claims dropped (low and high reserves
    separately), the reserve values dropped that year, average
    (mean) unadjusted InitialIncurredCalimsCost, and that average divided by the
    1988 average (ratio_to_1988, the "standardized" cost; 1988 = 1)
  * exploration_code/initial_cost_growth_summary_no_default_reserves.csv:
    two geometric means over
    the years 1989-2005 (1988 is left out because its ratio is 1 by construction,
    and 2006 because it is a partial year):
      - geomean_ratio_to_1988: geometric mean of ratio_to_1988, the typical
        level of the yearly average relative to 1988
      - geomean_annual_growth_factor: geometric mean of the year-over-year
        ratios (each year's average / the previous year's), the average annual
        growth factor. It equals (avg 2005 / avg 1988) ** (1 / 17).
  * exploration_code/exploration_visuals/initial_cost_by_year_nodr/
    initial_cost_nodr_<year>.png (nodr = no default reserves, kept short
    for Windows' path-length limit): one kernel density plot per
    year, log10 x-axis, with the year's average marked. All years share the
    same x- and y-axis so they can be compared. The axes are computed from the
    filtered data, so they can differ slightly from the original plots'.

Run from anywhere:  python exploration_code/initial_cost_by_year_no_default_reserves.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, gmean

from standard_reserves_by_year import fmt_values, reserves_in_year

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
TRAIN_CSV = PROJECT_DIR / "input_data" / "train.csv"
SUFFIX = "no_default_reserves"
# The plots use a short tag ("no default reserves"): with the full suffix the
# image paths pass Windows' 260-character path limit in this project folder.
PLOT_SUFFIX = "nodr"
VISUALS_DIR = CODE_DIR / "exploration_visuals" / f"initial_cost_by_year_{PLOT_SUFFIX}"
SUMMARY_CSV = CODE_DIR / f"initial_cost_by_year_{SUFFIX}.csv"
GROWTH_CSV = CODE_DIR / f"initial_cost_growth_summary_{SUFFIX}.csv"
VISUALS_REL = f"exploration_code/exploration_visuals/initial_cost_by_year_{PLOT_SUFFIX}"

COST = "InitialIncurredCalimsCost"  # sic: spelled this way in the data
GRID_POINTS = 512
BASE_YEAR = 1988
GEOMEAN_YEARS = range(1989, 2006)  # 1989-2005 inclusive


def main() -> None:
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(TRAIN_CSV, usecols=["DateReported", COST])
    raw["year"] = pd.to_datetime(raw["DateReported"], utc=True).dt.year

    # Flag each claim whose initial cost is a low or high reserve of its year.
    reserves = {int(y): reserves_in_year(int(y)) for y in raw["year"].unique()}
    is_low = pd.Series([c in reserves[y]["low"] for y, c in zip(raw["year"], raw[COST])],
                       index=raw.index)
    is_high = pd.Series([c in reserves[y]["high"] for y, c in zip(raw["year"], raw[COST])],
                        index=raw.index)
    is_reserve = is_low | is_high
    df = raw.loc[~is_reserve].copy()
    df["log_cost"] = np.log10(df[COST])

    summary = (
        df.groupby("year")[COST]
        .agg(n_claims="size", average_initial_cost="mean")
        .reset_index()
    )
    dropped_low = raw.loc[is_low].groupby("year").size()
    dropped_high = raw.loc[is_high].groupby("year").size()
    summary.insert(2, "n_dropped_low",
                   summary["year"].map(dropped_low).fillna(0).astype(int))
    summary.insert(3, "n_dropped_high",
                   summary["year"].map(dropped_high).fillna(0).astype(int))
    summary.insert(4, "low_reserves",
                   summary["year"].map(lambda y: fmt_values(reserves[y]["low"])))
    summary.insert(5, "high_reserves",
                   summary["year"].map(lambda y: fmt_values(reserves[y]["high"])))
    base_average = summary.loc[summary["year"] == BASE_YEAR, "average_initial_cost"].item()
    summary["ratio_to_1988"] = summary["average_initial_cost"] / base_average
    summary["plot"] = [f"{VISUALS_REL}/initial_cost_{PLOT_SUFFIX}_{y}.png"
                       for y in summary["year"]]
    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.4f")

    by_year = summary.set_index("year")
    years = list(GEOMEAN_YEARS)
    ratios = by_year.loc[years, "ratio_to_1988"]
    year_over_year = (by_year["average_initial_cost"]
                      / by_year["average_initial_cost"].shift(1)).loc[years]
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
        mean_x = np.log10(row.average_initial_cost)
        ax.axvline(mean_x, color="#c0392b", linestyle="--", linewidth=1.2)
        ax.text(mean_x, 0.97 * y_max, f" average = {row.average_initial_cost:,.0f}",
                color="#c0392b", fontsize=8, va="top")
        ax.set_xlim(grid[0], grid[-1])
        ax.set_ylim(0, y_max)
        ax.set_xlabel(f"log10({COST})")
        ax.set_ylabel("Density")
        ax.set_title(f"Initial claim cost, reported {row.year} (n={row.n_claims:,})\n"
                     f"default reserves removed: {row.low_reserves}; {row.high_reserves}",
                     fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(VISUALS_DIR / f"initial_cost_{PLOT_SUFFIX}_{row.year}.png")
        plt.close(fig)

    print(f"Dropped {is_reserve.sum():,} of {len(raw):,} claims at a standard reserve "
          f"({is_low.sum():,} low, {is_high.sum():,} high); kept {len(df):,}")
    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {GROWTH_CSV}")
    print(growth.to_string(index=False))
    print(f"Wrote {len(summary)} plots to {VISUALS_DIR}")


if __name__ == "__main__":
    main()
