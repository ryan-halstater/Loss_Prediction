"""Hourly wage by accident year (training data).

hourly_wage = WeeklyWages / HoursWorkedPerWeek, computed only for rows with
0 < HoursWorkedPerWeek <= 168 (zero hours cannot be divided by, and more than
168 hours a week is impossible). Wages are the raw (nominal) values.

Claims are grouped by the year of DateTimeOfAccident, since the wage is the one
earned at the time of the accident.

23% of WeeklyWages are exactly 200, which looks like a placeholder value, so the
yearly average is reported both for all valid rows and excluding WeeklyWages = 200.

Outputs:
  * exploration_code/hourly_wage_by_year.csv: per year, number of valid rows,
    number and share with WeeklyWages = 200, average hourly wage for all valid
    rows, and average hourly wage excluding WeeklyWages = 200
  * exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_<year>.png:
    one kernel density plot per year of all valid rows, log10 x-axis, with the
    year's average (all rows) marked. All years share the same x- and y-axis.
    The x-axis shows hourly wages of 1 to 100; the density is still fitted on
    all valid rows, and the number of values outside that view is printed on
    each plot.

Run from anywhere:  python exploration_code/hourly_wage_by_year.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
TRAIN_CSV = PROJECT_DIR / "input_data" / "train.csv"
VISUALS_DIR = CODE_DIR / "exploration_visuals" / "hourly_wage_by_year"
SUMMARY_CSV = CODE_DIR / "hourly_wage_by_year.csv"
VISUALS_REL = "exploration_code/exploration_visuals/hourly_wage_by_year"

MAX_HOURS = 168  # hours in a week
PLACEHOLDER_WAGE = 200
GRID_POINTS = 512
VIEW_MIN, VIEW_MAX = 1, 100  # hourly wages shown on the x-axis


def main() -> None:
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(
        TRAIN_CSV, usecols=["DateTimeOfAccident", "WeeklyWages", "HoursWorkedPerWeek"])
    n_all = len(df)
    df = df[(df["HoursWorkedPerWeek"] > 0) & (df["HoursWorkedPerWeek"] <= MAX_HOURS)].copy()
    print(f"Kept {len(df):,} of {n_all:,} rows with 0 < hours <= {MAX_HOURS}")

    df["year"] = pd.to_datetime(df["DateTimeOfAccident"], utc=True).dt.year
    df["hourly_wage"] = df["WeeklyWages"] / df["HoursWorkedPerWeek"]
    df["is_placeholder"] = df["WeeklyWages"] == PLACEHOLDER_WAGE
    df["log_wage"] = np.log10(df["hourly_wage"])

    grouped = df.groupby("year")
    summary = pd.DataFrame({
        "n_rows": grouped.size(),
        "n_wage_200": grouped["is_placeholder"].sum(),
        "share_wage_200": grouped["is_placeholder"].mean(),
        "average_hourly_wage": grouped["hourly_wage"].mean(),
        "n_rows_excl_200": df[~df["is_placeholder"]].groupby("year").size(),
        "average_hourly_wage_excl_200":
            df[~df["is_placeholder"]].groupby("year")["hourly_wage"].mean(),
    }).reset_index()
    summary["plot"] = [f"{VISUALS_REL}/hourly_wage_{y}.png" for y in summary["year"]]
    summary.to_csv(SUMMARY_CSV, index=False, float_format="%.4f")

    # Common axes: a fixed view of hourly wages from VIEW_MIN to VIEW_MAX;
    # the y limit is the tallest density within that view.
    grid = np.linspace(np.log10(VIEW_MIN), np.log10(VIEW_MAX), GRID_POINTS)
    densities = {
        year: gaussian_kde(group["log_wage"].to_numpy())(grid)
        for year, group in df.groupby("year")
    }
    y_max = 1.05 * max(d.max() for d in densities.values())

    for row in summary.itertuples():
        density = densities[row.year]
        fig, ax = plt.subplots(figsize=(5, 3.2), dpi=120)
        ax.plot(grid, density, color="#2f6db5", linewidth=1.6)
        ax.fill_between(grid, density, color="#2f6db5", alpha=0.25)
        mean_x = np.log10(row.average_hourly_wage)
        ax.axvline(mean_x, color="#c0392b", linestyle="--", linewidth=1.2)
        ax.text(mean_x, 0.97 * y_max, f" average = {row.average_hourly_wage:,.2f}",
                color="#c0392b", fontsize=8, va="top")
        ax.set_xlim(grid[0], grid[-1])
        wages = df.loc[df["year"] == row.year, "hourly_wage"]
        n_out = int(((wages < VIEW_MIN) | (wages > VIEW_MAX)).sum())
        ax.text(0.98, 0.80, f"{n_out} values outside\n{VIEW_MIN}-{VIEW_MAX} not shown",
                transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color="#555555")
        ax.set_ylim(0, y_max)
        ax.set_xlabel("log10(hourly wage = WeeklyWages / HoursWorkedPerWeek)")
        ax.set_ylabel("Density")
        ax.set_title(f"Hourly wage, accidents in {row.year} (n={row.n_rows:,})",
                     fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(VISUALS_DIR / f"hourly_wage_{row.year}.png")
        plt.close(fig)

    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {len(summary)} plots to {VISUALS_DIR}")


if __name__ == "__main__":
    main()
