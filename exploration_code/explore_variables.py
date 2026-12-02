"""Univariate exploration of the workers' compensation claims data.

For every variable of interest this script:
  * computes the observed range in the training and testing sets
    (written to exploration_code/variable_ranges.csv), and
  * saves one distribution plot per dataset to exploration_code/exploration_visuals/:
      - continuous variables -> kernel density plot
      - categorical / low-cardinality integer variables -> bar plot of counts

Train and test plots for the same variable share x-axis limits so they can be
compared side by side.

Run from anywhere:  python exploration_code/explore_variables.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "input_data"
VISUALS_DIR = Path(__file__).resolve().parent / "exploration_visuals"
RANGES_CSV = Path(__file__).resolve().parent / "variable_ranges.csv"

# Note: the data file spells this column "InitialIncurredCalimsCost" (sic).
# kind: "density" | "log_density" | "date_density" | "bar"
VARIABLES = {
    "DateTimeOfAccident": "date_density",
    "DateReported": "date_density",
    "Age": "density",
    "Gender": "bar",
    "MaritalStatus": "bar",
    "DependentChildren": "bar",
    "DependentsOther": "bar",
    "WeeklyWages": "log_density",
    "PartTimeFullTime": "bar",
    "HoursWorkedPerWeek": "density",
    "DaysWorkedPerWeek": "bar",
    "ClaimDescription": "bar",  # plotted/ranged as number of words
    "InitialIncurredCalimsCost": "log_density",
    "UltimateIncurredClaimCost": "log_density",  # target: train only
}

# Density x-axis view limits for variables whose extreme outliers would
# otherwise squash the plot. The KDE is still fit on all values; the number
# of values beyond the view is printed on the figure.
X_VIEW_MAX = {"HoursWorkedPerWeek": 100}

MISSING_LABEL = "Missing"
KDE_GRID_POINTS = 512


def load_data() -> dict[str, pd.DataFrame]:
    frames = {
        "train": pd.read_csv(DATA_DIR / "train.csv"),
        "test": pd.read_csv(DATA_DIR / "test.csv"),
    }
    for df in frames.values():
        for col in ("DateTimeOfAccident", "DateReported"):
            df[col] = pd.to_datetime(df[col], utc=True)
        # Free text is summarised by its word count.
        df["ClaimDescription"] = df["ClaimDescription"].str.split().str.len()
    return frames


def to_decimal_year(dates: pd.Series) -> np.ndarray:
    d = dates.dropna()
    start = pd.to_datetime(d.dt.year.astype(str) + "-01-01", utc=True)
    year_len = np.where(d.dt.is_leap_year, 366.0, 365.0)
    return (d.dt.year + (d - start).dt.total_seconds() / 86400.0 / year_len).to_numpy()


def describe_range(series: pd.Series, kind: str) -> str:
    s = series.dropna()
    if s.empty:
        return "N/A"
    if kind == "date_density":
        return f"{s.min():%Y-%m-%d} to {s.max():%Y-%m-%d}"
    if kind == "bar" and not pd.api.types.is_numeric_dtype(s):
        return "{" + ", ".join(sorted(s.astype(str).unique())) + "}"
    lo, hi = s.min(), s.max()
    fmt = "{:,.0f}" if float(lo).is_integer() and float(hi).is_integer() else "{:,.2f}"
    return f"{fmt.format(lo)} to {fmt.format(hi)}"


def plot_values(series: pd.Series, kind: str) -> np.ndarray | pd.Series:
    """Values in plotting space (log10 for skewed, decimal years for dates)."""
    s = series.dropna()
    if kind == "log_density":
        return np.log10(s.to_numpy(dtype=float))
    if kind == "date_density":
        return to_decimal_year(s)
    if kind == "density":
        return s.to_numpy(dtype=float)
    return series.fillna(MISSING_LABEL) if series.isna().any() else series


def x_label(var: str, kind: str) -> str:
    if var == "ClaimDescription":
        return "Number of words in description"
    if kind == "log_density":
        return f"log10({var})"
    if kind == "date_density":
        return f"{var} (year)"
    return var


def draw_density(ax, values: np.ndarray, x_min: float, x_max: float,
                 view_max: float | None = None) -> None:
    hi = x_max if view_max is None else min(x_max, view_max)
    pad = 0.02 * (hi - x_min)
    grid = np.linspace(x_min - pad, hi + pad, KDE_GRID_POINTS)
    density = gaussian_kde(values)(grid)
    ax.plot(grid, density, color="#2f6db5", linewidth=1.6)
    ax.fill_between(grid, density, color="#2f6db5", alpha=0.25)
    ax.set_xlim(grid[0], grid[-1])
    ax.set_ylabel("Density")
    if view_max is not None:
        n_hidden = int((values > view_max).sum())
        ax.text(0.98, 0.95, f"{n_hidden:,} values > {view_max:g} not shown",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                color="#555555")


def draw_bars(ax, values: pd.Series, categories: list) -> None:
    counts = values.value_counts().reindex(categories, fill_value=0)
    positions = np.arange(len(categories))
    ax.bar(positions, counts.to_numpy(), color="#2f6db5", alpha=0.85)
    ax.set_xticks(positions, [str(c) for c in categories])
    ax.set_ylabel("Count")
    for x, n in zip(positions, counts.to_numpy()):
        ax.annotate(f"{n:,}", (x, n), ha="center", va="bottom", fontsize=7,
                    xytext=(0, 2), textcoords="offset points")


def bar_categories(per_set: dict[str, pd.Series]) -> list:
    cats = set()
    for v in per_set.values():
        cats.update(v.unique())
    has_missing = MISSING_LABEL in cats
    cats.discard(MISSING_LABEL)
    if all(isinstance(c, (int, np.integer)) for c in cats):
        # Show every integer in the span so gaps (e.g. no 7 children) are visible.
        ordered = list(range(int(min(cats)), int(max(cats)) + 1))
    else:
        ordered = sorted(cats, key=str)
    return ordered + ([MISSING_LABEL] if has_missing else [])


def main() -> None:
    VISUALS_DIR.mkdir(exist_ok=True)
    frames = load_data()
    rows = []

    for var, kind in VARIABLES.items():
        present = {name: df[var] for name, df in frames.items() if var in df.columns}
        row = {"variable": var, "plot_type": kind}
        for name in frames:
            if name in present:
                row[f"{name}_range"] = describe_range(present[name], kind)
                row[f"{name}_missing"] = int(present[name].isna().sum())
                row[f"{name}_plot"] = f"exploration_code/exploration_visuals/{var}_{name}.png"
            else:
                row[f"{name}_range"] = "N/A (not in dataset)"
                row[f"{name}_missing"] = ""
                row[f"{name}_plot"] = ""
        rows.append(row)

        values = {name: plot_values(s, kind) for name, s in present.items()}
        if kind == "bar":
            categories = bar_categories(values)
        else:
            x_min = min(np.min(v) for v in values.values())
            x_max = max(np.max(v) for v in values.values())

        for name, v in values.items():
            fig, ax = plt.subplots(figsize=(5, 3.2), dpi=120)
            if kind == "bar":
                draw_bars(ax, v, categories)
            else:
                draw_density(ax, v, x_min, x_max, X_VIEW_MAX.get(var))
                if kind == "date_density":
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_xlabel(x_label(var, kind))
            ax.set_title(f"{var} ({name}, n={len(present[name]):,})", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(VISUALS_DIR / f"{var}_{name}.png")
            plt.close(fig)

    pd.DataFrame(rows).to_csv(RANGES_CSV, index=False)
    print(f"Wrote {RANGES_CSV}")
    print(f"Wrote {len(list(VISUALS_DIR.glob('*.png')))} plots to {VISUALS_DIR}")


if __name__ == "__main__":
    main()
