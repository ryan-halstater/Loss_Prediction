"""Univariate exploration of the engineered (v1) variables.

Same outputs as explore_variables.py, for the columns added by
engineer_features_v1.py:
  * observed ranges and missing counts for train and test, written to
    exploration_code/engineered_variable_ranges.csv
  * one distribution plot per variable per dataset, saved to
    exploration_code/exploration_visuals/visuals_adjusted/

Plot kinds (shared helpers come from explore_variables.py):
  density / log_density   kernel density, linear or log10 x-axis
  log1p_density           kernel density of log10(1 + x), for skewed values that can be 0
  symlog_density          kernel density of sign(x) * log10(1 + |x|), for skewed
                          values that can be negative
  bar                     bar plot of counts (flags, small integers, categories)

Run engineer_features_v1.py first, then:
    python exploration_code/explore_engineered_variables.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from explore_variables import (
    bar_categories,
    describe_range,
    draw_bars,
    draw_density,
    plot_values,
)

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DATA_DIR = PROJECT_DIR / "engineered_data"
VISUALS_DIR = CODE_DIR / "exploration_visuals" / "visuals_adjusted"
RANGES_CSV = CODE_DIR / "engineered_variable_ranges.csv"
VISUALS_REL = "exploration_code/exploration_visuals/visuals_adjusted"

VARIABLES = {
    "init_cost_adjusted": "log_density",
    "final_cost_adj": "log_density",  # train only
    "net_change_cost": "symlog_density",  # train only
    "weekly_wages_adj": "log_density",
    "severity": "log_density",
    "round_number_flag": "bar",
    "reporting_delay": "log1p_density",
    "part_time_hours_mismatch_flag": "bar",
    "total_dependents": "bar",
    "body_part": "bar",
    "injury_type": "bar",
    "cause": "bar",
    "side": "bar",
    "n_injuries": "bar",
}

X_LABELS = {
    "init_cost_adjusted": "log10(init_cost_adjusted, 2005 dollars)",
    "final_cost_adj": "log10(final_cost_adj, 2005 dollars)",
    "net_change_cost": "sign(x) * log10(1 + |net_change_cost|)",
    "weekly_wages_adj": "log10(weekly_wages_adj, 2005 dollars)",
    "severity": "log10(severity, weeks of wages)",
    "reporting_delay": "log10(1 + reporting_delay in days)",
}

NONE_LABEL = "none"
MANY_CATEGORIES = 8  # rotate tick labels and drop count labels above this


def describe(series: pd.Series, kind: str) -> str:
    """describe_range, but small non-zero minimums keep 3 significant figures."""
    s = series.dropna()
    if pd.api.types.is_float_dtype(s) and 0 < abs(s.min()) < 0.01:
        return f"{s.min():.3g} to {s.max():,.2f}"
    return describe_range(series, kind)


def to_plot_space(series: pd.Series, kind: str):
    s = series.dropna()
    if kind == "log1p_density":
        return np.log10(1 + s.to_numpy(dtype=float))
    if kind == "symlog_density":
        x = s.to_numpy(dtype=float)
        return np.sign(x) * np.log10(1 + np.abs(x))
    return plot_values(series, kind)


def ordered_categories(per_set: dict[str, pd.Series]) -> list:
    """Integers in numeric order; text categories by training frequency, 'none' last."""
    first = next(iter(per_set.values()))
    if pd.api.types.is_numeric_dtype(first):
        return bar_categories(per_set)
    counts = pd.concat(per_set.values()).value_counts()
    cats = [c for c in counts.index if c != NONE_LABEL]
    if per_set.get("train") is not None:
        train_counts = per_set["train"].value_counts()
        cats.sort(key=lambda c: -train_counts.get(c, 0))
    return cats + ([NONE_LABEL] if NONE_LABEL in counts.index else [])


def main() -> None:
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    frames = {
        name: pd.read_csv(DATA_DIR / f"{name}_engineered_v1.csv")
        for name in ("train", "test")
    }
    rows = []

    for var, kind in VARIABLES.items():
        present = {name: df[var] for name, df in frames.items() if var in df.columns}
        row = {"variable": var, "plot_type": kind}
        for name in frames:
            if name in present:
                row[f"{name}_range"] = describe(present[name], kind)
                row[f"{name}_missing"] = int(present[name].isna().sum())
                row[f"{name}_plot"] = f"{VISUALS_REL}/{var}_{name}.png"
            else:
                row[f"{name}_range"] = "N/A (not in dataset)"
                row[f"{name}_missing"] = ""
                row[f"{name}_plot"] = ""
        rows.append(row)

        values = {name: to_plot_space(s, kind) for name, s in present.items()}
        if kind == "bar":
            categories = ordered_categories(values)
        else:
            x_min = min(np.min(v) for v in values.values())
            x_max = max(np.max(v) for v in values.values())

        for name, v in values.items():
            fig, ax = plt.subplots(figsize=(5, 3.2), dpi=120)
            if kind == "bar":
                draw_bars(ax, v, categories)
                if len(categories) > MANY_CATEGORIES:
                    for text in list(ax.texts):
                        text.remove()
                    plt.setp(ax.get_xticklabels(), rotation=55, ha="right",
                             fontsize=7)
            else:
                draw_density(ax, v, x_min, x_max)
            ax.set_xlabel(X_LABELS.get(var, var))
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
