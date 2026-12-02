"""Univariate exploration of the engineered variables (v1 or v2).

Same outputs as explore_variables.py, for the columns added by
engineer_features_v1.py or engineer_features_v2.py:
  * observed ranges and missing counts for train and test, written to
    exploration_code/engineered_variable_ranges.csv (v1) or
    exploration_code/engineered_variable_ranges_v2.csv (v2)
  * one distribution plot per variable per dataset, saved to
    exploration_code/exploration_visuals/visuals_adjusted/ (v1) or
    exploration_code/exploration_visuals/visuals_adjusted_v2/ (v2)

Sentinel values (v2: hourly_pay = -1 when hours are 0 or above 168) are
treated as missing: they are left out of the ranges and plots, and the
*_missing column counts them.

Plot kinds (shared helpers come from explore_variables.py):
  density / log_density   kernel density, linear or log10 x-axis
  log1p_density           kernel density of log10(1 + x), for skewed values that can be 0
  symlog_density          kernel density of sign(x) * log10(1 + |x|), for skewed
                          values that can be negative
  bar                     bar plot of counts (flags, small integers, categories)

Run the matching engineer_features script first, then:
    python exploration_code/explore_engineered_variables.py            # v1
    python exploration_code/explore_engineered_variables.py --version v2
"""

import argparse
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

V1_VARIABLES = {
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

V1_X_LABELS = {
    "init_cost_adjusted": "log10(init_cost_adjusted, 2005 dollars)",
    "final_cost_adj": "log10(final_cost_adj, 2005 dollars)",
    "net_change_cost": "sign(x) * log10(1 + |net_change_cost|)",
    "weekly_wages_adj": "log10(weekly_wages_adj, 2005 dollars)",
    "severity": "log10(severity, weeks of wages)",
    "reporting_delay": "log10(1 + reporting_delay in days)",
}

# v2: trend-adjusted costs, no adjusted wage, new hourly_pay.
V2_VARIABLES = {
    ("hourly_pay" if k == "weekly_wages_adj" else k): v for k, v in V1_VARIABLES.items()
}
V2_X_LABELS = {
    "init_cost_adjusted": "log10(init_cost_adjusted, trend-adjusted 2005 dollars)",
    "final_cost_adj": "log10(final_cost_adj, trend-adjusted 2005 dollars)",
    "net_change_cost": "sign(x) * log10(1 + |net_change_cost|)",
    "hourly_pay": "log10(hourly_pay, unadjusted)",
    "severity": "log10(severity, weeks of wages)",
    "reporting_delay": "log10(1 + reporting_delay in days)",
}

VERSIONS = {
    "v1": {"variables": V1_VARIABLES, "x_labels": V1_X_LABELS, "sentinels": {},
           "ranges_csv": "engineered_variable_ranges.csv",
           "visuals": "visuals_adjusted"},
    "v2": {"variables": V2_VARIABLES, "x_labels": V2_X_LABELS,
           "sentinels": {"hourly_pay": -1},
           "ranges_csv": "engineered_variable_ranges_v2.csv",
           "visuals": "visuals_adjusted_v2"},
}

NONE_LABEL = "none"
MANY_CATEGORIES = 8  # rotate tick labels and drop count labels above this


def describe(series: pd.Series, kind: str) -> str:
    """describe_range, but small non-zero minimums keep 3 significant figures."""
    s = series.dropna()
    if pd.api.types.is_float_dtype(s) and 0 < abs(s.min()) < 0.1:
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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", choices=sorted(VERSIONS), default="v1")
    version = parser.parse_args().version
    config = VERSIONS[version]
    visuals_dir = CODE_DIR / "exploration_visuals" / config["visuals"]
    visuals_rel = f"exploration_code/exploration_visuals/{config['visuals']}"
    ranges_csv = CODE_DIR / config["ranges_csv"]

    visuals_dir.mkdir(parents=True, exist_ok=True)
    frames = {
        name: pd.read_csv(DATA_DIR / f"{name}_engineered_{version}.csv")
        for name in ("train", "test")
    }
    rows = []

    for var, kind in config["variables"].items():
        present = {name: df[var] for name, df in frames.items() if var in df.columns}
        if var in config["sentinels"]:
            present = {name: s.mask(s == config["sentinels"][var])
                       for name, s in present.items()}
        row = {"variable": var, "plot_type": kind}
        for name in frames:
            if name in present:
                row[f"{name}_range"] = describe(present[name], kind)
                row[f"{name}_missing"] = int(present[name].isna().sum())
                row[f"{name}_plot"] = f"{visuals_rel}/{var}_{name}.png"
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
            ax.set_xlabel(config["x_labels"].get(var, var))
            n_plotted = int(present[name].notna().sum())
            ax.set_title(f"{var} ({name}, n={n_plotted:,})", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(visuals_dir / f"{var}_{name}.png")
            plt.close(fig)

    pd.DataFrame(rows).to_csv(ranges_csv, index=False)
    print(f"Wrote {ranges_csv}")
    print(f"Wrote {len(list(visuals_dir.glob('*.png')))} plots to {visuals_dir}")


if __name__ == "__main__":
    main()
