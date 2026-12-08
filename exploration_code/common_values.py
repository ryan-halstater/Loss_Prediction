"""Common values in InitialIncurredCalimsCost and WeeklyWages, and signs of imputation.

A value that appears far more often than it should can be a default the insurer
filled in when the real figure was unknown (an imputed or placeholder value),
rather than a genuine measurement. Round numbers are expected in both fields
(insurers round their estimates, wages are often quoted in round amounts), so
frequency alone is not enough. For each of the TOP_N most common values, this
script computes three kinds of signal, separately for train.csv and test.csv:

  1. Excess over comparable values ("neighbour ratio"). The value's count is
     divided by the median count of its four nearest values on a grid one
     roundness level finer (see neighbour_values). For example, an initial cost
     of 500 is compared with 300, 400, 600 and 700; a weekly wage of 200.00 with
     180, 190, 210 and 220. A ratio far above 1 means the value is much more
     common than numbers of similar size and roundness.
  2. Year pattern. The value's share of claims in each year. A real rounding
     habit changes slowly; a default switched on or off by a system or policy
     change shows up as a sudden jump. Costs use the year of DateReported (when
     the initial estimate is made, as in initial_cost_by_year.py); wages use the
     year of DateTimeOfAccident (when the wage was earned, as in
     hourly_wage_by_year.py). Years with fewer than MIN_YEAR_ROWS claims (the
     partial 2006) are left out of the year metrics.
  3. Outcome and description mix. Within the value's "active years" (years
     where its share is at least its overall share, so that inflation does not
     drive the comparison), rows at the value are compared with all other rows:
     median initial cost, median UltimateIncurredClaimCost (train only, as test
     has no ultimate cost) and, for wages, median hours, part-time share and
     the median wage of the other rows (a wage that does not fit the hours
     suggests a default). The median ultimate / initial cost ratio is compared
     with the neighbour values' rows in the same years. Over all years, the
     most common ClaimDescription at the value and its lift (its share at the
     value divided by its share overall) are also reported.

Outputs (all under exploration_code/):
  * common_values_summary.csv: one row per field, dataset and top value, with
    all metrics above.
  * common_values_by_year.csv: the share of each top value by year (long format).
  * exploration_visuals/common_values/<field>_top_values_<dataset>.png:
    horizontal bar chart of the TOP_N most common values (% of rows).
  * exploration_visuals/common_values/<field>_top_values_by_year_<dataset>.png:
    one small bar chart per value for the TOP_BY_YEAR most common values,
    showing the value's share of claims in each year.

Run from anywhere:  python exploration_code/common_values.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent
DATA_DIR = PROJECT_DIR / "input_data"
VISUALS_DIR = CODE_DIR / "exploration_visuals" / "common_values"
SUMMARY_CSV = CODE_DIR / "common_values_summary.csv"
BY_YEAR_CSV = CODE_DIR / "common_values_by_year.csv"

COST = "InitialIncurredCalimsCost"  # sic: spelled this way in the data
WAGE = "WeeklyWages"
ULTIMATE = "UltimateIncurredClaimCost"

# field -> (date column that defines the year, units per currency unit,
#           value format, short label for titles)
FIELDS = {
    COST: ("DateReported", 1, "{:,.0f}", "Initial claim cost"),
    WAGE: ("DateTimeOfAccident", 100, "{:,.2f}", "Weekly wage"),
}
DATASETS = ("train", "test")

TOP_N = 25          # values in the summary and the top-values chart
TOP_BY_YEAR = 12    # values in the by-year small multiples
MIN_YEAR_ROWS = 500  # years with fewer claims are left out of year metrics
N_NEIGHBOURS = 4

BAR_COLOR = "#2f6db5"
REF_COLOR = "#555555"
TEXT_COLOR = "#333333"


# --------------------------------------------------------------------------
# Neighbour grid
# --------------------------------------------------------------------------

def roundness_ladder(max_units: int) -> list[int]:
    """1, 5, 10, 50, 100, 500, ... up to max_units (in integer units)."""
    ladder, k = [], 1
    while k <= max_units:
        ladder.extend([k, 5 * k])
        k *= 10
    return [s for s in ladder if s <= max_units]


def neighbour_values(v: int) -> list[int]:
    """The N_NEIGHBOURS nearest comparable values to v (integer units).

    The grid step is the largest of 1, 5, 10, 50, 100, ... that divides v and is
    at most v / 5, so neighbours stay within about +-40% of v. For 500 the step
    is 100 (neighbours 300, 400, 600, 700); for 10,000 it is 1,000; for 9,500 it
    is 500; for 200.00 dollars (20,000 cents) it is 1,000 cents.
    """
    steps = [s for s in roundness_ladder(max(v // 5, 1)) if v % s == 0]
    step = max(steps) if steps else 1
    half = N_NEIGHBOURS // 2
    offsets = [k for k in range(-half, half + 1) if k != 0]
    return [v + k * step for k in offsets if v + k * step > 0]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load(dataset: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / f"{dataset}.csv")
    for col in ("DateTimeOfAccident", "DateReported"):
        df[col] = pd.to_datetime(df[col], utc=True)
    for field, (_, units, _, _) in FIELDS.items():
        # Integer units (cents for wages) so that equality tests are exact.
        df[f"{field}_units"] = np.rint(df[field] * units).astype(np.int64)
    return df


def fmt_value(field: str, units_value: int) -> str:
    _, units, fmt, _ = FIELDS[field]
    return fmt.format(units_value / units)


def median_or_nan(s: pd.Series) -> float:
    return float(s.median()) if len(s) else np.nan


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def year_shares(df: pd.DataFrame, field: str, values: list[int]) -> pd.DataFrame:
    """Share of claims at each value, by year (long format)."""
    year_col = FIELDS[field][0]
    year = df[year_col].dt.year.rename("year")
    n_year = year.value_counts().sort_index()
    col = df[f"{field}_units"]
    rows = []
    for v in values:
        counts = year[col == v].value_counts().reindex(n_year.index, fill_value=0)
        for y, n in n_year.items():
            rows.append({"year": int(y), "n_year": int(n), "value_units": v,
                         "count": int(counts[y]), "share_pct": 100 * counts[y] / n})
    return pd.DataFrame(rows)


def value_metrics(df: pd.DataFrame, field: str, dataset: str, v: int,
                  counts: pd.Series, shares_v: pd.DataFrame) -> dict:
    col = df[f"{field}_units"]
    n = len(df)
    at_v = df[col == v]
    neighbours = neighbour_values(v)
    nb_counts = [int(counts.get(u, 0)) for u in neighbours]
    nb_median = float(np.median(nb_counts)) if nb_counts else np.nan

    full_years = shares_v[shares_v["n_year"] >= MIN_YEAR_ROWS].sort_values("year")
    yearly = full_years["share_pct"].to_numpy()
    overall_pct = 100 * len(at_v) / n
    peak_i = int(np.argmax(yearly))
    jumps = np.diff(yearly)
    jump_i = int(np.argmax(np.abs(jumps))) if len(jumps) else 0

    row = {
        "field": field,
        "dataset": dataset,
        "value": fmt_value(field, v),
        "count": len(at_v),
        "share_pct": overall_pct,
        # 1. excess over comparable values
        "neighbour_values": " / ".join(fmt_value(field, u) for u in neighbours),
        "neighbour_counts": " / ".join(str(c) for c in nb_counts),
        "neighbour_median_count": nb_median,
        "neighbour_ratio": len(at_v) / max(nb_median, 1.0),
        # 2. year pattern
        "min_year_share_pct": float(yearly.min()),
        "max_year_share_pct": float(yearly.max()),
        "peak_year": int(full_years["year"].iloc[peak_i]),
        "peak_to_overall": float(yearly.max() / overall_pct) if overall_pct else np.nan,
        "largest_jump_pp": float(jumps[jump_i]) if len(jumps) else np.nan,
        "largest_jump_years": (f"{full_years['year'].iloc[jump_i]}-"
                               f"{full_years['year'].iloc[jump_i + 1]}") if len(jumps) else "",
    }

    # 3. outcome and description mix, compared within the value's active years
    # (years where its share is at least its overall share) so that cost
    # inflation and wage growth do not masquerade as differences.
    active = full_years.loc[full_years["share_pct"] >= overall_pct, "year"].tolist()
    in_active = df[FIELDS[field][0]].dt.year.isin(active)
    v_act = df[in_active & (col == v)]
    other_act = df[in_active & (col != v)]
    nb_act = df[in_active & col.isin(neighbours)]
    row["active_years"] = year_ranges(active)
    row["active_n"] = len(v_act)
    row["median_initial_cost"] = median_or_nan(v_act[COST])
    row["other_median_initial_cost"] = median_or_nan(other_act[COST])
    if ULTIMATE in df.columns:
        ratio = df[ULTIMATE] / df[COST]
        row["median_ultimate"] = median_or_nan(v_act[ULTIMATE])
        row["other_median_ultimate"] = median_or_nan(other_act[ULTIMATE])
        row["median_ult_over_init"] = median_or_nan(ratio[v_act.index])
        row["neighbour_median_ult_over_init"] = median_or_nan(ratio[nb_act.index])
        row["neighbour_active_n"] = len(nb_act)
    desc_counts = at_v["ClaimDescription"].value_counts()
    top_desc = desc_counts.index[0]
    share_at_v = desc_counts.iloc[0] / len(at_v)
    share_all = (df["ClaimDescription"] == top_desc).mean()
    row["top_description"] = top_desc
    row["top_description_count"] = int(desc_counts.iloc[0])
    row["top_description_lift"] = share_at_v / share_all
    if field == WAGE:
        row["median_hours"] = median_or_nan(v_act["HoursWorkedPerWeek"])
        row["other_median_hours"] = median_or_nan(other_act["HoursWorkedPerWeek"])
        row["part_time_pct"] = 100 * (v_act["PartTimeFullTime"] == "P").mean()
        row["other_part_time_pct"] = 100 * (other_act["PartTimeFullTime"] == "P").mean()
        row["other_median_wage"] = median_or_nan(other_act[WAGE])
    return row


def year_ranges(years: list[int]) -> str:
    """[1995, 1996, 1997, 2001] -> '1995-1997, 2001'."""
    parts, start = [], None
    for i, y in enumerate(years):
        if start is None:
            start = y
        if i == len(years) - 1 or years[i + 1] != y + 1:
            parts.append(str(start) if start == y else f"{start}-{y}")
            start = None
    return ", ".join(parts)


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------

def style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)


def plot_top_values(field: str, dataset: str, summary: pd.DataFrame, n: int) -> None:
    label = FIELDS[field][3]
    s = summary.iloc[::-1]  # most common at the top
    fig, ax = plt.subplots(figsize=(6.4, 0.26 * len(s) + 1.2), dpi=120)
    y = np.arange(len(s))
    ax.barh(y, s["share_pct"], height=0.72, color=BAR_COLOR)
    ax.set_yticks(y, s["value"])
    x_max = s["share_pct"].max()
    for yi, (pct, cnt) in enumerate(zip(s["share_pct"], s["count"])):
        ax.text(pct + 0.01 * x_max, yi, f"{pct:.1f}%  ({cnt:,})", va="center",
                fontsize=7, color=TEXT_COLOR)
    ax.set_xlim(0, x_max * 1.25)
    ax.set_ylim(-0.6, len(s) - 0.4)
    ax.set_xlabel("% of rows", color=TEXT_COLOR, fontsize=9)
    ax.set_ylabel(field, color=TEXT_COLOR, fontsize=9)
    ax.xaxis.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    style_axes(ax)
    top_share = s["share_pct"].sum()
    ax.set_title(f"{label}: {len(s)} most common values ({dataset}, n={n:,})\n"
                 f"together {top_share:.1f}% of rows", fontsize=10, color=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / f"{field}_top_values_{dataset}.png")
    plt.close(fig)


def plot_by_year(field: str, dataset: str, summary: pd.DataFrame,
                 shares: pd.DataFrame) -> None:
    label, year_col = FIELDS[field][3], FIELDS[field][0]
    top = summary.head(TOP_BY_YEAR)
    years = sorted(shares["year"].unique())
    ncols = 4
    nrows = int(np.ceil(len(top) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.4 * nrows + 0.8), dpi=110,
                             squeeze=False)
    for ax, row in zip(axes.flat, top.itertuples()):
        sv = shares[shares["value"] == row.value].set_index("year").reindex(years)
        partial = (sv["n_year"] < MIN_YEAR_ROWS).to_numpy()
        colors = [("#a9c1e3" if p else BAR_COLOR) for p in partial]
        ax.bar(years, sv["share_pct"], width=0.8, color=colors)
        ax.axhline(row.share_pct, color=REF_COLOR, linestyle="--", linewidth=1)
        ax.set_title(f"{row.value}  (overall {row.share_pct:.1f}%)", fontsize=9,
                     color=TEXT_COLOR)
        ax.set_ylim(0, max(sv["share_pct"].max(), row.share_pct) * 1.12)
        ax.set_xticks([y for y in years if y % 4 == 0])
        ax.yaxis.grid(True, color="#e5e5e5", linewidth=0.8)
        ax.set_axisbelow(True)
        style_axes(ax)
    for ax in list(axes.flat)[len(top):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("% of the year's claims", fontsize=8, color=TEXT_COLOR)
    year_name = "reported" if year_col == "DateReported" else "accident"
    fig.suptitle(
        f"{label}: share of claims at each of the {len(top)} most common values, "
        f"by {year_name} year ({dataset})\n"
        f"Dashed line = overall share. Each panel has its own y-axis. "
        f"Pale bars = years with fewer than {MIN_YEAR_ROWS} claims.",
        fontsize=10, color=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / f"{field}_top_values_by_year_{dataset}.png")
    plt.close(fig)


# --------------------------------------------------------------------------

def main() -> None:
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    summaries, by_year = [], []
    for dataset in DATASETS:
        df = load(dataset)
        for field in FIELDS:
            counts = df[f"{field}_units"].value_counts()
            top_values = [int(v) for v in counts.index[:TOP_N]]
            shares = year_shares(df, field, top_values)
            rows = []
            for rank, v in enumerate(top_values, start=1):
                row = value_metrics(df, field, dataset, v, counts,
                                    shares[shares["value_units"] == v])
                rows.append({"rank": rank, **row})
            summary = pd.DataFrame(rows)
            shares["value"] = [fmt_value(field, v) for v in shares["value_units"]]
            shares.insert(0, "dataset", dataset)
            shares.insert(0, "field", field)

            plot_top_values(field, dataset, summary, len(df))
            plot_by_year(field, dataset, summary, shares)
            summaries.append(summary)
            by_year.append(shares.drop(columns="value_units"))

    summary_all = pd.concat(summaries, ignore_index=True)
    lead = ["field", "dataset", "rank", "value"]
    summary_all = summary_all[lead + [c for c in summary_all.columns if c not in lead]]
    summary_all.to_csv(SUMMARY_CSV, index=False, float_format="%.4f")
    by_year_all = pd.concat(by_year, ignore_index=True)
    by_year_all = by_year_all[["field", "dataset", "value", "year", "n_year",
                               "count", "share_pct"]]
    by_year_all.to_csv(BY_YEAR_CSV, index=False, float_format="%.4f")

    print(f"Wrote {SUMMARY_CSV}")
    print(f"Wrote {BY_YEAR_CSV}")
    print(f"Wrote {len(list(VISUALS_DIR.glob('*.png')))} plots to {VISUALS_DIR}")


if __name__ == "__main__":
    main()
