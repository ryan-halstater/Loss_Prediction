"""Linear trend in the (log) yearly mean initial claim cost, with the
placeholder weekly wages removed.

A copy of regression_log_mean_initial_cost.py. The only change to the analysis:
claims whose WeeklyWages is exactly 1.00, 200.00 or 500.00 are dropped before
the yearly means are computed. common_values_imputation.md found that these
values are placeholders rather than real wages. Every output gets the suffix
_no_placeholder_wages (plots: _nopw), so the original script's outputs are
left untouched.

Model (ordinary least squares):
    ln(mean initial cost in year t) = b0 + b1 * (t - 1988) + error

Input: input_data/train.csv. The yearly means are computed here, directly
from the claims kept, rather than read from a CSV, so this script does not
depend on any other script having been run. Claims are grouped by the year of
DateReported, as in initial_cost_by_year.py; the means match
initial_cost_by_year_no_placeholder_wages.csv. Years 1988-2005 are used; 2006
is left out because it is a partial year (158 claims kept, Jan-Sep).

Outputs (exploration_code/):
  regression_log_mean_initial_cost_no_placeholder_wages_coefficients.csv
      estimate, standard error, t, p-value and 95% CI for b0 and b1, plus the
      implied annual growth exp(b1) - 1 with its 95% CI
  regression_log_mean_initial_cost_no_placeholder_wages_fit_stats.csv
      n, R^2, adjusted R^2, residual standard error, Durbin-Watson,
      Shapiro-Wilk test of the residuals, and the number of claims dropped
  regression_log_mean_initial_cost_no_placeholder_wages_residuals.csv
      per-year claims kept and dropped, mean initial cost, fitted value,
      residual, standardized residual, leverage, Cook's D
  exploration_visuals/regr_log_mean_cost_nopw/*.png
      (nopw = no placeholder wages, kept short for Windows' path-length limit)
      fitted line, and the standard residual diagnostics: residuals vs fitted,
      normal Q-Q, scale-location, residuals vs leverage, residuals vs year

Computed with numpy/scipy (statsmodels is not required).

Run from anywhere:
    python exploration_code/regression_log_mean_initial_cost_no_placeholder_wages.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from scipy import stats

CODE_DIR = Path(__file__).resolve().parent
TRAIN_CSV = CODE_DIR.parent / "input_data" / "train.csv"
PREFIX = "regression_log_mean_initial_cost_no_placeholder_wages"
VISUALS_DIR = CODE_DIR / "exploration_visuals" / "regr_log_mean_cost_nopw"

COST = "InitialIncurredCalimsCost"  # sic: spelled this way in the data
WAGE = "WeeklyWages"
PLACEHOLDER_WAGES = [1.00, 200.00, 500.00]  # see common_values_imputation.md

BASE_YEAR = 1988
FIRST_YEAR, LAST_YEAR = 1988, 2005
COLOR = "#2f6db5"
ACCENT = "#c0392b"


def fit_ols(x: np.ndarray, y: np.ndarray) -> dict:
    X = np.column_stack([np.ones_like(x), x])
    n, p = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    fitted = X @ beta
    resid = y - fitted
    dof = n - p
    sigma2 = resid @ resid / dof
    se = np.sqrt(np.diag(xtx_inv) * sigma2)
    t_stat = beta / se
    p_val = 2 * stats.t.sf(np.abs(t_stat), dof)
    t_crit = stats.t.ppf(0.975, dof)
    leverage = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    std_resid = resid / np.sqrt(sigma2 * (1 - leverage))  # internally studentized
    cooks_d = std_resid**2 * leverage / (p * (1 - leverage))
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - resid @ resid / ss_tot
    return {
        "X": X, "beta": beta, "se": se, "t": t_stat, "p": p_val,
        "ci_low": beta - t_crit * se, "ci_high": beta + t_crit * se,
        "fitted": fitted, "resid": resid, "std_resid": std_resid,
        "leverage": leverage, "cooks_d": cooks_d, "sigma": np.sqrt(sigma2),
        "xtx_inv": xtx_inv, "t_crit": t_crit, "n": n, "p_params": p, "dof": dof,
        "r2": r2, "adj_r2": 1 - (1 - r2) * (n - 1) / dof,
        "durbin_watson": np.sum(np.diff(resid) ** 2) / (resid @ resid),
    }


def new_axes(title: str):
    fig, ax = plt.subplots(figsize=(5, 3.6), dpi=120)
    ax.set_title(title, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(VISUALS_DIR / f"{name}.png")
    plt.close(fig)


def label_points(ax, xs, ys, labels, which) -> None:
    for i in which:
        ax.annotate(str(labels[i]), (xs[i], ys[i]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")


def make_plots(years, x, y, fit) -> None:
    fitted, resid, std_resid = fit["fitted"], fit["resid"], fit["std_resid"]
    lev, cooks = fit["leverage"], fit["cooks_d"]
    top3 = np.argsort(-np.abs(std_resid))[:3]  # label the largest residuals

    # 1. Data with fitted line and 95% confidence band for the mean.
    fig, ax = new_axes("ln(mean initial cost) vs years since 1988\n"
                       "placeholder wages (1, 200, 500) removed")
    grid = np.linspace(x.min(), x.max(), 200)
    G = np.column_stack([np.ones_like(grid), grid])
    line = G @ fit["beta"]
    half = fit["t_crit"] * fit["sigma"] * np.sqrt(
        np.einsum("ij,jk,ik->i", G, fit["xtx_inv"], G))
    ax.fill_between(grid, line - half, line + half, color=COLOR, alpha=0.2,
                    label="95% CI for the mean")
    ax.plot(grid, line, color=COLOR, label="OLS fit")
    ax.scatter(x, y, color="black", s=14, zorder=3, label="Yearly mean")
    label_points(ax, x, y, years, top3)
    ax.set_xlabel(f"Years since {BASE_YEAR}")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("ln(mean initial cost)")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "fitted_line")

    # 2. Residuals vs fitted.
    fig, ax = new_axes("Residuals vs fitted")
    ax.scatter(fitted, resid, color=COLOR, s=14)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    label_points(ax, fitted, resid, years, top3)
    ax.set_xlabel("Fitted value")
    ax.set_ylabel("Residual")
    save(fig, "residuals_vs_fitted")

    # 3. Normal Q-Q of standardized residuals.
    fig, ax = new_axes("Normal Q-Q (standardized residuals)")
    (theo, ordered), (slope, intercept, _) = stats.probplot(std_resid, dist="norm")
    ax.scatter(theo, ordered, color=COLOR, s=14)
    ax.plot(theo, slope * theo + intercept, color="grey", linestyle="--", linewidth=1)
    order = np.argsort(std_resid)
    for rank, i in enumerate(order):
        if i in top3:
            ax.annotate(str(years[i]), (theo[rank], ordered[rank]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Theoretical normal quantiles")
    ax.set_ylabel("Standardized residual")
    save(fig, "normal_qq")

    # 4. Scale-location.
    fig, ax = new_axes("Scale-location")
    root = np.sqrt(np.abs(std_resid))
    ax.scatter(fitted, root, color=COLOR, s=14)
    label_points(ax, fitted, root, years, top3)
    ax.set_xlabel("Fitted value")
    ax.set_ylabel("sqrt(|standardized residual|)")
    save(fig, "scale_location")

    # 5. Residuals vs leverage with Cook's distance contours.
    fig, ax = new_axes("Residuals vs leverage")
    ax.scatter(lev, std_resid, color=COLOR, s=14)
    h = np.linspace(max(lev.min() * 0.9, 1e-3), lev.max() * 1.1, 200)
    p = fit["p_params"]
    for d, style in ((0.5, ":"), (1.0, "--")):
        bound = np.sqrt(d * p * (1 - h) / h)
        ax.plot(h, bound, color=ACCENT, linestyle=style, linewidth=1,
                label=f"Cook's D = {d}")
        ax.plot(h, -bound, color=ACCENT, linestyle=style, linewidth=1)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    label_points(ax, lev, std_resid, years, np.argsort(-cooks)[:3])
    ax.set_ylim(min(-3, std_resid.min() - 0.5), max(3, std_resid.max() + 0.5))
    ax.set_xlabel("Leverage")
    ax.set_ylabel("Standardized residual")
    save(fig, "residuals_vs_leverage")

    # 6. Residuals in time order (independence check for a time series).
    fig, ax = new_axes(f"Residuals vs year (Durbin-Watson = {fit['durbin_watson']:.2f})")
    ax.plot(years, resid, color=COLOR, marker="o", markersize=4, linewidth=1)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_xlabel("Report year")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Residual")
    save(fig, "residuals_vs_year")


def main() -> None:
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(TRAIN_CSV, usecols=["DateReported", COST, WAGE])
    raw["year"] = pd.to_datetime(raw["DateReported"], utc=True).dt.year
    is_placeholder = raw[WAGE].isin(PLACEHOLDER_WAGES)
    claims = raw.loc[~is_placeholder]
    data = (
        claims.groupby("year")[COST]
        .agg(n_claims="size", average_initial_cost="mean")
        .reset_index()
    )
    data.insert(2, "n_dropped", data["year"].map(
        raw.loc[is_placeholder].groupby("year").size()).fillna(0).astype(int))
    data = data[data["year"].between(FIRST_YEAR, LAST_YEAR)].reset_index(drop=True)
    years = data["year"].to_numpy()
    x = (years - BASE_YEAR).astype(float)
    y = np.log(data["average_initial_cost"].to_numpy())

    fit = fit_ols(x, y)

    coefs = pd.DataFrame({
        "term": ["intercept", "years_since_1988"],
        "estimate": fit["beta"], "std_error": fit["se"], "t_value": fit["t"],
        "p_value": fit["p"], "ci95_low": fit["ci_low"], "ci95_high": fit["ci_high"],
    })
    growth = {
        "term": "implied_annual_growth (exp(slope) - 1)",
        "estimate": np.expm1(fit["beta"][1]),
        "ci95_low": np.expm1(fit["ci_low"][1]),
        "ci95_high": np.expm1(fit["ci_high"][1]),
    }
    coefs = pd.concat([coefs, pd.DataFrame([growth])], ignore_index=True)
    coefs.to_csv(CODE_DIR / f"{PREFIX}_coefficients.csv", index=False)

    shapiro = stats.shapiro(fit["resid"])
    fit_stats = pd.DataFrame([
        ("n_years", fit["n"]),
        ("years_used", f"{FIRST_YEAR}-{LAST_YEAR}"),
        ("residual_df", fit["dof"]),
        ("r_squared", fit["r2"]),
        ("adj_r_squared", fit["adj_r2"]),
        ("residual_std_error", fit["sigma"]),
        ("durbin_watson", fit["durbin_watson"]),
        ("shapiro_wilk_W", shapiro.statistic),
        ("shapiro_wilk_p", shapiro.pvalue),
        ("max_cooks_distance", fit["cooks_d"].max()),
        ("max_cooks_distance_year", int(years[np.argmax(fit["cooks_d"])])),
        ("placeholder_wages_dropped", ", ".join(f"{w:.2f}" for w in PLACEHOLDER_WAGES)),
        ("claims_dropped_all_years", int(is_placeholder.sum())),
        ("claims_kept_all_years", int((~is_placeholder).sum())),
        ("claims_kept_years_used", int(data["n_claims"].sum())),
    ], columns=["statistic", "value"])
    fit_stats.to_csv(CODE_DIR / f"{PREFIX}_fit_stats.csv", index=False)

    pd.DataFrame({
        "year": years, "n_claims": data["n_claims"], "n_dropped": data["n_dropped"],
        "mean_initial_cost": data["average_initial_cost"],
        "years_since_1988": x, "ln_mean_initial_cost": y,
        "fitted": fit["fitted"], "residual": fit["resid"],
        "standardized_residual": fit["std_resid"], "leverage": fit["leverage"],
        "cooks_distance": fit["cooks_d"],
    }).to_csv(CODE_DIR / f"{PREFIX}_residuals.csv", index=False)

    make_plots(years, x, y, fit)

    print(f"Dropped {is_placeholder.sum():,} of {len(raw):,} claims with "
          f"{WAGE} in {PLACEHOLDER_WAGES}; kept {len(claims):,}")
    print(coefs.to_string(index=False))
    print(fit_stats.to_string(index=False))
    print(f"Wrote 3 CSVs to {CODE_DIR} and 6 plots to {VISUALS_DIR}")


if __name__ == "__main__":
    main()
