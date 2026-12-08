# Regression: Trend in the Log Mean Ultimate Claim Cost

Goal: estimate the yearly trend in the **unadjusted** ultimate claim cost, the prediction target, in the training data (`input_data/train.csv`). The method regresses the log of each year's mean ultimate cost on the number of years since 1988. This is the companion to `regression_log_mean_initial_cost.md`, which fits the same model to the initial cost.

The model is fitted by ordinary least squares:

> ln(mean ultimate cost in year *t*) = β₀ + β₁ · (*t* − 1988) + ε

- **Response:** the natural log of the yearly mean `UltimateIncurredClaimCost`, from `exploration_code/ultimate_cost_by_year.csv` (see `ultimate_cost_by_year.md`). Years are report years (`DateReported`), the same grouping as the initial-cost regression.
- **Predictor:** years since 1988, so 1988 = 0 and 2005 = 17.
- **Data:** 18 yearly means, 1988–2005. 2006 is left out because it is a partial year (242 claims, January–September). Its mean is also dominated by one claim of 4,027,136.
- **Script:** `exploration_code/regression_log_mean_ultimate_cost.py`. It is a copy of `regression_log_mean_initial_cost.py` with the input file, cost column, output names and plot labels changed. Nothing else differs. Its output is in three CSVs in `exploration_code/`: `regression_log_mean_ultimate_cost_coefficients.csv`, `regression_log_mean_ultimate_cost_fit_stats.csv` and `regression_log_mean_ultimate_cost_residuals.csv`. The plots are in `exploration_code/exploration_visuals/regression_log_mean_ultimate_cost/`.
- **Checks:**
  - The yearly means in the input CSV match means recomputed directly from `train.csv` (largest difference 0.00004, which is rounding).
  - The estimates, standard errors and R² match `scipy.stats.linregress`.
- **Maintenance:** this markdown was written from the script's output. Update it if the data changes.

## Coefficient estimates

| Term | Estimate | Standard error | t value | p-value | 95% CI |
|---|---|---|---|---|---|
| Intercept (β₀) | 8.4475 | 0.1049 | 80.53 | 2.6 × 10⁻²² | 8.2251 to 8.6698 |
| **Years since 1988 (β₁)** | **0.0835** | **0.0105** | 7.93 | 6.2 × 10⁻⁷ | 0.0612 to 0.1059 |

| Fit statistic | Value |
|---|---|
| Observations (years) | 18 (16 residual degrees of freedom) |
| R² | 0.7971 |
| Adjusted R² | 0.7844 |
| Residual standard error | 0.2319 (on the natural-log scale) |
| Durbin–Watson | 0.372 |
| Shapiro–Wilk test of residuals | W = 0.907, p = 0.075 |
| Largest Cook's distance | 0.270 (1988) |

### Interpretation

- **Slope:** each additional year multiplies the mean ultimate cost by e^0.0835 = 1.087. That is an estimated **8.7% growth per year**, with a 95% CI of 6.3% to 11.2%. These figures are `exp(slope) − 1` and `exp(CI bounds) − 1`, from the third row of the coefficients CSV. The CI is too narrow; see the caveat below.
- **Intercept:** the fitted 1988 mean is e^8.4475 ≈ 4,663, against an observed 6,292. The fitted 2005 mean is about 19,291, against an observed 25,804. Both end years sit well above the line, and the middle years sit below it.
- **Comparison with the earlier growth figure:** `ultimate_cost_by_year.md` reports 8.66% a year from the geometric mean of year-over-year ratios, which depends only on the 1988 and 2005 means. The regression gives almost the same figure, 8.71%. That agreement is a coincidence: 1988 and 2005 lie about equally far above the line (residuals +0.30 and +0.29), so the two effects cancel. It does not mean the line fits well.
- **Against the initial cost:** the same regression on the initial cost gave 11.9% a year (`regression_log_mean_initial_cost.md`). Ultimate cost grew about 3 percentage points a year more slowly. This matches the narrowing gap between ultimate and initial cost in `ultimate_cost_by_year.md`. Initial reserves were raised faster than final costs grew.
- **Against inflation:** Australian CPI grew 3.05% a year over the same period. The ultimate cost therefore grew about 5.5% a year faster than general inflation (1.0871 ÷ 1.0305 = 1.055).

## Residual analysis

The three largest standardized residuals are labelled with their years. In the leverage plot, the labels mark the three largest Cook's distances. 1988 and 2005 have the same leverage and almost the same residual, so their labels overlap.

| | |
|---|---|
| <img src="../exploration_code/exploration_visuals/regression_log_mean_ultimate_cost/fitted_line.png" width="400"> | <img src="../exploration_code/exploration_visuals/regression_log_mean_ultimate_cost/residuals_vs_fitted.png" width="400"> |
| <img src="../exploration_code/exploration_visuals/regression_log_mean_ultimate_cost/normal_qq.png" width="400"> | <img src="../exploration_code/exploration_visuals/regression_log_mean_ultimate_cost/scale_location.png" width="400"> |
| <img src="../exploration_code/exploration_visuals/regression_log_mean_ultimate_cost/residuals_vs_leverage.png" width="400"> | <img src="../exploration_code/exploration_visuals/regression_log_mean_ultimate_cost/residuals_vs_year.png" width="400"> |

What the plots show:

- **Linearity (fitted line, residuals vs fitted):** this is the main problem. The residuals form one large U shape: positive in 1988–1994, negative in 1995–2000 (as low as −0.40 in 1997), and positive again in 2001–2005. The data is not a steady exponential trend. It is flat, then steep:

  | Period | Slope | Annual growth | R² |
  |---|---|---|---|
  | 1988–1997 | 0.011 (SE 0.013) | 1.1% | 0.09 |
  | 1997–2005 | 0.167 (SE 0.011) | 18.2% | 0.97 |
  | 1988–2005 (this model) | 0.084 (SE 0.011) | 8.7% | 0.80 |

  The single line averages a near-zero trend and a very steep one. It understates recent growth and overstates early growth. The R² is lower than for the initial cost (0.80 against 0.93), and it is lower for this reason.
- **Normality (Q-Q):** the points broadly follow the reference line, but there is a gap between the negative cluster (1995–1999) and the rest, and the tails are short. The Shapiro–Wilk p-value of 0.075 is borderline. Both features most likely come from the U-shaped misfit rather than from heavy-tailed errors.
- **Constant variance (scale-location):** there is no funnel. The pattern rises and falls in step with the U shape, which again points to the wrong mean function, not to changing variance.
- **Influence (residuals vs leverage):** no point comes near the Cook's distance 0.5 contour. The largest values are 1988 (0.27) and 2005 (0.25). They sit at opposite ends and pull in opposite directions, so neither dominates. Dropping 1988 alone raises the growth estimate to 9.4% a year.
- **Independence (residuals vs year):** the Durbin–Watson statistic is **0.37**. That is far below the 5% lower critical bound (about 1.16 for 18 observations and one predictor). The lag-1 autocorrelation of the residuals is 0.71. This is much stronger than for the initial cost (0.88). Most of it is the U-shaped misfit appearing as autocorrelation, not autocorrelation in genuinely random year-to-year noise.

### Caveat on the standard error

Ordinary least squares assumes independent errors, so the slope standard error of **0.0105** is too small. Two standard corrections were run for comparison. Neither is in the script's output, because statsmodels is not installed; both were computed by hand with numpy.

| Method | Slope SE | 95% CI for annual growth |
|---|---|---|
| OLS (this model) | 0.0105 | 6.3% to 11.2% |
| Newey–West (HAC), 2 lags | 0.0131 | 5.7% to 11.8% |
| Regression with AR(1) errors (Prais–Winsten, ρ = 0.85) | 0.0208 | 4.0% to 13.6% |

The point estimate is stable at about 8.7% under every method. A fair summary is "about 9% a year, plausibly anywhere from 4% to 14%". The larger issue is the shape, not the standard error. If this trend is used to project costs forward, a single 1988–2005 rate is the wrong tool. A model with a break around 1997, or a trend fitted to recent years only, would describe the data far better.

## Sensitivity to how the yearly level is measured

The mean ultimate cost is pulled up by very large claims (it is 2.4 to 3.3 times the median each year). The same regression with other yearly summaries gives:

| Response | Annual growth | R² |
|---|---|---|
| ln(yearly mean), this model | 8.7% | 0.80 |
| ln(yearly median) | 8.6% | 0.71 |
| Yearly mean of ln(claim cost), i.e. ln of the geometric mean | 7.3% | 0.64 |

The mean and the median give almost the same rate, so the trend is not an artifact of a few large claims. The mean of the logs grows more slowly. The gap between ln(mean) and mean(ln) measures how spread out the claims are, so a slower-growing mean of logs means the claim distribution became more dispersed on the log scale over the period. All three summaries show the same flat-then-steep shape.
