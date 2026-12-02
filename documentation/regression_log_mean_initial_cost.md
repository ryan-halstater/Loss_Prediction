# Regression: Trend in the Log Mean Initial Claim Cost

Goal: estimate the yearly trend in the **unadjusted** initial claim cost in the training data (`input_data/train.csv`) by regressing the log of each year's mean initial cost on the number of years since 1988.

The model is fitted by ordinary least squares:

> ln(mean initial cost in year *t*) = β₀ + β₁ · (*t* − 1988) + ε

- **Response:** the natural log of the yearly mean `InitialIncurredCalimsCost`, from `exploration_code/initial_cost_by_year.csv` (see `initial_cost_by_year.md`). Years are report years.
- **Predictor:** years since 1988, so 1988 = 0 and 2005 = 17.
- **Data:** 18 yearly means, 1988–2005. 2006 is left out because it is a partial year (242 claims, January–September), the same as for the geometric means.
- **Script:** `exploration_code/regression_log_mean_initial_cost.py`, using numpy and scipy. Its output is in three CSVs in `exploration_code/`: `regression_log_mean_initial_cost_coefficients.csv`, `regression_log_mean_initial_cost_fit_stats.csv` and `regression_log_mean_initial_cost_residuals.csv`. The plots are in `exploration_code/exploration_visuals/regression_log_mean_initial_cost/`.
- **Check:** the estimates and standard errors match `scipy.stats.linregress`.
- **Maintenance:** this markdown was written from the script's output, so update it if the data changes.

## Coefficient estimates

| Term | Estimate | Standard error | t value | p-value | 95% CI |
|---|---|---|---|---|---|
| Intercept (β₀) | 7.8093 | 0.0755 | 103.39 | 4.9 × 10⁻²⁴ | 7.6491 to 7.9694 |
| **Years since 1988 (β₁)** | **0.1127** | **0.0076** | 14.86 | 8.8 × 10⁻¹¹ | 0.0966 to 0.1288 |

| Fit statistic | Value |
|---|---|
| Observations (years) | 18 (16 residual degrees of freedom) |
| R² | 0.9324 |
| Adjusted R² | 0.9282 |
| Residual standard error | 0.1670 (on the natural-log scale) |
| Durbin–Watson | 0.881 |
| Shapiro–Wilk test of residuals | W = 0.935, p = 0.240 |
| Largest Cook's distance | 0.803 (1988) |

### Interpretation

- **Slope:** each additional year multiplies the mean initial cost by e^0.1127 = 1.119. That is an estimated **11.9% growth per year**, with a 95% CI of 10.1% to 13.7%. These are `exp(slope) − 1` and `exp(CI bounds) − 1`, from the third row of the coefficients CSV.
- **Intercept:** the fitted 1988 mean is e^7.8093 ≈ 2,463. The observed 1988 mean is 3,573, well above the line.
- **Comparison with the earlier growth figure:** the geometric-mean figure in `initial_cost_by_year.md` was 10.0% a year, but it depends only on the 1988 and 2005 means. The regression uses all 18 years. Because 1988 sits high above the line, starting from 1988 understates the growth. The regression estimate is the more robust trend figure.
- **Against inflation:** both figures are far above the 3.05% a year growth in Australian CPI over the same period.

## Residual analysis

The three largest standardized residuals are labelled with their years. In the leverage plot, the labels mark the three largest Cook's distances.

| | |
|---|---|
| <img src="../exploration_code/exploration_visuals/regression_log_mean_initial_cost/fitted_line.png" width="400"> | <img src="../exploration_code/exploration_visuals/regression_log_mean_initial_cost/residuals_vs_fitted.png" width="400"> |
| <img src="../exploration_code/exploration_visuals/regression_log_mean_initial_cost/normal_qq.png" width="400"> | <img src="../exploration_code/exploration_visuals/regression_log_mean_initial_cost/scale_location.png" width="400"> |
| <img src="../exploration_code/exploration_visuals/regression_log_mean_initial_cost/residuals_vs_leverage.png" width="400"> | <img src="../exploration_code/exploration_visuals/regression_log_mean_initial_cost/residuals_vs_year.png" width="400"> |

What the plots show:

- **Linearity (fitted line, residuals vs fitted):** a straight line on the log scale fits well (R² = 0.93), but the residuals are not random scatter. They form runs: negative in 1990–1992, positive in 1993–1994, negative in 1995–1999 and mostly positive from 2000. This matches the step-like jumps in reserve levels described in `initial_cost_by_year.md`. A smooth trend is a simplification of a staircase.
- **Normality (Q-Q):** the points follow the reference line apart from 1988 (standardized residual 2.50). The Shapiro–Wilk test does not reject normality (p = 0.24), though with 18 points it has little power to.
- **Constant variance (scale-location):** there is no clear funnel shape. The highest point is 1988, and otherwise the spread is similar across the range.
- **Influence (residuals vs leverage):** 1988 has the highest leverage, together with 2005, being at the end of the range, and the largest residual. Its Cook's distance of 0.80 sits just below the 1.0 rule of thumb for an influential point. It pulls the intercept up and the slope down, so dropping it would make the slope steeper.
- **Independence (residuals vs year):** the Durbin–Watson statistic is **0.88**. That is below the 5% lower critical bound (about 1.16 for 18 observations and one predictor), so the residuals are **positively autocorrelated**: a year above the trend tends to be followed by another year above it.

### Caveat on the standard error

Ordinary least squares assumes independent errors. With positive autocorrelation, the standard error of **0.0076** for the slope is probably **too small**, and the confidence interval too narrow. The slope estimate itself is still unbiased. If the uncertainty matters, for example when using this trend to project costs forward, re-estimate it in a way that accounts for autocorrelation: Newey–West (HAC) standard errors, or a regression with AR(1) errors.
