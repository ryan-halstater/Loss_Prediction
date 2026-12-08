# Regression: Trend in the Log Mean Initial Claim Cost, Placeholder Wages Removed

Goal: repeat `regression_log_mean_initial_cost.md` without the claims whose weekly wage is a placeholder, and see how the estimated yearly trend in the **unadjusted** initial claim cost changes.

The model is unchanged, fitted by ordinary least squares:

> ln(mean initial cost in year *t*) = β₀ + β₁ · (*t* − 1988) + ε

- **What was removed:** every training claim with `WeeklyWages` exactly equal to **1.00, 200.00 or 500.00**. `common_values_imputation.md` found that these are placeholders rather than real wages. This drops **16,765 of 54,000** claims (31%). **37,235** claims remain, 37,077 of them in the years used.
- **Response:** the natural log of the yearly mean `InitialIncurredCalimsCost` of the claims kept. Years are report years (year of `DateReported`). The yearly means are the same as in `initial_cost_by_year_no_placeholder_wages.md`.
- **Predictor:** years since 1988, so 1988 = 0 and 2005 = 17.
- **Data:** 18 yearly means, 1988–2005. 2006 is left out because it is a partial year (158 claims kept, January–September).
- **Script:** `exploration_code/regression_log_mean_initial_cost_no_placeholder_wages.py`, a copy of `regression_log_mean_initial_cost.py`. The only change to the analysis is the filter. The copy computes the yearly means directly from `input_data/train.csv`, so it does not need another script to be run first. Its output is in three CSVs in `exploration_code/`: `regression_log_mean_initial_cost_no_placeholder_wages_coefficients.csv`, `..._fit_stats.csv` and `..._residuals.csv`. The residuals CSV also has each year's claims kept, claims dropped and mean cost. The plots are in `exploration_code/exploration_visuals/regr_log_mean_cost_nopw/`. The short folder name keeps the image paths under Windows' 260-character path limit.
- **Check:** the estimates and standard errors match `scipy.stats.linregress`.
- **Maintenance:** this markdown was written from the script's output, so update it if the data changes. The two side checks below (refit without 1988, and Newey–West standard errors) were computed separately from the residuals CSVs. They are not in the script's output.

## Coefficient estimates

| Term | Estimate | Standard error | t value | p-value | 95% CI |
|---|---|---|---|---|---|
| Intercept (β₀) | 7.7946 | 0.0658 | 118.54 | 5.5 × 10⁻²⁵ | 7.6552 to 7.9340 |
| **Years since 1988 (β₁)** | **0.1349** | **0.0066** | 20.43 | 6.9 × 10⁻¹³ | 0.1209 to 0.1489 |

### Compared with all claims

| | Placeholder wages removed | All claims (original) |
|---|---|---|
| Slope β₁ (SE) | **0.1349** (0.0066) | 0.1127 (0.0076) |
| Implied annual growth, exp(β₁) − 1 | **14.4%** | 11.9% |
| 95% CI for annual growth | 12.9% to 16.1% | 10.1% to 13.7% |
| Intercept β₀ (fitted 1988 mean) | 7.7946 (2,427) | 7.8093 (2,463) |
| Observed 1988 mean | 3,559 | 3,573 |
| R² / adjusted R² | **0.9631** / 0.9608 | 0.9324 / 0.9282 |
| Residual standard error (log scale) | 0.1453 | 0.1670 |
| Durbin–Watson | 0.909 | 0.881 |
| Shapiro–Wilk test of residuals | W = 0.935, p = 0.235 | W = 0.935, p = 0.240 |
| Largest Cook's distance | **1.122 (1988)** | 0.803 (1988) |
| Geometric-mean growth, 1988 to 2005 only | 11.5% | 10.0% |

### Interpretation

- **The trend is steeper.** Without the placeholder-wage claims, each additional year multiplies the mean initial cost by e^0.1349 = 1.144, an estimated **14.4% growth per year** (95% CI 12.9% to 16.1%). This is 2.5 percentage points above the all-claims estimate. The two confidence intervals barely overlap (12.9% vs. 13.7% at the edges). They come from overlapping data, so this is not a formal test of the difference. The cause is the same composition effect described in `initial_cost_by_year_no_placeholder_wages.md`:
  - the placeholder-wage claims are cheap (median initial cost 1,000, against 3,100 for the claims kept);
  - they make up under 10% of most years before 1995, but 38–57% of the claims in 1995–2001 and 29–38% from 2002.

  Removing them lifts the later years' means much more than the early years', which tilts the line upward.
- **The straight line fits better.** R² rises from 0.93 to 0.96 and the residual standard error falls from 0.167 to 0.145. Most of the improvement is in 1995–1999. With all claims, those years sat 0.10–0.23 below the line, because the 200.00 placeholder was most common then. Now they are within 0.11 of it (see the residual table below). Part of the original "staircase" pattern therefore came from the changing share of placeholder claims, not only from changes in reserve levels.
- **Intercept:** the fitted 1988 mean is e^7.7946 ≈ 2,427, still far below the observed 3,559. 1988 remains the worst-fitting year.
- **Against the geometric-mean figure:** `initial_cost_by_year_no_placeholder_wages.md` gives 11.5% a year from the 1988 and 2005 means alone. As with all claims, the endpoint figure is lower because 1988 sits high above the line. The regression uses all 18 years and is the more robust trend figure.
- **Against inflation:** Australian CPI grew about 3.05% a year over the same period. The trend is therefore about 11.1% a year above general inflation (1.144 ÷ 1.0305 = 1.111), compared with 8.6% for all claims.

## Residual analysis

The three largest standardized residuals are labelled with their years. In the leverage plot, the labels mark the three largest Cook's distances.

| | |
|---|---|
| <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nopw/fitted_line.png" width="400"> | <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nopw/residuals_vs_fitted.png" width="400"> |
| <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nopw/normal_qq.png" width="400"> | <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nopw/scale_location.png" width="400"> |
| <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nopw/residuals_vs_leverage.png" width="400"> | <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nopw/residuals_vs_year.png" width="400"> |

Residuals by year (log scale), with the original fit's residuals for comparison:

| Year | Claims kept (dropped) | Residual | Original residual | Standardized residual | Cook's distance |
|---|---|---|---|---|---|
| 1988 | 2,698 (72) | **+0.383** | +0.372 | **2.95** | **1.122** |
| 1989 | 2,688 (291) | +0.107 | +0.120 | 0.81 | 0.067 |
| 1990 | 2,137 (823) | −0.201 | −0.158 | −1.49 | 0.185 |
| 1991 | 2,424 (587) | −0.174 | −0.137 | −1.28 | 0.109 |
| 1992 | 2,820 (194) | −0.136 | −0.059 | −0.98 | 0.052 |
| 1993 | 2,770 (182) | −0.019 | +0.088 | −0.14 | 0.001 |
| 1994 | 2,649 (271) | +0.029 | +0.147 | 0.20 | 0.002 |
| 1995 | 1,855 (1,134) | −0.079 | −0.185 | −0.56 | 0.010 |
| 1996 | 1,637 (1,392) | −0.094 | −0.210 | −0.66 | 0.013 |
| 1997 | 1,580 (1,441) | −0.110 | −0.229 | −0.78 | 0.018 |
| 1998 | 1,513 (1,516) | +0.024 | −0.100 | 0.17 | 0.001 |
| 1999 | 1,383 (1,529) | −0.046 | −0.129 | −0.32 | 0.004 |
| 2000 | 1,282 (1,713) | +0.146 | +0.057 | 1.05 | 0.048 |
| 2001 | 1,613 (1,439) | +0.155 | +0.143 | 1.12 | 0.068 |
| 2002 | 1,907 (1,171) | +0.075 | +0.088 | 0.55 | 0.020 |
| 2003 | 1,916 (1,054) | −0.052 | −0.025 | −0.39 | 0.013 |
| 2004 | 2,054 (1,000) | +0.053 | +0.144 | 0.40 | 0.017 |
| 2005 | 2,151 (872) | −0.062 | +0.075 | −0.48 | 0.029 |

What the plots show:

- **Linearity (fitted line, residuals vs fitted):** from 1993 on, the points stay close to the line: every residual is within ±0.16, and the signs alternate more than before. The main departure is now at the start. 1988 sits well above the line, and 1990–1992 sit below it. Average costs were roughly flat from 1988 to 1992 (2,600–3,640) and only began rising steadily in 1993. A single straight line through 1988 understates that later rise.
- **Normality (Q-Q):** the points follow the reference line except for 1988, whose standardized residual (2.95) is now further out than before (2.50). The Shapiro–Wilk test does not reject normality (p = 0.235), though with 18 points it has little power to. Without 1988 there would be no sign of non-normality.
- **Constant variance (scale-location):** the residuals are larger at the low fitted values, 1988–1991, than elsewhere. This reflects the poor fit at the start of the period rather than a funnel that widens or narrows across the range. Excluding those years, the spread is fairly even.
- **Influence (residuals vs leverage):** **1988 is now an influential point.** Its Cook's distance is 1.12, above the 1.0 rule of thumb (0.80 with all claims). It combines the highest leverage (0.205, shared with 2005) with the largest residual. No other year has a Cook's distance above 0.19. As a side check, refitting without 1988 (17 years, 1989–2005) gives:

  | | Placeholder wages removed | All claims |
  |---|---|---|
  | Slope without 1988 (SE) | 0.1434 (0.0050) | 0.1209 (0.0067) |
  | Annual growth without 1988 (95% CI) | **15.4%** (14.2% to 16.7%) | 12.9% (11.3% to 14.5%) |
  | R² without 1988 | 0.982 | 0.956 |

  So 1988 pulls the growth estimate down by about one percentage point. Why 1988 is high is not established. One possibility: `common_values_imputation.md` shows a reserve of 10,000 on 4.5% of 1988 claims, against about 1% in 1989–1996, and the 1988 density has a third bump near 9,500. Whether to keep 1988 is a judgement call. Its effect should be reported either way.
- **Independence (residuals vs year):** the Durbin–Watson statistic is **0.91**. It is still below the 5% lower critical bound (about 1.16 for 18 observations and one predictor), so the residuals remain **positively autocorrelated**. Runs of same-sign residuals: 1990–1993 and 1995–1997 negative, 2000–2002 positive.

### Caveat on the standard error

As with all claims, positive autocorrelation means the OLS standard error of **0.0066** for the slope is probably **too small**. As a side check, Newey–West (HAC) standard errors, with a Bartlett kernel, 2 lags and an n/(n−k) small-sample correction:

| | Placeholder wages removed | All claims |
|---|---|---|
| OLS standard error of slope | 0.0066 | 0.0076 |
| Newey–West standard error of slope (2 lags) | 0.0092 (1.40 × OLS) | 0.0092 (1.21 × OLS) |
| 95% CI for annual growth, Newey–West | **12.2% to 16.7%** | 9.8% to 14.1% |

With 1 or 3 lags the Newey–West SE is 0.0096 or 0.0085, so the conclusion does not depend on the lag choice. With only 18 points the HAC estimate is itself imprecise. It is best read as "the interval is roughly 1.3–1.5 times wider than OLS suggests", not as an exact interval. The slope estimate itself is unaffected.

## Which trend to use

The two regressions answer different questions, and the data alone cannot decide between them:

- **All claims (11.9% a year)** is the trend in the average initial cost of the portfolio as it was. It mixes two things: the change in cost per claim, and the changing share of claims recorded with a placeholder wage. Those claims are cheap, and their share rose sharply from 1995.
- **Placeholder wages removed (14.4% a year)** is the trend for claims with a recorded wage. It removes the share effect, but the claims kept are not a fixed population either. The placeholder value changed from 200 to 500 in 2002, and its share differs a lot from year to year. Whatever kind of claim got a placeholder wage (possibly minor or medical-only claims, per `common_values_imputation.md`) is missing from some years far more than others.

For a claim-level model, neither figure should be used to replace the placeholder information. The placeholder is informative: it marks cheap claims, and it appears in the test data at almost the same rates (22.7% at 200.00 and 8.0% at 500.00, against 22.9% and 7.9% in training). A model is better served by a placeholder flag, together with a year or trend feature, than by dropping these rows. The steeper 14.4% figure is the better description of cost growth for claims that have a real wage, and the gap between 11.9% and 14.4% shows how much the placeholder mix distorts the all-claims trend.
