# Regression: Trend in the Log Mean Initial Claim Cost, Standard Reserves Removed

Goal: repeat `regression_log_mean_initial_cost.md` without the claims whose initial cost is a **standard reserve** (a default initial estimate), and see how the estimated yearly trend in the **unadjusted** initial claim cost changes.

The model is unchanged, fitted by ordinary least squares:

> ln(mean initial cost in year *t*) = β₀ + β₁ · (*t* − 1988) + ε

- **What was removed:** every training claim whose `InitialIncurredCalimsCost` equals a standard reserve **in use in its reported year**. The schedule comes from `standard_reserves_by_year.md`:

  | Reported years | Low reserve | High reserve |
  |---|---|---|
  | 1988–1992 | 500 | 3,500 |
  | 1993–1997 | 500 | 7,500 |
  | 1998–2000 | 500 | 10,000 |
  | 2001 | 500 | 9,500, 10,000 |
  | 2002–2005 | 1,000, 1,500 | 9,500, 10,000 |

  A value is only dropped in the years it was a reserve. For example, 10,000 in 1993 and 500 in 2003 are kept. This drops **19,064 of 54,000** claims (35%) and keeps **34,936**. In 1988–2005, 18,949 are dropped and 34,809 kept. The yearly counts match `exploration_code/standard_reserves_by_year.csv` exactly.
- **Response:** the natural log of the yearly mean `InitialIncurredCalimsCost` of the claims kept. Years are report years (year of `DateReported`).
- **Predictor:** years since 1988, so 1988 = 0 and 2005 = 17.
- **Data:** 18 yearly means, 1988–2005. 2006 is left out because it is a partial year (127 claims kept, January–September).
- **Script:** `exploration_code/regression_log_mean_initial_cost_no_standard_reserves.py`, a copy of `regression_log_mean_initial_cost.py`.
  - The only change to the analysis is the filter. The reserve schedule is copied from `standard_reserves_by_year.py` into the script, so the two must be kept in step.
  - The yearly means are computed directly from `input_data/train.csv`, so no other script needs to be run first.
  - Its output is in three CSVs in `exploration_code/`: `regression_log_mean_initial_cost_no_standard_reserves_coefficients.csv`, `..._fit_stats.csv` and `..._residuals.csv`. The residuals CSV also has, for each year, the reserve values dropped, the claims kept and dropped, and the mean of the claims kept and of all claims.
  - The plots are in `exploration_code/exploration_visuals/regr_log_mean_cost_nosr/`. The short folder name keeps the image paths under Windows' 260-character path limit.
- **Check:** the estimates and standard errors match `scipy.stats.linregress`.
- **Maintenance:** this markdown was written from the script's output, so update it if the data changes. Three things here were computed separately from the script's CSVs and are not in its output: the refit without 1988, the Newey–West standard errors, and the mean of the dropped claims.

## Coefficient estimates

| Term | Estimate | Standard error | t value | p-value | 95% CI |
|---|---|---|---|---|---|
| Intercept (β₀) | 7.7236 | 0.1157 | 66.75 | 5.3 × 10⁻²¹ | 7.4783 to 7.9689 |
| **Years since 1988 (β₁)** | **0.1492** | **0.0116** | 12.84 | 7.7 × 10⁻¹⁰ | 0.1245 to 0.1738 |

### Compared with all claims

| | Standard reserves removed | All claims (original) |
|---|---|---|
| Slope β₁ (SE) | **0.1492** (0.0116) | 0.1127 (0.0076) |
| Implied annual growth, exp(β₁) − 1 | **16.1%** | 11.9% |
| 95% CI for annual growth | 13.3% to 19.0% | 10.1% to 13.7% |
| Intercept β₀ (fitted 1988 mean) | 7.7236 (2,261) | 7.8093 (2,463) |
| Observed 1988 mean | 3,829 | 3,573 |
| R² / adjusted R² | **0.9115** / 0.9060 | 0.9324 / 0.9282 |
| Residual standard error (log scale) | **0.2558** | 0.1670 |
| Durbin–Watson | **0.500** | 0.881 |
| Shapiro–Wilk test of residuals | W = 0.952, p = 0.453 | W = 0.935, p = 0.240 |
| Largest Cook's distance | 0.686 (1988) | 0.803 (1988) |
| Endpoint growth, (2005 mean ÷ 1988 mean)^(1/17) | 12.9% | 10.0% |

### Interpretation

- **The trend is much steeper.** Without the standard reserves, each additional year multiplies the mean initial cost by e^0.1492 = 1.161. That is an estimated **16.1% growth per year** (95% CI 13.3% to 19.0%), 4.2 percentage points above the all-claims estimate. The two confidence intervals do not overlap. They come from overlapping data, so this is not a formal test of the difference.
- **But the straight line fits worse.** R² falls from 0.93 to 0.91, the residual standard error rises from 0.167 to 0.256, and the Durbin–Watson statistic falls from 0.88 to 0.50. Removing the reserves does not smooth the series. It adds a pronounced dip in 1995–1997 (see below).
- **Why the trend steepens: the dropped claims are cheap in the later years, not in the early ones.** For each year, compare the mean of the dropped reserve claims with the mean of all claims:

  | Reported years | Share of claims dropped | Mean of dropped claims | Mean of all claims | Mean of claims kept ÷ all claims |
  |---|---|---|---|---|
  | 1988–1992 | 20–28% | 2,220–2,560 | 2,630–3,640 | 1.05–1.11 |
  | 1993–1997 | 23–28% | 4,250–5,850 | 4,510–5,610 | **0.96–1.07** |
  | 1998 | 43% | 5,550 | 6,880 | 1.15 |
  | 1999–2005 | 41–57% | 3,350–4,350 | 7,480–18,050 | **1.47–1.94** |

  - **1988–1992:** the high reserve (3,500) is near the year's mean and the low reserve (500) is far below it. Removing both raises the mean by 5–11%.
  - **1993–1997:** the high reserve (7,500) is *above* the year's mean. It offsets the low reserve, so removing both barely moves the mean, and in 1994–1995 lowers it.
  - **From 1998:** the share of reserve claims doubles (to 41–57%), and the reserves (500 or 1,000/1,500 low, 9,500/10,000 high) are now *well below* the year's mean. Removing them raises the mean by 15% in 1998, and by half to almost double from 1999.

  The filter therefore raises the late years much more than the early ones, which tilts the line upward. It is not a uniform correction.
- **Intercept:** the fitted 1988 mean is e^7.7236 ≈ 2,261, far below the observed 3,829. 1988 remains the worst-fitting year.
- **Against the endpoint figure:** growth computed from the 1988 and 2005 means alone is 12.9% a year. As before, it is lower than the regression figure because 1988 sits high above the line.
- **Against inflation:** Australian CPI grew about 3.05% a year over the same period. The trend is therefore about 12.7% a year above general inflation (1.161 ÷ 1.0305 = 1.127), compared with 8.6% for all claims.

## Residual analysis

The three largest standardized residuals are labelled with their years. In the leverage plot, the labels mark the three largest Cook's distances. 1989 and 2004 have the same leverage and almost the same standardized residual (1.105 and 1.104), so their labels overlap.

| | |
|---|---|
| <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nosr/fitted_line.png" width="400"> | <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nosr/residuals_vs_fitted.png" width="400"> |
| <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nosr/normal_qq.png" width="400"> | <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nosr/scale_location.png" width="400"> |
| <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nosr/residuals_vs_leverage.png" width="400"> | <img src="../exploration_code/exploration_visuals/regr_log_mean_cost_nosr/residuals_vs_year.png" width="400"> |

Residuals by year (log scale), with the original fit's residuals for comparison:

| Year | Reserves dropped | Claims kept (dropped) | Mean of claims kept | Residual | Original residual | Standardized residual | Cook's distance |
|---|---|---|---|---|---|---|---|
| 1988 | 500, 3,500 | 2,212 (558) | 3,829 | **+0.527** | +0.372 | **2.31** | **0.686** |
| 1989 | 500, 3,500 | 2,215 (764) | 3,395 | +0.257 | +0.120 | 1.10 | 0.127 |
| 1990 | 500, 3,500 | 2,212 (748) | 2,774 | −0.094 | −0.158 | −0.40 | 0.013 |
| 1991 | 500, 3,500 | 2,167 (844) | 3,299 | −0.070 | −0.137 | −0.29 | 0.006 |
| 1992 | 500, 3,500 | 2,253 (761) | 4,039 | −0.016 | −0.059 | −0.07 | 0.000 |
| 1993 | 500, 7,500 | 2,248 (704) | 4,761 | −0.001 | +0.088 | −0.01 | 0.000 |
| 1994 | 500, 7,500 | 2,198 (722) | 5,534 | +0.000 | +0.147 | 0.00 | 0.000 |
| 1995 | 500, 7,500 | 2,158 (831) | 4,309 | **−0.399** | −0.185 | −1.61 | 0.083 |
| 1996 | 500, 7,500 | 2,332 (697) | 5,043 | **−0.391** | −0.210 | −1.57 | 0.074 |
| 1997 | 500, 7,500 | 2,267 (754) | 5,784 | **−0.403** | −0.229 | −1.62 | 0.078 |
| 1998 | 500, 10,000 | 1,730 (1,299) | 7,880 | −0.243 | −0.100 | −0.98 | 0.031 |
| 1999 | 500, 10,000 | 1,345 (1,567) | 11,179 | −0.043 | −0.129 | −0.17 | 0.001 |
| 2000 | 500, 10,000 | 1,520 (1,475) | 15,857 | +0.158 | +0.057 | 0.64 | 0.018 |
| 2001 | 500, 9,500, 10,000 | 1,800 (1,252) | 18,131 | +0.143 | +0.143 | 0.59 | 0.019 |
| 2002 | 1,000, 1,500, 9,500, 10,000 | 1,709 (1,369) | 19,986 | +0.091 | +0.088 | 0.38 | 0.010 |
| 2003 | 1,000, 1,500, 9,500, 10,000 | 1,291 (1,679) | 25,255 | +0.176 | −0.025 | 0.74 | 0.046 |
| 2004 | 1,000, 1,500, 9,500, 10,000 | 1,492 (1,562) | 31,800 | +0.257 | +0.144 | 1.10 | 0.126 |
| 2005 | 1,000, 1,500, 9,500, 10,000 | 1,660 (1,363) | 30,113 | +0.053 | +0.075 | 0.23 | 0.007 |

What the plots show:

- **Linearity (fitted line, residuals vs fitted, residuals vs year):** the residuals form three clear blocks rather than random scatter:
  - **1988–1989** above the line;
  - **1990–1994** within 0.10 of it;
  - **1995–1998** 0.24–0.40 below it, a 33% shortfall for 1995–1997;
  - **2000–2004** above it.

  The jump between the blocks lines up with the reserve schedule. The 1995 mean of the claims kept (4,309) is 22% *below* 1994's (5,534). The all-claims mean also fell in 1995, but the reserve filter deepens the drop, because 7,500 reserves made up 18% of 1995 claims. Then the mean of the claims kept rises steeply in 1998–2000, from 7,880 to 15,857 in two years. That is much faster than the all-claims mean (6,879 to 10,089), because the share of claims at the 500 low reserve jumps from 12% in 1997 to 20–32%. Over these years the means of the claims kept are a series with breaks, not a smooth trend.
- **Normality (Q-Q):** the points follow the reference line reasonably well. 1988 (2.31) is the highest, and 1995–1997 form a cluster at the bottom. The Shapiro–Wilk test does not reject normality (p = 0.45), with the usual caveat that 18 points give little power.
- **Constant variance (scale-location):** there is no steady funnel. Large residuals appear at both the low end (1988) and in the middle (1995–1997), while 1992–1994 have almost none. The pattern reflects the blocks above rather than changing variance.
- **Influence (residuals vs leverage):** no point reaches the Cook's distance 1.0 rule of thumb. 1988 is the most influential (0.69), followed by 1989 and 2004 (0.13). As a side check, refitting without 1988 (17 years, 1989–2005) gives:

  | | Standard reserves removed | All claims |
  |---|---|---|
  | Slope without 1988 (SE) | 0.1608 (0.0107) | 0.1209 (0.0067) |
  | Annual growth without 1988 (95% CI) | **17.4%** (14.8% to 20.2%) | 12.9% (11.3% to 14.5%) |
  | R² without 1988 | 0.938 | 0.956 |

  1988 pulls the growth estimate down by about 1.3 percentage points.
- **Independence (residuals vs year):** the Durbin–Watson statistic is **0.50**, far below the 5% lower critical bound (about 1.16 for 18 observations and one predictor). The residuals are **strongly positively autocorrelated**, more than with all claims (0.88). The block pattern above is the cause.

### Caveat on the standard error

With autocorrelation this strong, the OLS standard error of **0.0116** for the slope is too small. As a side check, Newey–West (HAC) standard errors, with a Bartlett kernel, 2 lags and an n/(n−k) small-sample correction:

| | Standard reserves removed | All claims |
|---|---|---|
| OLS standard error of slope | 0.0116 | 0.0076 |
| Newey–West standard error of slope (2 lags) | 0.0149 (1.28 × OLS) | 0.0092 (1.21 × OLS) |
| 95% CI for annual growth, Newey–West | **12.5% to 19.8%** | 9.8% to 14.1% |

With 1 or 3 lags the Newey–West SE is 0.0144 or 0.0151. With only 18 points the HAC estimate is itself imprecise, and with residuals in long blocks even it may understate the uncertainty. The growth figure is best read as "roughly 13–20% a year", with 16% as the central estimate.

## What this means

- **Removing the standard reserves does not give a cleaner trend.** The reserves are not random noise around the mean. They are a large, changing block of the claims (20–28% of each year to 1997, 41–57% from 1998), and their values move relative to the typical claim. Dropping them changes the yearly means by −4% to +94%, depending on the year's reserve values, so the trend of the claims kept partly reflects the reserve schedule itself.
- **The claims kept are those the insurer estimated individually.** If reserves were mainly given to claims that were small or uncertain when reported, the claims kept lean toward larger, better-documented claims. They lean further that way from 1998, when far more claims got a reserve. Part of the 16.1% therefore comes from that change in mix, not from rising costs.
- **16.1% is the trend for individually estimated claims; 11.9% is the trend for the portfolio as recorded.** Neither isolates "pure" cost inflation. For a claim-level model, the more useful step is to flag reserve claims (an indicator for "initial cost equals that year's reserve", or the low/high bucket from `standard_reserves_by_year.md`) and let the model learn their relationship with the ultimate cost, rather than dropping them. The same reserve values and shares appear in the test data (see `standard_reserves_by_year.md`), so the flag can be built for both datasets.
