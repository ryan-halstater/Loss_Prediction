# Engineered Variable Descriptions (v2)

Modeling goal (from `task.txt`): predict `UltimateIncurredClaimCost` for workers' compensation claims, evaluated by RMSE on a held-out set.

This document covers the columns added by `exploration_code/engineer_features_v2.py`. That script writes:
- `engineered_data/train_engineered_v2.csv` (54,000 rows): all original columns plus 15 new ones.
- `engineered_data/test_engineered_v2.csv` (36,000 rows): all original columns plus 13 new ones. `final_cost_adj` and `net_change_cost` need the target, so they aren't in the test file.

The original variables are described in `variable_descriptions.md`, and v1 in `engineered_variable_descriptions.md`.

**What changed from v1:**
- **Cost adjustment:** dollar costs are brought to 2005 dollars with the **claims-cost trend** from `regression_log_mean_initial_cost.md` (slope 0.1127 on the natural-log scale, compounded continuously, 11.93% a year), not Australian CPI.
- **Wages are not adjusted:** v1's `weekly_wages_adj` is dropped.
- **New column:** `hourly_pay`.
- **Unchanged:** `severity`, all flags, `reporting_delay`, `total_dependents` and all keyword columns are identical to v1.

How to read this table:
- **actual_range_training** and **actual_range_testing** are copied from `exploration_code/engineered_variable_ranges_v2.csv`.
- The images come from `exploration_code/exploration_visuals/visuals_adjusted_v2/`.
- `exploration_code/explore_engineered_variables.py --version v2` regenerates both. This markdown was written by hand from that output, so update it if the data changes.
- None of the new variables has missing values. `hourly_pay` uses **−1** to mark rows where hours are 0 or above 168 (65 rows in train, 35 in test). Those rows are left out of its ranges and plots.

Plot conventions:
- Continuous variables are drawn as kernel density plots. Flags, small integers and categories are drawn as bar plots of counts.
- Cost, pay and severity variables use a **log10** x-axis.
- `reporting_delay` uses log10(1 + days), because the delay can be 0.
- `net_change_cost` can be negative, so it uses sign(x) · log10(1 + |x|): negative values on the left, positive on the right.
- Categories are ordered by how often they appear in training, with `none` last. `none` means no keyword from that group appears in the description.
- Train and test plots for the same variable share the same x-axis.

| Variable name | Scientific meaning | Units | Expected range | actual_range_training | actual_range_testing | Actual distribution in training data | Actual distribution in testing data |
|---|---|---|---|---|---|---|---|
| `init_cost_adjusted` | The insurer's initial estimate brought to 2005 levels with the claims-cost trend: `InitialIncurredCalimsCost × trend_factor_2005`. The estimate is assumed to be made in the year the claim was reported. Removes the growth in claim costs over time so claims from different years can be compared. | Trend-adjusted 2005 dollars (currency not stated) | Above 0 | 1.00 to 2,238,592.19 | 1.00 to 3,034,518.67 | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/init_cost_adjusted_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/init_cost_adjusted_test.png" width="260"> |
| `final_cost_adj` | The target `UltimateIncurredClaimCost` brought to 2005 levels with the same report-year trend factor as the initial estimate. | Trend-adjusted 2005 dollars | Above 0 | 259.74 to 4,466,292.99 | N/A (not in test set) | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/final_cost_adj_train.png" width="260"> | N/A |
| `net_change_cost` | How the claim developed: `final_cost_adj − init_cost_adjusted`. Positive means the claim ended above the initial estimate (under-reserved); negative means it ended below (over-reserved). | Trend-adjusted 2005 dollars | Any real number. Negative values are expected for claims that closed below the estimate. | -2,140,918.71 to 4,425,626.56 | N/A (not in test set) | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/net_change_cost_train.png" width="260"> | N/A |
| `hourly_pay` | The worker's pay per hour: `WeeklyWages ÷ HoursWorkedPerWeek`, unadjusted. Set to **−1** when `HoursWorkedPerWeek` is 0 or above 168, which can't be divided by or is impossible. Range and plots exclude the −1 rows. | Dollars per hour (nominal) | Above 0; realistically a minimum-wage floor up to about 100 per hour | 0.0143 to 519.20 (65 rows = −1) | 0.0143 to 338.86 (35 rows = −1) | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/hourly_pay_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/hourly_pay_test.png" width="260"> |
| `severity` | `InitialIncurredCalimsCost ÷ WeeklyWages`, both unadjusted and from the same claim. Reads as how many weeks of wages the insurer first set aside. Identical to v1. | Weeks of wages | Above 0; typically about 0.5 to 100 weeks | 0.000984 to 690,000.00 | 0.000855 to 46,000.00 | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/severity_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/severity_test.png" width="260"> |
| `round_number_flag` | 1 if the unadjusted initial estimate is a multiple of 500. Marks standard reserve amounts rather than case-specific assessments. | Binary (0/1) | {0, 1} | 0 to 1 | 0 to 1 | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/round_number_flag_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/round_number_flag_test.png" width="260"> |
| `reporting_delay` | Whole days from the accident date to the report date. Late reporting is a classic sign of a more severe or disputed claim. | Days | 0 or more; mostly within a few weeks, rarely over a year | 0 to 1,095 | 0 to 1,089 | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/reporting_delay_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/reporting_delay_test.png" width="260"> |
| `part_time_hours_mismatch_flag` | 1 if the employment basis contradicts the hours: part-time (P) with 35 or more hours a week, or full-time (F) with fewer than 35. 35 hours is the Australian Bureau of Statistics full-time threshold. Points to data-entry errors or unusual work arrangements. | Binary (0/1) | {0, 1}, mostly 0 | 0 to 1 | 0 to 1 | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/part_time_hours_mismatch_flag_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/part_time_hours_mismatch_flag_test.png" width="260"> |
| `total_dependents` | `DependentChildren + DependentsOther`, not capped. Dependants affect dependency and death benefits. | Count | 0 to about 14 (sum of the two source ranges) | 0 to 9 | 0 to 8 | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/total_dependents_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/total_dependents_test.png" width="260"> |
| `body_part` | The body-part group mentioned **first** in `ClaimDescription`, taken as the primary injury site. | Categorical | One of 16 groups or `none` | {ankle, arm, back, chest_trunk, elbow, eye, finger_thumb, foot_toe, hand, head_face, hip, knee, leg, neck, none, shoulder, wrist} | {ankle, arm, back, chest_trunk, elbow, eye, finger_thumb, foot_toe, hand, head_face, hip, knee, leg, neck, none, shoulder, wrist} | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/body_part_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/body_part_test.png" width="260"> |
| `injury_type` | The most severe injury type mentioned in `ClaimDescription`, using the fixed priority order listed below, so "FRACTURE ... PAIN" gives `fracture`. | Categorical | One of 20 groups or `none` | {abrasion, amputation, bite_sting, burn, contusion, crush, dermatitis_infection, dislocation, foreign_body, fracture, hernia, inflammation_overuse, laceration, none, pain_unspecified, psychological, puncture, soft_tissue, sprain, strain, tear_rupture} | Same 21 levels as training | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/injury_type_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/injury_type_test.png" width="260"> |
| `cause` | The cause group mentioned **first** in `ClaimDescription` (how the injury happened). | Categorical | One of 11 groups or `none` | {airborne_material, animal_insect, assault_patient, caught_in_between, heat_chemical, manual_handling, none, repetitive, slip_trip_fall, struck_by_against, tool_machinery, vehicle} | Same 12 levels as training | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/cause_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/cause_test.png" width="260"> |
| `side` | Side of the body named in `ClaimDescription`. `both` means LEFT and RIGHT both appear, or BOTH or BILATERAL appears. | Categorical | {left, right, both, none} | {both, left, none, right} | {both, left, none, right} | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/side_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/side_test.png" width="260"> |
| `n_injuries` | Number of distinct body-part groups mentioned in `ClaimDescription`. Approximates multiple injuries. | Count | 0 to about 4 | 0 to 5 | 0 to 6 | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/n_injuries_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted_v2/n_injuries_test.png" width="260"> |

The engineered files also contain a helper column, `trend_factor_2005`: the multiplier from report-year dollars to 2005 levels. Its range is 0.8934 to 6.7930 in train and 0.7982 to 6.7930 in test. It is kept so you can check the adjustment or reverse it.

## Trend adjustment

- **Factor:** `trend_factor_2005 = exp(0.1127 × (2005 − year of DateReported))`, which converts `init_cost_adjusted`, `final_cost_adj` and `net_change_cost`.
- **Where 0.1127 comes from:** the slope of ln(yearly mean initial cost) on years since 1988 (`regression_log_mean_initial_cost.md`), with a standard error of 0.0076. It's compounded continuously, so each year back multiplies a cost by e^0.1127 = 1.1193 (11.93% a year).
- **What it measures:** the growth in the insurer's initial estimates, not general price inflation. Australian CPI grew only about 3.05% a year over the same period (see v1). The adjustment therefore removes the time trend in claim costs, not just inflation.
- **Wages are not adjusted:** `WeeklyWages`, `hourly_pay` and `severity` are all nominal.
- **Source:** the rate is stored as `TREND_RATE` in `engineer_features_v2.py`.

| Report year | Factor to 2005 | | Report year | Factor to 2005 |
|---|---|---|---|---|
| 1988 | 6.7930 | | 1998 | 2.2010 |
| 1989 | 6.0690 | | 1999 | 1.9664 |
| 1990 | 5.4222 | | 2000 | 1.7568 |
| 1991 | 4.8443 | | 2001 | 1.5696 |
| 1992 | 4.3280 | | 2002 | 1.4023 |
| 1993 | 3.8667 | | 2003 | 1.2528 |
| 1994 | 3.4546 | | 2004 | 1.1193 |
| 1995 | 3.0864 | | 2005 | 1.0000 |
| 1996 | 2.7574 | | 2006 | 0.8934 |
| 1997 | 2.4635 | | 2007 | 0.7982 |

Claims reported in 2006 and 2007 are adjusted *down* to 2005 levels, so their factor is below 1.

**Effect:** with this trend adjustment, the yearly mean of `init_cost_adjusted` in training no longer trends upward. It moves between about 13,300 (1997) and 24,300 (1988), against a rise from about 6,000 to 18,000 with v1's CPI adjustment. 1988 stays highest because it sits well above the fitted trend line (it had the largest residual in the regression).

## Keyword extraction rules

- **Matching:** whole words or phrases in the upper-case description, so `ARM` does not match `FOREARM`.
- **First match:** `body_part` and `cause` take the group whose keyword appears earliest in the text.
- **Priority:** `injury_type` takes the first group in this order: fracture → dislocation → amputation → crush → hernia → burn → tear_rupture → laceration → puncture → inflammation_overuse → sprain → strain → soft_tissue → foreign_body → contusion → abrasion → dermatitis_infection → bite_sting → psychological → pain_unspecified.
- **Full word lists:** `BODY_PARTS`, `INJURY_TYPES` and `CAUSES` in `engineer_features_v2.py` (unchanged from v1).

How often no keyword matched (share of `none`):

| Column | Train | Test |
|---|---|---|
| `body_part` | 2.6% | 2.6% |
| `injury_type` | 9.6% | 9.7% |
| `cause` | 17.9% | 18.0% |
| `side` | 37.1% | 36.9% |

Most descriptions without a `cause` only state the injury and body part, for example "LOWER BACK STRAIN". Most without an `injury_type` only state the cause and site, for example "STRUCK TIMBER RIGHT WRIST".

## Notes on the engineered values

These counts come from a one-off check on the engineered CSVs; they are not stored in `engineered_variable_ranges_v2.csv`.

| Check | Train | Test |
|---|---|---|
| `part_time_hours_mismatch_flag` = 1 | 2,153 (4.0%) | 1,409 (3.9%) |
|   of which part-time with 35 or more hours | 817 | 527 |
|   of which full-time with under 35 hours | 1,336 | 882 |
| `round_number_flag` = 1 | 68.0% | 67.7% |
| `WeeklyWages` exactly 200 (likely placeholder) | 12,372 (22.9%) | 8,157 (22.7%) |
| `hourly_pay` = −1 (hours 0 or above 168) | 65 | 35 |
| `hourly_pay` < 1 (excluding −1) | 405 | 257 |
| `hourly_pay` > 100 | 36 | 26 |
| `severity` > 52 (initial estimate above a year's wages) | 4,752 | 3,081 |
| `severity` < 0.1 | 54 | 36 |
| `reporting_delay` > 365 days | 359 | 210 |
| `net_change_cost` < 0 (claim closed below initial estimate) | 46.0% | N/A |

Other observations:
- The extreme severity values (maximum 690,000) come from the implausible weekly wages noted in `variable_descriptions.md`; the minimum wage is 1. Severity should be capped, or those wages treated as missing, before modeling.
- **Likely placeholder wage:** 23% of raw `WeeklyWages` are exactly 200. The share is about 50% for accidents in 1995–2001 but 0–5% in 1988, 1992–93 and 2003–05, which points to a default value rather than a real wage. For a 38-hour week it gives an `hourly_pay` of about 5.3, the sharp left peak in the `hourly_pay` plots (see `hourly_wage_by_year.md`). Consider adding a flag for these rows, or treating them as missing, before modeling.
- `net_change_cost` has two clear humps: one for claims that closed below the estimate and one for claims that closed above it. Its median is +218.2 in trend-adjusted 2005 dollars. The share of claims below zero (46.0%) is the same as in v1, since one factor scales both terms.
- `injury_type` already separates costs. The median `final_cost_adj` (trend-adjusted) is about 45,700 for `psychological` and 29,000 for `hernia`, against about 18,400 for `strain` and 11,500 for `fracture`.
