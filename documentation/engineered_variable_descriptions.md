# Engineered Variable Descriptions (v1)

Modeling goal (from `task.txt`): predict `UltimateIncurredClaimCost` for workers' compensation claims, evaluated by RMSE on a held-out set.

This document covers the columns added by `exploration_code/engineer_features_v1.py`. That script writes:
- `engineered_data/train_engineered_v1.csv` (54,000 rows): all original columns plus 15 new ones.
- `engineered_data/test_engineered_v1.csv` (36,000 rows): all original columns plus 13 new ones. `final_cost_adj` and `net_change_cost` need the target, so they aren't in the test file.

The original variables are described in `variable_descriptions.md`.

How to read this table:
- **actual_range_training** and **actual_range_testing** are copied from `exploration_code/engineered_variable_ranges.csv`.
- The images come from `exploration_code/exploration_visuals/visuals_adjusted/`.
- `exploration_code/explore_engineered_variables.py` regenerates both. This markdown was written by hand from that output, so update it if the data changes.
- None of the new variables has missing values in either dataset.

Plot conventions:
- Continuous variables are drawn as kernel density plots. Flags, small integers and categories are drawn as bar plots of counts.
- Cost, wage and severity variables use a **log10** x-axis.
- `reporting_delay` uses log10(1 + days), because the delay can be 0.
- `net_change_cost` can be negative, so it uses sign(x) · log10(1 + |x|): negative values on the left, positive on the right.
- Categories are ordered by how often they appear in training, with `none` last. `none` means no keyword from that group appears in the description.
- Train and test plots for the same variable share the same x-axis.

| Variable name | Scientific meaning | Units | Expected range | actual_range_training | actual_range_testing | Actual distribution in training data | Actual distribution in testing data |
|---|---|---|---|---|---|---|---|
| `init_cost_adjusted` | The insurer's initial estimate converted to 2005 dollars: `InitialIncurredCalimsCost × cpi_factor_2005`. The estimate is assumed to be made in the year the claim was reported. Removes inflation so claims from different years can be compared. | 2005 dollars (currency not stated; Australian CPI) | Above 0 | 1.00 to 2,053,360.65 | 1.00 to 925,677.17 | <img src="../exploration_code/exploration_visuals/visuals_adjusted/init_cost_adjusted_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/init_cost_adjusted_test.png" width="260"> |
| `final_cost_adj` | The target `UltimateIncurredClaimCost` converted to 2005 dollars with the same report-year factor as the initial estimate. | 2005 dollars | Above 0 | 151.66 to 3,889,444.54 | N/A (not in test set) | <img src="../exploration_code/exploration_visuals/visuals_adjusted/final_cost_adj_train.png" width="260"> | N/A |
| `net_change_cost` | How the claim developed: `final_cost_adj − init_cost_adjusted`. Positive means the claim ended above the initial estimate (under-reserved); negative means it ended below (over-reserved). | 2005 dollars | Any real number. Negative values are expected for claims that closed below the estimate. | -1,963,769.13 to 3,847,914.74 | N/A (not in test set) | <img src="../exploration_code/exploration_visuals/visuals_adjusted/net_change_cost_train.png" width="260"> | N/A |
| `weekly_wages_adj` | The worker's weekly wage converted to 2005 dollars: `WeeklyWages × CPI(2005) / CPI(accident year)`. Uses the **accident-year** CPI because the wage was earned when the accident happened. Wage-replacement benefits scale with it. | 2005 dollars per week | Above 0; realistically a minimum-wage floor up to a few thousand per week | 1.05 to 8,093.95 | 1.00 to 7,597.43 | <img src="../exploration_code/exploration_visuals/visuals_adjusted/weekly_wages_adj_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/weekly_wages_adj_test.png" width="260"> |
| `severity` | The initial estimate divided by the weekly wage, both in 2005 dollars. Reads as how many weeks of wages the insurer first set aside. Both are converted with the same factor, so it equals the unadjusted `InitialIncurredCalimsCost / WeeklyWages`. | Weeks of wages | Above 0; typically about 0.5 to 100 weeks | 0.000984 to 690,000.00 | 0.000855 to 46,000.00 | <img src="../exploration_code/exploration_visuals/visuals_adjusted/severity_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/severity_test.png" width="260"> |
| `round_number_flag` | 1 if the unadjusted initial estimate is a multiple of 500. Marks standard reserve amounts rather than case-specific assessments. | Binary (0/1) | {0, 1} | 0 to 1 | 0 to 1 | <img src="../exploration_code/exploration_visuals/visuals_adjusted/round_number_flag_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/round_number_flag_test.png" width="260"> |
| `reporting_delay` | Whole days from the accident date to the report date. Late reporting is a classic sign of a more severe or disputed claim. | Days | 0 or more; mostly within a few weeks, rarely over a year | 0 to 1,095 | 0 to 1,089 | <img src="../exploration_code/exploration_visuals/visuals_adjusted/reporting_delay_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/reporting_delay_test.png" width="260"> |
| `part_time_hours_mismatch_flag` | 1 if the employment basis contradicts the hours: part-time (P) with 35 or more hours a week, or full-time (F) with fewer than 35. 35 hours is the Australian Bureau of Statistics full-time threshold. Points to data-entry errors or unusual work arrangements. | Binary (0/1) | {0, 1}, mostly 0 | 0 to 1 | 0 to 1 | <img src="../exploration_code/exploration_visuals/visuals_adjusted/part_time_hours_mismatch_flag_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/part_time_hours_mismatch_flag_test.png" width="260"> |
| `total_dependents` | `DependentChildren + DependentsOther`, not capped. Dependants affect dependency and death benefits. | Count | 0 to about 14 (sum of the two source ranges) | 0 to 9 | 0 to 8 | <img src="../exploration_code/exploration_visuals/visuals_adjusted/total_dependents_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/total_dependents_test.png" width="260"> |
| `body_part` | The body-part group mentioned **first** in `ClaimDescription`, taken as the primary injury site. | Categorical | One of 16 groups or `none` | {ankle, arm, back, chest_trunk, elbow, eye, finger_thumb, foot_toe, hand, head_face, hip, knee, leg, neck, none, shoulder, wrist} | {ankle, arm, back, chest_trunk, elbow, eye, finger_thumb, foot_toe, hand, head_face, hip, knee, leg, neck, none, shoulder, wrist} | <img src="../exploration_code/exploration_visuals/visuals_adjusted/body_part_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/body_part_test.png" width="260"> |
| `injury_type` | The most severe injury type mentioned in `ClaimDescription`, using the fixed priority order listed below, so "FRACTURE ... PAIN" gives `fracture`. | Categorical | One of 20 groups or `none` | {abrasion, amputation, bite_sting, burn, contusion, crush, dermatitis_infection, dislocation, foreign_body, fracture, hernia, inflammation_overuse, laceration, none, pain_unspecified, psychological, puncture, soft_tissue, sprain, strain, tear_rupture} | Same 21 levels as training | <img src="../exploration_code/exploration_visuals/visuals_adjusted/injury_type_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/injury_type_test.png" width="260"> |
| `cause` | The cause group mentioned **first** in `ClaimDescription` (how the injury happened). | Categorical | One of 11 groups or `none` | {airborne_material, animal_insect, assault_patient, caught_in_between, heat_chemical, manual_handling, none, repetitive, slip_trip_fall, struck_by_against, tool_machinery, vehicle} | Same 12 levels as training | <img src="../exploration_code/exploration_visuals/visuals_adjusted/cause_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/cause_test.png" width="260"> |
| `side` | Side of the body named in `ClaimDescription`. `both` means LEFT and RIGHT both appear, or BOTH or BILATERAL appears. | Categorical | {left, right, both, none} | {both, left, none, right} | {both, left, none, right} | <img src="../exploration_code/exploration_visuals/visuals_adjusted/side_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/side_test.png" width="260"> |
| `n_injuries` | Number of distinct body-part groups mentioned in `ClaimDescription`. Approximates multiple injuries. | Count | 0 to about 4 | 0 to 5 | 0 to 6 | <img src="../exploration_code/exploration_visuals/visuals_adjusted/n_injuries_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/visuals_adjusted/n_injuries_test.png" width="260"> |

The engineered files also contain a helper column, `cpi_factor_2005`: the multiplier from report-year dollars to 2005 dollars. Its range is 0.9658 to 1.6669 in train and 0.9436 to 1.6669 in test. It is kept so you can check the inflation adjustment or reverse it.

## Inflation adjustment

- **Factor:** `cpi_factor_2005 = CPI(2005) / CPI(year of DateReported)`. This converts the costs (`init_cost_adjusted`, `final_cost_adj`, and so on).
- **Wages:** `weekly_wages_adj` uses the same formula with the **accident year** instead of the report year, so its factor (1.0000 to 1.6669) comes from the accident-year rows of the table below. The two years differ for 9.5% of training claims (9.3% of test), and then usually by one year of inflation. Severity is unaffected: it divides two amounts converted with the same report-year factor.
- **Source:** Australian CPI, all groups, quarterly index series GCPIAG, from the Reserve Bank of Australia's statistical table G1 (ABS / RBA; publication date 29-Oct-2026): <https://www.rba.gov.au/statistics/tables/xls/g01hist.xlsx>.
- **Annual index:** the average of the four quarterly index numbers (ABS convention).
- **Index base:** September 2025 = 100. Only ratios are used, so the base doesn't affect the results.
- The quarterly values are stored in `CPI_QUARTERLY` in `engineer_features_v1.py`.

| Report year | Annual CPI | Factor to 2005 $ | | Report year | Annual CPI | Factor to 2005 $ |
|---|---|---|---|---|---|---|
| 1988 | 34.57 | 1.6669 | | 1998 | 46.83 | 1.2306 |
| 1989 | 37.18 | 1.5500 | | 1999 | 47.52 | 1.2128 |
| 1990 | 39.89 | 1.4446 | | 2000 | 49.63 | 1.1611 |
| 1991 | 41.17 | 1.3996 | | 2001 | 51.81 | 1.1122 |
| 1992 | 41.58 | 1.3860 | | 2002 | 53.38 | 1.0796 |
| 1993 | 42.33 | 1.3612 | | 2003 | 54.85 | 1.0506 |
| 1994 | 43.14 | 1.3359 | | 2004 | 56.13 | 1.0267 |
| 1995 | 45.13 | 1.2768 | | 2005 | 57.62 | 1.0000 |
| 1996 | 46.31 | 1.2443 | | 2006 | 59.67 | 0.9658 |
| 1997 | 46.43 | 1.2411 | | 2007 | 61.07 | 0.9436 |

Claims reported in 2006 and 2007 are converted *down* to 2005 dollars, so their factor is below 1.

## Keyword extraction rules

- **Matching:** whole words or phrases in the upper-case description, so `ARM` does not match `FOREARM`.
- **First match:** `body_part` and `cause` take the group whose keyword appears earliest in the text.
- **Priority:** `injury_type` takes the first group in this order: fracture → dislocation → amputation → crush → hernia → burn → tear_rupture → laceration → puncture → inflammation_overuse → sprain → strain → soft_tissue → foreign_body → contusion → abrasion → dermatitis_infection → bite_sting → psychological → pain_unspecified.
- **Full word lists:** `BODY_PARTS`, `INJURY_TYPES` and `CAUSES` in `engineer_features_v1.py`.

How often no keyword matched (share of `none`):

| Column | Train | Test |
|---|---|---|
| `body_part` | 2.6% | 2.6% |
| `injury_type` | 9.6% | 9.7% |
| `cause` | 17.9% | 18.0% |
| `side` | 37.1% | 36.9% |

Most descriptions without a `cause` only state the injury and body part, for example "LOWER BACK STRAIN". Most without an `injury_type` only state the cause and site, for example "STRUCK TIMBER RIGHT WRIST".

## Notes on the engineered values

These counts come from a one-off check on the engineered CSVs; they are not stored in `engineered_variable_ranges.csv`.

| Check | Train | Test |
|---|---|---|
| `part_time_hours_mismatch_flag` = 1 | 2,153 (4.0%) | 1,409 (3.9%) |
|   of which part-time with 35 or more hours | 817 | 527 |
|   of which full-time with under 35 hours | 1,336 | 882 |
| `round_number_flag` = 1 | 68.0% | 67.7% |
| `WeeklyWages` exactly 200 (likely placeholder) | 12,372 (22.9%) | 8,157 (22.7%) |
| `weekly_wages_adj` < 50 | 507 | 304 |
| `severity` > 52 (initial estimate above a year's wages) | 4,752 | 3,081 |
| `severity` < 0.1 | 54 | 36 |
| `reporting_delay` > 365 days | 359 | 210 |
| `net_change_cost` < 0 (claim closed below initial estimate) | 46.0% | N/A |

Other observations:
- The extreme severity values (maximum 690,000) come from the implausible weekly wages noted in `variable_descriptions.md`; the minimum wage is 1. Severity should be capped, or those wages treated as missing, before modeling.
- **Likely placeholder wage:** 23% of raw `WeeklyWages` are exactly 200. The share is about 50% for accidents in 1995–2001 but 0–5% in 1988, 1992–93 and 2003–05, which points to a default value rather than a real wage. Inflation adjustment spreads these values out to about 220–290 (mostly 220–255, from the 1995–2001 rows), which is the sharp left peak in the `weekly_wages_adj` plots. Consider adding a flag for these rows, or treating them as missing, before modeling.
- `net_change_cost` has two clear humps: one for claims that closed below the estimate and one for claims that closed above it. Its median is +104.6 in 2005 dollars.
- `injury_type` already separates costs. The median `final_cost_adj` is about 33,300 for `psychological` and 15,300 for `hernia`, against about 8,800 for `strain` and 5,500 for `fracture`.
