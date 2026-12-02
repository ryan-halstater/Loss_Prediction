# Variable Descriptions

Modeling goal (from `task.txt`): predict `UltimateIncurredClaimCost` for workers' compensation claims, evaluated by RMSE on a held-out set.

How to read this table:
- **actual_range_training** and **actual_range_testing** are copied from `exploration_code/variable_ranges.csv`.
- The images come from `exploration_code/exploration_visuals/`.
- `exploration_code/explore_variables.py` regenerates both. This markdown was written by hand from that output, so update it if the data changes.

Plot conventions:
- Continuous variables are drawn as kernel density plots. Categorical variables and integers with few distinct values are drawn as bar plots of counts.
- `WeeklyWages`, `InitialIncurredCalimsCost` and `UltimateIncurredClaimCost` are plotted on a **log10** x-axis because they are heavily right-skewed. Their ranges below are in raw units.
- `HoursWorkedPerWeek` is plotted up to 100 hours only; the number of values beyond that is printed on the plot.
- `ClaimDescription` is free text, so its range and plot describe the **number of words** in each description.
- Train and test plots for the same variable share the same x-axis.

`ClaimNumber` is left out of the table because it is a unique record identifier with no predictive meaning.

| Variable name | Scientific meaning | Units | Expected range | actual_range_training | actual_range_testing | Actual distribution in training data | Actual distribution in testing data |
|---|---|---|---|---|---|---|---|
| `DateTimeOfAccident` | Date and time the workplace injury happened. It sets the accident year (cohort) and the start of the claim's development. | Date-time (UTC) | Inside the data's accident-period window; never after `DateReported` | 1988-01-01 to 2005-12-31 | 1988-01-01 to 2005-12-29 | <img src="../exploration_code/exploration_visuals/DateTimeOfAccident_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/DateTimeOfAccident_test.png" width="260"> |
| `DateReported` | Date the insurer was notified of the claim. The reporting delay (`DateReported − DateTimeOfAccident`) is a classic driver of claim severity. | Date | On or after `DateTimeOfAccident` | 1988-01-08 to 2006-09-23 | 1988-01-13 to 2007-01-07 | <img src="../exploration_code/exploration_visuals/DateReported_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/DateReported_test.png" width="260"> |
| `Age` | Worker's age at the time of the accident. Older workers usually recover more slowly. | Years (inferred) | About 14 to 80 (minimum working age to late career) | 13 to 81 | 13 to 80 | <img src="../exploration_code/exploration_visuals/Age_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/Age_test.png" width="260"> |
| `Gender` | Worker's gender | Categorical | {M, F}, with U for unknown | {F, M, U} | {F, M} | <img src="../exploration_code/exploration_visuals/Gender_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/Gender_test.png" width="260"> |
| `MaritalStatus` | Worker's marital status. It affects dependency-related benefits. | Categorical | {M (married), S (single), U (unknown)} | {M, S, U}; 29 missing | {M, S, U}; 18 missing | <img src="../exploration_code/exploration_visuals/MaritalStatus_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/MaritalStatus_test.png" width="260"> |
| `DependentChildren` | Number of dependent children. It affects dependency and death benefits. | Count | 0 to about 10 | 0 to 9 | 0 to 8 | <img src="../exploration_code/exploration_visuals/DependentChildren_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/DependentChildren_test.png" width="260"> |
| `DependentsOther` | Number of dependants who are not children (spouse, parents and so on) | Count | 0 to about 5 | 0 to 5 | 0 to 5 | <img src="../exploration_code/exploration_visuals/DependentsOther_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/DependentsOther_test.png" width="260"> |
| `WeeklyWages` | Worker's total weekly wage before the injury. It is the base for wage-replacement (indemnity) benefits. | Not given (currency per week; currency not stated) | Above 0; realistically a minimum-wage floor up to a few thousand per week | 1 to 7,497 | 1 to 7,400 | <img src="../exploration_code/exploration_visuals/WeeklyWages_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/WeeklyWages_test.png" width="260"> |
| `PartTimeFullTime` | Employment basis | Categorical | {P (part-time), F (full-time)} | {F, P} | {F, P} | <img src="../exploration_code/exploration_visuals/PartTimeFullTime_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/PartTimeFullTime_test.png" width="260"> |
| `HoursWorkedPerWeek` | Total hours the worker works per week. It measures exposure and links to wages. | Hours per week | Above 0 and at most 168 (the hours in a week); typically about 1 to 60 | 0 to 640 | 0 to 700 | <img src="../exploration_code/exploration_visuals/HoursWorkedPerWeek_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/HoursWorkedPerWeek_test.png" width="260"> |
| `DaysWorkedPerWeek` | Number of days the worker works per week | Days per week | 1 to 7 | 1 to 7 | 1 to 7 | <img src="../exploration_code/exploration_visuals/DaysWorkedPerWeek_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/DaysWorkedPerWeek_test.png" width="260"> |
| `ClaimDescription` | Free-text description of the accident and injury (cause, body part, injury type). Summarised here by its word count. | Words (word count) | At least 1 word | 1 to 14 | 1 to 14 | <img src="../exploration_code/exploration_visuals/ClaimDescription_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/ClaimDescription_test.png" width="260"> |
| `InitialIncurredCalimsCost` (sic, spelled this way in the data) | Insurer's first estimate of the claim cost (the initial case reserve). The column names `InitialIncurredClaimCost` in `column_details.txt`. | Not given (currency) | Above 0 | 1 to 2,000,000 | 1 to 725,000 | <img src="../exploration_code/exploration_visuals/InitialIncurredCalimsCost_train.png" width="260"> | <img src="../exploration_code/exploration_visuals/InitialIncurredCalimsCost_test.png" width="260"> |
| `UltimateIncurredClaimCost` | **Target.** Total the insurer pays on the claim once it fully develops. | Not given (currency) | Above 0 | 121.89 to 4,027,135.94 | N/A (not in test set) | <img src="../exploration_code/exploration_visuals/UltimateIncurredClaimCost_train.png" width="260"> | N/A |

## Notes on values outside the expected range

These counts come from a one-off check on the raw CSVs; they are not stored in `variable_ranges.csv`.

| Check | Train | Test |
|---|---|---|
| `HoursWorkedPerWeek` > 168 (physically impossible) | 36 | 24 |
| `HoursWorkedPerWeek` = 0 | 29 | 11 |
| `WeeklyWages` < 50 (implausibly low; minimum is 1) | 575 | 347 |
| `Age` = 13 (below typical working age) | 9 | 1 |
| `InitialIncurredCalimsCost` ≤ 10 | 51 | 28 |
| `Gender` = U | 2 | 0 |
| `MaritalStatus` missing | 29 | 18 |
| `DateReported` before the accident date | 0 | 0 |

Other observations:
- The ultimate cost is *below* the initial estimate in about 46% of training claims, so the initial reserve is not a floor for the target.
- Accident dates are spread evenly over 1988–2005 in both sets. The test set was not split off by time.
