# Engineered Variable Descriptions (v3)

Modeling goal (from `task.txt`): predict `UltimateIncurredClaimCost` for workers' compensation claims, evaluated by RMSE on a held-out set.

This document explains how the v3 engineered data is built by `exploration_code/engineer_features_v3.py`: what each added column means and exactly how it is computed. The original variables are described in `variable_descriptions.md`; earlier versions in `engineered_variable_descriptions.md` (v1) and `engineered_variable_descriptions_v2.md` (v2).

## Inputs and outputs

| | Train | Test |
|---|---|---|
| Input | `input_data/train.csv` | `input_data/test.csv` |
| Output | `engineered_data/train_engineered_v3.csv` | `engineered_data/test_engineered_v3.csv` |
| Rows | 54,000 | 36,000 |
| Columns | 33 (15 original + 18 engineered) | 29 (14 original + 15 engineered) |

- **Order:** rows keep the input order (one row per `ClaimNumber`). No rows are dropped or added.
- **Original columns:** all are kept with their original values. The one change is a rename: `InitialIncurredCalimsCost` (misspelled in the source data) becomes **`InitialIncurredClaimsCost`**.
- **Train only:** `UltimateIncurredClaimCost_2005dollars`, `net_change_cost` and `net_change_cost_2005dollars` need the target, so they aren't in the test file.
- **Missing values:** none in the engineered columns. The only missing values in the files are in the original `MaritalStatus` (29 in train, 18 in test).

**Rebuilding the files:** run `python exploration_code/engineer_features_v3.py` from anywhere. It overwrites both output CSVs.

**Reading the files back:** use `pd.read_csv(path, dtype={"wage_placeholder": str})`. Without this, pandas can turn the labels `"1"`/`"200"`/`"500"` into numbers when no `"other"` rows are present, for example after filtering.

## What changed from v2

- **Spelling fixed:** `InitialIncurredCalimsCost` is renamed `InitialIncurredClaimsCost`.
- **Clearer names for the adjusted costs:** v2's `init_cost_adjusted` and `final_cost_adj` are replaced by `InitialIncurredClaimsCost_2005dollars` and `UltimateIncurredClaimCost_2005dollars`.
  - The values are unchanged. A check against the v2 files found a largest relative difference of about 3e-16, which is floating-point rounding from the CSV round trip.
  - The unadjusted cost columns are still in the file next to them.
- **`net_change_cost` is now unadjusted:** it is `UltimateIncurredClaimCost − InitialIncurredClaimsCost` in report-year dollars. v2's trend-adjusted version is kept, with unchanged values, as the new column `net_change_cost_2005dollars`.
- **New column `initial_placeholder`:** marks initial estimates that equal the insurer's standard (default) reserve for that year.
- **New column `wage_placeholder`:** marks weekly wages that are known placeholder values (1, 200, 500).
- **Everything else** is identical to v2: `trend_factor_2005`, `severity`, `hourly_pay`, flags, `reporting_delay`, `total_dependents` and the keyword columns.

## How the script builds each file

`engineer()` runs these steps on train and test separately. No statistics are learned from one file and applied to the other, so the two files are built independently.

1. Rename `InitialIncurredCalimsCost` to `InitialIncurredClaimsCost`.
2. Parse `DateTimeOfAccident` and `DateReported` as UTC timestamps.
3. Compute the report-year trend factor and the 2005-dollar costs (see [Trend adjustment](#trend-adjustment)). In train, also compute the cost change, both unadjusted and in 2005 dollars.
4. Label standard reserves and placeholder wages (see [Standard reserves](#standard-reserves-initial_placeholder) and [Placeholder wages](#placeholder-wages-wage_placeholder)).
5. Compute the numeric features and flags from wages, hours, dates and dependants.
6. Extract keyword categories from `ClaimDescription` (see [Keyword extraction rules](#keyword-extraction-rules)).
7. Write the CSV without the index.

## Column reference

Ranges are min to max over the whole file. Medians are given where they help.

### Cost columns

| Column | Meaning | How it is computed | Units | Train range | Test range |
|---|---|---|---|---|---|
| `InitialIncurredClaimsCost` | The insurer's first estimate of the claim cost, **unadjusted**. This is the original column, renamed to fix the spelling. | Copied from `InitialIncurredCalimsCost` | Dollars in the report year (currency not stated) | 1 to 2,000,000 (median 2,000) | 1 to 725,000 (median 2,000) |
| `trend_factor_2005` | Multiplier that converts a cost from report-year levels to 2005 levels. Kept so you can check or reverse the adjustment. | `exp(0.1127 × (2005 − year of DateReported))` | Unitless multiplier | 0.8934 to 6.7930 | 0.7982 to 6.7930 |
| `InitialIncurredClaimsCost_2005dollars` | The initial estimate at 2005 claim-cost levels, so claims from different years can be compared. Assumes the estimate was made in the year the claim was reported. | `InitialIncurredClaimsCost × trend_factor_2005` | Trend-adjusted 2005 dollars | 1.00 to 2,238,592 (median 6,790) | 1.00 to 3,034,519 (median 6,782) |
| `UltimateIncurredClaimCost_2005dollars` | The target at 2005 levels. Uses the **same report-year factor** as the initial estimate, so the two can be compared directly. Train only. | `UltimateIncurredClaimCost × trend_factor_2005` | Trend-adjusted 2005 dollars | 259.74 to 4,466,293 (median 9,267) | N/A |
| `net_change_cost` | How the claim developed after the first estimate, **unadjusted**. Positive means it closed **above** the estimate (under-reserved); negative means **below** (over-reserved). Train only. | `UltimateIncurredClaimCost − InitialIncurredClaimsCost` | Dollars in the report year | −1,912,737 to 3,984,136 (median +82; 46.0% below 0) | N/A |
| `net_change_cost_2005dollars` | The same change at 2005 claim-cost levels, so changes on claims from different years can be compared. Train only. | `UltimateIncurredClaimCost_2005dollars − InitialIncurredClaimsCost_2005dollars`, which equals `net_change_cost × trend_factor_2005` | Trend-adjusted 2005 dollars | −2,140,919 to 4,425,627 (median +218; 46.0% below 0) | N/A |

### Placeholder labels (new in v3)

| Column | Meaning | How it is computed | Values | Train counts | Test counts |
|---|---|---|---|---|---|
| `initial_placeholder` | Whether the initial estimate is one of the insurer's standard default reserves in use that year, rather than a claim-specific estimate. | Compares the **unadjusted** `InitialIncurredClaimsCost` with the reserve schedule for the year of `DateReported` (table below). It is `low` if it equals a low reserve for that year, `high` if it equals a high reserve, and `other` otherwise. | `low`, `high`, `other` | low 10,382 (19.2%)<br>high 8,682 (16.1%)<br>other 34,936 (64.7%) | low 7,089 (19.7%)<br>high 5,708 (15.9%)<br>other 23,203 (64.5%) |
| `wage_placeholder` | Whether `WeeklyWages` is one of the known placeholder values rather than a real wage. | `WeeklyWages`, rounded to cents, compared with 1.00, 200.00 and 500.00. The same in every year. | `"1"`, `"200"`, `"500"`, `"other"` (stored as text) | 1: 122 (0.2%)<br>200: 12,372 (22.9%)<br>500: 4,271 (7.9%)<br>other: 37,235 (69.0%) | 1: 82 (0.2%)<br>200: 8,157 (22.7%)<br>500: 2,865 (8.0%)<br>other: 24,896 (69.2%) |

### Wage, hours, date and household features

| Column | Meaning | How it is computed | Units | Train range | Test range |
|---|---|---|---|---|---|
| `severity` | How many weeks of wages the insurer first set aside. | `InitialIncurredClaimsCost ÷ WeeklyWages`, both unadjusted | Weeks of wages | 0.000984 to 690,000 (median 5.83) | 0.000855 to 46,000 (median 5.76) |
| `hourly_pay` | Pay per hour worked, unadjusted. | `WeeklyWages ÷ HoursWorkedPerWeek`. Set to **−1** when hours are 0 (can't divide) or above 168 (more hours than a week has). | Dollars per hour (nominal) | 0.0143 to 519.20, median 10.57 (65 rows = −1) | 0.0143 to 338.86, median 10.59 (35 rows = −1) |
| `round_number_flag` | Whether the initial estimate looks like a rounded default amount. | 1 if the unadjusted `InitialIncurredClaimsCost` is a multiple of 500, else 0 | Binary 0/1 | 1 in 36,737 rows (68.0%) | 1 in 24,355 rows (67.7%) |
| `reporting_delay` | How long the claim took to be reported. Late reporting often signals a more severe or disputed claim. | Calendar days from the date of `DateTimeOfAccident` to the date of `DateReported`. Time of day is ignored. | Days | 0 to 1,095 (median 22) | 0 to 1,089 (median 23) |
| `part_time_hours_mismatch_flag` | Whether the employment type contradicts the hours. Points to data-entry errors or unusual work arrangements. | 1 if `PartTimeFullTime` is `P` with 35 or more hours a week, or `F` with fewer than 35 (the Australian Bureau of Statistics full-time threshold), else 0 | Binary 0/1 | 1 in 2,153 rows (4.0%) | 1 in 1,409 rows (3.9%) |
| `total_dependents` | Total dependants, which affect dependency and death benefits. | `DependentChildren + DependentsOther`, not capped | Count | 0 to 9 | 0 to 8 |

### Claim-description keyword features

| Column | Meaning | How it is computed | Values |
|---|---|---|---|
| `body_part` | Primary injury site. | The body-part group whose keyword appears **earliest** in `ClaimDescription` | 16 groups or `none` |
| `injury_type` | The most serious kind of injury mentioned. | The **first group in the priority order** below that has any keyword in the description, so "FRACTURE ... PAIN" gives `fracture` | 20 groups or `none` |
| `cause` | How the injury happened. | The cause group whose keyword appears **earliest** in the description | 11 groups or `none` |
| `side` | Side of the body. | `both` if BOTH or BILATERAL appears, or LEFT and RIGHT both appear; otherwise `left`, `right` or `none` | `left`, `right`, `both`, `none` |
| `n_injuries` | Rough count of injured sites. | Number of distinct body-part groups with any keyword in the description | 0 to 5 (train), 0 to 6 (test) |

## Trend adjustment

The 2005-dollar columns remove the growth in claim costs over time, so claims from different years can be compared.

- **Formula:** `trend_factor_2005 = exp(0.1127 × (2005 − year of DateReported))`.
- **Which year:** the year of **`DateReported`**, for both the initial and the ultimate cost. The initial estimate is assumed to be made when the claim is reported. Using one factor for both means `net_change_cost_2005dollars` is just `net_change_cost` rescaled. Because the factor is always positive, the two columns always have the same sign.
- **Where 0.1127 comes from:** it is the slope of ln(yearly mean initial cost) on years since 1988, from `regression_log_mean_initial_cost.md` (standard error 0.0076).
  - It is compounded continuously, so each year back multiplies a cost by e^0.1127 = 1.1193, an increase of 11.93% a year.
  - In the script it is `TREND_RATE`.
- **What it measures:** growth in the insurer's claim costs, not general price inflation. For comparison, Australian CPI grew about 3.05% a year over the same period.
- **Wages are not adjusted:** `WeeklyWages`, `hourly_pay` and `severity` are all nominal.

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

## Standard reserves (`initial_placeholder`)

A few initial-cost values occur far more often than any others and change from one period to the next. They behave like default reserves the insurer applied before assessing the claim (see `common_values_imputation.md` and `standard_reserves_by_year.md`). The script uses this schedule (`RESERVE_SCHEDULE` in the script), applied to the **year of `DateReported`**:

| Reported years | Low reserve | High reserve |
|---|---|---|
| 1988–1992 | 500 | 3,500 |
| 1993–1997 | 500 | 7,500 |
| 1998–2000 | 500 | 10,000 |
| 2001 | 500 | 9,500 or 10,000 |
| 2002–2007 | 1,000 or 1,500 | 9,500 or 10,000 |

- **Exact match on the year's values:** a claim is labelled only if its unadjusted initial cost exactly equals a reserve in use **that year**. For example, 7,500 is `high` for a claim reported in 1995 but `other` for one reported in 2003.
- **Matches the existing analysis:** the per-year low/high/other counts are the same as in `standard_reserves_by_year.md`.
- **Link to `round_number_flag`:** every `low` or `high` row is a multiple of 500, so it also has `round_number_flag = 1`. The reverse isn't true: 17,673 train rows (11,558 test) are round multiples of 500 but not a reserve for their year, for example 2,000 or 5,000. `initial_placeholder` is the more specific signal.
- **It separates outcomes:** in train, the median `UltimateIncurredClaimCost_2005dollars` is about 1,480 for `low`, 16,600 for `high` and 10,900 for `other`.

## Placeholder wages (`wage_placeholder`)

`WeeklyWages` of exactly 1.00, 200.00 and 500.00 look like placeholders rather than real wages (see `common_values_imputation.md` and `placeholder_wages_by_year.md`):

- **200.00:** about 23% of all claims. It reaches 39–54% of claims for accidents in 1995–2001, has a smaller peak in 1990–91 (18–28%), and falls below 10% from 2002.
- **500.00:** takes over from 200 as the common value from 2002.
- **1.00:** rare, but it produces the most extreme `severity` and `hourly_pay` values.

The label is the same in every year. The per-year counts match `placeholder_wages_by_year.md`.

- **Labels are text:** they are stored as `"1"`, `"200"`, `"500"` and `"other"`, so they can be used directly as a categorical feature.
- **Strongly linked to cost:** in train, the median `UltimateIncurredClaimCost_2005dollars` is about 3,120 for `"200"` and 2,530 for `"500"`, against 12,620 for `"other"`.
- **Wage-based features:** `severity` and `hourly_pay` are still computed from the placeholder wages. Use `wage_placeholder` to mask them or treat them as missing when modeling.

## Keyword extraction rules

How the description is matched:
- **Preparation:** `ClaimDescription` is converted to upper case and runs of whitespace are collapsed to single spaces. A missing description becomes an empty string.
- **Whole words only:** keywords match whole words or phrases, so `ARM` does not match `FOREARM` and `CUT` does not match `CUTTING`.
- **No match:** the column is set to `none` when no keyword from a group appears.

| Column | Rule | Groups |
|---|---|---|
| `body_part` | Earliest match in the text | eye, head_face, neck, shoulder, back, chest_trunk, arm, elbow, wrist, hand, finger_thumb, hip, leg, knee, ankle, foot_toe |
| `injury_type` | Priority order (first group listed wins) | fracture → dislocation → amputation → crush → hernia → burn → tear_rupture → laceration → puncture → inflammation_overuse → sprain → strain → soft_tissue → foreign_body → contusion → abrasion → dermatitis_infection → bite_sting → psychological → pain_unspecified |
| `cause` | Earliest match in the text | manual_handling, slip_trip_fall, struck_by_against, caught_in_between, tool_machinery, vehicle, repetitive, assault_patient, animal_insect, heat_chemical, airborne_material |

Example keywords for each group (the full lists are `BODY_PARTS`, `INJURY_TYPES` and `CAUSES` in the script):

| Group | Example keywords |
|---|---|
| back | BACK, SPINE, LUMBAR, THORACIC, COCCYX |
| finger_thumb | FINGER, THUMB, KNUCKLE, FINGERTIP, INDEX |
| strain | STRAIN, STRAINED, WHIPLASH, PULLED MUSCLE |
| laceration | LACERATION, CUT, GASH, WOUND |
| foreign_body | FOREIGN BODY, PARTICLE, SPLINTER |
| pain_unspecified | PAIN, SORE, ACHE, INJURY, INJURED |
| manual_handling | LIFTING, CARRYING, PUSHING, BENDING, PICKING UP |
| slip_trip_fall | FELL, SLIPPED, TRIPPED, LOST FOOTING |
| struck_by_against | STRUCK, HIT, BUMPED, KNOCKED |

How often no keyword matched (share of `none`):

| Column | Train | Test |
|---|---|---|
| `body_part` | 2.6% | 2.6% |
| `injury_type` | 9.6% | 9.7% |
| `cause` | 17.9% | 18.0% |
| `side` | 37.1% | 36.9% |

Most common values in train:
- **`body_part`:** back 20.9%, finger_thumb 15.4%, hand 9.7%.
- **`injury_type`:** strain 26.4%, laceration 21.0%.
- **`cause`:** manual_handling 23.0%, slip_trip_fall 19.9%, struck_by_against 17.0%.

## Notes for modeling

- **`severity` outliers:** extreme values (up to 690,000 weeks) come from implausible wages, mainly the `"1"` placeholder. 4,752 train rows and 3,080 test rows have `severity` above 52, meaning the initial estimate is more than a year's wages. Cap it, or mask the placeholder-wage rows, before modeling.
- **`hourly_pay`:** the −1 values are a sentinel, not a real rate. Treat them as missing.
- **Target leakage:** `UltimateIncurredClaimCost_2005dollars`, `net_change_cost` and `net_change_cost_2005dollars` are built from the target. Use them only as alternative targets or for analysis, **never as features**.
- **Predicting the target in original dollars:** if you model the 2005-dollar target, divide predictions by `trend_factor_2005` to get back to `UltimateIncurredClaimCost`.
- **Overlapping columns:** `round_number_flag` and `initial_placeholder` overlap, since every reserve is a round number. Keeping both lets a model separate "standard reserve" from "other round estimate".
