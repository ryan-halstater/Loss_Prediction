# Common Values and Possible Imputation: Initial Claim Cost and Weekly Wage

Goal: find values of `InitialIncurredCalimsCost` and `WeeklyWages` that appear so often they are probably **defaults or placeholders** (values filled in when the real figure was unknown) rather than real estimates or wages. Train and test are analysed separately.

**Short answer:**
- **Weekly wage:** 200.00 (1995–2001) and 500.00 (2002–2005) are almost certainly placeholders. Together they cover 28–55% of claims in most years from 1995 on. The token value 1.00 is also a placeholder.
- **Initial claim cost:** a handful of values (500, 1,000, 1,500, 3,500, 7,500, 9,500, 10,000) behave like **standard reserves** that the insurer switched abruptly from one period to the next. Together they make up 28–64% of claims each year.
- **Train and test show the same patterns**, at almost the same shares and in the same years.

## How this was produced

`exploration_code/common_values.py` produces every number and chart in this file. It writes:
- `exploration_code/common_values_summary.csv`: one row per field, dataset and top-25 value, with every metric below.
- `exploration_code/common_values_by_year.csv`: the share of each top-25 value in each year.
- Charts in `exploration_code/exploration_visuals/common_values/`.

This markdown was written from that output, so update it if the data changes.

Round numbers are normal in both fields: insurers round their estimates, and wages are often quoted in round amounts. A common value is therefore treated as a likely default only when **several signals** agree:

1. **Excess over comparable values (neighbour ratio).** The value's count is divided by the median count of its four nearest values on a grid one roundness level finer. For example, a cost of 500 is compared with 300, 400, 600 and 700, and a wage of 200.00 with 180, 190, 210 and 220. Ordinary rounding gives ratios of roughly 0.5–2; defaults give 10 or more.
2. **Year pattern.** A rounding habit changes slowly, and inflation moves shares gradually from small values to larger ones. A default that a system or policy change switched on or off shows up as a jump of 10–30 percentage points between two adjacent years. Costs are grouped by year of `DateReported` (when the initial estimate is made), wages by year of `DateTimeOfAccident` (when the wage was earned). These are the same conventions as `initial_cost_by_year.md` and `hourly_wage_by_year.md`. The partial year 2006 (under 500 claims) is left out of the year metrics.
3. **Outcome and description mix.** These comparisons use each value's *active years*, the years in which its share is at least its overall share, so that inflation does not drive the comparison. Within those years, rows at the value are compared with all other rows: median initial cost, median ultimate cost (train only) and, for wages, hours and part-time share. The ultimate ÷ initial ratio is compared with the neighbour values' rows from the same years. The most common `ClaimDescription` at each value is also checked for over-representation.

## Weekly wage

<img src="../exploration_code/exploration_visuals/common_values/WeeklyWages_top_values_train.png" width="420"> <img src="../exploration_code/exploration_visuals/common_values/WeeklyWages_top_values_test.png" width="420">

<img src="../exploration_code/exploration_visuals/common_values/WeeklyWages_top_values_by_year_train.png" width="860">

<img src="../exploration_code/exploration_visuals/common_values/WeeklyWages_top_values_by_year_test.png" width="860">

| Value | Train rows (%) | Test rows (%) | Neighbour ratio (train) | Year pattern (train) | Verdict |
|---|---|---|---|---|---|
| **200.00** | 12,372 (22.9%) | 8,157 (22.7%) | 853 (neighbours: 11 / 13 / 16 / 45 rows) | 3% in 1988; 28% in 1990; 4–5% in 1992–93; **38–54% in 1995–2001**; 9% in 2002; under 1% from 2003 | **Placeholder** |
| **500.00** | 4,271 (7.9%) | 2,865 (8.0%) | 12.5 | Under 2% in every year to 2000; 7% in 2001; **28–34% in 2002–2005** | **Placeholder (replaced 200 from 2002)** |
| **1.00** | 122 (0.2%) | 82 (0.2%) | No rows at 0.80–1.20 | Scattered, 1990–2001 | **Placeholder** (1 per week is impossible; median hours 38) |
| 100.00 | 100 (0.2%) | 73 (0.2%) | 13 | Scattered | Possible: 2.6 per hour at the median 38 hours; 38% part-time vs. 8% of other rows |
| 289.93, 431.40, 977.80, 417.20 (and 870.10 in test) | 79–145 each (0.1–0.3%) | 58–86 each | 16–145 (adjacent cents have 0–30 rows) | Each confined to 2–3 years: 417.20 to 1992–94, 289.93 to 2001–03, 431.40 and 977.80 to 2002–03, 870.10 to 2000–01 | **Copied standard rate** (see below) |
| 300, 400, 350, 600, 450, 250, 480, 360, 380, 800 … | 0.1–1.1% each | similar | 0.4–2.4 | Gradual: more common in early years when wages were lower | Ordinary rounding |

**200.00 and 500.00 are one placeholder that changed value in 2002.**
- From 2001 to 2002, the share of 200 fell by 29.6 points (38.8% → 9.2%) while the share of 500 rose by 21.5 points (7.2% → 28.7%).
- The combined share of 200 and 500 by accident year is 3% (1988), 29% (1990), 6% (1992–93), 39–55% (1995–2001), then 38%, 35%, 33% and 28% in 2002–2005.
- Neither value fits the worker's hours. Rows at both values have the same median hours (38) and almost the same part-time share as other rows. Yet in its active years, 200 a week is 5.3 per hour against a median weekly wage of 452 for the other rows. In 2002–2005, the other rows' median wage is 580.

**The placeholders mark cheap claims.** Within the active years (train):

| Value (active years) | Median initial cost: value / other rows | Median ultimate cost: value / other rows |
|---|---|---|
| 200.00 (1990, 1995–2001) | 630 / 4,000 | 1,061 / 4,853 |
| 500.00 (2002–2005) | 1,000 / 10,000 | 1,701 / 10,799 |

In 2002–2005, 68% of wage-500 claims have an initial cost of 500, 1,000 or 1,500, against 23% of other claims. A plausible explanation is that wages were not collected for minor claims, such as medical-only claims that pay no lost wages. If so, the placeholder is informative in itself, and a model should be told that it is present rather than having the value silently replaced.

**Repeated non-round wages.** Values such as 289.93 or 431.40 appear 80–145 times, while the neighbouring cent values have 0–30 rows each. Each is confined to two or three years. They are recorded for full-time and part-time workers alike: about 23% of rows at 289.93 and at 431.40 are part-time, against 14–15% of other rows in those years. Their hours also vary (mostly 38 or 40). One weekly amount for workers on different hours suggests a standard rate copied in, for example a statutory or award wage for that period (not verified), rather than each worker's own wage. They involve only about 0.1–0.3% of rows each, so they matter far less than 200 and 500.

**Description mix:** no claim description is noticeably more common at 200.00 or 500.00 than elsewhere (lift under 1.7). Description lifts for the smaller values are based on a handful of rows and are not meaningful.

## Initial claim cost

<img src="../exploration_code/exploration_visuals/common_values/InitialIncurredCalimsCost_top_values_train.png" width="420"> <img src="../exploration_code/exploration_visuals/common_values/InitialIncurredCalimsCost_top_values_test.png" width="420">

<img src="../exploration_code/exploration_visuals/common_values/InitialIncurredCalimsCost_top_values_by_year_train.png" width="860">

<img src="../exploration_code/exploration_visuals/common_values/InitialIncurredCalimsCost_top_values_by_year_test.png" width="860">

The 25 most common values cover 65% of training rows (37.8% for wages). Almost every one is round, so frequency alone says little. **The year pattern is the decisive signal**: several values switch on and off within a single year, which inflation cannot explain.

| Value | Train rows (%) | Test rows (%) | Neighbour ratio (train) | Share by reported year (train) |
|---|---|---|---|---|
| **3,500** | 2,600 (4.8%) | 1,768 (4.9%) | 4.7 | **14–17% in 1988–1992**; 6% in 1993; under 1% afterwards |
| **7,500** | 2,507 (4.6%) | 1,601 (4.4%) | 13.3 | Under 2% before 1993; **13–19% in 1993–1997**; under 1% from 1998 |
| **10,000** | 3,453 (6.4%) | 2,269 (6.3%) | 11.4 | 4.5% in 1988; about 1% in 1989–1996; 7% in 1997; **19–23% in 1998–2000**; 4–9% from 2001 |
| **9,500** | 1,255 (2.3%) | 861 (2.4%) | 8.6 | Under 0.4% to 2000; **7–9% from 2001** |
| **500** | 6,260 (11.6%) | 4,271 (11.9%) | 9.5 | 6–12% in 1988–1997; **20–32% in 1998–2001**; 6% in 2002; about 0 from 2003 |
| **1,000** | 4,587 (8.5%) | 3,049 (8.5%) | 16.4 | 1–8% to 2001; **19–28% from 2002** |
| **1,500** | 2,329 (4.3%) | 1,557 (4.3%) | 10.1 | 1–4% to 2001; 6% in 2002; **13–15% from 2003** |
| 2,000 | 1,607 (3.0%) | 962 (2.7%) | 14.2 | 7% in 1988 and 2002, otherwise 1–4% |
| 200 | 469 (0.9%) | 340 (0.9%) | 27.6 | Up to 3.6% in 1995; about 0 from 1999 |
| 5,000; 12,000; 15,000; 20,000; 25,000 | 0.9–1.7% each | similar | 2–5 | Rise gradually with inflation |
| 250–800, 2,500, 3,000, 4,000 | 0.6–1.4% each | similar | 0.4–1.7 | Gradual |

**Reading the switches as two standard reserves, one small and one large:**
- **Small claims:** 500 until 2001, then 1,000 from 2002, joined by 1,500 from 2003. In 2002, 500 fell 19.6 points and 1,000 rose 13.6 points.
- **Large claims:** 3,500 (1988–1992) → 7,500 (1993–1997) → 10,000 (1998–2000) → 9,500 (2001 onward, with 10,000 at a lower level). Each hand-over happens within one year: in 1993, 3,500 fell from 16.6% to 6.0% as 7,500 rose from 1.3% to 14.0%. In 1998, 7,500 fell from 13.4% to 0.2% as 10,000 rose from 7.1% to 22.8%. In 2001, 10,000 fell from 18.9% to 7.4% as 9,500 rose from 0.1% to 7.9%.

Together, these seven values (500, 1,000, 1,500, 3,500, 7,500, 9,500, 10,000) account for 28–36% of claims reported in 1988–1996, 42% in 1997, **52–64% in 1998–2001**, and 47–57% in 2002–2005.

**Outcome check (train, active years).** Several defaults sit away from the typical outcome, in both directions:

| Value (active years) | Median ultimate ÷ initial at the value | Same, neighbour values in the same years (rows) |
|---|---|---|
| 500 (1998–2001) | 0.93 | 1.29 (148) |
| 1,000 (2002–2005) | 0.90 | 1.39 (only 9 rows) |
| 10,000 (1997–2003) | 0.71 | 0.87 (808) |
| 3,500 (1988–1993) | 1.62 | 1.40 (714) |
| 7,500 (1993–1997) | 0.82 | 0.78 (268) |
| 9,500 (2001–2005) | 0.89 | 0.85 (1,111) |

The 10,000 reserve tended to overstate the final cost, and the 3,500 reserve to understate it, compared with similar non-default estimates made at the same time. The outcome signal is weaker and less consistent than the year pattern, so it supports the default reading rather than proving it.

**Description mix:** no single claim description dominates any default value. The most common description at each of the top values covers at most about 3% of its rows. The defaults look like reserve bands applied across injury types, not values tied to particular descriptions.

## Train vs. test

Both datasets show the same values at nearly identical shares. For example, wage 200.00 is 22.9% of train and 22.7% of test, and cost 500 is 11.6% and 11.9%. The switches also happen in the same years in both (see the test charts above). The top-25 lists differ only in small values, each under 0.2% of rows: wages 640.00, 977.80 and 494.00 appear only in train's list, and 456.00, 1,000.00 and 870.10 only in test's; costs 250 (train only) and 8,000 (test only). Whatever handling is chosen for train can be applied to test unchanged.

## Implications for modeling and earlier work

- **Flag the placeholders rather than overwrite them.** Wage placeholders mark much cheaper claims: median ultimate 1,061 vs. 4,853, and 1,701 vs. 10,799. A flag for wage = 200, 500 or 1.00 is probably predictive in its own right. If a wage is needed for derived features, impute one (for example, from year, hours and part-time status) **and keep the flag**.
- **Flag cost defaults by period.** An indicator for "the initial cost equals a standard reserve of its period" gives linear models what trees can find on their own. Defaults behave differently from estimates of the same size: the 10,000 reserve's ratio is 0.71 against 0.87 for nearby estimates.
- **`round_number_flag`** (multiple of 500, in `engineer_features_v1/v2.py`) also marks 2,500, 3,000, 4,000, 5,000, 15,000 and so on, which look like ordinary rounding. A flag for the specific default values and years above would be more targeted.
- **`severity`** (initial cost ÷ weekly wage) is distorted for every placeholder wage row, about 31% of training rows.
- **`hourly_wage_by_year.md`:** the "excl. wage = 200" averages for 2002–2005 still include the 500.00 placeholder (28–34% of those years' rows), so they understate wages in those years.
- **Cost trend (`initial_cost_by_year.md`, `regression_log_mean_initial_cost.md`):** part of the rise in average initial cost comes from default switches, such as 7,500 → 10,000 in 1998 and 500 → 1,000 in 2002, not from gradual claims inflation. Adjusting a default by an inflation or trend factor also makes it look like a real estimate.
