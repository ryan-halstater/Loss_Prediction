# Hourly Wage by Accident Year (training data)

Goal: see how workers' hourly wages changed over the years in `input_data/train.csv`.

- **Hourly wage** = `WeeklyWages ÷ HoursWorkedPerWeek`, using the raw (nominal) wages, not inflation-adjusted.
- **Rows used:** only those with hours above 0 and at most 168, since 0 hours can't be divided by and more than 168 hours a week is impossible. That keeps **53,935 of 54,000** rows (65 dropped).
- **Year** is the year of `DateTimeOfAccident`, because the wage is the one earned at the time of the accident. That gives 1988–2005, with about 3,000 rows per year.
- **Source:** the averages come from `exploration_code/hourly_wage_by_year.csv`, which `exploration_code/hourly_wage_by_year.py` produces. This markdown was written from that output, so update it if the data changes.

Columns:
- **Average hourly wage (all rows)** is the mean over every row used.
- **Average hourly wage (excl. wage = 200)** leaves out rows where `WeeklyWages` is exactly 200, a likely placeholder (see the notes below).
- **Density of hourly wage** is a kernel density plot of all rows used that year. The images are in `exploration_code/exploration_visuals/hourly_wage_by_year/`.

Plot conventions:
- The x-axis is log10(hourly wage) and shows wages from 1 to 100 per hour. The density is fitted on every row used; values outside that view (0.8% of rows overall) are counted on each plot.
- The red dashed line marks the year's average over all rows.
- All years share the same x-axis and y-axis.

| Year | Average hourly wage (all rows) | Average hourly wage (excl. wage = 200) | Density of hourly wage |
|---|---|---|---|
| 1988 | 9.34 | 9.45 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1988.png" width="260"> |
| 1989 | 9.45 | 9.89 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1989.png" width="260"> |
| 1990 | 9.50 | 11.10 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1990.png" width="260"> |
| 1991 | 10.40 | 11.46 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1991.png" width="260"> |
| 1992 | 11.14 | 11.45 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1992.png" width="260"> |
| 1993 | 11.00 | 11.21 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1993.png" width="260"> |
| 1994 | 11.39 | 12.07 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1994.png" width="260"> |
| 1995 | 9.36 | 11.85 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1995.png" width="260"> |
| 1996 | 9.08 | 12.01 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1996.png" width="260"> |
| 1997 | 9.33 | 12.67 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1997.png" width="260"> |
| 1998 | 9.55 | 13.14 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1998.png" width="260"> |
| 1999 | 9.59 | 13.81 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_1999.png" width="260"> |
| 2000 | 9.54 | 13.96 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_2000.png" width="260"> |
| 2001 | 11.03 | 14.34 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_2001.png" width="260"> |
| 2002 | 14.61 | 15.50 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_2002.png" width="260"> |
| 2003 | 15.60 | 15.67 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_2003.png" width="260"> |
| 2004 | 16.24 | 16.24 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_2004.png" width="260"> |
| 2005 | 17.51 | 17.52 | <img src="../exploration_code/exploration_visuals/hourly_wage_by_year/hourly_wage_2005.png" width="260"> |

## Observations

- **The 200 placeholder distorts 1995–2001.** Weekly wages of exactly 200 make up 38–54% of rows for accidents in 1995–2001, but under 3% in 1988 and 2003–2005. A weekly wage of 200 over a typical 38-hour week is about 5.3 per hour, which creates the sharp left peak in those years' plots. Because of it, the all-rows average dips to about 9.1–9.6 in 1995–2000 even though wages were rising. The gap between the two averages is largest in 2000 (4.42 per hour).
- **Excluding the placeholder, wages rise steadily.** The average without 200 wages rises in most years, with small dips in 1992–1993 and 1995, from 9.45 in 1988 to 17.52 in 2005: **3.7% a year** (compound, endpoints). The all-rows average has nearly the same endpoints (3.8% a year) only because the placeholder is almost absent in 1988 and 2005; its path in between is not reliable.
- **Wages grew far more slowly than initial claim costs.** Hourly wages grew about 3.7% a year, just above Australian CPI (about 3.05% a year). Initial claim costs grew about 10–12% a year (see `initial_cost_by_year.md` and `regression_log_mean_initial_cost.md`). Rising wages therefore explain only a small part of the growth in initial estimates.
- **Extreme values:** hourly wages range from 0.014 to 519.2. 405 rows are below 1 per hour and 36 are above 100. These come from implausibly low weekly wages (the minimum is 1) or very low hours. They barely move the yearly averages, but they should be cleaned before modeling.
