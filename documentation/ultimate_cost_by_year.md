# Ultimate Claim Cost by Year (training data)

Goal: see how the **unadjusted** ultimate claim cost (`UltimateIncurredClaimCost`, the prediction target, as recorded, not converted to 2005 dollars) has changed over the years in `input_data/train.csv`. This is the companion to `initial_cost_by_year.md`, which does the same for `InitialIncurredCalimsCost`.

How to read this table:
- **Year** is the year of `DateReported`, the same grouping as `initial_cost_by_year.md`, so the two documents line up year for year.
- **Average ultimate claims cost** is the mean for that year. It comes from `exploration_code/ultimate_cost_by_year.csv`, which `exploration_code/ultimate_cost_by_year.py` produces. That script is a copy of `initial_cost_by_year.py` with the cost column swapped. This markdown was written from that output, so update it if the data changes.
- **Density of ultimate claims cost** shows that year's distribution as a kernel density plot. The images are in `exploration_code/exploration_visuals/ultimate_cost_by_year/`.

Plot conventions:
- The x-axis is log10(cost) because the costs are heavily right-skewed.
- The red dashed line marks the year's average.
- All years share the same x-axis **and** y-axis, so the curves can be compared directly as you scroll. The axes are shared only within this document. They differ from the axes in `initial_cost_by_year.md`, so compare the two documents by the axis values, not by position on the page.
- The x-axis runs up to about 10^6.6 because of one claim of 4,027,136 reported in 2006, the largest in the data.

| Year | Average ultimate claims cost | Density of ultimate claims cost |
|---|---|---|
| 1988 | 6,291.80 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1988.png" width="260"> |
| 1989 | 6,407.26 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1989.png" width="260"> |
| 1990 | 5,589.37 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1990.png" width="260"> |
| 1991 | 6,019.34 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1991.png" width="260"> |
| 1992 | 7,121.25 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1992.png" width="260"> |
| 1993 | 7,708.83 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1993.png" width="260"> |
| 1994 | 8,010.07 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1994.png" width="260"> |
| 1995 | 6,117.70 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1995.png" width="260"> |
| 1996 | 6,367.08 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1996.png" width="260"> |
| 1997 | 6,648.44 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1997.png" width="260"> |
| 1998 | 7,977.97 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1998.png" width="260"> |
| 1999 | 9,321.52 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_1999.png" width="260"> |
| 2000 | 12,578.44 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_2000.png" width="260"> |
| 2001 | 16,010.44 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_2001.png" width="260"> |
| 2002 | 16,968.58 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_2002.png" width="260"> |
| 2003 | 17,090.95 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_2003.png" width="260"> |
| 2004 | 22,286.17 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_2004.png" width="260"> |
| 2005 | 25,804.24 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_2005.png" width="260"> |
| 2006 | 44,744.96 | <img src="../exploration_code/exploration_visuals/ultimate_cost_by_year/ultimate_cost_2006.png" width="260"> |

2006 covers only 242 claims, all reported between January and September 2006. Its average (44,744.96) is dominated by one claim, whose ultimate cost of 4,027,136 had an initial estimate of only 43,000. Without that claim the 2006 average is 28,220.52, in line with 2005. The 2006 figures should not be relied on.

## Growth relative to 1988

Each year's average ultimate claims cost is divided by the 1988 average (6,291.80), giving a **standardized** cost with 1988 = 1.00. For example, 1990 = 0.89, 2000 = 2.00 and 2005 = 4.10. The per-year values are in the `ratio_to_1988` column of `exploration_code/ultimate_cost_by_year.csv`.

`exploration_code/ultimate_cost_by_year.py` computes both geometric means below and writes them to `exploration_code/ultimate_cost_growth_summary.csv`. Both use the 17 years **1989–2005**: 1988 is left out because its ratio is 1 by construction, and 2006 because it is a partial year.

| Measure | Value | Meaning |
|---|---|---|
| Geometric mean of the standardized costs (ratio to 1988) | **1.5443** | Across 1989–2005, a typical year's average ultimate cost was about 1.54 times the 1988 level. |
| Average annual growth factor (geometric mean of year-over-year ratios) | **1.0866** | The average rose about **8.7% per year**. This equals (2005 average ÷ 1988 average)^(1/17) = 4.1013^(1/17). |

For comparison:
- **Inflation:** Australian CPI grew about 3.05% per year over 1988–2005 (factor 1.0305, from `engineered_variable_descriptions.md`). The ultimate cost therefore grew about 5.4% per year faster than general inflation (1.0866 ÷ 1.0305 = 1.054).
- **Initial cost:** the average initial estimate grew 10.0% per year (factor 1.0999, from `initial_cost_by_year.md`), faster than the ultimate cost. The geometric mean of the ratios is also lower here: 1.54 against 1.86.

The two measures answer different questions:
- **The geometric mean of the ratios** summarizes the *level* over the whole period, so it depends on the path. 1989–1997 all stayed between 0.89 and 1.27, which pulls it down.
- **The annual growth factor** depends only on the first and last years. It is the standard trend figure for projecting costs forward.

## Observations

- **The rise is real but starts late.** The average was flat through 1997: it stayed between 5,589 and 8,010 and was back at 6,648 in 1997. It then climbed every year from 1998, reaching 25,804 in 2005. Almost all of the 4.1× increase happened in 1998–2005.
- **The rise is broad, not driven by a few large claims.** The median rises from 2,656 in 1988 to 9,345 in 2005, about 7.7% per year. Excluding each year's top 1% of claims gives about 9.5% per year. The share of claims above 10,000 grows from 9.5% in 1988 to 48% in 2005.
- **The averages are still pulled up by very large claims.** In 1988–2005 the average is 2.4 to 3.3 times the median, and in 2006 it is 4.8 times. Every year has at least one claim of 265,000 or more.
- **Ultimate cost runs well above the initial estimate, but the gap narrowed.** The average ultimate cost was 1.8 to 2.1 times the average initial estimate in 1988–1992. The ratio fell to 1.16 by 1998, then sat at 1.25–1.43 through 2005. For the median claim, the ultimate cost was *below* the initial estimate in 1996–2003: the per-claim ratio (ultimate ÷ initial) had a median of 0.87–0.98. In those years fewer than half of claims ended above their initial estimate (40–48%), compared with 66–70% in 1988–1992. This looks like the reserving change seen in `initial_cost_by_year.md`: once standard initial reserves went up, more claims settled below them.
- **The distribution is smoother than the initial cost's and moves up more gradually.** Peak locations come from the plotted density curves:
  - **Main (upper) peak:** about 5,000–5,500 for 1988–1992, about 5,000–6,000 for 1993–1998, then climbing steadily to about 6,800 in 2000, 8,400–8,600 in 2002–2003 and about 10,000 in 2005.
  - **Lower peak or shoulder:** for most years it sits at a few hundred to about 1,800. It is clearest in 1995–2001, where it is a distinct peak at about 300–500. By 2005 it has flattened into a broad shoulder at about 1,000–3,000.
  - **Share above 3,000:** about 40–51% of claims in 1988–1998, rising to 72% in 2005.

  Unlike the initial estimate, the ultimate cost shows no sharp step changes from one year to the next. That is expected, because ultimate costs are actual settlement amounts rather than round reserve figures.
