# Initial Claim Cost by Year (training data)

Goal: see how the **unadjusted** initial claim cost (`InitialIncurredCalimsCost`, as recorded, not converted to 2005 dollars) has changed over the years in `input_data/train.csv`.

How to read this table:
- **Year** is the year of `DateReported`. The initial estimate is assumed to be made when the claim is reported, the same assumption used for the inflation adjustment in `engineered_variable_descriptions.md`.
- **Average initial claims cost** is the mean for that year. It comes from `exploration_code/initial_cost_by_year.csv`, which `exploration_code/initial_cost_by_year.py` produces. This markdown was written from that output, so update it if the data changes.
- **Density of initial claims cost** shows that year's distribution as a kernel density plot. The images are in `exploration_code/exploration_visuals/initial_cost_by_year/`.

Plot conventions:
- The x-axis is log10(cost) because the costs are heavily right-skewed.
- The red dashed line marks the year's average.
- All years share the same x-axis **and** y-axis, so the curves can be compared directly as you scroll.

| Year | Average initial claims cost | Density of initial claims cost |
|---|---|---|
| 1988 | 3,572.87 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1988.png" width="260"> |
| 1989 | 3,107.83 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1989.png" width="260"> |
| 1990 | 2,634.16 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1990.png" width="260"> |
| 1991 | 3,011.95 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1991.png" width="260"> |
| 1992 | 3,644.32 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1992.png" width="260"> |
| 1993 | 4,723.86 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1993.png" width="260"> |
| 1994 | 5,612.82 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1994.png" width="260"> |
| 1995 | 4,505.32 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1995.png" width="260"> |
| 1996 | 4,917.70 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1996.png" width="260"> |
| 1997 | 5,401.51 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1997.png" width="260"> |
| 1998 | 6,878.87 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1998.png" width="260"> |
| 1999 | 7,478.10 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_1999.png" width="260"> |
| 2000 | 10,088.97 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_2000.png" width="260"> |
| 2001 | 12,309.42 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_2001.png" width="260"> |
| 2002 | 13,029.65 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_2002.png" width="260"> |
| 2003 | 13,034.50 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_2003.png" width="260"> |
| 2004 | 17,276.33 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_2004.png" width="260"> |
| 2005 | 18,045.57 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_2005.png" width="260"> |
| 2006 | 20,140.00 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year/initial_cost_2006.png" width="260"> |

2006 covers only 242 claims, all reported between January and September 2006: the claims from late-2005 accidents that were reported after the year ended. Its average is less reliable than the other years'.

## Growth relative to 1988

Each year's average initial claims cost is divided by the 1988 average (3,572.87), giving a **standardized** cost with 1988 = 1.00. For example, 1990 = 0.74, 2000 = 2.82 and 2005 = 5.05. The per-year values are in the `ratio_to_1988` column of `exploration_code/initial_cost_by_year.csv`.

`exploration_code/initial_cost_by_year.py` computes both geometric means below and writes them to `exploration_code/initial_cost_growth_summary.csv`. Both use the 17 years **1989–2005**: 1988 is left out because its ratio is 1 by construction, and 2006 because it is a partial year.

| Measure | Value | Meaning |
|---|---|---|
| Geometric mean of the standardized costs (ratio to 1988) | **1.8603** | Across 1989–2005, a typical year's average initial cost was about 1.86 times the 1988 level. |
| Average annual growth factor (geometric mean of year-over-year ratios) | **1.0999** | The average rose about **10.0% per year**. This equals (2005 average ÷ 1988 average)^(1/17) = 5.0507^(1/17). |

For comparison, Australian CPI grew about 3.05% per year over 1988–2005 (factor 1.0305, from the annual CPI figures in `engineered_variable_descriptions.md`). The initial estimates therefore grew about 6.7% per year faster than general inflation (1.0999 ÷ 1.0305 = 1.067).

The two measures answer different questions:
- **The geometric mean of the ratios** summarizes the *level* over the whole period, so it depends on the path: years that stayed near the 1988 level (1989–1992 were at or below 1.02) pull it down.
- **The annual growth factor** depends only on the first and last years. It is the standard trend figure for projecting costs forward.

## Observations

- **The rise far outpaces inflation.** The average went from 3,572.87 in 1988 to 18,045.57 in 2005, 5.1 times higher. Australian CPI rose only 1.67 times over the same period (see `engineered_variable_descriptions.md`). In 2005 dollars, the average still roughly tripled. The CPI adjustment removes only part of the trend, so report year (or accident year) is worth keeping as a model feature.
- **The rise is broad, not driven by a few large claims.** The median shows the same pattern, from 2,000 in 1988 to 9,500 in 2005. Excluding each year's top 1% of claims also leaves the trend intact.
- **The averages are still pulled up by very large claims.** For example, the largest initial estimate is 2,000,000, in 2004, while that year's median is 9,500. In every year the average is well above the median: 1.8 to 4.7 times higher.
- **The distribution has two peaks, and both move up in steps, not gradually.** Peak locations come from the plotted density curves:
  - **Upper peak:** about 3,400–3,600 for 1988–1992, about 7,500–8,200 for 1993–1997, and about 10,000–11,700 for 1998–2005.
  - **Lower peak:** about 500–600 through 2001, then about 1,100–1,200 from 2002.
  - **Share above 3,000:** rises from 32–37% of claims in 1988–1991 to 58% in 2005.

  Jumps like these look more like changes in the insurer's standard reserve amounts than steady inflation. This fits the round reserve amounts noted earlier, such as 500, 1,000, 9,500 and 10,000. 2006 shows only the lower peak, at about 1,200, because it has few claims.

