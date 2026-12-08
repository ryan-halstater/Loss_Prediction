# Initial Claim Cost by Year, Default Reserves Removed (training data)

Goal: repeat `initial_cost_by_year.md` without the claims whose initial estimate is one of the insurer's standard reserves (default estimates). The question is the same: how the **unadjusted** initial claim cost (`InitialIncurredCalimsCost`, as recorded, not converted to 2005 dollars) has changed over the years in `input_data/train.csv`.

**What was removed:** every claim whose initial cost equals a low or high standard reserve **in use in its reported year**, using the reserve schedule in `standard_reserves_by_year.md`:

| Reported years | Low reserve | High reserve |
|---|---|---|
| 1988–1992 | 500 | 3,500 |
| 1993–1997 | 500 | 7,500 |
| 1998–2000 | 500 | 10,000 |
| 2001 | 500 | 9,500, 10,000 |
| 2002–2006 | 1,000, 1,500 | 9,500, 10,000 |

A value is only removed in the years it is a reserve. For example, a claim of 3,500 reported in 1995 is kept. This drops **19,064 of 54,000** training claims (35%): 10,382 at a low reserve and 8,682 at a high reserve. **34,936** claims remain. Each year's count matches the "other" bucket in `standard_reserves_by_year.md`. Nothing else differs from the original analysis.

How to read this table:
- **Year** is the year of `DateReported`. The initial estimate is assumed to be made when the claim is reported, the same assumption used for the inflation adjustment in `engineered_variable_descriptions.md`.
- **Reserves removed** lists that year's low reserve(s), then the high reserve(s).
- **Claims kept (dropped: low + high)** is the number of claims left that year, with the number removed at a low and at a high reserve in brackets.
- **Average initial claims cost** is the mean of the claims kept. It comes from `exploration_code/initial_cost_by_year_no_default_reserves.csv`, which `exploration_code/initial_cost_by_year_no_default_reserves.py` produces. That script imports the reserve schedule from `exploration_code/standard_reserves_by_year.py`, so the two always agree. This markdown was written from the script's output, so update it if the data or the schedule changes.
- **Original average** is the same year's average with every claim included, copied from `initial_cost_by_year.md` for comparison.
- **Density of initial claims cost** shows the distribution of the claims kept, as a kernel density plot. The images are in `exploration_code/exploration_visuals/initial_cost_by_year_nodr/` ("nodr" = no default reserves; the short name keeps the image paths under Windows' 260-character path limit).

Plot conventions (the same as the original):
- The x-axis is log10(cost) because the costs are heavily right-skewed.
- The red dashed line marks the year's average.
- All years share the same x-axis **and** y-axis, so the curves can be compared directly as you scroll. The shared axes are computed from the filtered data, so they are not guaranteed to match the original plots exactly. Compare this page's plots with each other.

| Year | Reserves removed (low; high) | Claims kept (dropped: low + high) | Average initial claims cost | Original average (all claims) | Density of initial claims cost |
|---|---|---|---|---|---|
| 1988 | 500; 3,500 | 2,212 (175 + 383) | 3,828.60 | 3,572.87 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1988.png" width="260"> |
| 1989 | 500; 3,500 | 2,215 (312 + 452) | 3,395.13 | 3,107.83 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1989.png" width="260"> |
| 1990 | 500; 3,500 | 2,212 (319 + 429) | 2,774.01 | 2,634.16 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1990.png" width="260"> |
| 1991 | 500; 3,500 | 2,167 (345 + 499) | 3,299.48 | 3,011.95 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1991.png" width="260"> |
| 1992 | 500; 3,500 | 2,253 (260 + 501) | 4,039.27 | 3,644.32 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1992.png" width="260"> |
| 1993 | 500; 7,500 | 2,248 (291 + 413) | 4,760.60 | 4,723.86 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1993.png" width="260"> |
| 1994 | 500; 7,500 | 2,198 (170 + 552) | 5,534.31 | 5,612.82 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1994.png" width="260"> |
| 1995 | 500; 7,500 | 2,158 (295 + 536) | 4,309.03 | 4,505.32 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1995.png" width="260"> |
| 1996 | 500; 7,500 | 2,332 (299 + 398) | 5,043.40 | 4,917.70 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1996.png" width="260"> |
| 1997 | 500; 7,500 | 2,267 (350 + 404) | 5,784.28 | 5,401.51 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1997.png" width="260"> |
| 1998 | 500; 10,000 | 1,730 (609 + 690) | 7,879.53 | 6,878.87 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1998.png" width="260"> |
| 1999 | 500; 10,000 | 1,345 (940 + 627) | 11,179.35 | 7,478.10 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_1999.png" width="260"> |
| 2000 | 500; 10,000 | 1,520 (909 + 566) | 15,856.55 | 10,088.97 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_2000.png" width="260"> |
| 2001 | 500; 9,500, 10,000 | 1,800 (786 + 466) | 18,130.75 | 12,309.42 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_2001.png" width="260"> |
| 2002 | 1,000, 1,500; 9,500, 10,000 | 1,709 (856 + 513) | 19,985.53 | 13,029.65 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_2002.png" width="260"> |
| 2003 | 1,000, 1,500; 9,500, 10,000 | 1,291 (1,195 + 484) | 25,254.81 | 13,034.50 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_2003.png" width="260"> |
| 2004 | 1,000, 1,500; 9,500, 10,000 | 1,492 (1,155 + 407) | 31,799.54 | 17,276.33 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_2004.png" width="260"> |
| 2005 | 1,000, 1,500; 9,500, 10,000 | 1,660 (1,019 + 344) | 30,112.81 | 18,045.57 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_2005.png" width="260"> |
| 2006 | 1,000, 1,500; 9,500, 10,000 | 127 (97 + 18) | 36,128.97 | 20,140.00 | <img src="../exploration_code/exploration_visuals/initial_cost_by_year_nodr/initial_cost_nodr_2006.png" width="260"> |

2006 covers only 127 claims after filtering (242 before), all reported between January and September 2006: the claims from late-2005 accidents that were reported after the year ended. Its average is less reliable than the other years'.

## Growth relative to 1988

Each year's average initial claims cost is divided by the 1988 average of the claims kept (3,828.60), giving a **standardized** cost with 1988 = 1.00. For example, 1990 = 0.72, 2000 = 4.14 and 2005 = 7.87 (originally 0.74, 2.82 and 5.05). The per-year values are in the `ratio_to_1988` column of `exploration_code/initial_cost_by_year_no_default_reserves.csv`.

`exploration_code/initial_cost_by_year_no_default_reserves.py` computes both geometric means below and writes them to `exploration_code/initial_cost_growth_summary_no_default_reserves.csv`. Both use the 17 years **1989–2005**: 1988 is left out because its ratio is 1 by construction, and 2006 because it is a partial year.

| Measure | Value | Original (all claims) | Meaning |
|---|---|---|---|
| Geometric mean of the standardized costs (ratio to 1988) | **2.1922** | 1.8603 | Across 1989–2005, a typical year's average initial cost was about 2.19 times the 1988 level. |
| Average annual growth factor (geometric mean of year-over-year ratios) | **1.1290** | 1.0999 | The average rose about **12.9% per year**. This equals (2005 average ÷ 1988 average)^(1/17) = 7.8652^(1/17). |

For comparison, Australian CPI grew about 3.05% per year over 1988–2005 (factor 1.0305, from the annual CPI figures in `engineered_variable_descriptions.md`). Without the default reserves, the initial estimates grew about 9.6% per year faster than general inflation (1.1290 ÷ 1.0305 = 1.096), compared with 6.7% with all claims.

The two measures answer different questions:
- **The geometric mean of the ratios** summarizes the *level* over the whole period, so it depends on the path: years that stayed near the 1988 level (1989–1991 were below 1.00 and 1992 was 1.06) pull it down. Here 1995 also dips back to 1.13.
- **The annual growth factor** depends only on the first and last years. It is the standard trend figure for projecting costs forward. 2005 (30,113) is slightly below 2004 (31,800), so a 1988–2004 trend would be a little steeper.

## Observations

- **Removing the defaults barely changes the early years but sharply raises the later ones.** For 1988–1997 the averages are within about −4% to +11% of the originals. From 1999 on they are 47–94% higher (1998: +15%). Two facts explain this:
  - The share of claims at a reserve is fairly steady at 20–28% for 1988–1997, then jumps to 41–57% from 1998 (see `standard_reserves_by_year.md`).
  - In the later years the reserves sit well below the typical real estimate. The high reserve of 9,500–10,000 is below the median of the claims kept from 2001 on (12,000–20,000), and the low reserves of 500–1,500 are far below it. In 1988–1992 the high reserve of 3,500 is close to the average of the claims kept, so removing it changes little.

  So the defaults hold the original averages down more and more over time. The real (non-default) estimates rose much faster than the original page suggests.
- **The rise far outpaces inflation.** The average went from 3,828.60 in 1988 to 30,112.81 in 2005, 7.9 times higher (5.1 with all claims). Australian CPI rose only 1.67 times over the same period (see `engineered_variable_descriptions.md`). In 2005 dollars, the average still rose about 4.7 times. Report year (or accident year) remains worth keeping as a model feature.
- **The rise is broad, not driven by a few large claims.** The median rises from 1,670 in 1988 to 20,000 in 2005. Excluding each year's top 1% of claims also leaves the trend intact: that trimmed average goes from 3,107 to 27,949.
- **The averages are still pulled up by very large claims.** The largest initial estimate is still 2,000,000, in 2004, while that year's median is 20,000. In every year the average is above the median: 1.5 to 4.3 times higher (1.8 to 4.7 with all claims). The gap is largest in 1994–1998 (3.5–4.3) and smallest from 2001 (about 1.5–1.8).
- **Most of the stepped two-peak shape was the reserves themselves.** Peak locations come from the plotted density curves:
  - **1988–1992:** the original upper peak at about 3,400–3,600 disappears. 1989–1991 have a single peak at about 670–710. (1988 has smaller bumps near 2,000 and 9,200; 1992 has one near 4,700.)
  - **1993–1997:** the original upper peak at about 7,500–8,200 is gone. A lower peak stays at about 820–900, and a weaker upper bump appears at different places each year (about 3,500 in 1993, 12,000 in 1994, 8,000 in 1996, 9,800 in 1997).
  - **1999** is a transition year, with three similar-sized peaks near 1,000, 5,400 and 19,900.
  - **2000–2005:** the main peak is now well above any reserve, at about 16,600–19,300. A smaller lower peak sits at about 1,100–1,200 for 2000–2001 and about 2,200–2,400 for 2002–2005.
  - **Share above 3,000:** rises from 23–32% of claims in 1988–1992 to 84–85% in 2004–2005 (originally 32–37% in 1988–1991 and 58% in 2005).

  With the defaults gone, the remaining distribution moves up much more smoothly than the original, which looked like step changes in the reserve amounts.
- **Some default-like values remain.** The schedule may miss a few defaults, mainly around the years it changes:
  - The most common value left in 1993 is 3,500 (178 claims), the high reserve the schedule ends in 1992.
  - The most common value left in 1997 is 10,000 (214 claims), the high reserve the schedule starts in 1998.

  So the switch between reserves probably overlapped the calendar boundary. Round values such as 1,000 (common in 1993–2001), 2,000, 5,000, 15,000 and 25,000 also stay common. Whether they are defaults too is worth checking in `common_values_imputation.md` before relying on these averages.
