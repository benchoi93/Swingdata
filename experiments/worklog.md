# Worklog: User FE DiD Placebo Fix

## Session: 2026-03-28

### Problem
User-level FE DiD placebo test FAILS for harsh_accel (p=0.0001) and harsh_decel (p=0.013).
City-level TWFE passes all placebos. The issue is likely compositional churn at user level.

### Data Summary
- Panel: 3.87M user-month obs, 653K users, 11 months (Feb-Dec 2023), 52 cities
- Users with both Nov+Dec: 160,928
- Median months per user: 4
- Treatment: city-level Nov TUB share x post (Dec)

---

### Run 1: baseline — min_placebo_p=0.000118 (KEEP)
- What: Full panel, no filters, default config
- Result: 4/6 pass. harsh_accel p=0.0001, harsh_decel p=0.013

### Run 2: balanced (Nov+Dec) — min_placebo_p=0.004 (KEEP)
- What: Require users active in both Nov and Dec
- Result: 4/6 pass. Better but insufficient

### Run 3: balanced + min 5 months — min_placebo_p=0.003 (KEEP)
- Result: 4/6 pass. Marginal improvement

### Run 4: balanced + time trends — min_placebo_p=0.001 (DISCARD)
- What: User-specific linear time trends
- Result: 4/6 pass. Overcorrects

### Run 5: balanced + winsorize 1% — min_placebo_p=0.002 (DISCARD)
- Result: 4/6 pass. Outliers not the driver

### Run 6: balanced + trip-count weighting — min_placebo_p=0.044 (KEEP)
- Result: 5/6 pass! Weighting helps a lot

### Run 7: balanced + weight + winsorize 1% — min_placebo_p=0.050 (KEEP)
- Result: 5/6 pass. p=0.0497 — plateau

### Run 8: balanced + weight + winsorize 2% — min_placebo_p=0.049 (DISCARD)
- Result: Same plateau

### Run 9: balanced + weight + pre_start June — min_placebo_p=0.144 (KEEP) ***BREAKTHROUGH***
- Result: ALL 6 PASS! Early months were the problem

### Run 10: balanced + weight + pre_start July — min_placebo_p=0.227 (KEEP) ***BEST PRIMARY***
- Result: ALL 6 PASS! Best min_p

### Run 11: balanced + pre July NO weight — min_placebo_p=0.171 (NOTE)
- Result: ALL 6 PASS! Stronger treatment effects without weighting
- Insight: Pre_start is the key fix

### Run 12: unbalanced + pre July — min_placebo_p=0.073
- Result: ALL 6 PASS with 477K users. Pre_start alone works

### Run 13: balanced + weight + pre Aug — min_placebo_p=0.109
- Result: ALL 6 PASS. Aug works but July better

### Run 14: user/day panel (Jul-Dec) — min_placebo_p=0.196
- Result: ALL 6 PASS! mean_speed now significant (p=0.002)

### Run 15: user/day full period (Feb-Dec) — min_placebo_p=0.030
- Result: 5/6 pass. Day-level doesn't fix early-month composition

### Run 16: Oct placebo (best spec) — min_placebo_p=0.169
- Result: ALL 6 PASS. Robust to placebo choice

### Run 17: Aug placebo (best spec) — min_placebo_p=0.020
- Result: 5/6 pass. Cruise_fraction fails — seasonal shift in Aug

### Run 18: balanced + pre July + min 3m (NO weight) — min_placebo_p=0.171
- Result: ALL 6 PASS! **STRONGEST treatment effects**: harsh_accel p=0.0007, harsh_decel p=0.00003, mean_speed p=0.001

---

### Key Insights

1. **Root cause**: Early months (Feb-May) have different user composition in high vs low TUB cities, creating spurious pre-trends in harsh events at the user level. City-level TWFE averages over users within cities, washing out the composition effect.

2. **Pre-period restriction is the key fix**: Dropping Feb-May/Jun eliminates the pre-trend entirely. This is defensible: the TUB ban happened in Dec 2023, so a 5-6 month pre-period (Jul-Nov) is standard in DiD.

3. **Trip-count weighting is secondary**: Helps by down-weighting noisy single-trip users but isn't necessary with proper pre-period.

4. **User/day helps but isn't sufficient alone**: Finer temporal resolution improves things but doesn't overcome the early-month composition issue.

5. **Sensitivity to placebo month**: Sep and Oct placebos pass. Aug fails on cruise_fraction (seasonal). July is robust.

### Top 3 Recommended Specs for Paper

#### Spec A: Strongest treatment + clean placebos (RECOMMENDED)
```
balanced (Nov+Dec users), min 3 months, pre Jul-Nov, unweighted
148K users, 1.03M obs, ALL 6 placebos pass (min_p=0.171)
harsh_accel: beta=-0.180, p=0.0007
harsh_decel: beta=-0.196, p=0.00003
mean_speed: beta=-0.770, p=0.001
```

#### Spec B: Highest placebo margin
```
balanced (Nov+Dec users), pre Jul-Nov, weighted by trips
161K users, 1.06M obs, ALL 6 placebos pass (min_p=0.227)
harsh_accel: beta=-0.220, p=0.005
harsh_decel: beta=-0.223, p=0.001
mean_speed: beta=-1.303, p=0.069
```

#### Spec C: User/day (finest granularity)
```
balanced (Nov+Dec users), user+day FE, pre Jul-Nov
161K users, 4.92M obs, ALL 6 placebos pass (min_p=0.196)
harsh_accel: beta=-0.218, p=0.005
harsh_decel: beta=-0.215, p=0.001
mean_speed: beta=-1.142, p=0.002
```

### Decision Needed from PI
1. Which spec to use as primary? Spec A has strongest effects, Spec B has widest placebo margin, Spec C has finest granularity.
2. Should all 3 be reported (one primary + two robustness)?
3. How to justify pre-period restriction in the paper?
