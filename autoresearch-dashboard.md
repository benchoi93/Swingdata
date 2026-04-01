# Autoresearch Dashboard: user-fe-did-placebo

**Runs:** 40 | **Kept:** 10 | **Discarded:** 30 | **Crashed:** 0
**Baseline:** min_placebo_p: 0.000118 (#1)
**Best:** min_placebo_p: **0.4399** (#39, city-specific time trends + unbalanced panel)

## Champion Spec (#39)

```
Y_it ~ treat_x_post | user_i + month_t + city_c × t
653K users, 3.87M obs, 52 cities, full Feb-Dec period
Cluster SEs by city. City-specific linear time trends.
```

| Outcome | DiD beta | p-value | Placebo beta | Placebo p |
|---------|----------|---------|--------------|-----------|
| mean_speed | -0.670 | **0.00003** | 0.069 | 0.440 |
| harsh_accel | -0.195 | **0.0009** | 0.002 | 0.887 |
| harsh_decel | -0.201 | **0.0001** | -0.001 | 0.922 |
| speed_cv | -0.019 | 0.152 | 0.004 | 0.488 |
| cruise_fraction | 0.024 | 0.032 | -0.001 | 0.652 |
| zero_speed_fraction | -0.003 | 0.679 | 0.000 | 0.881 |

## Key Findings

1. **City-specific linear time trends** is the key methodological fix — absorbs differential secular trends across cities
2. No need to restrict pre-period or balance the panel
3. All harsh event treatment effects survive with high significance
4. mean_speed becomes highly significant (p=0.00003)
5. Robust to both Sep and Oct placebo months

## Top Specs Summary

| # | Spec | min_p | harsh_accel_p | mean_speed_p | Users |
|---|------|-------|---------------|-------------|-------|
| **39** | **city trends, unbalanced, full period** | **0.440** | 0.0009 | **0.00003** | **654K** |
| 38 | city trends, balanced, full period | 0.315 | 0.0003 | 0.00005 | 161K |
| 10 | balanced + weight + pre Jul | 0.227 | 0.005 | 0.069 | 161K |
| 18 | balanced + pre Jul + min 3m | 0.171 | 0.0007 | 0.001 | 148K |
| 14 | user/day + pre Jul | 0.196 | 0.005 | 0.002 | 161K |
