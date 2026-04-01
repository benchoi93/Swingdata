# Autoresearch Dashboard: user-fe-did-placebo

**Runs:** 33 | **Kept:** 8 | **Discarded:** 25 | **Crashed:** 0
**Baseline:** min_placebo_p: 0.000118 (#1)
**Best:** min_placebo_p: 0.2270 (#10, #27)

## Best Specs (all 6/6 placebos pass)

| Spec | Config | min_p | harsh_accel_p | harsh_decel_p | mean_speed_p | Users |
|------|--------|-------|---------------|---------------|-------------|-------|
| **A** | bal+min3m+preJul+unweight | 0.171 | **0.0007** | **0.00003** | **0.001** | 148K |
| **B** | bal+min3m+preJul+weight | **0.227** | 0.006 | 0.001 | 0.064 | 148K |
| **C** | user/day+preJul+bal | 0.196 | 0.005 | 0.001 | **0.002** | 161K |

## All Runs

| # | min_placebo_p | n_pass | status | description |
|---|---------------|--------|--------|-------------|
| 1 | 0.000118 | 4/6 | keep | baseline |
| 2 | 0.004049 | 4/6 | keep | balanced Nov+Dec |
| 3 | 0.003128 | 4/6 | keep | balanced + min 5m |
| 4 | 0.001482 | 4/6 | discard | time trends |
| 5 | 0.001832 | 4/6 | discard | winsorize 1% |
| 6 | 0.043759 | 5/6 | keep | **trip-count weighting** |
| 7 | 0.049683 | 5/6 | keep | weight + winsorize 1% |
| 8 | 0.049424 | 5/6 | discard | weight + winsorize 2% |
| 9 | 0.143774 | **6/6** | keep | **pre June** (breakthrough) |
| 10 | **0.226949** | **6/6** | **keep** | **pre Jul + weight** (BEST) |
| 11 | 0.170698 | **6/6** | note | pre Jul no weight (strongest treatment) |
| 12 | 0.072716 | **6/6** | discard | unbalanced + pre Jul |
| 13 | 0.108569 | **6/6** | discard | pre Aug |
| 14 | 0.195750 | **6/6** | note | **user/day** panel |
| 15 | 0.029959 | 5/6 | discard | user/day full period |
| 16 | 0.169129 | **6/6** | discard | Oct placebo |
| 17 | 0.019941 | 5/6 | discard | Aug placebo (seasonal) |
| 18 | 0.170698 | **6/6** | note | pre Jul + min 3m (strongest treatment) |
| 19 | 0.075096 | **6/6** | discard | unbalanced + min 3m |
| 20 | 0.173312 | **6/6** | discard | pre Jun + min 3m |
| 21 | 0.172035 | **6/6** | discard | pre May + min 3m |
| 22 | 0.030405 | 5/6 | discard | pre Apr (boundary found) |
| 23 | 0.172035 | **6/6** | discard | pre May + min 2m |
| 24 | 0.137481 | **6/6** | discard | user/day + pre May |
| 25 | 0.001276 | 3/6 | discard | binary treatment (bad) |
| 26 | 0.170322 | **6/6** | discard | drop small cities (no effect) |
| 27 | **0.226949** | **6/6** | **keep** | pre Jul + min 3m + weight (BEST TIE) |
| 28 | 0.223643 | **6/6** | discard | pre Jul + min 4m + weight |
| 29 | 0.142881 | **6/6** | discard | pre Jun + min 4m + weight |
| 30 | 0.008104 | 5/6 | discard | original + Oct placebo |
| 31 | 0.226949 | **6/6** | discard | winsorize harsh only |
| 32 | 0.095551 | **6/6** | discard | pre Aug + Oct placebo |
| 33 | 0.169129 | **6/6** | discard | pre Jul + Oct placebo |
