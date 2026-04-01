# Autoresearch Dashboard: user-fe-did-placebo

**Runs:** 14 | **Kept:** 6 | **Discarded:** 8 | **Crashed:** 0
**Baseline:** min_placebo_p: 0.000118 (#1)
**Best:** min_placebo_p: 0.2270 (#10, +192,203%)

| # | commit | min_placebo_p | n_pass | harsh_accel_p | harsh_decel_p | n_users | status | description |
|---|--------|---------------|--------|---------------|---------------|---------|--------|-------------|
| 1 | fefa417 | 0.000118 | 4/6 | 0.001458 | 0.000175 | 653,568 | keep | baseline |
| 2 | fefa417 | 0.004049 (+3,331%) | 4/6 | 0.001245 | 0.000235 | 160,928 | keep | balanced Nov+Dec |
| 3 | fefa417 | 0.003128 (+2,551%) | 4/6 | 0.002294 | 0.000102 | 121,589 | keep | balanced + min 5 months |
| 4 | fefa417 | 0.001482 (+1,156%) | 4/6 | 0.000282 | 0.000047 | 160,928 | discard | balanced + time trends |
| 5 | fefa417 | 0.001832 (+1,453%) | 4/6 | 0.001285 | 0.000186 | 160,928 | discard | balanced + winsorize 1% |
| 6 | fefa417 | 0.043759 (+36,988%) | 5/6 | 0.008296 | 0.001230 | 160,928 | keep | balanced + weight |
| 7 | fefa417 | 0.049683 (+42,010%) | 5/6 | 0.007944 | 0.001857 | 160,928 | keep | balanced + weight + winsorize 1% |
| 8 | fefa417 | 0.049424 (+41,791%) | 5/6 | 0.008800 | 0.003854 | 160,928 | discard | balanced + weight + winsorize 2% |
| 9 | 5ba5657 | 0.143774 (+121,741%) | **6/6** | 0.006514 | 0.001151 | 160,928 | keep | **balanced + weight + pre June** |
| 10 | 3054857 | **0.226949** (+192,203%) | **6/6** | 0.005476 | 0.001093 | 160,928 | **keep** | **balanced + weight + pre July** |
| 11 | 3054857 | 0.170698 (+144,582%) | **6/6** | 0.000482 | 0.000051 | 160,928 | discard | balanced + pre July (no weight) |
| 12 | 3054857 | 0.072716 (+61,504%) | **6/6** | 0.000886 | 0.000052 | 477,023 | discard | unbalanced + pre July |
| 13 | 3054857 | 0.108569 (+91,880%) | **6/6** | 0.004233 | 0.001160 | 160,928 | discard | balanced + weight + pre Aug |
| 14 | c97bb1a | 0.195750 (+165,792%) | **6/6** | 0.005307 | 0.001081 | 160,928 | discard | user/day panel |
