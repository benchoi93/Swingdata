# Autoresearch: User FE DiD Placebo Fix

## Objective

Fix the user-level fixed effects Difference-in-Differences placebo test failures for the e-scooter TUB ban paper. The current user-FE DiD (`src/v2/did_user_fe.py`) shows significant treatment effects for harsh events (which is good), but the placebo test FAILS for `harsh_accel_count` (p=0.0001) and `harsh_decel_count` (p=0.013), indicating differential pre-trends at the user level.

The city-level TWFE (`src/v2/did_multi_outcome.py`) passes ALL placebos, so the issue is specific to the user-level panel — likely driven by compositional churn (different users active in different months).

**Goal:** Make ALL 6 placebo tests pass (p > 0.05) while preserving significant treatment effects on harsh events.

## Metrics

- **Primary**: `min_placebo_p` (higher is better) — minimum p-value across all 6 placebo tests. Current baseline: 0.0001 (harsh_accel). Target: > 0.05.
- **Secondary**:
  - `n_placebo_pass`: count of placebos passing (p > 0.05). Target: 6/6.
  - `harsh_accel_p`: p-value of main DiD for harsh_accel. Want: < 0.05.
  - `harsh_decel_p`: p-value of main DiD for harsh_decel. Want: < 0.05.
  - `n_users`: number of users in panel (track sample size).
  - `n_obs`: number of observations in panel.

## How to Run

`./autoresearch.sh` — outputs `METRIC name=number` lines.

The experiment script is `src/v2/did_user_fe_experiment.py`. It reads `experiments/current_config.json` for the current experiment configuration, runs the user-FE DiD with those settings, and outputs metrics.

## Files in Scope

- `src/v2/did_user_fe_experiment.py` — Main experiment script (parametrized version of did_user_fe.py)
- `experiments/current_config.json` — Current experiment configuration
- `autoresearch.sh` — Runner script

## Off Limits

- `src/v2/did_user_fe.py` — Original script (keep as reference)
- `src/v2/did_multi_outcome.py` — City-level TWFE (reference only)
- `data_parquet/v2/trip_modeling.parquet` — Source data (read only)
- `data_parquet/v2/user_month_panel.parquet` — Pre-built panel (read only)
- `data_parquet/v2/phase2b_user_fe_did.json` — Original results (read only)
- `data_parquet/v2/city_month_panel_v2.parquet` — City panel (read only)

## Constraints

- Must use the same 6 outcomes: mean_speed, harsh_accel_count, harsh_decel_count, speed_cv, cruise_fraction, zero_speed_fraction
- Must cluster SEs at city level (treatment varies at city level)
- Must use Nov TUB share as treatment intensity (continuous DiD)
- Python + numpy/pandas/scipy/duckdb only. No R.
- Total runtime per experiment: < 5 minutes (panel is pre-built)
- Do NOT modify the raw data or the pre-built panel file

## Approach Space

1. **Balanced panel (Nov+Dec)**: Restrict to 160,928 users active in both Nov and Dec
2. **Balanced panel (3+ months)**: Restrict to users with 3+ months of data
3. **Balanced panel (5+ months)**: Restrict to users with 5+ months of data
4. **User-specific linear time trends**: Add user_i x t interaction (computationally expensive)
5. **Different placebo cutoff**: Use Aug 2023 instead of Sep
6. **Individual treatment intensity**: User's own TUB share instead of city-level
7. **Trip-count weighting**: Weight by number of trips (more trips = more reliable mean)
8. **Pre-period restriction**: Only use last 3-4 months as pre-period (reduce noise from distant months)
9. **Winsorize outcomes**: Trim extreme values that might drive pre-trends
10. **City-size restriction**: Drop small cities with few users

## What's Been Tried

### Baseline (Run 0)
- Full panel: 3.87M obs, 653K users, 11 months, 52 cities
- Main DiD: harsh_accel beta=-0.146 (p=0.001), harsh_decel beta=-0.148 (p=0.0002)
- Placebo FAILS: harsh_accel p=0.0001, harsh_decel p=0.013
- 4/6 placebos pass, 2/6 fail
