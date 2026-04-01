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

### Key Insights
(updated as experiments progress)

### Next Ideas
1. Balanced panel (Nov+Dec users only)
2. Min 3+ months per user
3. Min 5+ months per user
4. User-specific linear time trends
5. Different placebo cutoff (Aug)
6. Trip-count weighting
7. Pre-period restriction (last 4 months only)
8. Winsorize outcomes (1%, 5%)
9. Drop small cities
10. Combine: balanced + winsorize + weight
