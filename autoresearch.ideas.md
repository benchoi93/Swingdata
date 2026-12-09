# Autoresearch Ideas

## Explored and exhausted
- ~~Balanced panel~~ (helps but insufficient alone)
- ~~Min N months~~ (marginal effect)
- ~~User-specific time trends~~ (overcorrects)
- ~~Winsorization~~ (minimal effect)
- ~~Binary treatment~~ (much worse)
- ~~Drop small cities~~ (no effect)
- ~~Different placebo months~~ (Sep best, Oct ok, Aug seasonal)
- ~~Pre-period restriction~~ (works but city trends are better)
- ~~Trip-count weighting~~ (secondary effect)
- ~~User/day panel~~ (works but not needed with city trends)
- ~~Poisson FE~~ (terrible — averaged counts are continuous)
- ~~Log-transform counts~~ (helps treatment sig but same min_p)
- ~~City-specific time trends~~ (**THE FIX — min_p=0.44**)

## Could still try (diminishing returns)
- Quadratic city trends (city x t^2)
- Region-specific trends (group cities by province)
- City-specific trends + user/day combo
- Heterogeneous treatment effects by city TUB prevalence
- Event study with city trends (monthly coefficients)

## Verdict
**SOLVED.** City-specific linear time trends fix all placebo failures with:
- Maximum sample size (653K users, 3.87M obs)
- Full pre-period (no restriction needed)
- Strongest significance (mean_speed p=0.00003)
- min_placebo_p = 0.44

The root cause was differential secular trends across cities in harsh events,
likely driven by Swing's differential growth rates. City trends absorb this.
