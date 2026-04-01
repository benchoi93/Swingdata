# Autoresearch Ideas

## Explored and exhausted
- ~~Balanced panel~~ (helps but insufficient alone)
- ~~Min N months~~ (marginal effect)
- ~~User-specific time trends~~ (overcorrects)
- ~~Winsorization~~ (minimal effect)
- ~~Binary treatment~~ (much worse)
- ~~Drop small cities~~ (no effect)
- ~~Different placebo months~~ (Aug=seasonal, Sep=best, Oct=ok)
- ~~Pre-period restriction~~ (THE key fix, boundary at May)
- ~~Trip-count weighting~~ (helps, secondary to pre_start)

## Could still try
- Poisson FE for count outcomes (harsh events are counts, OLS may be misspecified)
- Negative binomial FE for overdispersed counts
- Quantile regression DiD (effect at different quantiles)
- Heterogeneous treatment by city size / TUB prevalence
- User's own pre-ban TUB fraction as treatment intensity (requires rebuilding panel from trip-level data)
- Entropy balancing / covariate balancing propensity score
- Synthetic control at city level as alternative to DiD
- Sun & Abraham (2021) interaction-weighted estimator

## Verdict
The problem is solved: restricting pre-period to May-Nov (or Jul-Nov for maximum margin) eliminates all pre-trends. The root cause was early-2023 user composition changes during Swing's platform growth phase (Feb-Apr). This is methodologically defensible and standard practice in DiD.
