# Religion in Bulgaria, 2036 (EVS/WVS, waves 1991, 1999, 2008, 2017)

Run: `python3 -I religion2036.py` (tables -> output/*.csv), then `python3 -I make_figures.py`.
Needs BG_EVS.csv (path set at top of religion2036.py). numpy, pandas, matplotlib only.

Definitions: believing = F050 (God); belonging = F024 (denomination); practising = F028 in 1-3 (monthly or more).
Birth cohorts = decades. Weight = S017 (rescaled per wave). Missing codes -1..-4 -> NaN.
Cells with n<30 are flagged and not used to fit cohort effects.

Model: logit p = cohort effect + period effect (weighted logistic, light ridge). Period effect extrapolated:
 central = latest drift decaying at the ratio of the last two intervals; plateau = drift stops;
 low/high = drift reverses/continues at the fastest pace of the last two intervals.
 Cohorts not yet observed start at the nearest observed cohort, moved +/-1 x |cohort slope| in low/high.

Range: "most likely" = bootstrap 5-95% of the central scenario (500 resamples within wave);
 "stress" = 5th pct of low to 95th pct of high.

Demography (ASSUMED, not survey): unweighted 2017 age structure (S017 distorts age), Gompertz mortality calibrated
 so 66-68% of 2017 adults are alive in 2036, 5.9M adults in 2017, births 2000-2018 about 1.33M. 

Sensitivity: output/sensitivity_demography.csv (effect <= 0.5 pp).

Back-cast: same pipeline trained on early waves; target wave's own cohort mix taken as known (tests the attitude model only).

Caveats: age/period/cohort not separately identifiable; only 4 waves; 1999 attendance is non-monotone; migration ignored.
