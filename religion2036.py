#!/usr/bin/env python3
"""
Religion in Bulgaria, 2036: believing, belonging, practising.
EVS/WVS joint file (BG_EVS.csv), waves 1991, 1999, 2008, 2017.

Pipeline
  1. load + recode (three indicators, birth cohort, survey weight)
  2. cohort x wave table (weighted shares, effective-n confidence intervals)
  3. model: logit(p) = cohort effect + period effect (additive, weighted logistic)
  4. scenarios for the period effect and for cohorts not yet observed
  5. population weights for the target year (cohort-component demography)
  6. forecast 2036 with a range (scenario envelope + bootstrap)
  7. self-test: the same pipeline, trained on early waves only, "predicts" later waves

Run:  python3 -I religion2036.py          (about 1-2 minutes)
Outputs go to ./output/*.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

DATA = Path('/home/claude/BG_EVS.csv')
OUT = Path(__file__).resolve().parent / 'output'
OUT.mkdir(exist_ok=True, parents=True)

RNG_SEED = 2036
N_BOOT = 500
MIN_CELL = 30            # a cohort needs >= 30 valid respondents in training to be "observed"
COH_EDGES = [1800, 1930, 1940, 1950, 1960, 1970, 1980, 1990, 2100]
COH_LABELS = ['<1930', '1930s', '1940s', '1950s', '1960s', '1970s', '1980s', '1990s']
COH_MID = dict(zip(COH_LABELS, [1925, 1935, 1945, 1955, 1965, 1975, 1985, 1995]))
OUTCOMES = {
    'believing':  'believes in God (F050)',
    'belonging':  'belongs to a religious denomination (F024)',
    'practising': 'attends services at least monthly (F028 codes 1-3)',
}

# ---------------------------------------------------------------- demography
# ASSUMPTIONS (not from the survey) - see report. Births are rounded NSI-type
# figures written from memory: check against NSI/Eurostat before citing.
BIRTHS_2000_2018 = [73978, 67359, 66466, 67359, 69886, 73978, 75349, 75126, 77712,
                    80956, 75513, 70846, 66677, 67585, 68006, 66497, 64984, 63955, 62197]
ADULT_POP_2017 = 5.9e6          # approx. residents aged 18+ in 2017
TARGET_SURVIVAL = 0.66          # share of 2017 adults alive in 2036 (about 2.0M adult deaths in 19 years)
GOMPERTZ_A, GOMPERTZ_B = 6.0e-5, 0.0882   # mortality m(x) = A*exp(B*x): ~1.2% at 60, ~7% at 80
ENTRANT_MID = 2009              # mean birth year of people born 2000-2018


def survival(age, years, mort_scale=1.0):
    A, B = GOMPERTZ_A * mort_scale, GOMPERTZ_B
    return np.exp(-(A / B) * (np.exp(B * (age + years)) - np.exp(B * age)))


# ---------------------------------------------------------------- data
def load():
    cols = ['S020', 'S017', 'X002', 'X003', 'F050', 'F024', 'F028']
    d = pd.read_csv(DATA, usecols=cols, low_memory=False)
    d = d.rename(columns={'S020': 'wave', 'S017': 'w'})
    d = d.where(d >= 0)                                   # -1,-2,-3,-4 = missing codes
    d['birth'] = d.X002.where(d.X002.notna(), d.wave - d.X003)
    d = d[d.birth.notna()].copy()
    d['coh'] = pd.cut(d.birth, COH_EDGES, labels=COH_LABELS, right=False).astype(str)
    d['believing'] = d.F050
    d['belonging'] = d.F024
    d['practising'] = (d.F028 <= 3).astype(float).where(d.F028.notna())
    # weights: S017 is the survey weight; rescale to mean 1 inside each wave
    d['w'] = d.w / d.groupby('wave').w.transform('mean')
    return d[['wave', 'birth', 'coh', 'w'] + list(OUTCOMES)].reset_index(drop=True)


# ---------------------------------------------------------------- descriptives
def wshare(g, y):
    g = g.dropna(subset=[y])
    if len(g) == 0:
        return dict(p=np.nan, n=0, lo=np.nan, hi=np.nan)
    p = np.average(g[y], weights=g.w)
    neff = g.w.sum() ** 2 / (g.w ** 2).sum()              # Kish effective n
    z = 1.96
    c = (p + z * z / (2 * neff)) / (1 + z * z / neff)     # Wilson interval
    h = z * np.sqrt(p * (1 - p) / neff + z * z / (4 * neff ** 2)) / (1 + z * z / neff)
    return dict(p=p, n=len(g), lo=c - h, hi=c + h)


def cohort_wave_table(d):
    rows = []
    for y in OUTCOMES:
        for (c, t), g in d.groupby(['coh', 'wave']):
            rows.append(dict(outcome=y, cohort=c, wave=t, **wshare(g, y)))
        for t, g in d.groupby('wave'):
            rows.append(dict(outcome=y, cohort='ALL', wave=t, **wshare(g, y)))
    tab = pd.DataFrame(rows)
    tab['low_n'] = tab.n < MIN_CELL
    return tab


# ---------------------------------------------------------------- model
def fit_logit(X, y, w, lam=0.1, iters=60):
    """Weighted logistic regression by penalised IRLS (small ridge for sparse cells)."""
    b = np.zeros(X.shape[1])
    P = lam * np.eye(X.shape[1])
    for _ in range(iters):
        eta = X @ b
        p = 1 / (1 + np.exp(-eta))
        v = np.maximum(p * (1 - p), 1e-9)
        z = eta + (y - p) / v
        W = w * v
        bn = np.linalg.solve(X.T @ (W[:, None] * X) + P, X.T @ (W * z))
        done = np.max(np.abs(bn - b)) < 1e-8
        b = bn
        if done:
            break
    return b


def fit_model(train, y):
    """logit p = cohort effect + period effect; period effects are relative to the LAST training wave."""
    t = train.dropna(subset=[y])
    ncoh = t.groupby('coh').size()
    cohs = [c for c in COH_LABELS if ncoh.get(c, 0) >= MIN_CELL]
    t = t[t.coh.isin(cohs)]
    waves = sorted(t.wave.unique())
    last = waves[-1]
    cols = [(t.coh == c).astype(float).values for c in cohs] + \
           [(t.wave == w).astype(float).values for w in waves if w != last]
    X = np.column_stack(cols)
    b = fit_logit(X, t[y].values, t.w.values)
    coh_eff = dict(zip(cohs, b[:len(cohs)]))
    pi = {w: 0.0 for w in waves}
    for w, v in zip([w for w in waves if w != last], b[len(cohs):]):
        pi[w] = v
    return dict(coh=coh_eff, pi=pi, waves=waves)


def period_scenarios(m, h):
    """Change in the period effect (logit) h years after the last training wave."""
    ws, pi = m['waves'], m['pi']
    last, prev = ws[-1], ws[-2]
    L = last - prev
    s_last = (pi[last] - pi[prev]) / L                    # annual drift, latest interval
    if len(ws) >= 3:
        s_prev = (pi[prev] - pi[ws[-3]]) / (prev - ws[-3])
        rho = float(np.clip(s_last / s_prev, 0, 1)) if s_prev != 0 else 0.5
        scale = max(abs(s_last), abs(s_prev))             # fastest drift in the last two intervals
    else:                                                 # two waves: cannot tell a shock from a trend
        s_prev, rho, scale = np.nan, 0.5, abs(s_last)
    central = sum(s_last * rho ** (j / L) for j in range(1, h + 1))   # drift keeps decaying
    return dict(low=-scale * h, central=central, high=scale * h), dict(s_last=s_last, s_prev=s_prev, rho=rho, scale=scale)


def cohort_logit(m, c, mid, k):
    """Cohort effect; for cohorts not observed in training, start from the nearest observed cohort
    and move k * (distance in decades) * |cohort slope| (k=-1 low, 0 central, +1 high)."""
    if c in m['coh']:
        return m['coh'][c]
    obs = sorted(m['coh'], key=lambda x: COH_MID[x])
    ref = min(obs, key=lambda x: abs(COH_MID[x] - mid))
    pick = obs[-5:] if COH_MID[ref] >= COH_MID[obs[-1]] else obs[:5]
    xs = np.array([COH_MID[o] for o in pick], float)
    ys = np.array([m['coh'][o] for o in pick])
    slope = np.polyfit(xs, ys, 1)[0] * 10                 # logit change per decade of birth
    gap = abs(mid - COH_MID[ref]) / 10
    return m['coh'][ref] + k * gap * abs(slope)


def project(m, shares, mids, h):
    """shares: {cohort-or-'entrants': share}. Returns {low, central, high} predicted proportion."""
    dp, info = period_scenarios(m, h)
    dp['plateau'] = 0.0                                   # period drift stops completely
    kmap = dict(low=-1, central=0, high=1, plateau=0)
    res = {}
    for s in ('low', 'central', 'high', 'plateau'):
        p = 0.0
        for c, sh in shares.items():
            eta = cohort_logit(m, c, mids[c], kmap[s]) + dp[s]
            p += sh / (1 + np.exp(-eta))
        res[s] = p
    return res, info


def boot_project(train, y, shares, mids, h, B, rng):
    out = []
    groups = [g for _, g in train.groupby('wave')]
    for _ in range(B):
        bs = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in groups])
        try:
            r, _ = project(fit_model(bs, y), shares, mids, h)
            out.append([r['low'], r['central'], r['high']])
        except Exception:
            continue
    return np.array(out)


# ---------------------------------------------------------------- demography for 2036
def calibrated_mort_scale(ages, target=TARGET_SURVIVAL, years=19):
    lo, hi = 0.2, 3.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if survival(ages, years, mid).mean() > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def shares_2036(d, years=19, births_scale=1.0, mort_scale=1.0):
    """2036 adult population by cohort. The age structure comes from the UNWEIGHTED 2017 sample:
    the survey weight S017 up-weights people 75+ about 2.6x and gives a mean adult age of 58.7
    (unweighted 53.0), so it is not a reliable population pyramid."""
    s = d[d.wave == 2017].copy()
    s['age'] = 2017 - s.birth
    k = calibrated_mort_scale(s.age.values, years=years) * mort_scale
    s['surv'] = survival(s.age, years, k)
    scale = ADULT_POP_2017 / len(s)
    pop = (s.assign(x=s.surv * scale).groupby('coh').x.sum()).to_dict()
    entrants = sum(BIRTHS_2000_2018) * 0.985 * births_scale
    pop['entrants'] = entrants
    tot = sum(pop.values())
    shares = {c: v / tot for c, v in pop.items() if v > 0}
    mids = {**COH_MID, 'entrants': ENTRANT_MID}
    return shares, mids, pop


def shares_frozen_2017(d):
    s = d[d.wave == 2017]
    sh = (s.groupby('coh').w.sum() / s.w.sum()).to_dict()
    return sh, dict(COH_MID)


def shares_observed(d, wave):
    s = d[d.wave == wave]
    sh = (s.groupby('coh').w.sum() / s.w.sum()).to_dict()
    return sh, dict(COH_MID)


# ---------------------------------------------------------------- run
def main():
    rng = np.random.default_rng(RNG_SEED)
    d = load()

    # 1-2. descriptive table
    tab = cohort_wave_table(d)
    tab.to_csv(OUT / 'table1_cohort_by_wave.csv', index=False)
    wide = tab.pivot_table(index=['outcome', 'cohort'], columns='wave', values=['p', 'n']).round(3)
    wide.to_csv(OUT / 'table1_cohort_by_wave_wide.csv')

    # 3-6. forecast 2036
    shares, mids, pop = shares_2036(d)
    pd.DataFrame({'cohort': list(pop), 'adults_2036': [round(v) for v in pop.values()],
                  'share': [shares.get(c, 0) for c in pop]}).to_csv(OUT / 'table_pop_2036.csv', index=False)
    h = 2036 - 2017
    rows, coh_rows, par_rows = [], [], []
    for y in OUTCOMES:
        m = fit_model(d, y)
        r, info = project(m, shares, mids, h)
        bt = boot_project(d, y, shares, mids, h, N_BOOT, rng)
        last = d[d.wave == 2017].dropna(subset=[y])
        obs17 = np.average(last[y], weights=last.w)
        rows.append(dict(outcome=y, observed_2017=obs17,
                         low=r['low'], plateau=r['plateau'], central=r['central'], high=r['high'],
                         central_ci_lo=np.percentile(bt[:, 1], 5), central_ci_hi=np.percentile(bt[:, 1], 95),
                         range_lo=np.percentile(bt[:, 0], 5), range_hi=np.percentile(bt[:, 2], 95)))
        par_rows.append(dict(outcome=y, **info, **{f'pi_{k}': v for k, v in m['pi'].items()},
                             **{f'coh_{k}': v for k, v in m['coh'].items()}))
        # central forecast by cohort
        dp, _ = period_scenarios(m, h)
        for c in shares:
            eta = cohort_logit(m, c, mids[c], 0) + dp['central']
            coh_rows.append(dict(outcome=y, cohort=c, share_2036=shares[c], p_2036=1 / (1 + np.exp(-eta))))
    fc = pd.DataFrame(rows)
    fc.to_csv(OUT / 'forecast_2036.csv', index=False)
    pd.DataFrame(coh_rows).to_csv(OUT / 'forecast_2036_by_cohort.csv', index=False)
    pd.DataFrame(par_rows).to_csv(OUT / 'model_parameters.csv', index=False)

    # sensitivity of the central forecast to demographic assumptions
    sens = []
    variants = {
        'baseline': dict(),
        'births -15%': dict(births_scale=0.85), 'births +15%': dict(births_scale=1.15),
        'mortality x0.8': dict(mort_scale=0.8), 'mortality x1.2': dict(mort_scale=1.2),
    }
    models = {y: fit_model(d, y) for y in OUTCOMES}
    for name, kw in variants.items():
        sh, mi, _ = shares_2036(d, **kw)
        for y in OUTCOMES:
            r, _ = project(models[y], sh, mi, h)
            sens.append(dict(variant=name, outcome=y, central=r['central']))
    sh, mi = shares_frozen_2017(d)
    for y in OUTCOMES:
        r, _ = project(models[y], sh, mi, h)
        sens.append(dict(variant='2017 age structure frozen', outcome=y, central=r['central']))
    pd.DataFrame(sens).to_csv(OUT / 'sensitivity_demography.csv', index=False)

    # 7. back-casts (attitude model only: the target wave's own cohort mix is taken as known)
    tests = [([1991, 1999, 2008], 2017, '9 years, 3 waves'),
             ([1991, 1999], 2008, '9 years, 2 waves'),
             ([1991, 1999], 2017, '18 years, 2 waves (same horizon as the 2036 forecast)')]
    bc = []
    for train_w, target, label in tests:
        tr = d[d.wave.isin(train_w)]
        sh, mi = shares_observed(d, target)
        hh = target - train_w[-1]
        for y in OUTCOMES:
            m = fit_model(tr, y)
            r, info = project(m, sh, mi, hh)
            bt = boot_project(tr, y, sh, mi, hh, 300, rng)
            tg = d[d.wave == target].dropna(subset=[y])
            actual = np.average(tg[y], weights=tg.w)
            lw = tr[tr.wave == train_w[-1]].dropna(subset=[y])
            naive = np.average(lw[y], weights=lw.w)
            lo, hi = np.percentile(bt[:, 0], 5), np.percentile(bt[:, 2], 95)
            clo, chi = np.percentile(bt[:, 1], 5), np.percentile(bt[:, 1], 95)
            bc.append(dict(test=label, trained_on=','.join(map(str, train_w)), target=target, outcome=y,
                           actual=actual, model_central=r['central'], model_plateau=r['plateau'], model_low=r['low'], model_high=r['high'],
                           range_lo=lo, range_hi=hi, naive_last_wave=naive,
                           err_model_pp=100 * (r['central'] - actual), err_plateau_pp=100 * (r['plateau'] - actual), err_naive_pp=100 * (naive - actual),
                           central_ci_lo=clo, central_ci_hi=chi, actual_in_central_ci=bool(clo <= actual <= chi),
                           actual_in_range=bool(lo <= actual <= hi), range_width_pp=100 * (hi - lo)))
    bc = pd.DataFrame(bc)
    bc.to_csv(OUT / 'backcast.csv', index=False)

    pd.set_option('display.width', 220, 'display.max_columns', 30)
    print('\nFORECAST 2036'); print(fc.round(3).to_string(index=False))
    print('\nPARAMS'); print(pd.DataFrame(par_rows).round(3).T.to_string())
    print('\nPOP 2036'); print(pd.read_csv(OUT / 'table_pop_2036.csv').round(3).to_string(index=False))
    print('\nSENSITIVITY'); print(pd.DataFrame(sens).pivot(index='variant', columns='outcome', values='central').round(3))
    print('\nBACKCAST'); print(bc.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
