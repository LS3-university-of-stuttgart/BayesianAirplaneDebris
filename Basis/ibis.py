'''
Iterated batch importance sampling (IBIS, Chopin 2002) for static crash parameters with
sequentially revealed debris, and an archive estimator that reuses every likelihood
approximation built during the run.

Target after data step t:  pi_t(theta) ~ p(theta) * exp(ell_t(theta)),
where ell_t is the (tempered) log-likelihood the model returns for the data revealed so far.

Per data step:
    1. reweight the particles by the increment exp(ell_t - ell_{t-1})
    2. if ESS < ess_frac * N: systematic resampling, then Metropolis-Hastings moves with a
       Gaussian random-walk proposal scaled from the particle covariance, repeated until the
       particles have made `target_jumps` accepted moves on average (between min_moves and
       max_moves). Too few moves let the particles lag behind a target that shifts as debris is
       revealed (e.g. nearest pieces first).

Archive estimator: every likelihood approximation ever built (prior draws and all proposals,
accepted or rejected) is kept. Its importance weights for the current data are
    w_k ~ p(theta_k) exp(ell_t(theta_k)) / q_mix(theta_k),
where q_mix is the deterministic mixture of all proposal distributions, weighted by their
number of draws (Owen & Zhou 2000; Cornuet et al. 2012). Proposals outside the support count
as draws with zero weight, so q_mix uses the untruncated proposal densities.

The model is any object with
    build(thetas, rng) -> list of likelihood objects     (expensive, e.g. simulations + KDE)
    loglik(liks, data) -> array of log-likelihood values  (cheap, evaluated on the current data)
'''
import itertools

import numpy as np
from scipy.special import logsumexp
from scipy.stats import genpareto


class ParameterSpace:
    '''box-bounded parameters, optionally circular, with an optional extra support condition'''

    def __init__(self, names, lower, upper, circular=(), support=None):
        self.names = list(names)
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.circular = np.array([n in circular for n in self.names])
        self.period = np.where(self.circular, self.upper - self.lower, np.inf)
        self.extra_support = support

    @property
    def d(self):
        return len(self.names)

    def wrap(self, theta):
        theta = np.array(theta, dtype=float)
        c = self.circular
        theta[:, c] = self.lower[c] + np.mod(theta[:, c] - self.lower[c], self.period[c])
        return theta

    def in_support(self, theta):
        nc = ~self.circular
        ok = np.all((theta[:, nc] >= self.lower[nc]) & (theta[:, nc] <= self.upper[nc]), axis=1)
        if self.extra_support is not None:
            ok &= self.extra_support(theta)
        return ok

    def periodic_diff(self, diff):
        '''map differences of circular coordinates to the nearest image'''
        diff = np.array(diff, dtype=float)
        c = self.circular
        diff[..., c] = np.mod(diff[..., c] + self.period[c] / 2, self.period[c]) - self.period[c] / 2
        return diff

    def covariance(self, theta, weights):
        '''weighted covariance; circular coordinates are centred on their circular mean'''
        w = weights / weights.sum()
        center = np.sum(w[:, None] * theta, axis=0)
        for j in np.flatnonzero(self.circular):
            ang = 2 * np.pi * (theta[:, j] - self.lower[j]) / self.period[j]
            mean_ang = np.arctan2(np.sum(w * np.sin(ang)), np.sum(w * np.cos(ang)))
            center[j] = self.lower[j] + mean_ang / (2 * np.pi) * self.period[j]
        diff = self.periodic_diff(theta - center)
        return (w[:, None] * diff).T @ diff


def systematic_resampling(logw, rng):
    w = np.exp(logw - logw.max())
    w /= w.sum()
    n = len(w)
    positions = (rng.uniform() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(w), positions), n - 1)


def ess(logw):
    w = np.exp(logw - logw.max())
    return w.sum() ** 2 / np.sum(w ** 2)


def pareto_khat(logw):
    '''shape of a generalized Pareto fit to the largest weights (PSIS diagnostic; > 0.7 is unreliable)'''
    s = len(logw)
    m = int(min(0.2 * s, 3 * np.sqrt(s)))
    if m < 5:
        return np.nan
    w = np.sort(np.exp(logw - np.max(logw)))
    k, _, _ = genpareto.fit(w[-m:] - w[-m - 1], floc=0)
    return k


class IBIS:

    def __init__(self, space, model, prior_logpdf, prior_sample, n_particles=200, ess_frac=0.5,
                 target_jumps=4.0, min_moves=2, max_moves=20, scale=None, rng=None):
        self.space, self.model = space, model
        self.prior_logpdf, self.prior_sample = prior_logpdf, prior_sample
        self.n, self.ess_frac = n_particles, ess_frac
        self.target_jumps, self.min_moves, self.max_moves = target_jumps, min_moves, max_moves
        self.scale = 2.38 / np.sqrt(space.d) if scale is None else scale
        self.rng = np.random.default_rng() if rng is None else rng
        self.history = []

    # ------------------------------------------------------------------ particles

    def initialize(self):
        theta = self.prior_sample(self.rng, self.n)
        liks = self.model.build(theta, self.rng)
        self.theta, self.liks = theta, list(liks)
        self.ell = np.zeros(self.n)
        self.logw = np.zeros(self.n)
        self.t = 0
        # archive of all likelihood approximations and the proposals that produced them
        self.archive_theta, self.archive_liks, self.archive_step = [theta.copy()], list(liks), [np.zeros(self.n, int)]
        self.records = [{'kind': 'prior', 'draws': self.n}]

    def step(self, data):
        '''add the next data state (all debris revealed so far)'''
        self.t += 1
        ell_new = self.model.loglik(self.liks, data)
        self.logw = self.logw + ell_new - self.ell
        self.ell = ell_new
        info = {'step': self.t, 'ess': ess(self.logw), 'resampled': False, 'acceptance': np.nan, 'moves': 0}
        if info['ess'] < self.ess_frac * self.n:
            idx = systematic_resampling(self.logw, self.rng)
            self.theta, self.ell = self.theta[idx], self.ell[idx]
            self.liks = [self.liks[i] for i in idx]
            self.logw = np.zeros(self.n)
            rates = []
            while len(rates) < self.max_moves:
                rates.append(self._move(data))
                if len(rates) >= self.min_moves and sum(rates) >= self.target_jumps:
                    break
            info.update(resampled=True, acceptance=np.mean(rates), moves=len(rates))
        info['unique'] = len(np.unique(self.theta, axis=0))
        info['archive'] = sum(len(a) for a in self.archive_theta)
        self.history.append(info)
        return info

    def _move(self, data):
        '''one Metropolis-Hastings move of all particles targeting pi_t; returns the acceptance rate'''
        sp = self.space
        cov = self.scale ** 2 * sp.covariance(self.theta, np.exp(self.logw - self.logw.max()))
        cov += np.diag((1e-6 * np.where(sp.circular, sp.period, sp.upper - sp.lower)) ** 2)
        prop = sp.wrap(self.theta + self.rng.standard_normal(self.theta.shape) @ np.linalg.cholesky(cov).T)
        self.records.append({'kind': 'gauss', 'centers': self.theta.copy(), 'cov': cov, 'draws': self.n})

        inside = np.flatnonzero(sp.in_support(prop))
        accepted = 0
        if len(inside):
            liks = self.model.build(prop[inside], self.rng)
            ell_prop = self.model.loglik(liks, data)
            self.archive_theta.append(prop[inside].copy())
            self.archive_liks.extend(liks)
            self.archive_step.append(np.full(len(inside), self.t))
            log_alpha = (self.prior_logpdf(prop[inside]) + ell_prop) - (self.prior_logpdf(self.theta[inside]) + self.ell[inside])
            accept = np.log(self.rng.uniform(size=len(inside))) < log_alpha
            for j, k in enumerate(inside):
                if accept[j]:
                    self.theta[k], self.liks[k], self.ell[k] = prop[k], liks[j], ell_prop[j]
            accepted = accept.sum()
        return accepted / self.n

    # ------------------------------------------------------------------ archive

    def log_qmix(self, theta):
        '''log density of the deterministic mixture of all proposals at theta'''
        total = sum(r['draws'] for r in self.records)
        parts = []
        for r in self.records:
            if r['kind'] == 'prior':
                lq = self.prior_logpdf(theta)
            else:
                lq = self._log_gauss_mixture(theta, r['centers'], r['cov'])
            parts.append(np.log(r['draws'] / total) + lq)
        return logsumexp(np.array(parts), axis=0)

    def _log_gauss_mixture(self, theta, centers, cov, chunk=2000):
        sp = self.space
        chol = np.linalg.cholesky(cov)
        log_norm = -0.5 * sp.d * np.log(2 * np.pi) - np.sum(np.log(np.diag(chol)))
        circ = np.flatnonzero(sp.circular)
        shifts = [np.zeros(sp.d)]
        if len(circ):
            shifts = []
            for ks in itertools.product((-1, 0, 1), repeat=len(circ)):
                s = np.zeros(sp.d)
                s[circ] = np.array(ks) * sp.period[circ]
                shifts.append(s)
        out = np.empty(len(theta))
        for start in range(0, len(theta), chunk):
            diff = sp.periodic_diff(theta[start:start + chunk, None, :] - centers[None, :, :])
            terms = []
            for s in shifts:
                z = np.linalg.solve(chol, (diff + s).reshape(-1, sp.d).T).T
                terms.append(-0.5 * np.sum(z ** 2, axis=1).reshape(diff.shape[:2]))
            out[start:start + chunk] = logsumexp(np.stack(terms), axis=(0, 2)) - np.log(len(centers)) + log_norm
        return out

    def archive_estimate(self, data):
        '''archive parameter sets with log importance weights for the current data'''
        theta = np.vstack(self.archive_theta)
        logw = self.prior_logpdf(theta) + self.model.loglik(self.archive_liks, data) - self.log_qmix(theta)
        return theta, logw

    def posterior_sample(self, data, n, rng=None, khat_max=0.7):
        '''
        parameter sets for the posterior prediction: from the archive if its weights are reliable
        (k_hat < khat_max and ESS >= n), otherwise from the current particles
        '''
        rng = self.rng if rng is None else rng
        theta_a, logw_a = self.archive_estimate(data)
        diag = {'archive_ess': ess(logw_a), 'archive_khat': pareto_khat(logw_a), 'archive_size': len(theta_a),
                'particle_ess': ess(self.logw), 'particle_unique': len(np.unique(self.theta, axis=0))}
        use_archive = diag['archive_khat'] < khat_max and diag['archive_ess'] >= n
        theta, logw = (theta_a, logw_a) if use_archive else (self.theta, self.logw)
        w = np.exp(logw - logw.max())
        idx = rng.choice(len(theta), size=n, p=w / w.sum())
        diag['estimator'] = 'archive' if use_archive else 'particles'
        return theta[idx], diag
