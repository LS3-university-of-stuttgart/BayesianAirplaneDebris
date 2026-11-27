'''
Connects the debris simulator to the IBIS engine (Basis/ibis.py).

DebrisPrior: parameter space and prior of the inferred crash parameters, read from a scenario
    settings file (identifier, prior_identifier, prior_bounds, prior_positional, prior_spread),
    with the same distributions as Basis/pf_particle.py. Differences: the course is treated as a
    circular parameter on [0, 360), and c is bounded above by C_MAX (far in the tail of its prior).

DebrisModel: builds likelihood approximations in a process pool. For one parameter set it runs
    `sims` forward simulations and fits the KDE on (mass, x, y) exactly as WeightingKDE /
    createKDEFingerprint do. It stores the KDE log density at every target piece (floor -1000 for
    zero density, as in evaluateKDEFingerprint). Because target pieces are revealed in a fixed
    order, the log-likelihood for the first n pieces is
        n_eff * (sum_{j<n} log f(y_j) - log n) / n,
    which for n_eff = 1 equals evaluateKDEFingerprint(..., distance_bias='unbiased').
'''
import copy
import multiprocessing
import os
import sys

import numpy as np
from scipy.stats import lognorm, truncnorm, vonmises

from Basis.ibis import ParameterSpace
from Basis.simulation import Simulation
from Basis.fingerprintingKDE import createKDEFingerprint
from HFs.scenarioHFs import initialize_parameters
from HFs.debrisPieceHFs import TAIL_SLOPE_FACTOR

PARAM_NAMES = ['course', 'planeVel', 'sinkRate', 'phi', 'c', 'b']
B_SLOPE = TAIL_SLOPE_FACTOR  # upper bound of b is B_SLOPE * c (slope of the area-length curve at 4.6 m)
B_LOW = 0.05
C_PRIOR = lognorm(s=0.35, loc=0.0, scale=0.65)
C_MAX = 5.0
LOG_ZERO_DENSITY = -1000.0


def parse_list(value):
    if isinstance(value, str):
        return [v.strip().strip('\'"') for v in value.replace('[', '').replace(']', '').split(',')]
    return list(value)


class DebrisPrior:

    def __init__(self, settings):
        identifier = settings.get('identifier')
        self.kind = parse_list(settings.get('prior_identifier'))
        self.bounds = settings.get('prior_bounds')
        self.pos = settings.get('prior_positional')
        self.spread = settings.get('prior_spread')
        # identifier: course, planeVel, sinkRate, phi, (c and b)
        self.active = [d for d in range(4) if identifier[d]] + ([4, 5] if identifier[4] else [])
        self.names = [PARAM_NAMES[d] for d in self.active]
        lower, upper = [], []
        for d in self.active:
            if d == 0:
                lo, hi = 0.0, 360.0
            elif d == 4:
                lo, hi = B_LOW / B_SLOPE, C_MAX
            elif d == 5:
                lo, hi = B_LOW, B_SLOPE * C_MAX
            else:
                lo, hi = self.bounds[d]
            lower.append(lo)
            upper.append(hi)
        self.space = ParameterSpace(self.names, lower, upper, circular=['course'], support=self._extra_support)

    def col(self, name):
        return self.names.index(name)

    def _extra_support(self, theta):
        if 'b' not in self.names:
            return np.ones(len(theta), dtype=bool)
        return theta[:, self.col('b')] <= B_SLOPE * theta[:, self.col('c')]

    def logpdf(self, theta):
        theta = np.atleast_2d(theta)
        logp = np.zeros(len(theta))
        with np.errstate(divide='ignore'):
            for j, d in enumerate(self.active):
                x = theta[:, j]
                if d == 0:
                    if self.kind[0] == 'vmises':
                        logp += vonmises.logpdf(np.deg2rad(x), kappa=self.spread[0], loc=np.deg2rad(self.pos[0])) \
                            + np.log(np.pi / 180)
                    else:
                        logp += -np.log(360.0)
                elif d == 4:
                    logp += C_PRIOR.logpdf(x)
                elif d == 5:
                    c = theta[:, self.col('c')]
                    logp += -np.log(np.maximum(B_SLOPE * c - B_LOW, 1e-300))
                elif self.kind[d] == 'trnorm':
                    a, b = (np.array(self.bounds[d]) - self.pos[d]) / self.spread[d]
                    logp += truncnorm.logpdf(x, a, b, loc=self.pos[d], scale=self.spread[d])
                else:
                    logp += -np.log(self.bounds[d][1] - self.bounds[d][0])
        return np.where(self.space.in_support(theta), logp, -np.inf)

    def sample(self, rng, n):
        theta = np.empty((n, len(self.active)))
        for j, d in enumerate(self.active):
            if d == 0:
                if self.kind[0] == 'vmises':
                    theta[:, j] = np.rad2deg(vonmises.rvs(self.spread[0], loc=np.deg2rad(self.pos[0]), size=n,
                                                          random_state=rng)) % 360
                else:
                    theta[:, j] = rng.uniform(0, 360, n)
            elif d == 4:
                c = C_PRIOR.rvs(n, random_state=rng)
                while np.any(c > C_MAX):
                    c[c > C_MAX] = C_PRIOR.rvs(np.sum(c > C_MAX), random_state=rng)
                theta[:, j] = c
            elif d == 5:
                theta[:, j] = rng.uniform(B_LOW, B_SLOPE * theta[:, self.col('c')])
            elif self.kind[d] == 'trnorm':
                a, b = (np.array(self.bounds[d]) - self.pos[d]) / self.spread[d]
                theta[:, j] = truncnorm.rvs(a, b, loc=self.pos[d], scale=self.spread[d], size=n, random_state=rng)
            else:
                theta[:, j] = rng.uniform(self.bounds[d][0], self.bounds[d][1], n)
        return theta


# ---------------------------------------------------------------------------------- worker side

_W = {}


def _init_worker(settings, target, quiet):
    if quiet:
        sys.stdout = open(os.devnull, 'w')  # Simulation prints one line per failed collision detection
    parameters, pt_cloud, kd_tree = initialize_parameters(settings)
    _W.update(parameters=parameters, pt_cloud=pt_cloud, kd_tree=kd_tree, impact=np.array(parameters.impactLoc[:2]))
    # evaluation points of the target pieces: (mass, x, y) relative to the impact location
    _W['target'] = np.vstack([target[:, 0], target[:, 2] - _W['impact'][0], target[:, 3] - _W['impact'][1]])


def _parameters_for(active, theta):
    '''copy of the scenario parameters with the inferred values set in the order WeightingKDE uses'''
    p = copy.deepcopy(_W['parameters'])
    values = dict(zip([PARAM_NAMES[d] for d in active], theta))
    if 'course' in values:
        p.set_course(values['course'])
    if 'planeVel' in values:
        p.set_planeVel(values['planeVel'])
    if 'sinkRate' in values:
        p.set_sinkRate(values['sinkRate'])
    if 'phi' in values:
        p.set_phi(values['phi'])
    if 'c' in values:
        p.set_bAndc(values['b'], values['c'])
    return p


def _simulate(rng, params):
    '''one forward simulation: (mass, distance, x, y) of the pieces, pieces lost, pieces created'''
    sim = Simulation(rng, params, _W['pt_cloud'], _W['kd_tree'], '', False)
    created = params.numberOfPieces
    return np.column_stack([sim.results[:, 1], sim.results[:, 6], sim.results[:, 3], sim.results[:, 4]]), \
        created - len(sim.results), created


def _build_task(args):
    active, theta, seed, sims, keep_sims = args
    rng = np.random.default_rng(seed)
    params = _parameters_for(active, theta)
    pooled, lost, created, failed = [], 0, 0, 0
    for _ in range(sims):
        try:
            debris, l, c = _simulate(rng, params)
        except Exception:
            failed += 1
            continue
        pooled.append(debris)
        lost, created = lost + l, created + c
    pooled = np.vstack(pooled)
    kde, _ = createKDEFingerprint(pooled, _W['parameters'].impactLoc, bw='silverman')
    dens = kde(_W['target'])
    logdens = np.where(dens > 0, np.log(np.where(dens > 0, dens, 1.0)), LOG_ZERO_DENSITY)
    return logdens, (lost, created, failed), (pooled.astype(np.float32) if keep_sims else None)


def _predict_task(args):
    active, theta, seed = args
    try:
        debris, _, _ = _simulate(np.random.default_rng(seed), _parameters_for(active, theta))
    except Exception:
        debris = np.empty((0, 4))
    return debris


# ---------------------------------------------------------------------------------- model

class DebrisModel:

    def __init__(self, settings, prior, target, sims, workers, n_eff=1.0, save_sims_dir=None, quiet_workers=True):
        self.prior, self.target, self.sims, self.n_eff = prior, target, sims, n_eff
        self.save_sims_dir = save_sims_dir
        self.n_built, self.lost, self.created, self.failed = 0, 0, 0, 0
        # spawn, not fork: the main process may already run threads (e.g. the LAZ reader after loading a
        # .laz terrain), and forking a multithreaded process can deadlock the workers
        ctx = multiprocessing.get_context('spawn')
        self.pool = ctx.Pool(workers, initializer=_init_worker, initargs=(settings, target, quiet_workers))

    def build(self, thetas, rng):
        seeds = rng.integers(0, 2 ** 63 - 1, size=len(thetas))
        keep = self.save_sims_dir is not None
        tasks = [(self.prior.active, t, s, self.sims, keep) for t, s in zip(thetas, seeds)]
        results = self.pool.map(_build_task, tasks, chunksize=1)
        liks = [r[0] for r in results]
        for _, (lost, created, failed), _ in results:
            self.lost, self.created, self.failed = self.lost + lost, self.created + created, self.failed + failed
        if keep:
            ids = range(self.n_built, self.n_built + len(results))
            np.savez_compressed(os.path.join(self.save_sims_dir, f'sims_{self.n_built:06d}.npz'),
                                **{f'entry_{i}': r[2] for i, r in zip(ids, results)})
        self.n_built += len(results)
        return liks

    def loglik(self, liks, data):
        n = len(data)
        sums = np.array([np.sum(l[:n]) for l in liks])
        return self.n_eff * (sums - np.log(n)) / n

    def predict(self, thetas, rng):
        '''one forward simulation per parameter set: list of (mass, distance, x, y) arrays'''
        seeds = rng.integers(0, 2 ** 63 - 1, size=len(thetas))
        return self.pool.map(_predict_task, [(self.prior.active, t, s) for t, s in zip(thetas, seeds)], chunksize=1)

    def close(self):
        self.pool.close()
        self.pool.join()
