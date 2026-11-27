'''
Simulation-based calibration of the tempering exponent n_eff of the KDE-based likelihood.

For a scenario setting (aircraft, terrain, prior), M synthetic crashes are drawn from the prior and
simulated with the forward model; their debris is revealed close-biased as in ibis_workflow.py.
A library of K independent prior draws, each with a KDE from `sims` simulations, provides the
posterior for every synthetic crash by importance sampling (weights exp(n_eff * mean log density),
the prior cancels). For n_eff in a list and several revealed fractions, the script records whether
the true parameters lie in the central 50 % and 90 % posterior intervals. A calibrated n_eff gives
coverage close to the nominal levels. No observed data are used.

Usage (from the repository root):
    python analysis/calibrate_neff.py <scenario config> [--library 1000] [--targets 30]
        [--neff 1 2 5 10] [--fractions 10 50 100] [--sims N] [--workers N] [--seed 1] [--out results]

Output folder results/<sc_name>_calibration_<timestamp>/:
    run_info.json, coverage.csv (per target, n_eff, fraction, parameter), summary.csv,
    library.npz (library parameters, per-piece KDE log densities at all target pieces, targets)
'''
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
from Basis.settings import Settings  # noqa: E402
from Basis.ibis import ess  # noqa: E402
from Basis.ibis_debris import DebrisPrior, DebrisModel, _init_worker, _simulate, _parameters_for  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ibis_workflow import provenance  # noqa: E402


def simulate_targets(settings, prior, n_targets, rng):
    '''true parameters from the prior and one close-biased ordered debris field each'''
    _init_worker(settings, np.zeros((1, 4)), quiet=True)
    truths = prior.sample(rng, n_targets)
    fields = []
    for theta in truths:
        debris, _, _ = _simulate(rng, _parameters_for(prior.active, theta))
        debris = debris[np.argsort(debris[:, 1])]
        n = len(debris)
        rng.shuffle(debris[:int(0.7 * n)])
        rng.shuffle(debris[int(0.5 * n):])
        fields.append(debris)
    sys.stdout = sys.__stdout__
    return truths, fields


def weighted_quantiles(x, w, qs):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return np.interp(qs, cw / cw[-1], x[o])


def covered(x, w, truth, level, circular):
    '''is the truth inside the central `level` interval of the weighted sample?'''
    if circular:
        ang = np.deg2rad(x)
        center = np.rad2deg(np.arctan2(np.sum(w * np.sin(ang)), np.sum(w * np.cos(ang))))
        x = (x - center + 180) % 360 - 180
        truth = (truth - center + 180) % 360 - 180
    lo, hi = weighted_quantiles(x, w, [(1 - level) / 2, (1 + level) / 2])
    return lo <= truth <= hi


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config')
    parser.add_argument('--library', type=int, default=1000)
    parser.add_argument('--targets', type=int, default=30)
    parser.add_argument('--neff', type=float, nargs='+', default=[1, 2, 5, 10])
    parser.add_argument('--fractions', type=float, nargs='+', default=[10, 50, 100])
    parser.add_argument('--sims', type=int, help='simulations per KDE (default: heatmap_size of the config)')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--out', default='results')
    args = parser.parse_args()

    settings = Settings()
    settings.get_from_txt(args.config)
    sims = args.sims or settings.get('heatmap_size')
    prior = DebrisPrior(settings)
    rng = np.random.default_rng(args.seed)
    run_dir = os.path.join(args.out, f'{settings.get("sc_name")}_calibration_{time.strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(run_dir)
    info = {'config': args.config, 'arguments': vars(args), 'inferred': prior.names, 'sims_per_kde': sims,
            'start': time.strftime('%Y-%m-%d %H:%M:%S'), **provenance()}
    print(f'run folder {run_dir}\ninferred: {", ".join(prior.names)}; library {args.library} x {sims} simulations; '
          f'{args.targets} synthetic crashes; {args.workers} workers', flush=True)

    t0 = time.perf_counter()
    truths, fields = simulate_targets(settings, prior, args.targets, rng)
    offsets = np.concatenate([[0], np.cumsum([len(f) for f in fields])])
    print(f'targets: {[len(f) for f in fields]} pieces, {time.perf_counter() - t0:.0f} s', flush=True)

    # library of prior draws; each KDE is evaluated at the pieces of all synthetic crashes at once
    t0 = time.perf_counter()
    model = DebrisModel(settings, prior, np.vstack(fields), sims, args.workers)
    library = prior.sample(rng, args.library)
    logdens = np.array(model.build(library, rng))
    model.close()
    print(f'library: {time.perf_counter() - t0:.0f} s; pieces lost {model.lost} of {model.created}', flush=True)
    np.savez_compressed(os.path.join(run_dir, 'library.npz'), library=library, logdens=logdens, truths=truths,
                        offsets=offsets, names=prior.names, targets=np.vstack(fields))

    rows = []
    for m, (truth, field) in enumerate(zip(truths, fields)):
        for frac in args.fractions:
            n = max(1, int(len(field) * frac / 100))
            mean_logdens = (logdens[:, offsets[m]:offsets[m] + n].sum(axis=1) - np.log(n)) / n
            for neff in args.neff:
                lw = neff * mean_logdens
                w = np.exp(lw - lw.max())
                e = ess(lw)
                for i, name in enumerate(prior.names):
                    circ = name == 'course'
                    rows.append((m, frac, neff, name, e, covered(library[:, i], w, truth[i], 0.5, circ),
                                 covered(library[:, i], w, truth[i], 0.9, circ)))
    with open(os.path.join(run_dir, 'coverage.csv'), 'w') as f:
        f.write('target,fraction,n_eff,parameter,ess,in50,in90\n')
        for r in rows:
            f.write(f'{r[0]},{r[1]:g},{r[2]:g},{r[3]},{r[4]:.1f},{int(r[5])},{int(r[6])}\n')

    print('\ncoverage of the central 50 % / 90 % intervals (nominal 0.50 / 0.90), mean over targets')
    lines = ['fraction,n_eff,parameter,cov50,cov90,median_ess,min_ess']
    for frac in args.fractions:
        for neff in args.neff:
            sel = [r for r in rows if r[1] == frac and r[2] == neff]
            esses = np.array([r[4] for r in sel if r[3] == prior.names[0]])
            cells = []
            for name in prior.names:
                s = [r for r in sel if r[3] == name]
                c50, c90 = np.mean([r[5] for r in s]), np.mean([r[6] for r in s])
                cells.append(f'{name} {c50:.2f}/{c90:.2f}')
                lines.append(f'{frac:g},{neff:g},{name},{c50:.3f},{c90:.3f},{np.median(esses):.1f},{esses.min():.1f}')
            print(f'{frac:5.0f} %  n_eff {neff:4g}: ' + ' | '.join(cells)
                  + f'  (ESS median {np.median(esses):.0f}, min {esses.min():.0f})', flush=True)
    with open(os.path.join(run_dir, 'summary.csv'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    info.update(end=time.strftime('%Y-%m-%d %H:%M:%S'), pieces_lost=model.lost, pieces_created=model.created)
    with open(os.path.join(run_dir, 'run_info.json'), 'w') as f:
        json.dump(info, f, indent=2, default=str)
    print(f'\nwrote {run_dir}', flush=True)


if __name__ == '__main__':
    main()
