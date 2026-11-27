'''
Sequential inference with IBIS (Basis/ibis.py) on the debris simulator (Basis/ibis_debris.py).

The target debris are revealed in the stored order in steps of 10 %, 15 %, ..., 100 %. After each
step the particles are reweighted and, if the ESS drops below N/2, resampled and moved. At the
snapshot steps a posterior sample is drawn (archive estimator, or particles as fallback) and
propagated through the forward model for the predictive debris map.

Usage (from the repository root):
    python ibis_workflow.py <scenario config> --target <targetDebris.txt> [--particles 200] [--sims N]
        [--workers N] [--seed 1] [--n-eff 1] [--snapshots 10 30 50 100] [--n-pred N]
        [--set key=value ...] [--save-sims] [--out results]

Without --target, a target field is simulated with the config's crash parameters and ordered
close-biased (--target-seed). --target-set KEY=VALUE changes config entries for this target
simulation only, e.g. a fixed model parameter for a misspecification stress test.

Output folder results/<sc_name>_ibis_<timestamp>/:
    run_info.json      settings, arguments, git commit, package versions, host, timing, diagnostics
    history.csv        per data step: ESS, resampling, moves, acceptance, archive size, time
    snapshot_<p>.npz   posterior sample and estimator diagnostics, particles, predictive debris
    state.pkl          final particles, archive (parameters, per-piece KDE log densities), proposals
    target.npy         target debris in reveal order (mass, distance, x, y)
'''
import argparse
import json
import os
import pickle
import platform
import re
import subprocess
import sys
import time

import numpy as np
import scipy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Basis.settings import Settings  # noqa: E402
from Basis.ibis import IBIS  # noqa: E402
from Basis.ibis_debris import DebrisPrior, DebrisModel, _init_worker, _simulate, _W  # noqa: E402


def load_target(path):
    '''target debris file: one bracketed [mass distance x y] per piece'''
    text = open(path).read()
    rows = [np.array(re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', m), dtype=float)
            for m in re.findall(r'\[([^\]]*)\]', text)]
    return np.array([r for r in rows if len(r) == 4])


def simulate_target(settings, seed):
    '''one forward simulation at the config's crash parameters, ordered as initialize_target(close_biased)'''
    rng = np.random.default_rng(seed)
    _init_worker(settings, np.zeros((1, 4)), quiet=False)
    debris, _, _ = _simulate(rng, _W['parameters'])
    debris = debris[np.argsort(debris[:, 1])]
    n = len(debris)
    rng.shuffle(debris[:int(0.7 * n)])
    rng.shuffle(debris[int(0.5 * n):])
    return debris


def provenance():
    root = os.path.dirname(os.path.abspath(__file__))
    def git(*a):
        try:
            return subprocess.run(['git', *a], cwd=root, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ''
    return {'git_commit': git('rev-parse', 'HEAD'), 'git_dirty': bool(git('status', '--porcelain', '--untracked-files=no')),
            'host': platform.node(), 'platform': platform.platform(), 'python': platform.python_version(),
            'numpy': np.__version__, 'scipy': scipy.__version__}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config')
    parser.add_argument('--target', help='target debris file in reveal order')
    parser.add_argument('--target-seed', type=int, default=0)
    parser.add_argument('--particles', type=int, default=200)
    parser.add_argument('--sims', type=int, help='simulations per KDE (default: heatmap_size of the config)')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--n-eff', type=float, default=1.0)
    parser.add_argument('--percentages', type=float, nargs='+', default=[float(p) for p in range(10, 101, 5)])
    parser.add_argument('--snapshots', type=float, nargs='+', default=[10, 30, 50, 100])
    parser.add_argument('--n-pred', type=int, help='posterior samples for prediction (default: n_o_pred_samples)')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE', help='override config entries')
    parser.add_argument('--target-set', nargs='*', default=[], metavar='KEY=VALUE',
                        help='override config entries for the simulated target only (stress test with a model '
                             'setting that differs from the one used for inference)')
    parser.add_argument('--save-sims', action='store_true', help='store pooled simulations of every KDE')
    parser.add_argument('--out', default='results')
    args = parser.parse_args()

    settings = Settings()
    settings.get_from_txt(args.config)
    for kv in args.set:
        key, value = kv.split('=', 1)
        settings.set(key, Settings.parse_value(value))
    sims = args.sims or settings.get('heatmap_size')
    n_pred = args.n_pred or settings.get('n_o_pred_samples')

    run_dir = os.path.join(args.out, f'{settings.get("sc_name")}_ibis_{time.strftime("%Y%m%d_%H%M%S")}')
    os.makedirs(run_dir)
    sims_dir = None
    if args.save_sims:
        sims_dir = os.path.join(run_dir, 'sims')
        os.makedirs(sims_dir)

    if args.target and args.target_set:
        parser.error('--target-set only applies to a simulated target (without --target)')
    if args.target:
        target = load_target(args.target)
    else:
        target_settings = settings
        if args.target_set:
            target_settings = Settings()
            target_settings.get_from_txt(args.config)
            for kv in args.set + args.target_set:
                key, value = kv.split('=', 1)
                target_settings.set(key, Settings.parse_value(value))
        target = simulate_target(target_settings, args.target_seed)
    np.save(os.path.join(run_dir, 'target.npy'), target)
    prior = DebrisPrior(settings)
    info = {'config': args.config, 'arguments': vars(args), 'settings': {k: str(v) for k, v in settings.settings.items()},
            'inferred': prior.names, 'sims_per_kde': sims, 'n_pred': n_pred, 'n_target': len(target),
            'start': time.strftime('%Y-%m-%d %H:%M:%S'), **provenance()}
    with open(os.path.join(run_dir, 'run_info.json'), 'w') as f:
        json.dump(info, f, indent=2, default=str)
    print(f'run folder {run_dir}\ninferred: {", ".join(prior.names)}; {len(target)} target pieces; '
          f'{args.particles} particles x {sims} simulations per KDE; {args.workers} workers', flush=True)

    model = DebrisModel(settings, prior, target, sims, args.workers, n_eff=args.n_eff, save_sims_dir=sims_dir)
    rng = np.random.default_rng(args.seed)
    ibis = IBIS(prior.space, model, prior.logpdf, prior.sample, n_particles=args.particles, rng=rng)
    t_start = t0 = time.perf_counter()
    ibis.initialize()
    print(f'initial prior sample: {time.perf_counter() - t0:.0f} s', flush=True)

    with open(os.path.join(run_dir, 'history.csv'), 'w') as f:
        f.write('step,percent,n_pieces,ess,resampled,moves,acceptance,unique,archive,seconds\n')
    snapshots = {}
    for p in args.percentages:
        n = max(1, int(len(target) * p / 100))
        data = target[:n]
        t0 = time.perf_counter()
        h = ibis.step(data)
        h.update(percent=p, n_pieces=n, seconds=time.perf_counter() - t0)
        with open(os.path.join(run_dir, 'history.csv'), 'a') as f:
            f.write(f'{h["step"]},{p:g},{n},{h["ess"]:.2f},{int(h["resampled"])},{h["moves"]},{h["acceptance"]:.3f},'
                    f'{h["unique"]},{h["archive"]},{h["seconds"]:.1f}\n')
        print(f'step {h["step"]:2d} ({p:5.1f} %, {n:3d} pieces): ESS {h["ess"]:6.1f}'
              + (f', resampled, {h["moves"]} moves, acceptance {h["acceptance"]:.2f}' if h['resampled'] else '')
              + f', archive {h["archive"]}, {h["seconds"]:.0f} s', flush=True)

        if any(abs(p - s) < 1e-9 for s in args.snapshots):
            t0 = time.perf_counter()
            sample, diag = ibis.posterior_sample(data, n_pred, rng=rng)
            pred = model.predict(sample, rng)
            pred_ids = np.concatenate([np.full(len(d), i) for i, d in enumerate(pred)])
            np.savez_compressed(os.path.join(run_dir, f'snapshot_{p:g}.npz'), sample=sample, names=prior.names,
                                particles=ibis.theta, particle_logw=ibis.logw, predicted=np.vstack(pred),
                                predicted_sample_id=pred_ids, **{k: v for k, v in diag.items()})
            snapshots[f'{p:g}'] = {k: (float(v) if not isinstance(v, str) else v) for k, v in diag.items()}
            print(f'  snapshot {p:g} %: prediction from {diag["estimator"]} (archive ESS {diag["archive_ess"]:.0f}, '
                  f'k_hat {diag["archive_khat"]:.2f}; particles ESS {diag["particle_ess"]:.0f}, '
                  f'{diag["particle_unique"]} unique), {time.perf_counter() - t0:.0f} s', flush=True)

    state = {'names': prior.names, 'theta': ibis.theta, 'logw': ibis.logw, 'ell': ibis.ell,
             'archive_theta': np.vstack(ibis.archive_theta), 'archive_step': np.concatenate(ibis.archive_step),
             'archive_logdens': np.array(ibis.archive_liks), 'records': ibis.records, 'history': ibis.history}
    with open(os.path.join(run_dir, 'state.pkl'), 'wb') as f:
        pickle.dump(state, f)
    model.close()

    info.update(end=time.strftime('%Y-%m-%d %H:%M:%S'), hours=(time.perf_counter() - t_start) / 3600,
                kdes_built=model.n_built, simulations=model.n_built * sims, pieces_created=model.created,
                pieces_lost=model.lost, simulations_failed=model.failed, snapshots=snapshots)
    with open(os.path.join(run_dir, 'run_info.json'), 'w') as f:
        json.dump(info, f, indent=2, default=str)
    print(f'done in {info["hours"]:.2f} h: {model.n_built} KDEs, {model.n_built * sims} simulations; '
          f'pieces lost in collision detection {model.lost} of {model.created} ({100 * model.lost / max(model.created, 1):.3f} %), '
          f'failed simulations {model.failed}', flush=True)


if __name__ == '__main__':
    main()
