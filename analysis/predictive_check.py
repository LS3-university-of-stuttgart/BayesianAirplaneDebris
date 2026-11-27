'''
Predictive check of an ibis_workflow.py run: how well does the posterior predictive debris map locate
the debris pieces that were not yet revealed at a snapshot?

For each snapshot (e.g. 10, 30, 50 % revealed), the map is a 2-D KDE of the predicted debris locations
(one forward simulation per posterior sample). It is compared with a baseline map that only smooths the
pieces revealed so far (2-D KDE, Silverman), i.e. what is available without the model. Reported per map:
    coverage   share of hidden pieces inside the 50 / 80 / 95 % highest-density regions
    area80     area of the 80 % highest-density region (search effort) in m^2
    logdens    mean log density at the hidden pieces (higher is better)

Usage (from the repository root):
    python analysis/predictive_check.py results/<run folder> [results/<run folder> ...]
'''
import glob
import os
import sys

import numpy as np
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LEVELS = (0.5, 0.8, 0.95)


class Map:
    '''2-D density with highest-density-region thresholds estimated from its own sample'''

    def __init__(self, xy, bw=None, max_points=10000, threshold_points=5000):
        # large predictive samples are subsampled (fixed seed) to keep KDE evaluation affordable
        rng = np.random.default_rng(0)
        if len(xy) > max_points:
            xy = xy[rng.choice(len(xy), max_points, replace=False)]
        self.kde = gaussian_kde(xy.T, bw_method=bw)
        sample = xy if len(xy) <= threshold_points else xy[rng.choice(len(xy), threshold_points, replace=False)]
        dens_at_sample = self.kde(sample.T)
        # the alpha-HDR contains the points whose density exceeds the (1 - alpha) quantile of f(X)
        self.thresholds = {a: np.quantile(dens_at_sample, 1 - a) for a in LEVELS}

    def inside(self, xy, level):
        return self.kde(xy.T) >= self.thresholds[level]

    def area(self, level, grid):
        gx, gy, cell = grid
        dens = self.kde(np.vstack([gx.ravel(), gy.ravel()]))
        return np.sum(dens >= self.thresholds[level]) * cell

    def logdens(self, xy):
        return np.log(np.maximum(self.kde(xy.T), 1e-300))


def make_grid(predicted, target, n=300):
    '''grid over the target field and the central 98 % of the predicted debris'''
    lo = np.minimum(np.quantile(predicted, 0.01, axis=0), target.min(axis=0))
    hi = np.maximum(np.quantile(predicted, 0.99, axis=0), target.max(axis=0))
    pad = 0.15 * (hi - lo)
    xs = np.linspace(lo[0] - pad[0], hi[0] + pad[0], n)
    ys = np.linspace(lo[1] - pad[1], hi[1] + pad[1], n)
    gx, gy = np.meshgrid(xs, ys)
    return gx, gy, (xs[1] - xs[0]) * (ys[1] - ys[0])


def check_run(run):
    target = np.load(os.path.join(run, 'target.npy'))
    txy = target[:, 2:4]
    name = os.path.basename(run.rstrip('/\\'))
    snaps = sorted(glob.glob(os.path.join(run, 'snapshot_*.npz')), key=lambda p: float(p.split('_')[-1][:-4]))
    rows, panels = [], []
    print(f'\n{name}: {len(target)} target pieces')
    print(f'{"revealed":>9} {"hidden":>6}  {"map":8s} {"coverage 50/80/95 %":>22} {"area80 [m2]":>12} {"logdens":>8}')
    for path in snaps:
        p = float(path.split('_')[-1][:-4])
        n = max(1, int(len(target) * p / 100))
        revealed, hidden = txy[:n], txy[n:]
        snap = np.load(path)
        pred_xy = snap['predicted'][:, 2:4]
        if len(hidden) == 0:
            # all debris revealed: in-sample check whether the pieces fall into the regions as often as nominal
            m = Map(pred_xy)
            cov = [np.mean(m.inside(txy, a)) for a in LEVELS]
            rows.append((name, p, n, 0, 'model (all pieces, in-sample)', *cov, m.area(0.8, make_grid(pred_xy, txy)),
                         np.mean(m.logdens(txy))))
            print(f'{p:8.0f}% {"all":>6s}  {"model, in-sample":16s} {" / ".join(f"{c:.2f}" for c in cov):>14s}')
            continue
        grid = make_grid(pred_xy, txy)
        maps = {'model': Map(pred_xy)}
        if n >= 3:
            maps['baseline'] = Map(revealed, bw='silverman')
        for label, m in maps.items():
            cov = [np.mean(m.inside(hidden, a)) for a in LEVELS]
            area = m.area(0.8, grid)
            ld = np.mean(m.logdens(hidden))
            rows.append((name, p, n, len(hidden), label, *cov, area, ld))
            print(f'{p:8.0f}% {len(hidden):6d}  {label:8s} {" / ".join(f"{c:.2f}" for c in cov):>22} {area:12.0f} {ld:8.2f}')
        panels.append((p, revealed, hidden, maps, grid))

    fig, axs = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.8))
    for ax, (p, revealed, hidden, maps, grid) in zip(np.atleast_1d(axs), panels):
        gx, gy, _ = grid
        dens = maps['model'].kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
        ax.imshow(np.log(dens + dens.max() * 1e-6), origin='lower', cmap='Reds',
                  extent=[gx.min(), gx.max(), gy.min(), gy.max()], aspect='equal')
        ax.contour(gx, gy, dens, levels=[maps['model'].thresholds[0.8]], colors='darkred', linewidths=1.2)
        if 'baseline' in maps:
            bd = maps['baseline'].kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
            ax.contour(gx, gy, bd, levels=[maps['baseline'].thresholds[0.8]], colors='tab:blue', linewidths=1.0,
                       linestyles='--')
        ax.scatter(*revealed.T, s=10, c='k', label='revealed')
        ax.scatter(*hidden.T, s=12, facecolors='none', edgecolors='tab:green', label='not yet revealed')
        ax.set_title(f'{p:.0f} % revealed (solid: model 80 %, dashed: baseline 80 %)', fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    np.atleast_1d(axs)[0].legend(fontsize=8, loc='lower left')
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(os.path.join(run, 'predictive_check.png'), dpi=130)
    plt.close(fig)
    with open(os.path.join(run, 'predictive_check.csv'), 'w') as f:
        f.write('run,percent,n_revealed,n_hidden,map,cov50,cov80,cov95,area80_m2,mean_logdens_hidden\n')
        for r in rows:
            f.write(','.join(str(v) if isinstance(v, str) else f'{v:.4g}' for v in r) + '\n')


if __name__ == '__main__':
    for run in sys.argv[1:]:
        check_run(run)
