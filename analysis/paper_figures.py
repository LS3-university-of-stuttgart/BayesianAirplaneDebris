'''
Figures 4-7 and 9-11 of the revised manuscript from the IBIS runs (snapshot_<p>.npz, target.npy).

The prediction maps follow the style of the original figures: a 1 m histogram of the predicted debris locations,
log(count + 1), drawn with 'hot_r', terrain points on top, and
the revealed target pieces as black dots. The posterior figures use the prediction sample of the
snapshot with all debris revealed (Figs 5, 7) or of every snapshot (Fig 11).

Usage (from the repository root):
    python analysis/paper_figures.py [--out figures] [--only 4 5 6 7 9 10 11]
'''
import argparse
import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.getcwd())

RUNS = {
    'learjet': 'results/restored_mass/GTA_golf_learjet_moresample_ibis_20261104_153601',
    'cessna': 'results/restored_mass/GTA_hilly_h_cessna_moresample_ibis_20261104_181305',
    'remscheid': 'results/restored_mass/Remscheid_calibration_moresample_ibis_20261104_151416',
    'smolensk': 'results/smolensk_tests/Smolensk_widesink_moresample_ibis_20261112_161033',
}
SNAPSHOTS = (10, 30, 50, 100)
LABELS = {'course': 'course', 'planeVel': 'velocity', 'sinkRate': 'sinkrate', 'phi': 'phi', 'c': 'c', 'b': 'b'}
UNITS = {'course': r'course [$^\circ$]', 'planeVel': 'velocity [m/s]', 'sinkRate': 'sink rate [m/s]',
         'phi': r'$\phi$ [-]', 'c': '$c$ [-]', 'b': '$b$ [-]'}


def snapshot(run, p):
    return np.load(os.path.join(run, f'snapshot_{p}.npz'))


def n_revealed(n_target, p):
    return max(1, int(n_target * p / 100))  # as in ibis_workflow.py


def heatmap(xy, origin, lim):
    '''1 m histogram of the predicted pieces relative to origin, log(count + 1); x, y limits lim'''
    (x0, x1), (y0, y1) = lim
    h, _, _ = np.histogram2d(xy[:, 0] - origin[0], xy[:, 1] - origin[1],
                             bins=[np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)])
    return np.log(h + 1)


def terrain_in(points, origin, lim, max_points=600000, seed=0):
    (x0, x1), (y0, y1) = lim
    rel = points[:, :2] - origin
    keep = (rel[:, 0] > x0) & (rel[:, 0] < x1) & (rel[:, 1] > y0) & (rel[:, 1] < y1)
    sel = np.column_stack([rel[keep], points[keep, 2]])
    if len(sel) > max_points:
        sel = sel[np.random.default_rng(seed).choice(len(sel), max_points, replace=False)]
    return sel


def map_panel(ax, pred_xy, revealed_xy, terrain, origin, lim, vmax_frac, terrain_alpha):
    (x0, x1), (y0, y1) = lim
    h = heatmap(pred_xy, origin, lim)
    # the image is drawn below the terrain points (zorder 0 vs 1), as in the original figures
    ax.imshow(h.T, cmap='hot_r', interpolation='gaussian', origin='lower', extent=[x0, x1, y0, y1],
              vmax=h.max() * vmax_frac)
    ax.scatter(terrain[:, 0], terrain[:, 1], c=terrain[:, 2], cmap='gist_earth', marker='.', s=1,
               alpha=terrain_alpha, edgecolors='none')
    ax.scatter(revealed_xy[:, 0] - origin[0], revealed_xy[:, 1] - origin[1], c='black', marker='.', s=4, zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')


def fig_sequence(run, terrain_file, origin, lim, path, figsize, layout):
    '''Figs 9 and 10: prediction maps with 10, 30, 50 and 100 % of the debris revealed'''
    target = np.load(os.path.join(run, 'target.npy'))
    terrain = terrain_in(np.load(terrain_file)['points'], origin, lim)
    plt.rcParams.update({'font.size': 14})
    fig, axs = plt.subplots(*layout, figsize=figsize)
    for ax, p, letter in zip(axs.ravel(), SNAPSHOTS, 'ABCD'):
        pred = snapshot(run, p)['predicted'][:, 2:4]
        map_panel(ax, pred, target[:n_revealed(len(target), p), 2:4], terrain, origin, lim, 0.5, 0.6)
        ax.text(-0.18, 1.02, letter, transform=ax.transAxes, fontsize=12, fontweight='bold', va='bottom')
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def fig_remscheid(path):
    run = RUNS['remscheid']
    target = np.load(os.path.join(run, 'target.npy'))
    origin = np.array([3.71468110e+05, 5.67212786e+06])
    lim = ((-100, 200), (-500, 50))
    # background: LiDAR first returns of Geobasis NRW within the figure extent
    pts = np.load('Metadata/remscheid_fig4_background.npz')['points']
    terrain = terrain_in(pts, origin, lim, max_points=4000000)
    plt.rcParams.update({'font.size': 15})
    fig, ax = plt.subplots(figsize=(8, 8))
    pred = snapshot(run, 100)['predicted'][:, 2:4]
    map_panel(ax, pred, target[:, 2:4], terrain, origin, lim, 1.0, 0.1)
    ax.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_smolensk_map(path):
    """Fig 6: Smolensk prediction on open data only (CC BY compatible): SRTM elevation (NASA/USGS, public
    domain) and OpenStreetMap layers (ODbL). OSM shows the present state, not April 2010."""
    import json
    from matplotlib.patches import Polygon
    run = RUNS['smolensk']
    target = np.load(os.path.join(run, 'target.npy'))
    reported = np.genfromtxt('Metadata/Smolensk_Debris_with_Mass.csv', delimiter=';', skip_header=1,
                             usecols=(0, 1, 2, 3), dtype=float, encoding=None)[:, 1:3]
    used = np.array([np.min(np.hypot(*(target[:, 2:4] - r).T)) < 1e-3 for r in reported])
    pred = snapshot(run, 100)['predicted'][:, 2:4]
    lim = ((1700, 2250), (-2000, -1650))
    from matplotlib.colors import LightSource
    osm = json.load(open('Metadata/smolensk_osm.json'))  # OpenStreetMap layers in scenario coordinates
    plt.rcParams.update({'font.size': 14})
    fig, ax = plt.subplots(figsize=(12, 8))
    # terrain: SRTM grid of the scenario (889 x 2457 points, row 0 at the northern edge) as shaded relief
    grid = np.load('Metadata/point_clouds/smolensk_heightmap_geotiff_addpt_fix.npz')['points'].reshape(889, 2457, 3)
    gx, gy, gz = grid[0, :, 0], grid[:, 0, 1], grid[:, :, 2]
    rgb = LightSource(azdeg=315, altdeg=45).shade(gz, cmap=plt.get_cmap('gist_earth'), blend_mode='soft',
                                                  vert_exag=3, dx=gx[1] - gx[0], dy=gy[0] - gy[1])
    ax.imshow(rgb, extent=[gx[0], gx[-1], gy[-1], gy[0]], alpha=0.45, zorder=0)
    # prediction: opacity grows with the density, so that the map stays visible
    colors = cm.get_cmap('hot_r')(np.arange(256))
    colors[:, -1] = np.clip(np.linspace(0.0, 2.0, 256), 0, 0.9)
    colors[0, -1] = 0.0
    h = heatmap(pred, np.zeros(2), lim)
    ax.imshow(h.T, cmap=ListedColormap(colors), interpolation='gaussian', origin='lower',
              extent=[lim[0][0], lim[0][1], lim[1][0], lim[1][1]], zorder=2)
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')

    def polygons(key, **style):
        for p in osm[key]:
            ax.add_patch(Polygon(np.array(p), closed=True, **style))

    def lines(key, **style):
        for p in osm[key]:
            xy = np.array(p)
            ax.plot(xy[:, 0], xy[:, 1], **style)

    polygons('forest', facecolor='forestgreen', edgecolor='none', alpha=0.25, zorder=1.5)
    polygons('water', facecolor='steelblue', edgecolor='none', alpha=0.4, zorder=1.5)
    polygons('buildings', facecolor='0.55', edgecolor='0.35', linewidth=0.4, alpha=0.7, zorder=1.6)
    lines('roads', color='0.45', linewidth=0.8, zorder=1.7)
    lines('railways', color='0.3', linewidth=0.8, linestyle='--', zorder=1.7)
    ax.scatter(*reported[used].T, c='black', marker='x', s=14, linewidths=0.8, zorder=3,
               label=f'Reported debris, used for calibration ({used.sum()})')
    ax.scatter(*reported[~used].T, c='royalblue', marker='x', s=14, linewidths=0.8, zorder=3,
               label=f'Reported debris, before the impact point ({(~used).sum()})')
    ax.set_xlim(*lim[0])
    ax.set_ylim(*lim[1])
    ax.set_aspect('equal')
    ax.legend(loc='upper right', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_corner(run, path):
    '''Figs 5 and 7: marginals and pairwise densities of the posterior prediction sample'''
    import pandas as pd
    import seaborn as sns
    z = snapshot(run, 100)
    df = pd.DataFrame(z['sample'], columns=[LABELS[n] for n in z['names']])
    plt.rcParams.update({'font.size': 14})
    g = sns.pairplot(df, corner=True, kind='kde', diag_kind='hist')
    for ax in g.axes.ravel():
        if ax is not None:
            ax.grid(True, which='both', linestyle='--', linewidth=0.5)
            ax.minorticks_on()
    g.savefig(path, dpi=300)
    plt.close('all')


def fig_cessna_marginals(path):
    '''Fig 11: posterior samples of the Cessna scenario as 3-D histograms over the data steps, in the style of
    the original figure; the snapshots 10, 30, 50, 100 % are data steps 1, 5, 9, 19'''
    from matplotlib.ticker import MaxNLocator
    from Basis.settings import Settings
    run = RUNS['cessna']
    settings = Settings()
    settings.get_from_txt('config/GTA_hilly_h_cessna.txt')
    # ranges of the original figure, widened for c and b to the support of the revised prior
    ranges = {'course': (0, 360), 'planeVel': (0, 300), 'sinkRate': (-200, 0), 'phi': (0.1, 0.9),
              'c': (0.1, 1.8), 'b': (0, 6.5)}
    iterations = [int(round((p - 10) / 5)) for p in SNAPSHOTS]  # 0-based data step
    names = list(snapshot(run, 100)['names'])
    plt.rcParams.update({'font.size': 11})
    fig = plt.figure(figsize=(10, 15))
    for j, name in enumerate(names):
        ax = fig.add_subplot(3, 2, j + 1, projection='3d')
        ax.set_xlabel(LABELS[name] if name != 'planeVel' else 'velocity')
        ax.set_ylabel('Iteration')
        ax.set_zlabel('Value')
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        for p, it in zip(SNAPSHOTS, iterations):
            data = snapshot(run, p)['sample'][:, j]
            hist, bins = np.histogram(data, bins=50, range=ranges[name])
            centers = 0.5 * (bins[1:] + bins[:-1])
            ax.bar(centers, hist, zs=it, zdir='y', alpha=0.8, width=0.8 * (bins[1] - bins[0]))
        ax.plot([float(settings.get(name))] * 2, [iterations[0], iterations[-1]], zs=0, zdir='z', color='red',
                linestyle='--')
        ax.set_ylim(0, 18)
        ax.text2D(-0.02, 0.98, 'ABCDEF'[j], transform=ax.transAxes, fontsize=20, fontweight='bold')
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.03, top=0.97, wspace=0.12, hspace=0.12)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default='figures')
    parser.add_argument('--only', type=int, nargs='+', default=[4, 5, 6, 7, 9, 10, 11])
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out = lambda n: os.path.join(args.out, f'Fig{n}.png')
    jobs = {
        4: lambda: fig_remscheid(out(4)),
        5: lambda: fig_corner(RUNS['remscheid'], out(5)),
        6: lambda: fig_smolensk_map(out(6)),
        7: lambda: fig_corner(RUNS['smolensk'], out(7)),
        9: lambda: fig_sequence(RUNS['learjet'], 'Metadata/point_clouds/GTA_point_cloud_golf.npz',
                                np.array([-1050.0, -50.0]), ((-450, 50), (-50, 600)), out(9), (16, 16), (2, 2)),
        10: lambda: fig_sequence(RUNS['cessna'], 'Metadata/point_clouds/GTA_point_cloud_hilly_houses.npz',
                                 np.array([200.0, 200.0]), ((-600, 100), (-250, 150)), out(10), (20, 11), (2, 2)),
        11: lambda: fig_cessna_marginals(out(11)),
    }
    for n in args.only:
        jobs[n]()
        print(f'wrote {out(n)}', flush=True)


if __name__ == '__main__':
    main()
