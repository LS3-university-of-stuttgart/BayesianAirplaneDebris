'''
Independent check of a Smolensk predictive debris map against the archaeological survey (gridded counts
of small fragments in 10 m cells, Metadata/Smolensk_debris_density_arch.csv), which is not used in the
inference.

The survey grid leaves two things open, so both are varied as sensitivities:
    cell coordinates: cell centres or lower-left corners (centres then lie 5 m further in x and y)
    fragment size:    map from all simulated pieces, or only from the lightest quarter
Measures (the main one does not depend on whether zero cells were surveyed):
    share of the found fragments (count-weighted) inside the 50 / 80 / 95 % highest-density regions
    Spearman rank correlation between map density and count, over cells with finds (and over all cells)
Baseline: map from the large calibration pieces alone (2-D KDE, Silverman).

Usage (from the repository root):
    python analysis/smolensk_archaeology.py --predicted <snapshot_100.npz | heatmapDebris_*.txt>
        --pieces <target.npy | targetDebris.txt> [--arch Metadata/Smolensk_debris_density_arch.csv] [--out DIR]
'''
import argparse
import os
import sys

import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from predictive_check import Map, LEVELS  # noqa: E402
from ibis_workflow import load_target  # noqa: E402


def read_arch(path):
    '''cell x, cell y and fragment count from the semicolon / decimal-comma grid'''
    lines = [l.strip().lstrip('﻿') for l in open(path, encoding='utf-8') if l.strip()]
    to_float = lambda s: float(s.replace(',', '.'))
    xs = np.array([to_float(v) for v in lines[0].split(';')[1:]])
    cells = []
    for line in lines[1:]:
        parts = line.split(';')
        y = to_float(parts[0])
        for x, c in zip(xs, parts[1:]):
            cells.append((x, y, to_float(c)))
    return np.array(cells)


def read_predicted(path):
    if path.endswith('.npz'):
        return np.load(path)['predicted']
    return np.loadtxt(path, delimiter=',', skiprows=1)  # heatmapDebris_*.txt of the original workflow


def read_pieces(path):
    return np.load(path) if path.endswith('.npy') else load_target(path)


def evaluate(m, cells):
    xy, counts = cells[:, :2], cells[:, 2]
    found = counts > 0
    share = [np.sum(counts[m.inside(xy, a)]) / counts.sum() for a in LEVELS]
    dens = m.kde(xy.T)
    rho_found = spearmanr(dens[found], counts[found]).statistic
    rho_all = spearmanr(dens, counts).statistic
    return share, rho_found, rho_all


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--predicted', required=True)
    parser.add_argument('--pieces', required=True)
    parser.add_argument('--arch', default='Metadata/Smolensk_debris_density_arch.csv')
    parser.add_argument('--out', default='.')
    args = parser.parse_args()

    arch = read_arch(args.arch)
    pred = read_predicted(args.predicted)
    pieces = read_pieces(args.pieces)
    small = pred[pred[:, 0] <= np.quantile(pred[:, 0], 0.25)]
    maps = {'model, all pieces': Map(pred[:, 2:4]), 'model, lightest 25 %': Map(small[:, 2:4]),
            'baseline (large pieces)': Map(pieces[:, 2:4], bw='silverman')}
    print(f'survey: {len(arch)} cells, {int((arch[:, 2] > 0).sum())} with finds, {int(arch[:, 2].sum())} fragments; '
          f'predicted pieces {len(pred)} (lightest quarter <= {np.quantile(pred[:, 0], 0.25):.2g} kg); '
          f'calibration pieces {len(pieces)}')
    print(f'{"cell coordinates":>17} {"map":26s} {"fragments in 50/80/95 %":>24} {"rho (finds)":>11} {"rho (all)":>9}')
    rows = []
    for coord, shift in (('centres', 0.0), ('corners', 5.0)):
        cells = arch.copy()
        cells[:, :2] += shift
        for label, m in maps.items():
            share, rf, ra = evaluate(m, cells)
            rows.append((coord, label, *share, rf, ra))
            print(f'{coord:>17} {label:26s} {" / ".join(f"{s:.2f}" for s in share):>24} {rf:11.2f} {ra:9.2f}')

    # figure: map of all pieces with 80 % regions, survey cells sized by count, calibration pieces
    allxy = np.vstack([arch[:, :2], pieces[:, 2:4]])
    lo, hi = allxy.min(axis=0) - 60, allxy.max(axis=0) + 60
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    pts = np.vstack([gx.ravel(), gy.ravel()])
    fig, ax = plt.subplots(figsize=(9, 6))
    dens = maps['model, all pieces'].kde(pts).reshape(gx.shape)
    ax.imshow(np.log(dens + dens.max() * 1e-6), origin='lower', cmap='Reds', extent=[lo[0], hi[0], lo[1], hi[1]])
    for label, col, ls in (('model, all pieces', 'darkred', '-'), ('model, lightest 25 %', 'tab:orange', '-'),
                           ('baseline (large pieces)', 'tab:blue', '--')):
        d = maps[label].kde(pts).reshape(gx.shape)
        ax.contour(gx, gy, d, levels=[maps[label].thresholds[0.8]], colors=col, linestyles=ls, linewidths=1.2)
    f = arch[:, 2] > 0
    ax.scatter(arch[f, 0], arch[f, 1], s=4 + arch[f, 2] / 4, facecolors='none', edgecolors='tab:green',
               label='archaeological finds (size ~ count)')
    ax.scatter(*pieces[:, 2:4].T, s=8, c='k', label='calibration pieces')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title('80 % regions: model all pieces (dark red), lightest quarter (orange), baseline (blue, dashed)',
                 fontsize=9)
    fig.tight_layout()
    os.makedirs(args.out, exist_ok=True)
    fig.savefig(os.path.join(args.out, 'smolensk_archaeology.png'), dpi=130)
    with open(os.path.join(args.out, 'smolensk_archaeology.csv'), 'w') as fh:
        fh.write('cell_coordinates,map,share50,share80,share95,spearman_finds,spearman_all\n')
        for r in rows:
            fh.write(f'{r[0]},{r[1]},' + ','.join(f'{v:.4f}' for v in r[2:]) + '\n')
    print(f'wrote {args.out}/smolensk_archaeology.png and .csv')


if __name__ == '__main__':
    main()
