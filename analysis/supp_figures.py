'''
Figures of the S Appendices that replace third-party material (PLOS requires CC BY compatible content).

S2 Appendix (Remscheid): the charted debris positions (Metadata/Remscheid_Debris_with_Mass.csv,
reconstructed by V. Wolf from the charting of the NRW State Office of Criminal Investigation) on the
historical orthophoto of 1988 from Geobasis NRW (WMS nw_hist_dop_1988). Orthophotos from 1970 on are
published under the Datenlizenz Deutschland - Zero - Version 2.0 (dl-de/zero-2-0), i.e. without
restrictions. The orthophoto is downloaded once and cached in Metadata/.

Usage (from the repository root):
    python analysis/supp_figures.py [--out figures]
'''
import argparse
import os
import urllib.parse
import urllib.request

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

WMS_HIST_DOP = 'https://www.wms.nrw.de/geobasis/wms_nw_hist_dop'
REM_ORIGIN = np.array([371468.11, 5672127.86])      # impact location (config/Remscheid_calibration.txt), EPSG:25832
REM_LIM = ((-150, 200), (-380, 80))                  # map extent relative to the impact location [m]
REM_RES = 0.2                                        # requested pixel size [m]


def wms_orthophoto(year, origin, lim, res, cache):
    '''Grey-scale historical orthophoto of Geobasis NRW for the extent lim around origin (EPSG:25832).'''
    if not os.path.exists(cache):
        (x0, x1), (y0, y1) = lim
        bbox = (origin[0] + x0, origin[1] + y0, origin[0] + x1, origin[1] + y1)
        width, height = int(round((x1 - x0) / res)), int(round((y1 - y0) / res))
        assert width <= 5000 and height <= 5000, 'WMS limit of 5000 px'
        query = urllib.parse.urlencode({
            'SERVICE': 'WMS', 'VERSION': '1.3.0', 'REQUEST': 'GetMap', 'LAYERS': f'nw_hist_dop_{year}',
            'STYLES': '', 'CRS': 'EPSG:25832', 'BBOX': ','.join(f'{v:.2f}' for v in bbox),
            'WIDTH': width, 'HEIGHT': height, 'FORMAT': 'image/png'})
        req = urllib.request.Request(f'{WMS_HIST_DOP}?{query}', headers={'User-Agent': 'debris-figures/1.0'})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        if not data.startswith(b'\x89PNG'):
            raise RuntimeError(f'WMS did not return an image: {data[:300]!r}')
        with open(cache, 'wb') as fh:
            fh.write(data)
    img = plt.imread(cache)
    return img[..., 0] if img.ndim == 3 else img


def fig_remscheid_charting(path):
    '''S2 Appendix: charted debris of Remscheid on the 1988 orthophoto of Geobasis NRW.'''
    debris = np.genfromtxt('Metadata/Remscheid_Debris_with_Mass.csv', delimiter=';', skip_header=1)
    pos, count = np.unique(debris[:, 1:3], axis=0, return_counts=True)
    rel = pos - REM_ORIGIN
    (x0, x1), (y0, y1) = REM_LIM
    photo = wms_orthophoto(1988, REM_ORIGIN, REM_LIM, REM_RES, 'Metadata/remscheid_hist_dop_1988.png')

    plt.rcParams.update({'font.size': 13})
    fig, ax = plt.subplots(figsize=(7.5, 9.5))
    ax.imshow(photo, cmap='gray', vmin=0, vmax=1, extent=[x0, x1, y0, y1], origin='upper', interpolation='bilinear')
    ax.scatter(rel[:, 0], rel[:, 1], s=30, c='#ff7f0e', edgecolors='black', linewidths=0.5, zorder=3)
    ax.scatter([0], [0], marker='*', s=260, c='red', edgecolors='black', linewidths=0.7, zorder=4)
    handles = [Line2D([], [], marker='o', ls='', mfc='#ff7f0e', mec='black', ms=np.sqrt(30), label='charted debris'),
               Line2D([], [], marker='*', ls='', mfc='red', mec='black', ms=15, label='impact location')]
    ax.legend(handles=handles, loc='lower left', framealpha=0.9, fontsize=11)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect('equal')
    ax.set_xlabel('x [m]')
    ax.set_ylabel('y [m]')
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f'{path}: {len(debris)} pieces at {len(pos)} positions')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', default='figures')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fig_remscheid_charting(os.path.join(args.out, 'S_Fig1.png'))


if __name__ == '__main__':
    main()
