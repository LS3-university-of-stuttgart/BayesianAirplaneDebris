# Estimating airplane debris locations with Bayesian inversion

Code and data for the article *Estimating airplane debris locations with Bayesian inversion*
(T. Brünnette, A. Kaiserauer, T. Stegmeyer, Y. Juwailes, V. Wolf, W. Nowak; PLOS ONE).

The repository contains the stochastic debris forward model, the sequential Bayesian inference
(iterated batch importance sampling, IBIS, with an archive estimator for the posterior prediction),
the configurations and observations of the four scenarios of the article, the results of the
reported runs, and the scripts that produce the figures and tables from these results.

## Installation

Python 3.9 or newer.

```
python -m pip install -r requirements.txt
```

`requirements-lock.txt` lists the exact package versions of the environment in which the reported
runs were computed (Python 3.14).

All commands below are run from the repository root.

## Repository structure

| Path | Content |
|---|---|
| `Basis/`, `HFs/` | forward model (fragmentation, trajectories, terrain collision), KDE-based likelihood approximation, IBIS and archive estimator |
| `ibis_workflow.py` | sequential inference for one scenario, including the posterior prediction |
| `analysis/` | calibration of the likelihood weight, KDE sensitivity, predictive checks, analytic test problems, figures |
| `config/` | scenario configurations and target debris of the reported runs |
| `Metadata/` | observed debris, terrain, map data (see *Data sources and licences*) |
| `results/` | results of the reported runs (posterior samples and predictions at 10, 30, 50 and 100 % of the debris revealed, diagnostics, summary tables) |

## Figures and tables from the stored results

These commands use only the stored results and take seconds to minutes.

| Item of the article | Command |
|---|---|
| Figs 4–7, 9–11 | `python analysis/paper_figures.py` (output in `figures/`; single figures with `--only 4 6`) |
| S2 Appendix, Fig A | `python analysis/supp_figures.py` |
| S2 Appendix, Table A; S3 Appendix, Table A | `python analysis/predictive_check.py <run folder>` for the Remscheid and Smolensk runs (writes `predictive_check.csv`, stored in each run folder) |
| S3 Appendix, Table B | `python analysis/smolensk_archaeology.py --predicted <Smolensk run>/snapshot_100.npz --pieces <Smolensk run>/target.npy` |
| S4 Appendix, Table C | field `snapshots` in `run_info.json` of each run (estimator, archive ESS and k-hat) |
| S4 Appendix, Table D | `summary.csv` of the `*_calibration_*` folders |
| S4 Appendix, Table E | `summary.csv` of the `*_kdesens_*` folders |
| S4 Appendix, Table G | `python analysis/analyze_ibis_run.py <run folder>` and `predictive_check.csv` of the stress-test runs (`*_ibis_20261106_*`) |
| S5 Appendix, Tables A and B | `results/toy/toy_ibis_summary.csv` |

The reported runs:

| Scenario | Run folder |
|---|---|
| Learjet on a golf course | `results/restored_mass/GTA_golf_learjet_moresample_ibis_20261104_153601` |
| Cessna 208 in a hilly neighborhood | `results/restored_mass/GTA_hilly_h_cessna_moresample_ibis_20261104_181305` |
| Remscheid 1988 | `results/restored_mass/Remscheid_calibration_moresample_ibis_20261104_151416` |
| Smolensk 2010 | `results/smolensk_tests/Smolensk_widesink_moresample_ibis_20261112_161033` |
| Stress test, Learjet | `results/restored_mass/GTA_golf_learjet_moresample_ibis_20261106_131007` |
| Stress test, Cessna | `results/restored_mass/GTA_hilly_h_cessna_moresample_ibis_20261106_120219` |

## Rerunning the computations

The runs of the article took between 0.3 and 1.2 hours each on 32 cores. Add `--workers N` to set
the number of processes. New runs are written to `results/<scenario>_<type>_<timestamp>/`; to draw
the figures from them, change the folder names in `RUNS` at the top of `analysis/paper_figures.py`.

Inference runs:

```
python ibis_workflow.py config/GTA_golf_learjet.txt --target-seed 2026 --particles 200 --seed 1 --save-sims
python ibis_workflow.py config/GTA_hilly_h_cessna.txt --target-seed 2026 --particles 200 --seed 1 --save-sims
python ibis_workflow.py config/Remscheid_calibration.txt --target config/Remscheid_targetDebris.txt --particles 200 --seed 1 --save-sims
python ibis_workflow.py config/Smolensk_widesink.txt --target config/Smolensk_impactsite_targetDebris.txt --particles 200 --seed 1
```

Stress test with a perturbed forward model (target debris only):

```
python ibis_workflow.py config/GTA_golf_learjet.txt --target-seed 2026 --particles 200 --seed 1 --target-set "model_constants={'length_exponent':1.85,'dv_intercept':3.0,'cw_low':0.6,'cw_high':2.5}"
python ibis_workflow.py config/GTA_hilly_h_cessna.txt --target-seed 2026 --particles 200 --seed 1 --target-set "model_constants={'length_exponent':1.85,'dv_intercept':3.0,'cw_low':0.6,'cw_high':2.5}"
```

Calibration of the likelihood weight (S4 Appendix, Table D):

```
python analysis/calibrate_neff.py config/GTA_golf_learjet.txt --library 1000
python analysis/calibrate_neff.py config/GTA_hilly_h_cessna.txt --library 2000
python analysis/calibrate_neff.py config/Remscheid_calibration.txt --library 1000
python analysis/calibrate_neff.py config/Smolensk_widesink.txt --library 1000
```

Sensitivity to the number of simulations and the bandwidth (S4 Appendix, Table E):

```
python analysis/kde_sensitivity.py results/restored_mass/GTA_golf_learjet_moresample_ibis_20261104_153601 --library 1000 --proposal run
python analysis/kde_sensitivity.py results/restored_mass/GTA_hilly_h_cessna_moresample_ibis_20261104_181305 --library 1000 --proposal run
```

Analytic test problems (S5 Appendix):

```
python analysis/toy_ibis.py --out results/toy
```

The simulation libraries of the calibration and sensitivity runs (`library.npz`) are not stored
because of their size; the commands above regenerate them.

## Data sources and licences

| Data | Source | Licence |
|---|---|---|
| Remscheid terrain (`Metadata/merged2Cut06_1.laz`, `Metadata/remscheid_fig4_background.npz`) | airborne laser scanning (3D-Messdaten) of Geobasis NRW | Data Licence Germany – Zero – Version 2.0 (dl-de/zero-2-0) |
| Remscheid orthophoto of 1988 (`Metadata/remscheid_hist_dop_1988.png`) | historical digital orthophotos of Geobasis NRW | dl-de/zero-2-0 |
| Remscheid debris (`Metadata/Remscheid_Debris_with_Mass.csv`) | debris charting of the State Office of Criminal Investigation of North Rhine-Westphalia, reconstructed by V. Wolf from archival records; masses estimated | provided with this repository |
| Smolensk terrain (`Metadata/point_clouds/smolensk_heightmap_geotiff_addpt_fix.npz`) | SRTM (NASA), distributed by OpenTopography, doi:10.5069/G9445JDF; resampled | open, cite as given |
| Smolensk debris (`Metadata/Smolensk_Debris_with_Mass.csv`, `config/Smolensk_impactsite_targetDebris.txt`) | positions from the final report of the Interstate Aviation Committee (2011); masses estimated | positions as facts from the cited report |
| Smolensk archaeological survey (`Metadata/Smolensk_debris_density_arch.csv`) | fragment counts from the field survey report of the Institute of Archaeology and Ethnology, Polish Academy of Sciences (2010) | counts as facts from the cited report |
| Smolensk map layers (`Metadata/smolensk_osm.json`) | © OpenStreetMap contributors, present state | Open Database License (ODbL) |
| Synthetic terrains (`Metadata/point_clouds/GTA_point_cloud_*.npz`) | derived from the height map of the virtual landscape of Grand Theft Auto V in https://github.com/Andreas1331/ragemp-gtav-heightmap | MIT License, see `THIRD_PARTY_NOTICES.md` |

Terrain point clouds are stored as compressed `.npz` files (array `points`, columns x, y, z).
`Metadata/terrain_manifest.sha256` lists the checksums of the original files.

## Licence

The code is released under the MIT License (`LICENSE`). Data from third parties are subject to the
licences listed above.
