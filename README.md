# Detection-gating losses in federated automotive-radar learning

Code and run outputs for the paper "Detection Gating in Federated Automotive-Radar
Perception: Training Volume, Vehicle Participation, and Class Recall" by Thuan Van
Le, Nam Van Dinh and Ngoc-Thanh Nguyen. Version 1.0.0 of this archive carries an
earlier title of the same paper.

In federated learning on radar data, a vehicle only trains on the objects its
detector finds. The code simulates this and separates the loss of accuracy into
the part due to fewer detected samples (volume) and the part due to which
samples are detected (selection). It also measures on nuScenes how long radar
misses of the same target persist.

## Requirements

Python 3.13 and the packages in `requirements.txt` (tested on Windows, CPU
only). The figures use the Times New Roman font if it is installed.

    pip install -r requirements.txt

## Data

No dataset content is included. Both datasets are obtained from their
providers and come under the providers' own terms.

* CARRADA: https://github.com/valeoai/carrada_dataset
* nuScenes (trainval metadata and radar blobs): https://www.nuscenes.org

Build the CARRADA target crops once, from the repository root. `<CARRADA dir>`
is the folder that holds the sequence folders.

    python scripts/build_carrada_target_crops.py <CARRADA dir>

This writes `data/carrada_ra_crops.npz`. To keep the file elsewhere, set the
environment variable `CARRADA_CROPS` to its path.

## Folder layout

    src/           simulator, detector model, network, metrics
    scripts/       data preparation, main experiment grid, analyses, output generators
    persistence/   runs and analyses with persistent misses, cross-validation,
                   varying operating factor; their outputs in persistence/out/
    results/grid/  stored outputs of the main grid
    results/revision/  raw logs and analysis of the follow-up experiments
    data_splits/   sequence names of the main split and of the six cross-validation folds
    tests/         unit tests

Only the stored runs that the generators and analyses read are included.

## Paper items

Run all commands from the repository root.

The flow diagram of the paper is a drawing and is not produced by the code
(`S1_flow.pdf` written by the first script is a plain version of it).

| Paper item | Script | Command |
|---|---|---|
| Missingness figure (S2), `numbers_sensors.tex` | `scripts/make_base_outputs.py` | `python scripts/make_base_outputs.py` |
| Tables of compared corrections and detection models, mechanism figure (V1), gain figure (V3), `numbers_v2.tex` | `scripts/make_comparison_outputs.py` | `python scripts/make_comparison_outputs.py` |
| Attribution, persistence, participation and Holm tables, `numbers_v3.tex` | `scripts/make_attribution_outputs.py` | `python scripts/make_attribution_outputs.py` |
| Scheduling and detector follow-up tables, `numbers_v4.tex` | `scripts/analyze_followup.py` | see "Follow-up experiments" |
| Headroom from the gated models | `persistence/analyze5.py` | `python persistence/analyze5.py` |
| Loss decomposition under measured persistence (printed) | `persistence/analyze4.py` | `python persistence/analyze4.py` |
| Headroom and posterior stability | `scripts/posterior_stability.py` | `python scripts/posterior_stability.py` |
| Buffer composition | `scripts/buffer_selection.py` | `python scripts/buffer_selection.py` |
| Weight geometry | `scripts/weight_geometry.py` | `python scripts/weight_geometry.py` |
| Corrected detector model | `scripts/analyze_physics.py` | `python scripts/analyze_physics.py` |
| Volume-matched blind gate | `scripts/analyze_volume_gate.py` | `python scripts/analyze_volume_gate.py` |
| Baseline hyperparameters | `scripts/select_baseline_hparams.py` | `python scripts/select_baseline_hparams.py` |
| nuScenes persistence of misses | `scripts/measure_miss_persistence.py` | see below |
| Effect of the 125-point limit of the radar list | `scripts/check_point_limit.py` | see below |

## Rebuild numbers and figures from the included run outputs

The crops are needed (see Data). No training is run.

    python scripts/make_base_outputs.py
    python scripts/make_comparison_outputs.py
    python scripts/make_attribution_outputs.py
    python persistence/analyze4.py
    python persistence/analyze5.py

The first three write to `outputs/` (or to the folder in `OUTPUT_DIR`), in this
order. Files there that are not listed in the table above are extra
diagnostics.

Checks:

    python tests/test_sim_core.py
    python persistence/check.py
    python persistence/check5.py
    python tests/test_followup.py

The analysis scripts of the table write their JSON file in `results/grid/`
again. Keep a copy of the stored files, in particular for these two:

* `scripts/calibrate_volume_gate.py`: the stored
  `results/grid/volume_gate_calibration.json` also holds
  `occupancy_matched_p = 0.0905`, which was interpolated by hand (see the note in
  the file) and is read by group G22 of the grid. The script does not produce it.
* `scripts/posterior_stability.py`: it trains central reference models. The stored
  file is reproduced exactly with the default `--threads 8`. Another thread count
  changes the order of the floating-point sums and gives another training result.
  `posterior_stability_threads2.json` holds a repetition with `--threads 2`, which
  the paper reports next to the main value.

## Rerun the training

A run is skipped when its output file exists. Move or delete the stored files of
the runs you want to repeat. One run takes a few minutes on one CPU core, and
there are several thousand runs.

    python scripts/run_main_grid.py --workers 4 G1        # one group; no group = all
    python scripts/run_main_grid.py --workers 4 G23
    python persistence/run_pilot.py                       # buffer oracle
    python persistence/run3.py
    python persistence/run4.py main
    python persistence/run4.py ref
    python persistence/run5.py cv het rest

The number of processes of the `persistence/` runs is set by the environment
variable `NP` (default 4). Group G15 of the grid needs group G15A followed by
`scripts/select_baseline_hparams.py`.

## Follow-up experiments

Three experiments were added after the original results were known: an uplink
schedule with a readiness flag (A), the volume and selection attribution with the
guarded Rayleigh detector (B), and a trace-matched composition control (C). The
protocol, with arms, seeds and the uplink cap, is in `results/revision/protocol.md`.
The runner reads the crops, skips a stored run only if its configuration, code and
crop file have the same hash, and never overwrites one.

    python scripts/run_followup.py smoke --out results/revision/raw --workers 4
    python scripts/run_followup.py A_cv B_main A_main B_cv C_cv C_main --out results/revision/raw --workers 12
    python scripts/check_followup.py results/revision/raw --csv results/revision/reproduction_check.csv
    python scripts/analyze_followup.py results/revision/raw results/revision/analysis

The check compares the repeated baseline runs with the original logs and tests the
bookkeeping of every round. The analysis trains nothing.

## nuScenes measurement

The stored aggregate statistics are in `persistence/nuscenes_persistence*.json`.
To measure again (`<meta>` is the `v1.0-trainval` metadata folder, `<radar>` the
folder with the `*_blobs_radar.tgz` files):

    python scripts/build_nuscenes_miss_table.py <meta> outputs/miss_table.npz
    python scripts/check_miss_box_tolerance.py <meta> <radar> outputs/miss_table.npz outputs/miss_table_tol.npz

The paper uses a miss defined on the box widened by 0.5 m, over boxes seen by
all five radars:

    python -c "import numpy as np; z=np.load('outputs/miss_table_tol.npz'); d={k: z[k][z['n_radar']==5] for k in z.files if not k.startswith('ctl')}; d['nr']=d['hit0.5']; np.savez_compressed('outputs/tol0.5.npz', **d)"
    python scripts/measure_miss_persistence.py outputs/tol0.5.npz outputs/nuscenes_persistence_tol0.5.json

Use `hit1` instead of `hit0.5` for the 1 m margin. The 125-point check:

    python scripts/check_point_limit.py read <radar>
    python scripts/check_point_limit.py <meta> outputs/miss_table_tol.npz

Create the `outputs/` folder first if it does not exist.

## Licence

MIT, see `LICENSE`.

## How to cite

Please cite the paper and this repository.

    T. V. Le, N. V. Dinh, and N.-T. Nguyen, "System-Level Attribution of
    Detection-Gating Losses in Federated Automotive-Radar Perception," 2026.
    Code repository, version 1.0.0.
