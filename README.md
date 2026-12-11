# TAMR: Tolerance-constrained reinforcement learning for adaptive mesh refinement

Reference implementation of **tolerance-constrained reinforcement learning for
adaptive mesh refinement (AMR)**, as described in the accompanying paper
*Tolerance-constrained reinforcement learning for adaptive mesh refinement*.

A reinforcement-learning agent schedules the refinement strength (the solver's
`sensorWeight`) of the production CFD solver **m-AIA** in closed loop. The
agent is coupled to the solver non-intrusively through an MPI MPMD channel:
the solver and the Python environment run as separate parallel programs and
exchange forces, probe data, cell counts, and control actions through the
interface in `tamr/maia_mpmd_interface.py`.

The repository contains:

- Gym environments that expose the AMR sensor weight as the RL action and the
  drag error relative to a reference trajectory as the reward.
- A tolerance-constrained reward: a softplus barrier on the windowed relative
  drag error plus a normalized mesh-cost term.
- TorchRL implementations of PPO, TD3, and DDPG for training, and a
  deterministic one-rollout evaluation script.
- Solver property files (TOML) and training configurations (YAML) for the
  paper's four cases and the fluidic-pinball transfer study.

Parts of the environment and training scaffolding are inherited from
HydroGym; see `LICENSE` for attribution.

## Requirements

- Python 3.10 or newer.
- An MPI implementation (OpenMPI 4.x is used in the paper).
- The **m-AIA** solver executable, built with the MPMD coupling interface.
  m-AIA is open source; the archived release is
  <https://doi.org/10.5281/zenodo.13350586> and the development repository
  is <https://git.rwth-aachen.de/aia/MAIA/Solver/>. It is **not** included
  in this repository.
- Python packages listed in `requirements.txt`. Training additionally needs
  PyTorch, TorchRL, and TensorDict (pinned in `requirements.txt`).

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The editable install makes `tamr` importable while keeping the case data in
place. The training and evaluation scripts must be launched with the current
directory set to `tamr/`, because the YAML configurations use paths
relative to that directory. The helper scripts in `scripts/` handle this.

## Deployment

This repository contains the Python agent side of TAMR only. The m-AIA
solver is a separate, open-source codebase maintained by the m-AIA team.
The archived release is <https://doi.org/10.5281/zenodo.13350586>; the
development repository is <https://git.rwth-aachen.de/aia/MAIA/Solver/>.

It is not included here.

A full deployment needs three pieces:

1. **m-AIA executable** built with the MPMD coupling interface. Clone and
   build it following the instructions in
   <https://git.rwth-aachen.de/aia/MAIA/Solver/> (its README lists the
   prerequisites — parallel NetCDF, OpenMPI >= 4, MPI-enabled FFTW — and
   documents the `configure.py` / `make` steps); this repository only
   depends on the resulting executable.
2. **Python environment** from this repository
   (`pip install -r requirements.txt && pip install -e .`).
3. **Case state**: the grid and restart files (`out*/restart*.Netcdf`) named
   in the YAML configurations. These are solver outputs and are not
   shipped; generate them with m-AIA's grid-generation and initialization
   runs.

Once the executable is available, point `MAIA_BIN` at it and run the
commands in "Quick start". Without the executable the Python package can
still be installed and inspected, but no environment can step: every RL
action advances the solver through the MPMD channel.

## Repository layout

```
TAMR/
├── tamr/                    Python package (Gym environments)
│   ├── maia_env_core.py        base environment and MPMD step loop
│   ├── maia_mpmd_interface.py  MPI MPMD client (actions, forces, probes, cells)
│   ├── probe_placement_pod.py  POD/QR-pivot probe placement (2D LB cases)
│   ├── probe_placement_transonic.py  probe placement for transonic restart chains
│   ├── compute_obs_norm.py     offline observation normalization from snapshots
│   ├── data/                   reference drag curves, probes, obs normalization
│   └── envs/
│       ├── cylinder/           Cylinder (2D LB and 3D FV, Case I and IV)
│       ├── naca0012/           NACA0012 (Case II)
│       ├── transonic/          TransonicCylinder (Case III)
│       └── pinball/            Pinball (appendix transfer study)
├── torchRL_examples/           PPO / TD3 / DDPG training, evaluation utilities
├── scripts/                    launch helpers
├── requirements.txt
└── LICENSE
```

The shipped data are kept out of the case directories:

```
tamr/data/
├── cd_ref/              reference drag trajectories (cd_ref_*.npy)
├── cylinder_2d/         Case I probe coordinates and observation normalization
├── cylinder_3d_fv/      Case IV probe coordinates
├── naca0012_2d/         Case II probe coordinates and observation normalization
├── pinball_re30/        pinball training probes
├── pinball_transfer/    pinball transfer probes
└── transonic_cylinder/  Case III probes
```

Solver cases and their configuration files live under
`tamr/envs/<env>/default_configuration_files/<case>/`. The YAML files in
those directories are the training/evaluation configurations; the TOML files
are m-AIA property files.

## Cases

| Case | Environment | Configuration directory | Discretization |
|------|-------------|-------------------------|----------------|
| I: cylinder, Re = 100, Reynolds sweep | `Cylinder` | `envs/cylinder/default_configuration_files/Cylinder_2D_Re100` | LBM |
| II: NACA0012, AoA 16 deg, Re_c = 1000 | `NACA0012` | `envs/naca0012/default_configuration_files/NACA0012_2D_Re100_16Deg` | LBM |
| III: transonic cylinder, Ma = 0.85 | `TransonicCylinder` | `envs/transonic/default_configuration_files/TransonicCylinder_Ma085_ReD240` | FV, cut cell |
| IV: 3D cylinder, Re = 100 | `Cylinder` (nDim = 3) | `envs/cylinder/default_configuration_files/Cylinder_3D_Re100_FV` | FV, cut cell |
| Appendix: fluidic pinball transfer | `Pinball` | `envs/pinball/default_configuration_files/Pinball_2D_Re30` and `Pinball_2D_Re100/rladp_transfer` | LBM |

Note: the airfoil configuration directory is named
`NACA0012_2D_Re100_16Deg` for historical reasons; the property files run the
case at Re = 1000 on the chord (Re_c = 1000, c = 8).

Each case directory contains the reference chain TOML files, the adaptive
chain TOML files, fixed-weight baseline TOML files, and the YAML
configurations used to produce the paper's training and test runs.

## Quick start

Set the paths to the solver, the MPI launcher, and the Python interpreter:

```bash
export MAIA_BIN=/path/to/maia          # m-AIA executable with MPMD support
export MPIRUN=/path/to/mpirun          # e.g. /opt/openmpi-414/bin/mpirun
export PYTHON=/path/to/python          # absolute path; mpirun cannot resolve a bare "python"
```

All commands below are run from the repository root and assume that
`MAIA_BIN` points to the m-AIA release (see "Deployment") and that the
solver-side reference and restart files for the case have been generated
(see "Restart and reference files" below).

Collect the reference drag trajectory for Case I (optional; a reference is
already shipped):

```bash
bash scripts/collect_cdref_cylinder_re100.sh 40
```

Train PPO on Case I (one `mpirun` call is one episode; the script repeats it
and checkpoints are carried across episodes with `--resume`):

```bash
bash scripts/run_train.sh ppo \
  envs/cylinder/default_configuration_files/Cylinder_2D_Re100/config_cylinder_ppo_re100_main_tol.yaml \
  envs/cylinder/default_configuration_files/Cylinder_2D_Re100/rladp_main/properties_run_rladp.toml \
  40 1
```

Evaluate a trained checkpoint deterministically:

```bash
bash scripts/run_test.sh \
  envs/cylinder/default_configuration_files/Cylinder_2D_Re100/config_cylinder_ppo_re100_main_tol_test50.yaml \
  tamr/results_re100_main_tol/PPO/cylinder/Re_100/.../checkpoints/<name>_best.pt \
  envs/cylinder/default_configuration_files/Cylinder_2D_Re100/rladp_main/properties_run_rladp_test50.toml \
  40
```

`run_train.sh` and `run_test.sh` accept the same arguments and are thin
wrappers around the MPMD command:

```bash
mpirun -np 1 python ../torchRL_examples/ppo.py --config_file <config.yaml> --resume \
  : -np <N> <maia> <properties.toml>
```

## Configuration keys

The reward and observation design is controlled from the `maia:` section of
each YAML file. The most important keys are:

| Key | Meaning |
|-----|---------|
| `num_sim_substeps_per_actuation` | solver steps per RL action |
| `num_action_inputs` | action dimension (1 for single-sensor, 2 for the transonic dual-sensor case) |
| `sensorType`, `sensorWeight` | solver-side sensor configuration (in the TOML files) |
| `cd_ref_file` | reference drag trajectory (`npy`) |
| `collect_cd` | if true, the run collects raw drag instead of the tolerance reward |
| `reward_tol` | relative drag-error tolerance epsilon |
| `reward_lambda`, `reward_mu` | barrier and mesh-cost weights |
| `reward_shape` | `softplus` (paper default) or `hinge` |
| `reward_err_window` | number of steps in the windowed error |
| `reward_scale_div` | reward divisor |
| `obs_augment`, `obs_augment_dim` | append previous action and mesh state to the observation |
| `probe_file`, `obs_norm_file` | probe coordinates and normalization factors (POD-based) |

The tolerance reward implemented in the environments is

```
r = -( lambda * softplus((err_w - tol) / (0.25 * tol)) + mu * cost ) / reward_scale_div
```

where `err_w` is the mean relative drag error over the last
`reward_err_window` steps and `cost` is the cell count normalized by its
initial value. The barrier caps the penalty at five times `lambda`.

## Restart and reference files

The repository ships the small data needed to configure and train the cases:
YAML configurations, TOML solver properties, STL geometry, reference drag
trajectories (`tamr/data/cd_ref/cd_ref_*.npy`), probe coordinates, and
observation normalization factors (`tamr/data/<case>/`). It does **not** ship
the m-AIA executable or the
NetCDF restart/picture files (`out*/restart*.Netcdf`), which are large solver
outputs. The YAML files name the restart file expected by each case; generate
it with m-AIA's grid generation and initialization runs, or point `restart:`
to an existing restart file.

## MPMD coupling

The Python member and the solver member are launched as one MPMD job:

```
mpirun -np 1 python <script> [args] : -np <N> <maia> <properties.toml>
```

The interface supports the following operations (see
`tamr/maia_mpmd_interface.py`):

- `setControlProperties` — send the sensor-weight vector to the solver.
- `getForce` — read the force on a wall boundary segment.
- `getNocells` — read the cell count used by the mesh-cost term.
- `getProbeData` — read velocity at probe locations.
- `runTimeSteps` — advance the solver by a number of steps.

The solver-side property files must enable adaptation (`adaptation = true`)
and expose `sensorType` / `sensorWeight` in the run TOML.

## Utilities

- `tamr/probe_placement_pod.py` — POD + QR-pivot probe placement from
  uniform reference snapshots.
- `tamr/probe_placement_transonic.py` — probe placement for transonic restart
  chains.
- `tamr/compute_obs_norm.py` — offline observation mean/std from snapshot
  series.
- `tamr/maia_env_core.py` — when run as a script (`python maia_env_core.py
  --config_file ...`), collects a reference drag trajectory in `collect_cd`
  mode; this is how the shipped `tamr/data/cd_ref/cd_ref_*.npy` files can be
  regenerated.

## Citation

```bibtex
@article{tao2026tamr,
  title   = {Tolerance-constrained reinforcement learning for adaptive mesh refinement},
  author  = {Tao, Yihan and Gondrum, Miro and Meinke, Matthias and Kou, Jiaqing},
  year    = {2026}
}
```

## License

This project is released under the MIT license; see `LICENSE`.
