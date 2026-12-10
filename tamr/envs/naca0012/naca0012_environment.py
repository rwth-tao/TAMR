import warnings
import sys
import os
import time
from pathlib import Path

# Navigate up to the parent directory of 'tamr'
tamr_parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, tamr_parent_dir)

from tamr.maia_env_core import TAMREnv
import numpy as np
from einops import rearrange
import gym

# AMR tolerance-reward environment for the NACA0012 AoA cases
# (NACA0012_2D_Re100_16Deg suite):
#  - get_reward: dual mode, identical convention to the cylinder AMR suite
#      collect_cd=True  (cd_ref collection): reward = raw cd
#      otherwise        (AMR training):     softplus tolerance reward
#      r = (-lam*min(excess,5) - mu*nocells/nocells_init) / div
#  - convert_action: AMR control, action in [-1,1] -> sensorWeight w = 2+a in [1,3]

class NACA0012Base(TAMREnv):
    def __init__(self, env_config):
        super().__init__(env_config)

        # set default values if necessary
        self.generate_general_defaults()

        # spanwise extent for 3D force normalization (yaml/toml key zLength,
        # default 1.0 keeps the 2D per-unit-span convention)
        _pf = self.runTime_propertyFileData
        self.zLength = float(_pf["zLength"]) if "zLength" in _pf else 1.0

        # sliding window of per-step relative cd errors (yaml key
        # maia.reward_err_window, default 1 = instantaneous). One mpirun =
        # one episode, so a fresh list per process is also a fresh list per
        # episode.
        self._err_hist = []
        # phase-robust cd window (yaml key maia.reward_cd_window, see get_reward)
        self._cd_hist = []
        self._cdref_hist = []

    def get_reward(self):
        # Dual-mode reward, cylinder AMR convention (single wall bcId):
        #  - collect_cd=True  (cd_ref collection run): reward = raw cd
        #  - otherwise        (AMR training run):      softplus tolerance reward
        collect_cd = self.cfg.maia.get("collect_cd", False)
        if collect_cd:
            # collection mode: no reference needed, reward = raw cd
            cd_ref_set = None
        else:
            # training mode: yaml key maia.cd_ref_file selects the reference
            # trajectory (uniform fine-grid cd, e.g. data/cd_ref/cd_ref_naca0012_16deg.npy)
            cd_ref_file = self.cfg.maia.get("cd_ref_file", "data/cd_ref/cd_ref.npy")
            cd_ref_set = np.load(Path(cd_ref_file))

        forces = self.maiaInterface.getForce(self.bcId[0])

        # compute lift and drag coefficients
        nonDim_coefficients = self.compute_nondim_coefficients(forces=forces,
                                                                density=1.0,
                                                                referenceVelocity=self.Ma/np.sqrt(3),
                                                                projectionLength=self.force_projection_length)

        obj_dict = {
            'forces': forces,
        }

        cd = nonDim_coefficients[0]
        if collect_cd:
            reward = cd
        else:
            cd_ref = cd_ref_set[self.iter]
            # Phase-robust error (yaml key maia.reward_cd_window, default 1 =
            # instantaneous): the Re=1000/16deg wake sheds with T=2480 solver
            # steps, and the adp and fine chains are FULLY decorrelated
            # (separate warmups, different discretizations -> chaotic phase
            # separation), so the instantaneous per-block error is phase
            # noise even on a perfect grid (pairwise |e| floor ~2.8%
            # regardless of w). Comparing the means of the last K live cds
            # vs the last K reference cds cancels the oscillation when the
            # window is an integer number of periods (at 250-substep blocks
            # K=10 = 2500 steps ~ 1 period; at 100-substep K=25; at
            # 1000-substep K=5 = 2 periods) and leaves the grid-quality bias
            # the tolerance should police. NOTE: this mean-difference window
            # is a deliberate DEVIATION from the paper's err_window=3
            # mean-of-|e| smoothing (cylinder/transonic): a 3-step window << T
            # cannot cancel the decorrelation noise, whose floor would eat
            # any meaningful tol - flag as a case-specific adaptation in
            # paper 2.
            K = int(self.cfg.maia.get("reward_cd_window", 1))
            if K > 1:
                self._cd_hist.append(float(np.asarray(cd).ravel()[0]))
                self._cdref_hist.append(float(cd_ref))
                del self._cd_hist[:-K]
                del self._cdref_hist[:-K]
                cd_w = float(np.mean(self._cd_hist))
                ref_w = float(np.mean(self._cdref_hist))
                err_eff = abs(cd_w - ref_w) / abs(ref_w)
                error = np.abs(cd - cd_ref) / np.abs(cd_ref)  # print only
            else:
                error = np.abs(cd - cd_ref) / np.abs(cd_ref)
                win = int(self.cfg.maia.get("reward_err_window", 1))
                if win > 1:
                    self._err_hist.append(float(error))
                    del self._err_hist[:-win]
                    err_eff = float(np.mean(self._err_hist))
                else:
                    err_eff = float(error)
            # tolerance reward: error beyond the target tolerance is
            # penalized steeply (relative to tol); within tolerance the
            # agent purely minimizes the absolute cell ratio (cylinder run4
            # shape, see cylinder_environment.py for the full rationale).
            tol = self.cfg.maia.get("reward_tol", 0.008)
            lam = self.cfg.maia.get("reward_lambda", 10.0)
            mu = self.cfg.maia.get("reward_mu", 1.0)
            shape = self.cfg.maia.get("reward_shape", "hinge")
            if shape == "softplus":
                width = 0.25 * tol
                # overflow-safe softplus((err_eff - tol)/width)
                excess = float(np.logaddexp(0.0, (err_eff - tol) / width))
            else:
                excess = max(0.0, err_eff - tol) / tol
            # cap the penalty tail (ep17-style advantage outliers)
            excess = min(excess, 5.0)
            cost = self.nocells / self.nocells_init
            div = float(self.cfg.maia.get("reward_scale_div", 1.0))
            reward = (- lam * excess - mu * cost) / div
            # expose the mesh/error state for obs_augment (maia_env_core._augment_obs)
            self._last_cost = float(np.asarray(cost).ravel()[0])
            self._last_err_rel = err_eff / tol
            print(f"[rew] it {self.iter:>2} cd {float(np.asarray(cd).ravel()[0]):.4f} "
                  f"ref {float(cd_ref):.4f} "
                  f"err {100*float(error):6.3f}% errW {100*err_eff:6.3f}% "
                  f"cdW {self._cd_w_str()} "
                  f"excess {excess:6.3f} "
                  f"cells {int(np.asarray(self.nocells).ravel()[0])} "
                  f"cost {float(np.asarray(cost).ravel()[0]):.3f} "
                  f"r {float(np.asarray(reward).ravel()[0]):7.3f}", flush=True)

        return reward, obj_dict

    def _cd_w_str(self):
        # window-mean cd/ref for the [rew] log line; "-" in collection mode
        if len(self._cd_hist) == 0:
            return "-"
        return f"{np.mean(self._cd_hist):.4f}/{np.mean(self._cdref_hist):.4f}"

    @property
    def force_projection_length(self):
        """Reference extent for force normalization, in finest-level cells.
        2D: chord/dX (per-unit-span force, the training convention).
        3D: chord*span/dX^2 (planform area; NACA0012_3D_Re1000_16Deg: 1*4/dX^2
        with dX = 32/2^13 -> 262144). test_policy.py logs cd with the same
        quantity so test50 cd is directly comparable with cd_ref."""
        if int(self.nDim) == 3:
            return self.referenceLength * self.zLength / self.dX ** 2
        return self.referenceLength / self.dX

    def generate_general_defaults(self):
        """Set default values based on Re and nDim"""

        # Re number for default environment configuration, if simulated Re number
        # differs from default values in dict AND no other environment parameters are given
        self.Re_default = 100

        self.default_values = {
            (100, 2): {  # Defaults for Re=100, nDim=2 (AoA16 suite)
                # airfoil shedding period ~1000-2700 lattice steps at Ma=0.1
                'num_substeps_per_iteration': 1000,
                # fallback wake box (POD probe_file overrides): TE at the
                # origin, wake deflected downward (nose-down STL convention)
                'xMin': 1.0,
                'xMax': 9.0,
                'nXProbes': 7,
                'yMin': -3.5,
                'yMax': 0.5,
                'nYProbes': 5,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 25,
            },
            (1000, 2): {  # Defaults for Re=1000, nDim=2 (same AoA16 geometry as Re=100;
                # the previous 315-substep/65-probe set was replaced when
                # this case moved to Re=1000: box/count are geometry params, not Re params.
                # 2026-11-13 night: decision A -> 250 substeps (30x250 = 7500
                # steps = 3 shedding periods, above the accuracy horizon)
                'num_substeps_per_iteration': 250,
                'xMin': 1.0,
                'xMax': 9.0,
                'nXProbes': 7,
                'yMin': -3.5,
                'yMax': 0.5,
                'nYProbes': 5,
                'observation_type': ['u', 'v'],
                'max_episode_steps': 30,
            },
            (1000, 3): {  # Defaults for Re=1000, nDim=3 (NACA0012_3D_Re1000_16Deg
                # zero-shot transfer, 2026-11-16). 84 substeps = the 2D block's
                # physical time (250 x 0.608 chord at the 2D cell size -> 84 at
                # the 3D L8 cell 0.125). The box is a FALLBACK only: always set
                # probe_file (probes_naca3d.npy) - the checkpoint requires the
                # mapped 2D POD layout, and the default-box path is untested 3D.
                'num_substeps_per_iteration': 84,
                'xMin': 0.5,
                'xMax': 8.0,
                'nXProbes': 7,
                'yMin': -3.5,
                'yMax': 0.5,
                'nYProbes': 5,
                # 3D probe-generation keys (fix 2026-11-17): set_defaults calls
                # _generate_3d_probe_locations UNCONDITIONALLY for nDim=3 even
                # when probe_file is set - missing keys made .get() return None
                # -> np.linspace(None) TypeError, killing the MPMD python rank
                # before the handshake (naca3d_smoke.log line 175). Fallback
                # only: always superseded by probes_naca3d.npy.
                'zMin': -2.0,
                'zMax': 2.0,
                'nZProbes': 1,  # single z-plane, matches the z=0 probe file
                'observation_type': ['u', 'v'],
                'max_episode_steps': 50,
            },
        }

class NACA0012(NACA0012Base):
    def __init__(self, env_config):
        super().__init__(env_config)

        # NACA0012 AMR default values (obs normalization is injected by the
        # training scripts from maia.obs_norm_file; None = no hardcoded fallback)
        self.environment_default_values = {
            (100, 2): {  # Defaults for Re=100, nDim=2
                'num_inputs': 1,
                'MAX_CONTROL': 0.5,
                'obs_loc': None,
                'obs_scale': None,
            },
            (1000, 2): {  # Defaults for Re=1000, nDim=2
                'num_inputs': 1,
                'MAX_CONTROL': 0.5,
                'obs_loc': None,
                'obs_scale': None,
            },
            (1000, 3): {  # Defaults for Re=1000, nDim=3 (zero-shot transfer; obs
                # normalization always injected from maia.obs_norm_file = the
                # frozen 2D out_fine/obs_norm.npy)
                'num_inputs': 1,
                'MAX_CONTROL': 0.5,
                'obs_loc': None,
                'obs_scale': None,
            },
        }

        # merge general default values with environment default values
        self.merge_defaults(self.environment_default_values)

        # set default values if necessary
        self.set_defaults()

        # configure observation and action space
        self.configure_observations()
        self.configure_probe_dimensions()
        self.set_observation_action_spaces()

        self.set_default_normalization_factors()

    def convert_action(self, action):
        #TODO: assert length of action input in each environment - if necessary
        # AMR control: the MPMD control channel routes the action to the
        # vorticity sensorWeight, so map action in [-1,1] to w = 2 + a in [1,3]
        # like the cylinder environment.
        maia_action_sequence = [2 + float(action[0][0]) * (1)]
        return maia_action_sequence
