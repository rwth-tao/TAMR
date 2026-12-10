"""Transonic cylinder (FV solver) with dual-sensor refinement-weight control.

Case: Ma=0.85, Re_D=240 (solver Re=20, D=12 solver units), m-AIA finite-volume
solver, sensors = [VORTICITY, DERIVATIVE(p)].  The agent outputs TWO sensor
weights w = (w_vort, w_p), each in [1, 5] via w = 3 + 2a with a in [-1, 1]
(w-sweep 2026-11-04: the [1,3] range left the 10-action Cd error at the
0.02-0.06% noise floor, collapsing the reward to pure cost; w=5 raises the
in-horizon error to 0.08-0.24% so the tolerance boundary is inside the range).

Differences from the LB cylinder env:
  - the FV MPMD force reply already contains force COEFFICIENTS integrated
    over all solid walls and normalized by 1/2*rho*U^2 (see
    FvCartesianSolverXD::callMPMDRoutines); the only conversion left is the
    division by the projection length D (cfx/D = Cd). No LB lattice
    conversion (compute_nondim_coefficients) is applied.
  - the action is a 2-vector; obs_augment therefore appends FOUR scalars
    (both previous raw actions + cost deviation + err/tol), and training
    scripts must extend obs_loc/scale by maia.obs_augment_dim = 4.
  - cd_ref alignment: dt is set by the uniform base level (L9), not by the
    AMR fine levels -- verified empirically: the internal L12 chain and an
    L10 chain both run dt = 0.023444. Index-based lookup (cd_ref[iter]) is
    therefore exact for the 9<->12 AMR span used here.
"""
import numpy as np
from pathlib import Path

from tamr.maia_env_core import TAMREnv


class TransonicCylinder(TAMREnv):
    def __init__(self, env_config):
        super().__init__(env_config)

        # projection length for coefficient normalization: cylinder diameter
        # in solver units (D = 12 for the transonic-cylinder geometry). yaml-overridable.
        self.force_projection_length = float(self.cfg.maia.get("force_projection_length", 12.0))

        # dual-sensor action -> 2 raw actions + cost + err in the augment
        self.augment_dim = 2 + 2

        # sliding window of per-step relative cd errors (reward_err_window)
        self._err_hist = []

        # defaults -> merge -> spaces, same sequence as the other envs
        self.generate_general_defaults()
        self.environment_default_values = {
            (20, 2): {'num_inputs': 2, 'MAX_CONTROL': 1.0},
            (16.7, 2): {'num_inputs': 2, 'MAX_CONTROL': 1.0},
        }
        self.merge_defaults(self.environment_default_values)
        self.set_defaults()
        self._last_action_vec = np.zeros(self.num_inputs)
        # slew-rate limit on the applied weights: constant-w chains of ANY w in
        # [1,5] are stable for 28000+ steps, but free jumps (random exploration
        # swung cells 502k->244k->321k within 3 actions) crash at the shock
        # foot within a few adaptations. Limit |dw| per action to tame the
        # mesh churn; episodes restart the solver from the toml baseline w.
        self._w_slew = float(self.cfg.maia.get("w_slew_rate", 1.0))
        self._w_init = [float(x) for x in self.cfg.maia.get("w_init", [1.5, 1.2])]
        self._w_applied = list(self._w_init)
        self.configure_observations()
        self.configure_probe_dimensions()
        self.set_observation_action_spaces()

    # ------------------------------------------------------------------
    def convert_action(self, action):
        """Map agent actions in [-1,1]^2 to sensor weights w in [1,5]^2.

        Order follows the solver toml sensorType list:
          sensorType = ["VORTICITY", "DERIVATIVE"] -> [w_vort, w_p]
        The core calls convert_action(action=[action]), so action[0] is the
        (MAX_CONTROL-scaled) action vector of this step.
        """
        a = np.asarray(action[0], dtype=float).ravel()
        target = [3.0 + 2.0 * float(a[i]) for i in range(len(a))]
        w = [float(np.clip(target[i],
                           self._w_applied[i] - self._w_slew,
                           self._w_applied[i] + self._w_slew))
             for i in range(len(target))]
        w = [float(np.clip(x, 1.0, 5.0)) for x in w]
        self._w_applied = list(w)
        # obs_augment sees the APPLIED weights (normalized back to [-1,1]),
        # not the commanded target, so the agent observes the slew state
        self._last_action_vec = np.array([(x - 3.0) / 2.0 for x in w])
        return w

    # ------------------------------------------------------------------
    def reset(self, seed=None, options={}):
        obs, info = super().reset(seed=seed, options=options)
        # every episode is a fresh mpirun restarting from the same checkpoint:
        # the solver is back at the toml baseline weights
        self._w_applied = list(self._w_init)
        self._last_action_vec = np.zeros(self.num_inputs)
        self._err_hist = []
        return obs, info

    # ------------------------------------------------------------------
    def _augment_obs(self):
        # 4 pre-normalized state scalars:
        #   prev raw actions a_vort, a_p in [-1,1]   (w = 3 + 2a)
        #   cell-ratio deviation (cost-1)*5          (+-20% cells -> +-1)
        #   windowed err/tol capped at 6, /3         (tol edge -> 0.33)
        return np.array([
            float(self._last_action_vec[0]) if self._last_action_vec.size > 0 else 0.0,
            float(self._last_action_vec[1]) if self._last_action_vec.size > 1 else 0.0,
            (self._last_cost - 1.0) * 5.0,
            min(self._last_err_rel, 6.0) / 3.0,
        ])

    # ------------------------------------------------------------------
    def get_reward(self):
        """Tolerance reward on Cd (same shape as the Re100 cylinder suite).

        collect_cd mode (yaml maia.collect_cd: true): reward = raw cd, used to
        collect a reference trajectory. Training mode: reward =
        -(lambda*softplus((errW-tol)/0.25tol) + mu*cost)/div with errW the
        sliding-window mean of |cd-cd_ref|/cd_ref.
        """
        collect_cd = self.cfg.maia.get("collect_cd", False)
        if collect_cd:
            cd_ref_set = None
        else:
            cd_ref_file = self.cfg.maia.get("cd_ref_file", "data/cd_ref/cd_ref_transonic_cylinder.npy")
            cd_ref_set = np.load(Path(cd_ref_file))

        # FV MPMD force reply: global force coefficients over all solid
        # walls; the transmitted segment id is drained but unused -> a single
        # getForce call per step regardless of bcId content.
        forces = np.asarray(self.maiaInterface.getForce(self.bcId[0]), dtype=float)
        cd = float(forces[0]) / self.force_projection_length
        cl = float(forces[1]) / self.force_projection_length
        self._last_cl = cl

        if collect_cd:
            reward = cd
        else:
            cd_ref = float(cd_ref_set[self.iter])
            error = abs(cd - cd_ref) / abs(cd_ref)
            tol = self.cfg.maia.get("reward_tol", 0.008)
            lam = self.cfg.maia.get("reward_lambda", 5.0)
            mu = self.cfg.maia.get("reward_mu", 1.0)
            win = int(self.cfg.maia.get("reward_err_window", 1))
            if win > 1:
                self._err_hist.append(float(error))
                del self._err_hist[:-win]
                err_eff = float(np.mean(self._err_hist))
            else:
                err_eff = float(error)
            shape = self.cfg.maia.get("reward_shape", "hinge")
            if shape == "softplus":
                width = 0.25 * tol
                excess = float(np.logaddexp(0.0, (err_eff - tol) / width))
            else:
                excess = max(0.0, err_eff - tol) / tol
            excess = min(excess, 5.0)
            cost = float(np.asarray(self.nocells).ravel()[0]) / float(np.asarray(self.nocells_init).ravel()[0])
            div = float(self.cfg.maia.get("reward_scale_div", 1.0))
            reward = (-lam * excess - mu * cost) / div
            self._last_cost = cost
            self._last_err_rel = err_eff / tol
            print(f"[rew] it {self.iter:>2} cd {cd:.4f} ref {cd_ref:.4f} "
                  f"err {100*error:6.3f}% errW {100*err_eff:6.3f}% "
                  f"excess {excess:6.3f} "
                  f"cells {int(np.asarray(self.nocells).ravel()[0])} "
                  f"cost {cost:.3f} cl {cl:+.4f} "
                  f"r {float(reward):7.3f}", flush=True)

        obj_dict = {'forces': [forces]}
        return reward, obj_dict

    # ------------------------------------------------------------------
    def generate_general_defaults(self):
        """Defaults keyed by (Re, nDim); Re is the SOLVER Re (20 = Re_D 240)."""
        self.Re_default = 20
        self.default_values = {
            (20, 2): {
                'num_substeps_per_iteration': 600,
                # fallback probe box (wake region in solver units, D=12);
                # overridden by maia.probe_file (POD layout) in practice
                'xMin': 8.0, 'xMax': 60.0, 'nXProbes': 10,
                'yMin': -15.0, 'yMax': 15.0, 'nYProbes': 6,
                'observation_type': ['u', 'v', 'p'],
                'max_episode_steps': 10,
            },
            (16.7, 2): {  # Re_D = 200 transfer condition
                'num_substeps_per_iteration': 600,
                'xMin': 8.0, 'xMax': 60.0, 'nXProbes': 10,
                'yMin': -15.0, 'yMax': 15.0, 'nYProbes': 6,
                'observation_type': ['u', 'v', 'p'],
                'max_episode_steps': 10,
            },
        }
