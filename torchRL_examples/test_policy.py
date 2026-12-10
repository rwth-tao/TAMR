"""One-shot deterministic policy evaluation on a MAIA MPMD environment.

Collects, in a single rollout, everything needed to judge an AMR policy:
  - action trajectory (raw action and the sensorWeight actually commanded)
  - per-cylinder force coefficients (cd, cl) from the env's own get_reward
  - cell-count evolution (nocells per step, plus the episode baseline)

Run from tamr/ as the python member of an MPMD pair, e.g.:
  mpirun -np 1 python ../torchRL_examples/test_policy.py \
      --config_file <cfg.yaml> --ckpt_path <ckpt.pt> \
      : -np 40 ./maia <properties_run_rladp.toml>

No training code is modified: the cd and nocells channels are intercepted by
wrapping the base env's get_reward/step at runtime.

Outputs (under <cfg.env.data_path>/test/):
  rollout.npz           all trajectories
  rollout_summary.png   3 panels: w(t), cd(t) vs cd_ref(t), nocells(t)
"""

import argparse
import os
import warnings
from pathlib import Path

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torchrl.envs.utils import ExplorationType, set_exploration_type

from tamr_torchrl_wrapper import make_tamr_env, apply_env_transforms


def build_env(cfg, config_file):
    """Build the evaluation env exactly like the training scripts do
    (same probe_file / probe_box logic, same identity obs normalization)."""
    # yaml key maia.probe_file (POD-based layout, see tamr/probe_placement_*.py)
    # takes precedence over the uniform probe_box grid below
    probe_file = cfg.maia.get("probe_file", None)
    if probe_file is not None:
        _probes = np.load(probe_file)
        assert _probes.ndim == 2 and _probes.shape[1] == int(getattr(cfg.maia, "nDim", 2)), (
            f"probe_file {probe_file}: expected (n, {getattr(cfg.maia, 'nDim', 2)}) array, got {_probes.shape}")
        probe_locations = _probes.reshape(-1).tolist()
        print(f"[probes] loaded {len(_probes)} POD probes from {probe_file}", flush=True)
    else:
        probe_box = cfg.maia.get("probe_box", None)
        if probe_box is not None:
            xMin, xMax, nXProbes = probe_box[0], probe_box[1], int(probe_box[2])
            yMin, yMax, nYProbes = probe_box[3], probe_box[4], int(probe_box[5])
        else:
            xMin, xMax, nXProbes = 2.0, 8, 7
            yMin, yMax, nYProbes = -0.75, 0.75, 5

        xp = np.linspace(xMin, xMax, nXProbes)
        yp = np.linspace(yMin, yMax, nYProbes)
        X, Y = np.meshgrid(xp, yp)
        probe_list = [(x, y) for x, y in zip(X.ravel(), Y.ravel())]
        probe_locations = [c for p in probe_list for c in p]

    nDim = int(getattr(cfg.maia, "nDim", 2))
    n_obs = len(probe_locations) // nDim * len(cfg.maia.observation_type)
    # maia.obs_norm_file: same normalization as training (see ppo/ddpg/td3.py);
    # a policy trained on normalized obs MUST be tested with the same loc/scale
    obs_norm_file = cfg.maia.get("obs_norm_file", None)
    if obs_norm_file is not None:
        _norm = np.load(obs_norm_file)
        assert _norm.shape == (2, n_obs), (
            f"obs_norm_file {obs_norm_file}: expected (2, {n_obs}), got {_norm.shape}")
        obs_loc = _norm[0].tolist()
        obs_scale = _norm[1].tolist()
        print(f"[obs-norm] loaded loc/scale for {n_obs} obs from {obs_norm_file}", flush=True)
    else:
        obs_loc = [0.0] * n_obs
        obs_scale = [1.0] * n_obs
    # maia.obs_augment: same +3 identity entries as the training scripts
    if bool(cfg.maia.get("obs_augment", False)):
        n_aug = int(cfg.maia.get("obs_augment_dim", 3))
        n_obs += n_aug
        obs_loc = list(obs_loc) + [0.0] * n_aug
        obs_scale = list(obs_scale) + [1.0] * n_aug
        print(f"[obs-augment] +{n_aug} state scalars (prev actions, cost dev, err/tol)", flush=True)
    env_config = {
        "configuration_file": config_file,
        "is_testing": False,
        "render": cfg.maia.render,
        "probe_locations": probe_locations,
        "obs_loc": obs_loc,
        "obs_scale": obs_scale,
    }
    env = make_tamr_env(environment=cfg.maia.environment, env_config=env_config)
    env.set_seed(cfg.env.seed)
    return apply_env_transforms(env, max_episode_steps=cfg.env.max_episode_steps)


def build_agent(cfg, env, device):
    agent = cfg.env.agent
    if agent == "DDPG":
        from utils_ddpg import make_ddpg_agent as make
    elif agent == "TD3":
        from utils_td3 import make_td3_agent as make
    elif agent == "PPO":
        from utils_ppo import make_ppo_agent as make
    else:
        raise NotImplementedError(f"agent {agent} not supported")
    model, _ = make(cfg, env, env, device)
    return model


def load_checkpoint(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt.get("model_state_dict", ckpt)
    try:
        model.load_state_dict(sd, strict=True)
        print(f"checkpoint loaded (strict): {ckpt_path}", flush=True)
    except RuntimeError as e:
        print(f"strict load failed ({e}); retrying strict=False", flush=True)
        model.load_state_dict(sd, strict=False)
        print(f"checkpoint loaded (non-strict): {ckpt_path}", flush=True)


def instrument(base_env):
    """Wrap get_reward/step so every step records the force coefficients
    the env computes anyway and the cell count it reads from the grid.

    obj_dict['forces'] is NOT normalized across envs: pinball stores
    non-dimensionalized coefficients, cylinder stores RAW lattice forces.
    For cylinder we apply the same conversion its get_reward uses, so the
    saved cd_cyl/cd_tot are directly comparable with cd_ref.
    """
    forces_log = []
    cells_log = []
    convert_raw = ("cylinder" in type(base_env).__module__
                   or "naca0012" in type(base_env).__module__)
    # FV transonic env: forces are integrated wall coefficients; its
    # get_reward divides by the projection length D (cfx/D = Cd), so do the
    # same here or cd_tot is off from cd_ref by a factor of D
    proj_len = float(getattr(base_env, "force_projection_length", 1.0))

    orig_get_reward = base_env.get_reward

    def get_reward_logged():
        reward, obj_dict = orig_get_reward()
        f = obj_dict["forces"]
        f = np.asarray(f, dtype=float)
        if f.ndim == 1:
            f = f[None, :]      # single-body env (naca0012): (2,) -> (1, 2)
        if convert_raw:
            # raw lattice forces -> coefficients, exactly like the env's own
            # get_reward (cylinder AND naca0012 use the same formula).
            # nDim-aware projection length: envs that define
            # force_projection_length (naca0012: chord/dX in 2D, chord*span/dX^2
            # in 3D) supply it; others fall back to the 2D formula.
            _proj = getattr(base_env, "force_projection_length", None)
            if _proj is None:
                _proj = base_env.referenceLength / base_env.dX
            f = np.stack([base_env.compute_nondim_coefficients(
                     forces=fi, density=1.0,
                     referenceVelocity=base_env.Ma / np.sqrt(3),
                     projectionLength=_proj)
                 for fi in f])
        else:
            f = f / proj_len
        forces_log.append(np.asarray(f, dtype=float).copy())
        return reward, obj_dict

    base_env.get_reward = get_reward_logged

    orig_step = base_env.step

    def step_logged(action=None):
        out = orig_step(action)
        cells_log.append(float(base_env.nocells))
        return out

    base_env.step = step_logged

    # applied sensor weights: convert_action output includes any slew-rate
    # clipping (transonic), so log it instead of re-deriving w from the action
    w_log = []
    orig_convert = base_env.convert_action

    def convert_action_logged(action):
        w = orig_convert(action)
        w_log.append(np.asarray(w, dtype=float).copy())
        return w

    base_env.convert_action = convert_action_logged
    return forces_log, cells_log, w_log


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, required=True)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--eval_rollout_steps", type=int, default=None,
                        help="default: cfg.env.max_episode_steps")
    args = parser.parse_args()

    from omegaconf import OmegaConf

    cfg = OmegaConf.load(args.config_file)
    steps = args.eval_rollout_steps or cfg.env.max_episode_steps
    device = torch.device(cfg.network.device)
    torch.manual_seed(cfg.env.seed)

    print(f"config : {args.config_file}", flush=True)
    print(f"ckpt   : {args.ckpt_path}", flush=True)
    print(f"steps  : {steps} (agent {cfg.env.agent})", flush=True)

    env = build_env(cfg, args.config_file)
    model = build_agent(cfg, env, device)
    load_checkpoint(model, args.ckpt_path, device)

    # runtime instrumentation of the underlying gym-style env
    base_env = env.base_env.base_env
    forces_log, cells_log, w_log = instrument(base_env)

    print("starting deterministic rollout ...", flush=True)
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        rollout = env.rollout(
            max_steps=steps,
            policy=model[0],
            auto_cast_to_device=True,
            break_when_any_done=True,
        )
    print(f"rollout done: {rollout.numel()} steps", flush=True)

    # ---- assemble trajectories ----
    actions = rollout["action"].detach().cpu().numpy()
    actions = actions.reshape(actions.shape[0], -1)       # (N, act_dim)
    rewards = rollout["next", "reward"].detach().cpu().numpy().reshape(-1)
    forces = np.stack(forces_log[: len(actions)])        # (N, ncyl, 2)
    cells = np.array(cells_log[: len(actions)], dtype=float)

    cd_cyl = forces[:, :, 0]                              # per-cylinder cd
    cl_cyl = forces[:, :, 1]
    cd_tot = cd_cyl.sum(axis=1)
    if w_log:
        w = np.stack(w_log[: len(actions)])               # (N, n_w) applied w
    else:
        # legacy envs map action in [-1,1] to w = 2 + a (see convert_action)
        w = 2.0 + actions
    nocells_init = float(getattr(base_env, "nocells_init", np.nan))

    cd_ref = None
    ref_file = cfg.maia.get("cd_ref_file", None)
    if ref_file and Path(ref_file).exists():
        cd_ref = np.load(Path(ref_file))[: len(cd_tot)]

    # ---- save ----
    # obs trajectory: shows whether the policy actually reacts to the
    # observation (flat action + varying obs = constant/anchored policy).
    obs = None
    if "observation" in rollout.keys():
        obs = rollout["observation"].detach().cpu().numpy()
        if obs.ndim == 3:                 # (T, batch, features) -> (T, features)
            obs = obs[:, 0, :]
    out_dir = os.path.join(cfg.env.data_path, "test")
    os.makedirs(out_dir, exist_ok=True)
    np.savez(
        os.path.join(out_dir, "rollout.npz"),
        action=actions, w=w, reward=rewards,
        cd_cyl=cd_cyl, cd_tot=cd_tot, cl_cyl=cl_cyl,
        nocells=cells, nocells_init=nocells_init,
        cd_ref=cd_ref, obs=obs,
    )

    # ---- summary ----
    print("\n===== summary =====", flush=True)
    print(f"steps              : {len(actions)}", flush=True)
    w2 = w.reshape(len(w), -1)
    w_names = (["w_vort", "w_p"] if w2.shape[1] == 2
               else [f"w{j}" for j in range(w2.shape[1])])
    for j, nm in enumerate(w_names):
        print(f"{nm:<7}(applied)   : mean {w2[:, j].mean():.3f}  "
              f"min {w2[:, j].min():.3f}  max {w2[:, j].max():.3f}", flush=True)
    print(f"cd_tot             : mean {cd_tot.mean():.4f}  std {cd_tot.std():.4f}", flush=True)
    if cd_ref is not None:
        n = min(len(cd_tot), len(cd_ref))
        err = np.abs(cd_tot[:n] - cd_ref[:n]) / np.abs(cd_ref[:n])
        print(f"cd rel. error      : mean {err.mean()*100:.2f}%  max {err.max()*100:.2f}% "
              f"(first {n} steps, ref length {len(cd_ref)})", flush=True)
    print(f"nocells            : init {nocells_init:.0f}  mean {cells.mean():.0f}  "
          f"final {cells[-1]:.0f}  (+{(cells[-1]-nocells_init)/nocells_init*100:.1f}%)", flush=True)
    print(f"episode reward sum : {rewards.sum():.4f}", flush=True)

    # ---- plot: 3 stacked panels ----
    fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)

    for j, nm in enumerate(w_names):
        axes[0].plot(w2[:, j], "o-", label=nm)
    # auto-zoom on a near-constant curve makes matplotlib use offset notation
    # (ticks read like 0.002 -> misread as the w value). Fix the axis to the
    # full action range so the actual w value is legible.
    axes[0].set_ylim(0.8, 5.2 if w2.max() > 3.05 else 3.1)
    axes[0].yaxis.get_major_formatter().set_useOffset(False)
    axes[0].set_ylabel("sensorWeight w (applied)")
    w_means = ", ".join(f"{nm} {w2[:, j].mean():.2f}" for j, nm in enumerate(w_names))
    axes[0].set_title(f"{cfg.env.agent} deterministic rollout "
                      f"(reward sum {rewards.sum():.3f}; {w_means})")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(cd_tot, "o-", color="tab:red", label="cd_tot")
    if cd_ref is not None:
        axes[1].plot(cd_ref, "s--", color="k", markersize=3, label="cd_ref")
        if len(cd_tot) > len(cd_ref):
            axes[1].axvline(len(cd_ref) - 0.5, color="tab:gray", linestyle=":",
                            linewidth=1)
            axes[1].text(len(cd_ref), axes[1].get_ylim()[1] * 0.97,
                         "extrapolation", fontsize=8, color="tab:gray",
                         va="top")
    for i in range(cd_cyl.shape[1]):
        axes[1].plot(cd_cyl[:, i], "-", color="tab:orange", alpha=0.4, linewidth=0.8)
    axes[1].set_ylabel("cd")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(cells, "o-", color="tab:green", label="nocells")
    axes[2].axhline(nocells_init, color="k", linestyle="--", linewidth=1, label="init")
    axes[2].set_ylabel("cells")
    axes[2].set_xlabel("env step")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig_path = os.path.join(out_dir, "rollout_summary.png")
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"\nsaved: {fig_path}", flush=True)
    print(f"saved: {os.path.join(out_dir, 'rollout.npz')}", flush=True)

    env.finish_run()


if __name__ == "__main__":
    main()
