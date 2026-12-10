import warnings


import time
import os
import sys

import numpy as np
import torch
import torch.cuda
import tqdm
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp
from torchrl._utils import logger as torchrl_logger

from torchrl.record.loggers import generate_exp_name, get_logger
from utils import make_collector, make_replay_buffer, save_checkpoint, load_checkpoint
from utils_ppo import (
    log_metrics,
    make_loss_module,
    make_ppo_agent,
    make_ppo_optimizer,
)

from tamr_torchrl_wrapper import make_tamr_env, apply_env_transforms
from torchrl.envs.transforms import ObservationNorm
from torchrl.envs import TransformedEnv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import argparse
import omegaconf


def main():  # noqa: F821
    parser = argparse.ArgumentParser(description="My Awesome Script")
    parser.add_argument("--config_file", help="Property File")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest checkpoint")
    #added by Tao
    parser.add_argument("--max_episodes", type=int, default=None, help="break after several episodes")
    args = parser.parse_args()

    with warnings.catch_warnings():
        # ignore all caught warnings
        warnings.filterwarnings("ignore")

        cfg = omegaconf.OmegaConf.load(args.config_file)
        device = torch.device(cfg.network.device)

        # Create logger
        logger = None
        if cfg.logger.backend:
            logger = get_logger(
                logger_type=cfg.logger.backend,
                logger_name=cfg.env.data_path + "tensorboard",
                experiment_name="",
                wandb_kwargs={"mode": cfg.logger.mode, "config": cfg},
            )

        torch.manual_seed(cfg.env.seed)
        np.random.seed(cfg.env.seed)

        # --- Generate Probe Locations ---
        # Define ranges for x/y dimensions
        # Default: wake region downstream of the cylinder (center 0,0, r=0.5)
        # MUST match ddpg.py / td3.py so all algorithms share the same obs space
        # yaml key maia.probe_file = "/abs/path/probes_pod.npy"
        # loads POD-based probe coordinates produced by tamr/probe_placement_pod.py
        # (LB uniform grids) or tamr/probe_placement_transonic.py (AMR restart chains);
        # takes precedence over the uniform probe_box grid below
        # MUST match ddpg.py / td3.py so all algorithms share the same obs space
        probe_file = cfg.maia.get("probe_file", None)
        if probe_file is not None:
            _probes = np.load(probe_file)
            assert _probes.ndim == 2 and _probes.shape[1] == cfg.maia.nDim, (
                f"probe_file {probe_file}: expected (n, {cfg.maia.nDim}) array, got {_probes.shape}")
            probe_locations = _probes.reshape(-1).tolist()
            print(f"[probes] loaded {len(_probes)} POD probes from {probe_file}", flush=True)
        else:
            # yaml key maia.probe_box = [xMin, xMax, nXProbes, yMin, yMax, nYProbes]
            # overrides the default (e.g. pinball Re30: [2.0, 12.0, 6, -1.8, 1.8, 7])
            probe_box = cfg.maia.get("probe_box", None)
            if probe_box is not None:
                xMin, xMax, nXProbes = probe_box[0], probe_box[1], int(probe_box[2])
                yMin, yMax, nYProbes = probe_box[3], probe_box[4], int(probe_box[5])
            else:
                xMin, xMax, nXProbes = 2.0, 8, 7
                yMin, yMax, nYProbes = -0.75, 0.75, 5
            # Create 1D arrays for each dimension
            xp = np.linspace(xMin, xMax, nXProbes)
            yp = np.linspace(yMin, yMax, nYProbes)
            probe_list=[]
            if cfg.maia.nDim == 2:
                # Create 2D meshgrid
                X, Y = np.meshgrid(xp, yp)
                # Create list of (x, y, z) tuples
                probe_list = probe_list + [(x, y) for x, y in zip(X.ravel(), Y.ravel())]
                # Flatten to a single list
                probe_locations = [item for sublist in probe_list for item in sublist]
            else:
                zMin, zMax, nZProbes = -1.5, 1.5, 5  # Add Z dimension
                zp = np.linspace(zMin, zMax, nZProbes)
                # Create 3D meshgrid
                X, Y, Z = np.meshgrid(xp, yp, zp)
                # Create list of (x, y, z) tuples
                probe_list = [(x, y, z) for x, y, z in zip(X.ravel(), Y.ravel(), Z.ravel())]
                # Flatten to a single list
                probe_locations = [item for sublist in probe_list for item in sublist]
        
        nDim = getattr(cfg.maia, 'nDim', 2)
        n_obs = int(len(probe_locations) // nDim) * len(cfg.maia.observation_type)
        # yaml key maia.obs_norm_file: (2, n_obs) npy from compute_obs_norm.py
        # (row 0 = loc, row 1 = scale, layout [u(all), v(all)]); without it the
        # identity values below keep the raw LB velocities (~0.05) as obs.
        # MUST match ddpg.py / td3.py AND the test scripts.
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

        # yaml key maia.obs_augment: the env appends 3 state scalars to the
        # observation (prev raw action, cell-ratio deviation, err/tol) so the
        # critic can see the mesh state the reward actually depends on. The
        # env emits them pre-normalized -> identity loc/scale entries here.
        # MUST match ddpg.py / td3.py AND the test scripts.
        if bool(cfg.maia.get("obs_augment", False)):
            n_aug = int(cfg.maia.get("obs_augment_dim", 3))
            n_obs += n_aug
            obs_loc = list(obs_loc) + [0.0] * n_aug
            obs_scale = list(obs_scale) + [1.0] * n_aug
            print(f"[obs-augment] +{n_aug} state scalars (prev actions, cost dev, err/tol)", flush=True)

        # identity reward normalization
        reward_loc = [0.0] * n_obs
        reward_scale = [1.0] * n_obs

        
        env_config = {
            "configuration_file": args.config_file,
            "is_testing": False,
            "render": cfg.maia.render,
            # set customized probes values
            "probe_locations": probe_locations,
            # if applicable, set normalization values via obs_loc and obs_scale - otherwise will be computed
            "obs_loc": obs_loc,
            "obs_scale": obs_scale,
            # reward scale (identity)
            "reward_loc": reward_loc,
            "reward_scale": reward_scale,
            }

        # create TorchRL environment
        train_env = make_tamr_env(environment=cfg.maia.environment,
                                            env_config=env_config)
        train_env.set_seed(cfg.env.seed)
        train_env = apply_env_transforms(train_env, max_episode_steps=cfg.env.max_episode_steps)

        # Create agent
        model, exploration_policy = make_ppo_agent(cfg, train_env, train_env, device)

        # Create PPO loss
        adv_module, loss_module = make_loss_module(cfg, model)

        # Create off-policy collector
        collector = make_collector(cfg, train_env, exploration_policy)

        # Create replay buffer
        replay_buffer = make_replay_buffer(
            batch_size=cfg.optim.batch_size,
            prb=cfg.replay_buffer.prb,
            buffer_size=cfg.replay_buffer.size,
            device="cpu",
            agent=cfg.env.agent
        )

        # Create optimizers
        (
            optimizer_actor,
            optimizer_critic,
        ) = make_ppo_optimizer(cfg, loss_module)

        # Initialize training state
        collected_frames = 0
        update_counter = 0
        # best full-episode return so far (persisted in the checkpoint); used
        # to write the "best" checkpoint. run3 fix: this used to be reset to
        # [] every loop iteration, so no best actor was ever saved.
        highest_reward_tracking = float("-inf")

        # Try to resume from checkpoint if requested
        if args.resume:
            print("Attempting to resume from checkpoint...")
            loaded_frames, loaded_counter, loaded_rewards, loaded_buffer = load_checkpoint(
                cfg, model, optimizer_actor, optimizer_critic, exploration_policy, device
            )

            if loaded_frames is not None:
                collected_frames = loaded_frames
                update_counter = loaded_counter
                _lr = np.asarray(loaded_rewards, dtype=float).ravel()
                if _lr.size > 0 and np.isfinite(_lr[0]):
                    highest_reward_tracking = float(_lr[0])

                if loaded_buffer is not None:
                    replay_buffer = loaded_buffer

                print(f"✓ Successfully resumed training from frame {collected_frames}")
                #time.sleep(3)
                #Update collector policy weights to match loaded model
                collector.update_policy_weights_()

                # Circuit breaker: a NaN-poisoned checkpoint must not start
                # another episode (run3 burned 152 fake episodes feeding NaN
                # actions to a frozen solver). Nonzero exit aborts the whole
                # MPMD job and multiTrain's set -e stops the episode loop.
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    print("✗ FATAL: non-finite parameters in resumed checkpoint "
                          "— actor/critic is poisoned, refusing to train. "
                          "Restore from the _best checkpoint or restart fresh.", flush=True)
                    sys.exit(3)
            else:
                print("⚠ Could not load checkpoint, starting fresh training")
        else:
            print("Starting fresh training (use --resume to resume from checkpoint)")

        # Per-episode reseed: one mpirun = one episode, and the fixed
        # torch.manual_seed(seed) above made every episode draw the SAME
        # base-noise sequence (exploration correlated across all episodes).
        # Advance the seed with training progress instead.
        # os.getpid() nonce: a CRASHED episode updates neither frames nor
        # weights, so a frames-only seed would replay the identical action
        # sequence and crash deterministically forever (transonic-cylinder case, 2026-11-04)
        ep_seed = int(cfg.env.seed) + int(collected_frames) + (os.getpid() % 100000)
        torch.manual_seed(ep_seed)
        np.random.seed(ep_seed % (2**31))
        collector.set_seed(ep_seed)
        print(f"[seed] episode RNG seed = {ep_seed} (base {cfg.env.seed} + frames {collected_frames} + pid nonce)", flush=True)

        #------------added by Tao-------------
        completed_episodes = 0
        target_episodes = args.max_episodes
        episode_return_accum = 0.0  # full-episode return across sub-episode batches
        #-------------------------------------
        # Main loop
        start_time = time.time()
        
        # Adjust progress bar to account for resumed training
        total_frames = cfg.collector.total_frames
        remaining_frames = max(0, total_frames - collected_frames)
        pbar = tqdm.tqdm(total=remaining_frames, desc="Training Progress")

        num_mini_batches = cfg.collector.frames_per_batch // cfg.optim.batch_size
        total_network_updates = (
            (cfg.collector.total_frames // cfg.collector.frames_per_batch)
            * cfg.optim.ppo_epochs
            * num_mini_batches
        )

        sampling_start = time.time()

        # extract cfg variables
        cfg_loss_ppo_epochs = cfg.optim.ppo_epochs
        cfg_optim_anneal_lr = cfg.optim.anneal_lr
        cfg_actor_lr = cfg.optim.actor_lr
        cfg_critic_lr = cfg.optim.critic_lr
        cfg_loss_anneal_clip_eps = cfg.optim.anneal_clip_epsilon
        cfg_loss_clip_epsilon = cfg.optim.clip_epsilon

        prb = cfg.replay_buffer.prb
        init_random_frames = cfg.collector.init_random_frames
        eval_iter = cfg.logger.eval_iter
        frames_per_batch = cfg.collector.frames_per_batch
        eval_rollout_steps = cfg.env.max_episode_steps_validation

        losses = TensorDict({}, batch_size=[cfg_loss_ppo_epochs, num_mini_batches])

        for i, data in enumerate(collector):

            log_info = {}
            sampling_time = time.time() - sampling_start
            frames_in_batch = data.numel()
            collected_frames += frames_in_batch
            done_in_batch = data["next", "done"].sum().item()  #Tao
            completed_episodes += int(done_in_batch)  #Tao
            pbar.update(data.numel())

            # frames_per_batch < max_episode_steps: each batch holds only a
            # fraction of an episode, and within-episode reward levels differ
            # (early steps: mesh not yet adapted). Logging the per-batch sum
            # directly produces a sawtooth with period = batches/episode.
            # -> accumulate and log the FULL episode return on the batch where
            # the episode ends; keep the raw batch sum as train/reward_batch.
            # Circuit breaker: non-finite actions mean the actor is already
            # poisoned — the solver freezes the mesh on NaN sensorWeight and
            # every further episode is garbage (run3: 152 fake episodes).
            if not torch.isfinite(data["action"]).all():
                print("✗ FATAL: non-finite action in collected batch — actor "
                      "poisoned, aborting without saving a checkpoint.", flush=True)
                sys.exit(2)

            batch_reward_sum = data["next", "reward"].sum().item()
            episode_return_accum += batch_reward_sum
            # full-episode return, available on the batch where the episode
            # ends (used for logging AND the best-checkpoint decision below)
            episode_return_final = episode_return_accum if done_in_batch > 0 else None

            episode_rewards = data["next", "reward"].sum(-2)
            if len(episode_rewards) > 0:
                log_info.update(
                    {
                        "train/reward": episode_rewards.mean().item(),
                    }
                )


            training_start = time.time()
            for j in range(cfg_loss_ppo_epochs):

                # Compute GAE
                with torch.no_grad():
                    data = adv_module(data)
                data_reshape = data.reshape(-1)

                # Update the data buffer
                replay_buffer.extend(data_reshape)

                for k, batch in enumerate(replay_buffer):

                    # prefetch=3 + SamplerWithoutReplacement over-yields on the
                    # first pass after the buffer is (re)filled: with
                    # frames_per_batch == batch_size it returns 3 duplicate
                    # batches instead of 1 -> losses[j, k] IndexError (k=1) and
                    # the whole MPMD job then hangs in MPI_Finalize. The extra
                    # batches are resamples of the same frames; drop them.
                    if k >= num_mini_batches:
                        break

                    # Get a data batch
                    batch = batch.to(device)

                    # Linearly decrease the learning rate and clip epsilon
                    alpha = 1.0
                    if cfg_optim_anneal_lr:
                        alpha = 1 - (update_counter / total_network_updates)
                        for group in optimizer_actor.param_groups:
                            group["lr"] = cfg_actor_lr * alpha
                        for group in optimizer_critic.param_groups:
                            group["lr"] = cfg_critic_lr * alpha
                    if cfg_loss_anneal_clip_eps:
                        loss_module.clip_epsilon.copy_(cfg_loss_clip_epsilon * alpha)
                    update_counter += 1

                    # Forward pass PPO loss
                    loss = loss_module(batch)
                    losses[j, k] = loss.select(
                        "loss_critic", "loss_entropy", "loss_objective"
                    ).detach()
                    critic_loss = loss["loss_critic"]
                    actor_loss = loss["loss_objective"] + loss["loss_entropy"]

                    # NaN guard: a collapsed TanhNormal sigma can produce
                    # NaN log-probs; one NaN backward would poison weights
                    # AND Adam state irrecoverably (run2 ep46-47). Skip the
                    # batch instead.
                    if not (torch.isfinite(actor_loss) and torch.isfinite(critic_loss)):
                        print(f"[ppo] WARNING: non-finite loss at update {update_counter}, "
                              f"skipping batch (j={j},k={k})", flush=True)
                        optimizer_actor.zero_grad()
                        optimizer_critic.zero_grad()
                        continue

                    # Backward pass
                    actor_loss.backward()
                    critic_loss.backward()

                    # Gradient finiteness guard — MUST run BEFORE clipping:
                    # a finite loss can still backward into inf grads (tanh
                    # saturation), and clip_grad_norm_ on an inf grad computes
                    # coef = max_norm/inf = 0, then 0*inf = NaN — which is
                    # exactly how run3's NaN reached the parameters past the
                    # loss guard above. Skip the batch instead.
                    # checked on the optimizers' own param groups — these are
                    # by construction the tensors optimizer.step() updates
                    grads_finite = all(
                        p.grad is None or torch.isfinite(p.grad).all()
                        for opt in (optimizer_actor, optimizer_critic)
                        for group in opt.param_groups
                        for p in group["params"]
                    )
                    if not grads_finite:
                        print(f"[ppo] WARNING: non-finite gradient at update {update_counter}, "
                              f"skipping batch (j={j},k={k})", flush=True)
                        optimizer_actor.zero_grad()
                        optimizer_critic.zero_grad()
                        continue

                    # Guard against gradient blow-ups (Re100 tol-reward: an
                    # advantage outlier on a saturated TanhNormal loc once
                    # produced ~1e17 gradients, poisoning Adam's second
                    # moments and silently freezing the actor from then on)
                    torch.nn.utils.clip_grad_norm_(model[0].parameters(), 1.0)
                    torch.nn.utils.clip_grad_norm_(model[1].parameters(), 1.0)

                    # Update the networks
                    optimizer_actor.step()
                    optimizer_critic.step()
                    optimizer_actor.zero_grad()
                    optimizer_critic.zero_grad()

            # Get training losses and times
            training_time = time.time() - training_start
            losses_mean = losses.apply(lambda x: x.float().mean(), batch_size=[])
            for key, value in losses_mean.items():
                log_info.update({f"train/{key}": value.item()})

            # Logging
            metrics_to_log = {}
            if len(episode_rewards) > 0:
                # per-batch reward sum (partial episode when
                # frames_per_batch < max_episode_steps) - kept for debugging,
                # this is the curve that looks like a sawtooth
                metrics_to_log["train/reward_batch"] = episode_rewards.mean().item()
                # full episode return: only log on the batch where an episode
                # actually finished, so the curve is one point per episode
                if done_in_batch > 0:
                    metrics_to_log["train/reward"] = episode_return_final
                    episode_return_accum = 0.0
            #if collected_frames >= init_random_frames:
                metrics_to_log["train/loss_critic"] = losses_mean["loss_critic"]
                metrics_to_log["train/actor_loss"] = losses_mean["loss_objective"] + losses_mean["loss_entropy"]
                metrics_to_log["train/actor_lr"] = alpha * cfg_actor_lr
                metrics_to_log["train/critic_lr"] = alpha * cfg_critic_lr
                metrics_to_log["train/clip_epsilon"] = alpha * cfg_loss_clip_epsilon if cfg_loss_anneal_clip_eps else cfg_loss_clip_epsilon
                metrics_to_log["train/entropy"] = losses_mean["loss_entropy"]
                metrics_to_log["train/sampling_time"] = sampling_time
                metrics_to_log["train/training_time"] = training_time

            # Evaluation
            if abs(collected_frames % eval_iter) < frames_per_batch:
                with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
                    eval_start = time.time()
                    eval_rollout = train_env.rollout(
                        eval_rollout_steps,
                        model[0],
                        auto_cast_to_device=True,
                        break_when_any_done=True,
                    )
                    eval_time = time.time() - eval_start
                    eval_reward = eval_rollout["next", "reward"].sum(-2).mean().item()
                    metrics_to_log["eval/reward"] = eval_reward
                    metrics_to_log["eval/time"] = eval_time

            ckpt_dir = os.path.join(cfg.env.data_path, 'checkpoints')
            if not os.path.exists(ckpt_dir):
                os.makedirs(ckpt_dir)
            # Track the best full-episode return and persist it in the
            # checkpoint (run3 fix: this was reset to [] here every batch,
            # so the ep237 best actor was never saved and died with latest).
            new_best = (episode_return_final is not None
                        and episode_return_final > highest_reward_tracking)
            if new_best:
                highest_reward_tracking = episode_return_final
            # Save latest training checkpoint during evaluation
            save_checkpoint(cfg, model, optimizer_actor, optimizer_critic, replay_buffer,
                               collected_frames, update_counter, highest_reward_tracking,
                               exploration_policy, checkpoint_type="latest")
            if new_best:
                print(f"[ckpt] new best episode return {highest_reward_tracking:.3f} "
                      f"at frame {collected_frames} -> saving best checkpoint", flush=True)
                save_checkpoint(cfg, model, optimizer_actor, optimizer_critic, replay_buffer,
                                   collected_frames, update_counter, highest_reward_tracking,
                                   exploration_policy, checkpoint_type="best")

            if logger is not None:
                log_metrics(logger, metrics_to_log, collected_frames)
            sampling_start = time.time()
            if target_episodes is not None and completed_episodes >= target_episodes:
               print(f"finish episode：{completed_episodes}，kill MPI")
               time.sleep(0.01)
               break


        collector.shutdown()
        train_env.finish_run()

if __name__ == "__main__":
    main()
