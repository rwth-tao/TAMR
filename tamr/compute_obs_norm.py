#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Offline observation-normalization factors from out_fine PV snapshots.

No solver run needed: the same PV_*.Netcdf series used for POD probe placement
already contains the full u,v fields. For each probe we take the nearest cell,
collect its time series over the snapshots, and emit loc = temporal mean,
scale = temporal std (floored) in the env's obs layout [u(all), v(all)].

Output: <out-dir>/<out-name>.npy, shape (2, 2*nProbes): row 0 = loc, row 1 = scale.
Wire into training via yaml key maia.obs_norm_file (see ppo/ddpg/td3.py).

Usage:
  python3 compute_obs_norm.py --case-dir <rladp_main dir> \
      [--probes out_fine/probes_pod.npy] [--scale-floor 1e-3] [--out-name obs_norm]
"""
import argparse, glob, os, re
import numpy as np

from probe_placement_pod import nc_text, nc_attrs, decode_coords_2d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case-dir", required=True, help="dir containing out_fine/")
    p.add_argument("--out-dir", default=None, help="default: <case-dir>/out_fine")
    p.add_argument("--grid-name", default="grid_fine.Netcdf")
    p.add_argument("--snap-glob", default="PV_*.Netcdf")
    p.add_argument("--probes", default=None,
                   help="probe npy (n,2); default: <out-dir>/probes_pod.npy")
    p.add_argument("--scale-floor", type=float, default=1e-3,
                   help="minimum std (LB units); probes in quiet regions would "
                        "otherwise blow up the normalized signal")
    p.add_argument("--out-name", default="obs_norm")
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(args.case_dir, "out_fine")
    grid_path = os.path.join(out_dir, args.grid_name)
    probe_path = args.probes or os.path.join(out_dir, "probes_pod.npy")

    probes = np.load(probe_path)
    assert probes.ndim == 2 and probes.shape[1] == 2, f"expected (n,2), got {probes.shape}"

    gattr = nc_attrs(grid_path)
    min_level = int(float(gattr["minLevel"]))
    length0 = float(gattr["lengthLevel0"])
    center = [float(v) for v in np.atleast_1d(gattr["centerOfGravity"])]
    no_cells = int(float(gattr["noCells"]))
    tree_ids = nc_text(grid_path, "minLevelCellsTreeId").astype(np.int64)
    coord = decode_coords_2d(tree_ids, min_level, center, length0)

    # nearest cell per probe (plain numpy: nCells x nProbes fits easily in 2D)
    d2 = ((coord[:, None, :] - probes[None, :, :]) ** 2).sum(-1)
    idx = d2.argmin(0)
    worst = np.sqrt(d2[idx, np.arange(len(probes))]).max()
    cell_h = length0 * 2.0 ** (-min_level)
    print(f"grid: {no_cells} cells L{min_level}; worst probe-to-cell distance "
          f"{worst:.4f} ({worst/cell_h:.2f} h)")

    snaps = sorted(glob.glob(os.path.join(out_dir, args.snap_glob)),
                   key=lambda f: int(re.search(r"(\d+)", os.path.basename(f)).group(1)))
    assert snaps, f"no snapshots matching {args.snap_glob} in {out_dir}"
    U = np.stack([nc_text(f, "variables0")[idx] for f in snaps])  # (T, nProbes)
    V = np.stack([nc_text(f, "variables1")[idx] for f in snaps])
    print(f"snapshots: {len(snaps)} ({os.path.basename(snaps[0])} .. {os.path.basename(snaps[-1])})")

    # env obs layout: [u(all probes), v(all probes)] (observation_type order u,v)
    loc = np.concatenate([U.mean(0), V.mean(0)])
    scale = np.concatenate([U.std(0), V.std(0)])
    n_floor = int((scale < args.scale_floor).sum())
    scale = np.maximum(scale, args.scale_floor)
    print(f"loc:   u mean {loc[:len(probes)].mean():+.4f}, v mean {loc[len(probes):].mean():+.4f}")
    print(f"scale: median {np.median(scale):.4f}, min {scale.min():.4f}, "
          f"max {scale.max():.4f}, floored {n_floor}/{len(scale)}")

    out = os.path.join(out_dir, args.out_name + ".npy")
    np.save(out, np.vstack([loc, scale]).astype(np.float64))
    print(f"-> {out}  shape (2, {len(loc)})")
    print(f"\nyaml snippet (add under maia:):\n  obs_norm_file: {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
