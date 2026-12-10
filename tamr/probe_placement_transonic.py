#!/usr/bin/env python3
"""POD + QR probe placement for the transonic-cylinder AMR restart chain.

Unlike probe_placement_pod.py (uniform LB fine grids with PV_*.Netcdf
snapshots), this case stores one restartGrid_*.Netcdf + restartVariables_*.Netcdf
pair per sample: an AMR quadtree (minLevel 9 / maxLevel 11) that changes
between samples. Pipeline per sample:

  1. ncdump-read cellInfo + minLevelCellsTreeId, rebuild cell centers
     (pre-order DFS, bits: 0-3 childCnt, 4-6 position, 7 isMinLevel)
  2. rasterize u, v of the LEAF cells onto the common maxLevel (L11) lattice
     over the analysis window -> rectangular snapshot field

Afterwards identical to the uniform case: fluctuation POD -> per-cell mode
features -> column-pivot QR sensor picks -> farthest-point fill.
Solid exclusion is geometric here (cylinder at (6,0), r=6): the body is a
hole in the grid, so wall distance = |sqrt((x-6)^2+y^2) - r|.

Output: probes_pod_transonic_cylinder.npy (N,2), probes_pod_transonic_cylinder.png.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probe_placement_pod import scipy_linalg_qr


def ncdump_text(path, *vars):
    r = subprocess.run(["ncdump", "-v", ",".join(vars), str(path)],
                       check=True, capture_output=True, text=True)
    return r.stdout


def read_vars(path, names):
    """Read named NetCDF variables via ncdump text (CDF-5, no netCDF4 here)."""
    txt = ncdump_text(path, *names)
    body = txt.split("\ndata:\n", 1)[1]
    out = {}
    for v in names:
        i = body.index(v + " =")
        seg = body[i + len(v) + 2:]
        seg = seg[:seg.index(";")]
        out[v] = np.fromstring(seg.replace("LL", ""), sep=",")
    return out


def header(path):
    r = subprocess.run(["ncdump", "-h", str(path)], check=True,
                       capture_output=True, text=True)
    txt = r.stdout
    out = {}
    for k in ["noCells", "noLeafCells", "noMinLevelCells", "minLevel", "maxLevel",
              "lengthLevel0", "centerOfGravity", "boundingBox", "globalTimeStep",
              "time", "timeStep"]:
        m = re.search(rf":{k} = ([^;]+);", txt)
        if m is None:
            continue
        s = m.group(1).strip()
        parts = [p.strip().rstrip("LL") for p in s.split(",") if p.strip()]
        vals = []
        for p in parts:
            try:
                vals.append(int(p))
            except ValueError:
                vals.append(float(p))
        out[k] = vals[0] if len(vals) == 1 else vals
    return out


def decode_amr_coords(gpath, hdr):
    """(x, y, level, leaf) for every cell of an AMR restartGrid."""
    d = read_vars(gpath, ["cellInfo", "minLevelCellsTreeId"])
    ci = d["cellInfo"].astype(np.int64)
    tids = d["minLevelCellsTreeId"].astype(np.int64)
    childCnt = ci & 15
    pos = (ci >> 4) & 7
    is_min = (ci >> 7) & 1
    n = len(ci)
    assert n == hdr["noCells"], (n, hdr["noCells"])
    assert int((childCnt == 0).sum()) == hdr["noLeafCells"]
    assert len(tids) == hdr["noMinLevelCells"]

    l0 = float(hdr["lengthLevel0"])
    cx, cy = hdr["centerOfGravity"][0], hdr["centerOfGravity"][1]
    min_l = int(hdr["minLevel"])
    # treeIdToCoordinates (bitwalk, x first; validated by the E1 scripts)
    rx = np.full(len(tids), cx, float)
    ry = np.full(len(tids), cy, float)
    bc = 0
    for lvl in range(1, min_l + 1):
        step = l0 * 2.0 ** (-(lvl + 1))
        for arr in (rx, ry):
            bit = (tids >> bc) & 1
            arr += np.where(bit == 1, step, -step)
            bc += 1

    coords = np.zeros((n, 2))
    level = np.zeros(n, np.int16)
    stack = []
    k = 0
    for i in range(n):
        if is_min[i]:
            x, y, lev = rx[k], ry[k], min_l
            k += 1
        else:
            px, py, pl, rem = stack[-1]
            half = 0.5 * l0 * 2.0 ** (-(pl + 1))
            x = px + (half if (pos[i] & 1) else -half)
            y = py + (half if (pos[i] & 2) else -half)
            lev = pl + 1
            rem -= 1
            if rem == 0:
                stack.pop()
            else:
                stack[-1][3] = rem
        coords[i, 0] = x
        coords[i, 1] = y
        level[i] = lev
        if childCnt[i] > 0:
            stack.append([x, y, lev, childCnt[i]])
    assert k == hdr["noMinLevelCells"] and not stack
    return coords, level, childCnt == 0


def scan_steps(out_dir):
    """step -> filename maps; zero-padding width differs between file kinds."""
    gmap, vmap = {}, {}
    for f in os.listdir(out_dir):
        m = re.match(r"restart(Grid|Variables)_(\d+)\.Netcdf$", f)
        if m:
            (gmap if m.group(1) == "Grid" else vmap)[int(m.group(2))] = f
    return gmap, vmap


def raster_step(out_dir, step, ggx0, ggy0, ix_lo, iy_lo, nx, ny, cache_dir,
                gmap, vmap):
    """Rasterize u, v leaves of one restart pair onto the lattice; cached.

    Indices are computed on the GLOBAL lattice (origin = L0 corner) so coarse
    leaves snap to aligned blocks, then shifted by the window offset."""
    cache = os.path.join(cache_dir, f"rp_{step}_{ix_lo}_{iy_lo}_{nx}_{ny}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["u"], z["v"], z["p"]
    gpath = os.path.join(out_dir, gmap[step])
    vpath = os.path.join(out_dir, vmap[step])
    hdr = header(gpath)
    coords, level, leaf = decode_amr_coords(gpath, hdr)
    fields = read_vars(vpath, ["variables0", "variables1", "variables3"])
    u = np.full((ny, nx), np.nan)
    v = np.full((ny, nx), np.nan)
    p = np.full((ny, nx), np.nan)
    x, y = coords[:, 0], coords[:, 1]
    max_l = int(hdr["maxLevel"])
    l0 = float(hdr["lengthLevel0"])
    cell = l0 * 2.0 ** (-max_l)
    m = leaf & (x >= ggx0 + ix_lo * cell) & (x < ggx0 + (ix_lo + nx) * cell) \
             & (y >= ggy0 + iy_lo * cell) & (y < ggy0 + (iy_lo + ny) * cell)
    for i in np.nonzero(m)[0]:
        w = 2 ** (max_l - int(level[i]))
        cl = l0 * 2.0 ** (-int(level[i]))
        ix = int(round((x[i] - ggx0) / cl - 0.5)) * w - ix_lo
        iy = int(round((y[i] - ggy0) / cl - 0.5)) * w - iy_lo
        u[max(iy, 0):min(iy + w, ny), max(ix, 0):min(ix + w, nx)] = \
            fields["variables0"][i]
        v[max(iy, 0):min(iy + w, ny), max(ix, 0):min(ix + w, nx)] = \
            fields["variables1"][i]
        p[max(iy, 0):min(iy + w, ny), max(ix, 0):min(ix + w, nx)] = \
            fields["variables3"][i]
    np.savez_compressed(cache, u=u, v=v, p=p)
    return u, v, p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case-dir", required=True, help="dir with restart*.Netcdf")
    p.add_argument("--steps", default=None,
                   help="comma-separated restart steps; default: last 16 available")
    p.add_argument("--window", default="-15,45,-16,16", help="x0,x1,y0,y1")
    p.add_argument("--body", default="6,0,6", help="cylinder cx,cy,r")
    p.add_argument("--n-probes", type=int, default=35)
    p.add_argument("--rank", default="auto")
    p.add_argument("--activity-q", type=float, default=0.3)
    p.add_argument("--solid-margin", type=float, default=3.0,
                   help="cell widths from the wall (hard floor)")
    p.add_argument("--wall-annulus", default="3,10",
                   help="[lo,hi] cell widths merged into candidates; '' disables")
    p.add_argument("--corridor", default=None,
                   help="shock/feedback corridor merge: 'lo,hi,R' with lo,hi = "
                        "activity fractions (of max) bracketing the corridor band "
                        "and R = max body distance; '' disables")
    p.add_argument("--shock-sweep", type=float, default=None,
                   help="merge the swept shock region: union over snapshots of "
                        "cells with |grad p| above this threshold (0.15 works "
                        "for this case; background ~0.01, bow shock ~0.9)")
    p.add_argument("--out-name", default="probes_pod_transonic_cylinder")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    out_dir = args.case_dir
    cache_dir = os.path.join(out_dir, "pod_cache")
    os.makedirs(cache_dir, exist_ok=True)
    gmap, vmap = scan_steps(out_dir)

    if args.steps:
        steps = [int(s) for s in args.steps.split(",")]
    else:
        steps = sorted(set(gmap) & set(vmap))
        steps = steps[-16:]
    print(f"snapshots: {len(steps)} steps {steps[0]}..{steps[-1]}")

    # lattice anchored to the L0 square corner (same as E1 rasterize)
    h0 = header(os.path.join(out_dir, gmap[steps[-1]]))
    l0, max_l = float(h0["lengthLevel0"]), int(h0["maxLevel"])
    cg = h0["centerOfGravity"]
    cell = l0 * 2.0 ** (-max_l)
    gx0, gy0 = cg[0] - 0.5 * l0, cg[1] - 0.5 * l0
    x0, x1, y0, y1 = (float(v) for v in args.window.split(","))
    ix_lo, ix_hi = int(np.floor((x0 - gx0) / cell)), int(np.ceil((x1 - gx0) / cell))
    iy_lo, iy_hi = int(np.floor((y0 - gy0) / cell)), int(np.ceil((y1 - gy0) / cell))
    nx, ny = ix_hi - ix_lo, iy_hi - iy_lo
    ox, oy = gx0 + ix_lo * cell, gy0 + iy_lo * cell
    print(f"raster: L{max_l} cell {cell:.4f}, {nx}x{ny} = {nx*ny} cells, "
          f"origin ({ox:.2f},{oy:.2f})")

    U = np.stack([raster_step(out_dir, s, gx0, gy0, ix_lo, iy_lo, nx, ny,
                              cache_dir, gmap, vmap)[0].ravel() for s in steps],
                 axis=1)
    V = np.stack([raster_step(out_dir, s, gx0, gy0, ix_lo, iy_lo, nx, ny,
                              cache_dir, gmap, vmap)[1].ravel() for s in steps],
                 axis=1)
    P = np.stack([raster_step(out_dir, s, gx0, gy0, ix_lo, iy_lo, nx, ny,
                              cache_dir, gmap, vmap)[2].ravel() for s in steps],
                 axis=1)
    valid = np.isfinite(U).all(1) & np.isfinite(V).all(1)
    # window-edge slivers (leaves whose block pokes in but center lies outside)
    # and the body hole are NaN; they carry no signal, zero them for the POD
    U[~valid] = 0.0
    V[~valid] = 0.0
    print(f"valid raster cells: {valid.sum()}/{U.shape[0]} "
          f"({U.shape[0]-valid.sum()} body hole + window-edge slivers)")

    mean_u, mean_v = U.mean(1), V.mean(1)
    fluct = np.vstack([U - mean_u[:, None], V - mean_v[:, None]])  # (2N,T)
    activity = np.sqrt((U - mean_u[:, None]).var(1) + (V - mean_v[:, None]).var(1))
    activity[~valid] = 0.0
    print(f"activity max {activity.max():.4e}, median {np.median(activity[valid]):.4e}")

    # geometric solid handling: wall distance from the analytic circle
    bcx, bcy, br = (float(v) for v in args.body.split(","))
    X = ox + (np.arange(nx) + 0.5) * cell
    Y = oy + (np.arange(ny) + 0.5) * cell
    xx, yy = np.meshgrid(X, Y)
    wall_dist = np.abs(np.hypot(xx.ravel() - bcx, yy.ravel() - bcy) - br)
    inside = np.hypot(xx.ravel() - bcx, yy.ravel() - bcy) < br

    keep = valid & (wall_dist > args.solid_margin * cell)
    keep &= activity >= args.activity_q * activity.max()
    if args.wall_annulus:
        lo, hi = (float(v) for v in args.wall_annulus.split(","))
        annulus = valid & (wall_dist > args.solid_margin * cell) & (wall_dist <= hi * cell)
        n_act = int(keep.sum())
        keep |= annulus
        print(f"wall annulus ({args.wall_annulus})h: {int(annulus.sum())} cells merged, "
              f"candidates {n_act} -> {int(keep.sum())}")
    if args.corridor:
        clo, chi, crad = (float(v) for v in args.corridor.split(","))
        r_body = np.hypot(xx.ravel() - bcx, yy.ravel() - bcy)
        corr = (valid & (wall_dist > args.solid_margin * cell)
                & (r_body < crad)
                & (activity >= clo * activity.max())
                & (activity < chi * activity.max()))
        n_b = int(keep.sum())
        keep |= corr
        print(f"corridor [{clo},{chi})x max within r<{crad}: {int(corr.sum())} cells "
              f"merged, candidates {n_b} -> {int(keep.sum())}")
    swept = None
    if args.shock_sweep:
        # union over snapshots of |grad p| > threshold = region shocks sweep.
        # NaN propagates through np.gradient, so the body hole and window-edge
        # slivers yield NaN gradients and drop out (a constant fill there would
        # fake a shock ring around the hole).
        swept = np.zeros_like(valid)
        Pr = np.ascontiguousarray(P.T).reshape(len(steps), ny, nx)
        for k in range(len(steps)):
            gp = np.hypot(np.gradient(Pr[k], cell, axis=1),
                          np.gradient(Pr[k], cell, axis=0))
            swept |= (gp > args.shock_sweep).ravel()
        # drop window-edge artifacts (3-cell border) and body margin
        edge = np.zeros((ny, nx), bool)
        edge[:3, :] = edge[-3:, :] = edge[:, :3] = edge[:, -3:] = True
        swept &= ~(edge.ravel() | inside | (wall_dist <= args.solid_margin * cell))
        n_b = int(keep.sum())
        keep |= swept
        sm = swept.reshape(ny, nx)
        jj, ii = np.nonzero(sm)
        print(f"shock sweep |grad p|>{args.shock_sweep}: {int(swept.sum())} cells "
              f"(x [{X[ii].min():.1f},{X[ii].max():.1f}] y [{Y[jj].min():.1f},{Y[jj].max():.1f}]), "
              f"candidates {n_b} -> {int(keep.sum())}")

    # ---- POD + QR + fill (same as the uniform case) -------------------------
    Phi, s, _ = np.linalg.svd(fluct, full_matrices=False)
    energy = s ** 2 / (s ** 2).sum()
    if args.rank == "auto":
        r = int(np.searchsorted(np.cumsum(energy), 0.99) + 1)
    else:
        r = int(args.rank)
    r = max(1, min(r, len(steps), keep.sum()))
    print(f"POD: rank r = {r}, energy fractions = {np.round(energy[:r], 4)}")

    N = U.shape[0]
    feats = np.hstack([Phi[:N, :r], Phi[N:, :r]])
    cand = np.where(keep)[0]
    _, _, piv = scipy_linalg_qr(feats[cand].T, mode="economic", pivoting=True)
    qr_picks = piv[:min(r, args.n_probes)]
    chosen = list(cand[qr_picks])
    if len(chosen) < args.n_probes:
        # farthest-point (max-min) fill over candidates, seeded by the QR picks
        cand_xy = np.stack([xx.ravel()[cand], yy.ravel()[cand]], axis=1)
        d = np.inf * np.ones(len(cand))
        for ci in chosen:
            d = np.minimum(d, np.hypot(cand_xy[:, 0] - xx.ravel()[ci],
                                       cand_xy[:, 1] - yy.ravel()[ci]))
        while len(chosen) < args.n_probes:
            j = int(np.argmax(d))
            chosen.append(int(cand[j]))
            d = np.minimum(d, np.hypot(cand_xy[:, 0] - cand_xy[j, 0],
                                       cand_xy[:, 1] - cand_xy[j, 1]))
    probes = np.stack([xx.ravel()[chosen], yy.ravel()[chosen]], axis=1)
    print(f"probes: {len(probes)} (QR: {min(r, args.n_probes)}, "
          f"farthest-point: {len(probes)-min(r, args.n_probes)})")
    np.save(os.path.join(out_dir, args.out_name + ".npy"), probes)
    print("probe coords (x, y):")
    for x, y in probes:
        print(f"  {x:9.3f} {y:9.3f}")

    wd = np.abs(np.hypot(probes[:, 0] - bcx, probes[:, 1] - bcy) - br)
    if args.wall_annulus:
        lo, hi = (float(v) for v in args.wall_annulus.split(","))
        ina = (wd > lo * cell) & (wd <= hi * cell)
        print(f"near-wall probes (annulus {args.wall_annulus}h = "
              f"[{lo*cell:.2f},{hi*cell:.2f}]): {int(ina.sum())}/{len(probes)}")
    if args.corridor:
        clo, chi, crad = (float(v) for v in args.corridor.split(","))
        r_pr = np.hypot(probes[:, 0] - bcx, probes[:, 1] - bcy)
        ic = np.round((probes[:, 0] - ox) / cell - 0.5).astype(int)
        jc = np.round((probes[:, 1] - oy) / cell - 0.5).astype(int)
        a_pr = activity[jc * nx + ic]
        inc = (r_pr < crad) & (a_pr >= clo * activity.max()) & (a_pr < chi * activity.max())
        print(f"corridor probes (activity [{clo},{chi})x max, r<{crad}): "
              f"{int(inc.sum())}/{len(probes)}")
    if swept is not None:
        ic = np.round((probes[:, 0] - ox) / cell - 0.5).astype(int)
        jc = np.round((probes[:, 1] - oy) / cell - 0.5).astype(int)
        ins = swept[jc * nx + ic]
        print(f"probes inside swept shock region: {int(ins.sum())}/{len(probes)}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(14, 5))
        im = ax.pcolormesh(xx, yy, activity.reshape(ny, nx), cmap="magma",
                           shading="auto")
        fig.colorbar(im, ax=ax, label="activity")
        th = np.linspace(0, 2 * np.pi, 200)
        ax.fill(bcx + br * np.cos(th), bcy + br * np.sin(th), color="grey")
        ax.plot(probes[min(r, args.n_probes):, 0], probes[min(r, args.n_probes):, 1],
                "o", mfc="none", mec="cyan", ms=7, mew=1.4, label="fill")
        ax.plot(probes[:min(r, args.n_probes), 0], probes[:min(r, args.n_probes), 1],
                "s", mfc="none", mec="lime", ms=9, mew=1.8, label="QR picks")
        ax.set_aspect("equal")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title(f"POD+QR probes, transonic cylinder "
                     f"(activity-q={args.activity_q}, {len(steps)} snapshots)")
        ax.legend(loc="upper right")
        out_png = os.path.join(out_dir, args.out_name + ".png")
        fig.savefig(out_png, dpi=160, bbox_inches="tight")
        print(f"-> {out_png}")

    print(f"\nyaml snippet (add under maia:):\n  probe_file: "
          f"{os.path.abspath(os.path.join(out_dir, args.out_name + '.npy'))}")


if __name__ == "__main__":
    main()
