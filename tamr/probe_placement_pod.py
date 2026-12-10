#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""POD + QR-pivot automated probe placement (Manohar/Brunton/Kutz sensor placement).

Reads the uniform-grid reference solution (out_fine PV_*.Netcdf + grid_fine.Netcdf,
CDF-5 -> ncdump text parsing), decodes cell coordinates from treeId, then:

  1. fluctuation snapshot matrix F = [u; v] - temporal mean   (2N x T)
  2. SVD -> r POD modes  (data-driven: wake dynamics for unsteady, slow
     transient for steady cases)
  3. candidate mask: cells with temporal activity above threshold, excluding
     solids and a margin around them
  4. greedy column-pivot QR on the mode-coefficient matrix (rows = candidate
     cells, cols = 2r mode features)  -> first r probes
  5. remaining probes by farthest-point (max-min distance) fill inside the
     candidate set, so the probe cloud covers the active region

Outputs:  probes_pod.npy        (N x nDim, LB-units coordinates)
          probes_pod.png        (field + old box probes vs POD probes)
          yaml snippet printed  (maia.probe_file: ...)

Usage:
  python3 probe_placement_pod.py --case-dir <rladp_main dir> \
      [--out-name probes_pod] [--n-probes 35] [--rank auto] \
      [--activity-q 0.05] [--solid-margin 3.0] [--wall-annulus 3,10]
      [--old-box 2,8,7,-0.75,0.75,5]
"""
import argparse, glob, os, re, subprocess, sys
import numpy as np

_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def nc_text(path, var):
    """ncdump -v <var> and parse the value list (CDF-5 safe)."""
    o = subprocess.run(["ncdump", "-v", var, path], capture_output=True, text=True).stdout
    m = re.search(re.escape(var) + r"\s*=\s*(.*?)\s*;", o, re.S)
    if m is None:
        raise RuntimeError(f"variable {var} not found in {path}")
    return np.array([float(x) for x in _NUM.findall(m.group(1))])


def nc_attrs(path):
    o = subprocess.run(["ncdump", "-h", path], capture_output=True, text=True).stdout
    a = {}
    for m in re.finditer(r"^\s*:(\w+)\s*=\s*(.*?)\s*;", o, re.M):
        key, raw = m.group(1), m.group(2)
        vals = _NUM.findall(raw) if _NUM.search(raw) else re.findall(r'"([^"]*)"', raw)
        a[key] = vals[0] if len(vals) == 1 else vals
    return a


def decode_coords_2d(tree_ids, min_level, center, length0):
    """MAIA treeIdToCoordinates for a uniform minLevel grid (2D)."""
    N = tree_ids.size
    coord = np.tile(np.asarray(center, float)[:2], (N, 1))
    ti = tree_ids.astype(np.int64)
    bc = 0
    for lvl in range(1, min_level + 1):
        for j in range(2):
            bit = (ti >> bc) & 1
            coord[:, j] += np.where(bit == 1, 1.0, -1.0) * length0 * 2.0 ** (-(lvl + 1))
            bc += 1
    return coord


def pivoted_qr_sensors(G, k):
    """Greedy sensor selection: rows of G = per-cell mode features.

    Column-pivot QR on G^T pivots = greedily chosen rows (cells) that best
    span the mode space.  Returns sensor row indices in greedy order.
    """
    Q, R, piv = scipy_linalg_qr(G.T, mode="economic", pivoting=True)
    return piv[:k]


def scipy_linalg_qr(*a, **kw):
    from scipy.linalg import qr
    return qr(*a, **kw)


def farthest_point_fill(cand_xy, chosen_local, n_total, seed_pt):
    """Max-min distance fill inside the candidate set (deterministic)."""
    from scipy.spatial import cKDTree
    chosen = list(chosen_local)
    # start: candidate farthest from the seed probe
    d0 = np.hypot(cand_xy[:, 0] - seed_pt[0], cand_xy[:, 1] - seed_pt[1])
    chosen.append(int(np.argmax(d0)))
    dist = np.full(cand_xy.shape[0], np.inf)
    for c in chosen:
        d = np.hypot(cand_xy[:, 0] - cand_xy[c, 0], cand_xy[:, 1] - cand_xy[c, 1])
        dist = np.minimum(dist, d)
    while len(chosen) < n_total:
        c = int(np.argmax(dist))
        chosen.append(c)
        d = np.hypot(cand_xy[:, 0] - cand_xy[c, 0], cand_xy[:, 1] - cand_xy[c, 1])
        dist = np.minimum(dist, d)
    return chosen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case-dir", required=True, help="dir containing out_fine/")
    p.add_argument("--out-dir", default=None, help="default: <case-dir>/out_fine")
    p.add_argument("--grid-name", default="grid_fine.Netcdf")
    p.add_argument("--snap-glob", default="PV_*.Netcdf")
    p.add_argument("--n-probes", type=int, default=35)
    p.add_argument("--rank", default="auto", help="POD rank r, or 'auto' (99% energy)")
    p.add_argument("--activity-q", type=float, default=0.3,
                   help="candidate cells: activity >= q * max(activity); "
                        "controls the spatial extent of both QR picks and fill probes")
    p.add_argument("--solid-margin", type=float, default=3.0,
                   help="exclude cells within this many cell widths of a solid")
    p.add_argument("--wall-annulus", default="3,10",
                   help="near-wall annulus [lo,hi] cell widths (distance to the "
                        "nearest solid cell center) merged into the candidate pool "
                        "regardless of the activity gate; the solid margin stays a "
                        "hard floor. '' disables")
    p.add_argument("--old-box", default=None,
                   help="xMin,xMax,nX,yMin,yMax,nY of the hand-coded probe box to overlay")
    p.add_argument("--out-name", default="probes_pod")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    out_dir = args.out_dir or os.path.join(args.case_dir, "out_fine")
    grid_path = os.path.join(out_dir, args.grid_name)

    # ---- grid + coordinates -------------------------------------------------
    gattr = nc_attrs(grid_path)
    n_dim = int(float(gattr["nDim"]))
    assert n_dim == 2, "this script handles 2D cases only"
    min_level = int(float(gattr["minLevel"]))
    length0 = float(gattr["lengthLevel0"])
    center = [float(v) for v in np.atleast_1d(gattr["centerOfGravity"])]
    no_cells = int(float(gattr["noCells"]))
    cell_h = length0 * 2.0 ** (-min_level)

    tree_ids = nc_text(grid_path, "minLevelCellsTreeId").astype(np.int64)
    assert tree_ids.size == no_cells, "grid file / attribute mismatch"
    coord = decode_coords_2d(tree_ids, min_level, center, length0)
    print(f"grid: {no_cells} cells, L{min_level}, cell h = {cell_h:.4f}, "
          f"x [{coord[:,0].min():.1f},{coord[:,0].max():.1f}] "
          f"y [{coord[:,1].min():.1f},{coord[:,1].max():.1f}]")
    assert len(np.unique(coord[:, 0] * 1e6 + coord[:, 1])) == no_cells, "coord decode not unique"

    # ---- snapshots ----------------------------------------------------------
    snaps = sorted(glob.glob(os.path.join(out_dir, args.snap_glob)),
                   key=lambda f: int(re.search(r"(\d+)", os.path.basename(f)).group(1)))
    U = np.stack([nc_text(f, "variables0") for f in snaps], axis=1)  # (N,T)
    V = np.stack([nc_text(f, "variables1") for f in snaps], axis=1)
    T = len(snaps)
    print(f"snapshots: {T} ({[os.path.basename(f) for f in snaps]})")

    mean_u, mean_v = U.mean(1), V.mean(1)
    fluct = np.vstack([U - mean_u[:, None], V - mean_v[:, None]])  # (2N,T)

    # ---- activity + solid mask ----------------------------------------------
    activity = np.sqrt((U - mean_u[:, None]).var(1) + (V - mean_v[:, None]).var(1))
    solid = (np.abs(mean_u) + np.abs(mean_v)) < 1e-9
    print(f"solids: {solid.sum()} cells, activity max {activity.max():.3e}, "
          f"median {np.median(activity):.3e}")

    from scipy.spatial import cKDTree
    keep = ~solid
    wall_dist = None
    if solid.any():
        stree = cKDTree(coord[solid])
        wall_dist, _ = stree.query(coord)
        keep &= wall_dist > args.solid_margin * cell_h
    keep &= activity >= args.activity_q * activity.max()
    if args.wall_annulus and solid.any():
        lo, hi = (float(v) for v in args.wall_annulus.split(","))
        # solid margin stays a hard floor (interpolation into cut cells is unsafe)
        annulus = ((~solid) & (wall_dist > args.solid_margin * cell_h)
                   & (wall_dist <= hi * cell_h))
        n_act = int(keep.sum())
        keep |= annulus
        print(f"wall annulus ({args.wall_annulus})h: {int(annulus.sum())} cells "
              f"merged, candidates {n_act} -> {int(keep.sum())}")

    # ---- POD ----------------------------------------------------------------
    # (2N,T) economy SVD; modes Phi (2N,r)
    Phi, s, _ = np.linalg.svd(fluct, full_matrices=False)
    energy = s ** 2 / (s ** 2).sum()
    if args.rank == "auto":
        r = int(np.searchsorted(np.cumsum(energy), 0.99) + 1)
    else:
        r = int(args.rank)
    r = max(1, min(r, T, keep.sum()))
    print(f"POD: rank r = {r}, energy fractions = {np.round(energy[:r], 4)}")

    # per-cell mode features: [Phi_u[i,:], Phi_v[i,:]]
    N = no_cells
    feats = np.hstack([Phi[:N, :r], Phi[N:, :r]])  # (N, 2r)

    cand = np.where(keep)[0]
    G = feats[cand]  # (nCand, 2r)
    # QR works on rows -> pivot QR of G^T picks columns of G^T = candidate rows
    _, _, piv = scipy_linalg_qr(G.T, mode="economic", pivoting=True)
    qr_picks = piv[:min(r, args.n_probes)]
    probes_g = list(qr_picks)

    # ---- fill remaining probes by farthest-point ----------------------------
    if len(probes_g) < args.n_probes:
        seed = cand[probes_g[0]]
        all_local = farthest_point_fill(coord[cand], probes_g, args.n_probes, coord[seed])
        probes_g = all_local
    probes = coord[cand][probes_g]

    print(f"probes: {len(probes)} (QR: {min(r, args.n_probes)}, farthest-point: "
          f"{max(0, args.n_probes - min(r, args.n_probes))})")
    print("probe coords (x, y):")
    for x, y in probes:
        print(f"  {x:9.4f} {y:9.4f}")

    np.save(os.path.join(out_dir, args.out_name + ".npy"), probes)

    # ---- plot ----------------------------------------------------------------
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x0, x1 = coord[:, 0].min(), coord[:, 0].max()
        y0, y1 = coord[:, 1].min(), coord[:, 1].max()
        H, xe, ye = np.histogram2d(coord[:, 1], coord[:, 0], bins=400,
                                   range=[[y0, y1], [x0, x1]], weights=mean_u)
        Cnt, _, _ = np.histogram2d(coord[:, 1], coord[:, 0], bins=400,
                                   range=[[y0, y1], [x0, x1]])
        img = np.where(Cnt > 0, H / np.maximum(Cnt, 1), np.nan)

        fig, ax = plt.subplots(figsize=(12, 3.6), constrained_layout=True)
        im = ax.imshow(img, origin="lower", extent=[x0, x1, y0, y1], cmap="viridis",
                       aspect="auto")
        ax.plot(coord[solid, 0], coord[solid, 1], "k.", ms=0.5)
        ax.plot(probes[:, 0], probes[:, 1], "o", mfc="none", mec="red", ms=7, mew=1.4,
                label=f"POD+QR probes (N={len(probes)}, r={r})")
        if args.old_box:
            xMin, xMax, nX, yMin, yMax, nY = [float(v) for v in args.old_box.split(",")]
            ox, oy = np.meshgrid(np.linspace(xMin, xMax, int(nX)),
                                 np.linspace(yMin, yMax, int(nY)))
            ax.plot(ox.ravel(), oy.ravel(), "x", color="white", ms=6, mew=1.2,
                    label="hand-coded box")
        # candidate region outline
        ax.plot(coord[cand, 0], coord[cand, 1], ".", color="0.75", ms=0.3, alpha=0.25)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.legend(loc="upper right", fontsize=8)
        cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("mean u")
        ax.set_title(f"POD+QR probe placement — {os.path.basename(args.case_dir)} "
                     f"(activity-q={args.activity_q}, {T} snapshots)")
        out_png = os.path.join(out_dir, args.out_name + ".png")
        fig.savefig(out_png, dpi=150)
        print(f"-> {out_png}")

    print(f"\nyaml snippet (add under maia:):\n  probe_file: {os.path.abspath(os.path.join(out_dir, args.out_name + '.npy'))}")


if __name__ == "__main__":
    main()
