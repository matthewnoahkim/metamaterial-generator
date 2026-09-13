"""
Real SIMP-optimized unit-cell dataset generator (train on optimal data, not
hand-drawn clip art).

The v2 model's raw samples look scattered because its training data
(generate_unitcells.py) is hand-drawn clip art: a diffusion model can only
reproduce and blend its data distribution. This script replaces that
distribution with cells that are themselves the *output of a real density-
based topology optimizer* (SIMP), run to convergence from a neutral density
-- not the short warm-started polish in index.html's optimizeCell(), a full
inverse-homogenization design. References: Bendsoe & Sigmund, "Topology
Optimization" (2003); Sigmund, "Materials with prescribed constitutive
parameters: an inverse homogenization problem," IJSS (1994); Sigmund,
"Tailoring general and extreme elastic properties via topology
optimization" (1995) for the auxetic objective; Andreassen, Clausen, Schevenels,
Lazarov & Sigmund, "Efficient topology optimization in MATLAB using 88
lines of code" (2011) for the OC update + density filter used here.

Physics reuses scripts/metrics.py's element stiffness (_element_stiffness)
and periodic homogenization conventions directly, so labels are measured
with the SAME evaluator used everywhere else in the pipeline. The per-
element sensitivity formula mirrors the already-verified stiffnessGrad /
optimizeCell code in index.html:
    dCH_ij/dx_e = dscale_e * (chi0-chi_e)_i^T ke (chi0-chi_e)_j / V

Each cell samples one target volume fraction and one extremal objective
(bulk, shear, uniaxial x/y, anisotropic, auxetic) -- the periodic-cell
analogue of varying boundary conditions/loads in classic single-load SIMP,
giving a spread of distinct optimal microstructure families to learn from.

Output is drop-in for ddpm2.py: images/<name>.png (0=void, 255=solid) plus
labels_cond.csv with columns filename, volume_fraction, E_mean_rel (plus
objective, beta for analysis; ddpm2.py's loader ignores extra columns).

Usage:
  python generate_simp_dataset.py --n 300 --out unitcells_simp_pilot --montage pilot.png
  python generate_simp_dataset.py --n 6000 --workers 8 --out unitcells_simp
"""
import os
import csv
import math
import argparse
import multiprocessing as mp
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

import metrics

OBJECTIVES = ["bulk", "shear", "uniaxial_x", "uniaxial_y", "anisotropic", "auxetic"]
# single-axis objectives (shear/uniaxial/anisotropic) legitimately disconnect
# their unconstrained direction more often (see _objective_grad's floor
# comment), so a 5000-cell uniform-probability run measured ~93% of accepted
# cells landing in bulk/shear/auxetic and only ~7% in uniaxial/anisotropic.
# Oversample the harder families roughly in proportion to their observed
# accept-rate deficit so the FINAL accepted mix is closer to even.
OBJECTIVE_WEIGHTS = {"bulk": 1.0, "shear": 1.3, "auxetic": 1.3,
                      "uniaxial_x": 2.0, "uniaxial_y": 2.0, "anisotropic": 5.0}

_G = {}   # per-process globals, populated by _pool_init


# ----------------------------- one-time setup -----------------------------
def _build_periodic_edof(m):
    """Element-DOF table with periodic node wrap-around (right edge = left,
    top = bottom), so an m x m grid has ndof = 2*m*m free-ish dofs total."""
    ex = np.tile(np.arange(m), m)
    ey = np.repeat(np.arange(m), m)

    def nid(ix, iy):
        return (iy % m) * m + (ix % m)
    bl, br = nid(ex, ey), nid(ex + 1, ey)
    tr, tl = nid(ex + 1, ey + 1), nid(ex, ey + 1)
    nodes = np.stack([bl, br, tr, tl], axis=1)
    edof = np.empty((m * m, 8), dtype=np.int64)
    edof[:, 0::2] = 2 * nodes
    edof[:, 1::2] = 2 * nodes + 1
    return edof


def _build_filter_matrix(m, rmin):
    """Periodic, row-normalized density-filter operator W (mesh-independency
    filter; Bruns & Tortorelli 2001 / Andreassen et al. 2011). filter(x) =
    W @ x; the adjoint used in the sensitivity chain rule is W.T @ g."""
    rr = int(math.floor(rmin))
    rows, cols, vals = [], [], []
    for ey in range(m):
        for ex in range(m):
            e = ey * m + ex
            local, ws = [], 0.0
            for dy in range(-rr, rr + 1):
                for dx in range(-rr, rr + 1):
                    dist = math.hypot(dx, dy)
                    if dist >= rmin:
                        continue
                    j = ((ey + dy) % m) * m + ((ex + dx) % m)
                    w = rmin - dist
                    local.append((j, w))
                    ws += w
            for j, w in local:
                rows.append(e); cols.append(j); vals.append(w / ws)
    return coo_matrix((vals, (rows, cols)), shape=(m * m, m * m)).tocsr()


def _pool_init(m, rmin):
    ke, chi0 = metrics._element_stiffness()
    _G.update(
        m=m, nel=m * m, ndof=2 * m * m,
        ke=ke, chi0=chi0, keflat=ke.ravel(), fe=ke @ chi0,
        edofp=_build_periodic_edof(m),
        Wmat=_build_filter_matrix(m, rmin),
    )
    _G["WmatT"] = _G["Wmat"].T.tocsr()


# ----------------------------- per-iteration FE -----------------------------
def _assemble_K(scale):
    edofp, keflat, ndof = _G["edofp"], _G["keflat"], _G["ndof"]
    sK = (keflat[None, :] * scale[:, None]).ravel()
    iK = np.repeat(edofp, 8, axis=1).ravel()
    jK = np.tile(edofp, (1, 8)).ravel()
    return coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()


def _assemble_F(scale):
    edofp, fe, ndof = _G["edofp"], _G["fe"], _G["ndof"]
    F = np.zeros((ndof, 3))
    contrib = scale[:, None, None] * fe[None, :, :]
    for c in range(3):
        np.add.at(F[:, c], edofp.ravel(), contrib[:, :, c].ravel())
    return F


def _solve_chi(scale):
    """Solve the 3 periodic macro-strain load cases; one LU factorization
    shared across all 3 RHS (dominant cost, so this matters at dataset scale)."""
    ndof = _G["ndof"]
    K = _assemble_K(scale)
    F = _assemble_F(scale)
    free = np.arange(2, ndof)     # pin node 0 to remove rigid-body translation
    lu = splu(K[free][:, free].tocsc())
    chi = np.zeros((ndof, 3))
    chi[free, :] = lu.solve(F[free, :])
    return chi


def _element_energies(chi):
    """Per-element bilinear-form energies E[e,i,j] = d_i^T ke d_j, where
    d_i = chi0_i - chi_e_i. Diagonal terms give C00/C11/C22(=G); E01 gives
    the C01 coupling. Same quantity as index.html's en(i,j)/E00/E11/E01."""
    ke, chi0, edofp = _G["ke"], _G["chi0"], _G["edofp"]
    chi_e = chi[edofp]                                   # (nel,8,3)
    d = chi0.T[None, :, :] - np.transpose(chi_e, (0, 2, 1))  # (nel,3,8)
    dk = np.einsum("eik,kl->eil", d, ke)                  # (nel,3,8)
    return np.einsum("eil,ejl->eij", dk, d)               # (nel,3,3)


def _objective_grad(objective, beta, aniso_sign, scale, dscale, E, floor=0.25):
    """Return dObj/dx_phys for the chosen extremal objective (all posed as
    MINIMIZE, matching optimizeCell's convention). bulk/shear/uniaxial
    maximize a stiffness component; anisotropic maximizes |C00-C11| in a
    random direction; auxetic is Sigmund 1995's C01-beta*(C00+C11). The
    single-axis objectives (shear/uniaxial/anisotropic) only reward stiffness
    along their own direction, so an unconstrained orthogonal direction can
    legitimately optimize to near-zero density and disconnect the cell there
    -- blend in a small `floor` weight on the bulk (all-direction) objective
    so every design keeps some stiffness, and hence connectivity, in both
    directions. bulk and auxetic already couple both directions on their own."""
    nel = _G["nel"]
    E00, E11, E22, E01 = E[:, 0, 0], E[:, 1, 1], E[:, 2, 2], E[:, 0, 1]
    dBulk = -dscale * (E00 + E11 + 2 * E01) / 4.0 / nel
    if objective == "bulk":
        return dBulk
    if objective == "shear":
        return -dscale * E22 / nel + floor * dBulk
    if objective == "uniaxial_x":
        return -dscale * E00 / nel + 3.2 * floor * dBulk
    if objective == "uniaxial_y":
        return -dscale * E11 / nel + 3.2 * floor * dBulk
    if objective == "anisotropic":
        return -aniso_sign * dscale * (E00 - E11) / nel + 3.2 * floor * dBulk
    if objective == "auxetic":
        return dscale * (E01 - beta * (E00 + E11)) / nel
    raise ValueError(objective)


def _seed_field(m, rng, n_waves=10, max_freq=4):
    """A smooth, periodic, band-limited random field (a coarse Gaussian
    random field, same construction as generate_spinodoid.py's
    spinodoid_field) used to build the initial density -- NOT to nudge a
    uniform start. Periodic homogenization under a UNIFORM macro-strain has
    no spatial forcing asymmetry (unlike point-loaded SIMP problems): a
    uniform density has a uniform sensitivity field, so OC finds a genuine
    fixed point there and small perturbations get damped back out rather
    than amplified (verified empirically -- amplitudes up to 0.15 around
    uniform density all reconverged to a flat, undifferentiated design).
    Starting from an already-differentiated, already-connected level set of
    this field instead (see _seed_density) sidesteps that fixed point
    entirely: SIMP then has real structure to refine toward the mechanical
    objective rather than having to bootstrap differentiation from nothing."""
    coord = np.arange(m)
    yy, xx = np.meshgrid(coord, coord, indexing="ij")
    field = np.zeros((m, m))
    for _ in range(n_waves):
        nx = int(rng.integers(-max_freq, max_freq + 1))
        ny = int(rng.integers(-max_freq, max_freq + 1))
        if nx == 0 and ny == 0:
            continue
        phase = rng.uniform(0, 2 * np.pi)
        field += np.cos(2 * np.pi * (nx * xx / m + ny * yy / m) + phase)
    std = field.std()
    if std > 1e-9:
        field = field / std
    return field.ravel()


def _seed_density(m, vf, rng):
    """Initial density: a soft sigmoid level-set of _seed_field at the
    target volume fraction -- already a connected, differentiated blob
    pattern (not gray, not uniform), but still smooth enough that SIMP's
    continuous-relaxation gradients are informative from iteration 1."""
    field = _seed_field(m, rng)
    thr = np.quantile(field, vf)
    scale = max(float(field.std()), 1e-6) * 0.35
    x = 1.0 / (1.0 + np.exp((field - thr) / scale))
    return np.clip(x, 1e-3, 1 - 1e-3)


def _oc_update(x, dc, dv, target_vf, move=0.2):
    """Optimality-criteria update with bisection on the volume Lagrange
    multiplier (Andreassen et al. 2011 / classic 99-line SIMP)."""
    Wmat = _G["Wmat"]
    l1, l2 = 1e-9, 1e9
    xnew = x
    while (l2 - l1) / (l1 + l2) > 1e-4:
        lmid = 0.5 * (l1 + l2)
        be = np.maximum(0.0, -dc / (dv * lmid + 1e-30))
        lo, hi = np.maximum(0.0, x - move), np.minimum(1.0, x + move)
        xnew = np.clip(x * np.sqrt(be), lo, hi)
        vol = float((Wmat @ xnew).mean())
        if vol > target_vf:
            l1 = lmid
        else:
            l2 = lmid
    return xnew


# ----------------------------- one cell, from scratch -----------------------------
def optimize_cell(vf, objective, beta, aniso_sign, seed, iters=150,
                   p_lo=3.0, p_hi=3.0, Emin=1e-3, tol=1e-3, move=0.2):
    """Run SIMP inverse homogenization to convergence from a level-set-seeded
    density -- a DESIGN, not a warm-started polish.

    p is FIXED at 3 (no 1->3 continuation), which is the opposite of classic
    point-load SIMP advice -- and deliberately so. Point-load compliance
    problems ramp p up from 1 because the load's spatial concentration
    already breaks symmetry, and starting unpenalized just avoids a
    premature local optimum. Periodic homogenization under a uniform
    macro-strain has no such forcing asymmetry: verified empirically here,
    a p=1 start relaxes toward a near-uniform "gray" density (the
    continuous-relaxation optimum for this objective), which is an exact
    fixed point of the OC update -- once reached, ramping p up later never
    escapes it, even from a well-differentiated starting density. Fixing
    p=3 throughout keeps the SIMP penalty (and hence the incentive to
    concentrate material) active from iteration 0, verified to converge to
    a properly differentiated, non-uniform density instead."""
    m, nel = _G["m"], _G["nel"]
    Wmat = _G["Wmat"]
    rng = np.random.default_rng(seed)
    x = _seed_density(m, vf, rng)
    xPhys = np.clip(Wmat @ x, 0.0, 1.0)
    dv = _G["WmatT"] @ np.full(nel, 1.0 / nel)
    ramp = max(1, int(0.4 * iters))

    for it in range(iters):
        p = p_lo + (p_hi - p_lo) * min(1.0, it / ramp)
        scale = Emin + (1 - Emin) * xPhys ** p
        dscale = (1 - Emin) * p * np.maximum(xPhys, 1e-6) ** (p - 1)
        chi = _solve_chi(scale)
        E = _element_energies(chi)
        dObj = _objective_grad(objective, beta, aniso_sign, scale, dscale, E)
        dc = _G["WmatT"] @ dObj
        xnew = _oc_update(x, dc, dv, vf, move)
        change = float(np.max(np.abs(xnew - x)))
        x = xnew
        xPhys = np.clip(Wmat @ x, 0.0, 1.0)
        if change < tol:
            break

    k = int(round(vf * nel))
    order = np.argsort(-xPhys)
    solid = np.zeros(nel, dtype=np.uint8)
    solid[order[:k]] = 1
    xphys_u8 = (np.clip(xPhys, 0.0, 1.0) * 255).astype(np.uint8)
    return solid.reshape(m, m), xphys_u8.reshape(m, m)


_OBJ_P = np.array([OBJECTIVE_WEIGHTS[o] for o in OBJECTIVES])
_OBJ_P = _OBJ_P / _OBJ_P.sum()


def make_cell(args):
    idx, rmin, iters, seed_base, continuous = args
    rng = np.random.default_rng(seed_base + idx)
    for attempt in range(10):
        vf = float(rng.uniform(0.25, 0.65))
        objective = OBJECTIVES[int(rng.choice(len(OBJECTIVES), p=_OBJ_P))]
        beta = float(rng.uniform(0.3, 1.0)) if objective == "auxetic" else 0.0
        aniso_sign = float(rng.choice([-1.0, 1.0])) if objective == "anisotropic" else 1.0
        seed = seed_base * 1_000_003 + idx * 97 + attempt
        solid, xphys_img = optimize_cell(vf, objective, beta, aniso_sign, seed, iters=iters)

        # accept/reject and labels always come from the binarized cell --
        # only the SAVED IMAGE differs by --continuous. Labels represent
        # "what you get once this cell is manufactured/thresholded."
        con = metrics.connectivity(solid)
        if not (con["periodic_connected_x"] and con["periodic_connected_y"]):
            continue
        # a real SIMP-optimized cell at 32px commonly has a thin diagonal
        # brace or two, which fails metrics.manufacturability's strict <2%
        # thin-member gate even though it's a legitimate structure -- use
        # largest_component_fraction as the quality bar instead: it still
        # rejects genuinely fragmented/multi-blob results (the failure mode
        # this guard exists for) without rejecting normal bracing patterns.
        if con["largest_component_fraction"] < 0.85:
            continue
        if solid.sum() <= 4:
            continue
        hom = metrics.homogenize(solid)
        e_mean = 0.5 * (hom["E_eff_x_rel"] + hom["E_eff_y_rel"])
        image = xphys_img if continuous else (solid * 255).astype(np.uint8)
        return {"image": image, "vf": float(solid.mean()), "e_mean": e_mean,
                "objective": objective, "beta": beta}
    return None


# ----------------------------- CLI -----------------------------
def main():
    ap = argparse.ArgumentParser(description="Real-SIMP unit-cell dataset (drop-in for ddpm2.py)")
    ap.add_argument("--n", type=int, default=6000, help="number of cells")
    ap.add_argument("--size", type=int, default=32, help="cell resolution (px)")
    ap.add_argument("--out", default="unitcells_simp", help="output dir (images/ + labels_cond.csv)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rmin", type=float, default=3.0,
                    help="density-filter radius (px); larger = thicker minimum features")
    ap.add_argument("--iters", type=int, default=150, help="max OC iterations per cell")
    ap.add_argument("--workers", type=int, default=0, help="parallel worker processes (0/1 = serial)")
    ap.add_argument("--montage", default=None, help="also write an NxN contact sheet here for visual QA")
    ap.add_argument("--continuous", action="store_true",
                    help="save the converged continuous density field (0-255 grayscale) "
                         "instead of the thresholded binary image; labels/accept-gate unchanged")
    args = ap.parse_args()

    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    _pool_init(args.size, args.rmin)   # also needed in the main process for serial mode

    pool = None
    if args.workers and args.workers > 1:
        pool = mp.Pool(args.workers, initializer=_pool_init, initargs=(args.size, args.rmin))

    rows, thumbs = [], []
    made, next_idx = 0, 0
    batch_n = max(args.workers, 1) * 8
    try:
        while made < args.n and next_idx < args.n * 20:
            batch = [(i, args.rmin, args.iters, args.seed, args.continuous)
                     for i in range(next_idx, next_idx + batch_n)]
            next_idx += batch_n
            results = pool.map(make_cell, batch) if pool else [make_cell(a) for a in batch]
            for r in results:
                if r is None or made >= args.n:
                    continue
                fname = f"simp_{made:05d}.png"
                Image.fromarray(r["image"], mode="L").save(os.path.join(img_dir, fname))
                rows.append({"filename": fname, "volume_fraction": round(r["vf"], 4),
                            "E_mean_rel": round(float(r["e_mean"]), 6),
                            "objective": r["objective"], "beta": round(r["beta"], 3)})
                if args.montage and len(thumbs) < 64:
                    thumbs.append(r["image"])
                made += 1
            print(f"  {made}/{args.n}  (consumed {next_idx} attempts)")
    finally:
        if pool:
            pool.close(); pool.join()

    with open(os.path.join(args.out, "labels_cond.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "volume_fraction", "E_mean_rel",
                                          "objective", "beta"])
        w.writeheader(); w.writerows(rows)
    accept_rate = made / max(next_idx, 1)
    print(f"wrote {len(rows)} cells to {args.out}  (accept rate ~{accept_rate:.0%})")

    if args.montage and thumbs:
        g = int(np.ceil(np.sqrt(len(thumbs))))
        s = args.size
        sheet = np.full((g * (s + 2), g * (s + 2)), 200, np.uint8)
        for i, t in enumerate(thumbs):
            r, c = divmod(i, g)
            sheet[r * (s + 2):r * (s + 2) + s, c * (s + 2):c * (s + 2) + s] = t
        Image.fromarray(sheet, mode="L").resize((g * (s + 2) * 6,) * 2,
            Image.NEAREST).save(args.montage)
        print(f"montage -> {args.montage}")


if __name__ == "__main__":
    main()
