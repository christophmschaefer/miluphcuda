#!/usr/bin/env python3
"""Compare runs of the porous impact test, e.g. kdk against rk2_adaptive.

Usage: compare.py <run dir> <run dir> ...   (the first one is the reference)

For the last output that all runs have, per run:
- momentum of the target (materials 0 and 1, active particles) along z, and the momentum lost to the removed particles
  (removed_particles.txt, REMOVAL_LOG), in units of the projectile momentum;
- target mass faster than 10, 100 and 1000 m/s above the original surface (ejecta);
- compaction: mass of matrix with alpha < alpha_0 - 0.01, depth of the compaction front below the impact point,
  mass weighted mean alpha of the compacted matrix;
- depth of the deepest projectile particle;
- boulders: mean damage, fraction of the boulder mass with damage >= 0.999;
- removed particles (number, mass), total energy E_kin + E_inn and its change since the start;
and the relative difference of each quantity to the reference. Removed particles and energy refer to the time of the
output, so that runs of different length can be compared.
"""
import glob
import os
import sys

import numpy as np

try:
    import h5py
except ImportError:
    sys.exit("compare.py needs h5py")


def setup(d):
    s = {}
    f = os.path.join(d, "setup.txt")
    if os.path.exists(f):
        for line in open(f):
            if " = " in line:
                k, v = line.split(" = ", 1)
                s[k.strip()] = v.strip()
    return s


def removed(d, t):
    f = os.path.join(d, "removed_particles.txt")
    if not os.path.exists(f):
        return 0, 0.0, 0.0
    rows = [line.split() for line in open(f) if line.strip() and not line.startswith("#")]
    if not rows:
        return 0, 0.0, 0.0
    a = np.array([[float(x) for x in r] for r in rows])
    a = a[a[:, 0] <= t * (1 + 1e-9)]
    # time id material pointmass reason mass dx dy dz dvx dvy dvz (relative to the point mass, which is at rest)
    m = a[:, 5]
    pz = np.sum(m * a[:, 11])
    return len(a), m.sum(), pz


def energy(d, t):
    f = os.path.join(d, "conserved_quantities.log")
    if not os.path.exists(f):
        return np.nan, np.nan
    a = np.loadtxt(f, ndmin=2)
    e = a[:, 5] + a[:, 6]
    k = np.argmin(np.abs(a[:, 0] - t))
    return e[k], e[k] / e[0] - 1


def metrics(d, fname, s):
    out = {}
    with h5py.File(os.path.join(d, fname), "r") as h:
        x, v, m = h["x"][...], h["v"][...], h["m"][...]
        mt = h["material_type"][...]
        alpha = h["alpha_jutzi"][...] if "alpha_jutzi" in h else None
        dmg = h["DIM_root_of_damage_tensile"][...] ** 3 if "DIM_root_of_damage_tensile" in h else None
        out["t"] = float(np.ravel(h["time"][...])[0])
    vimp = float(s.get("v_imp", 6145.0))
    mproj = float(s.get("projectile_mass", 579.4))
    p0 = mproj * vimp
    tgt = (mt == 0) | (mt == 1)
    out["p_z target / m_p v_imp"] = np.sum(m[tgt] * v[tgt, 2]) / p0
    nrem, mrem, pzrem = removed(d, out["t"])
    out["p_z removed / m_p v_imp"] = pzrem / p0
    above = tgt & (x[:, 2] > 0)
    speed = np.linalg.norm(v, axis=1)
    for vt in (10.0, 100.0, 1000.0):
        out["ejecta mass, v > %g m/s [kg]" % vt] = np.sum(m[above & (speed > vt)])
    if alpha is not None:
        a0 = float(s.get("alpha_matrix", 1.818182))
        comp = (mt == 0) & (alpha < a0 - 0.01)
        out["compacted matrix mass [kg]"] = np.sum(m[comp])
        r_axis = np.hypot(x[:, 0], x[:, 1])
        below = comp & (r_axis < 1.0)
        out["compaction front depth [m]"] = -x[below, 2].min() if below.any() else 0.0
        out["mean alpha compacted matrix"] = np.sum(m[comp] * alpha[comp]) / np.sum(m[comp]) if comp.any() else np.nan
    pr = mt == 2
    out["deepest projectile particle [m]"] = -x[pr, 2].min() if pr.any() else np.nan
    if dmg is not None:
        b = mt == 1
        out["boulders: mean damage"] = np.sum(m[b] * dmg[b]) / np.sum(m[b]) if b.any() else np.nan
        out["boulders: mass fraction D >= 0.999"] = np.sum(m[b] * (dmg[b] >= 0.999)) / np.sum(m[b]) if b.any() \
            else np.nan
    out["removed particles"] = nrem
    out["removed mass [kg]"] = mrem
    e, de = energy(d, out["t"])
    out["E_kin + E_inn [J]"] = e
    out["E_kin + E_inn, rel. change"] = de
    return out


def main():
    runs = sys.argv[1:]
    if len(runs) < 1:
        sys.exit(__doc__)
    sets = [set(os.path.basename(f) for f in glob.glob(os.path.join(d, "impact.[0-9][0-9][0-9][0-9].h5")))
            for d in runs]
    common = sorted(set.intersection(*sets)) if sets else []
    if not common:
        sys.exit("no common output of %s" % " ".join(runs))
    fname = common[-1]
    res = [metrics(d, fname, setup(d)) for d in runs]
    names = [os.path.basename(os.path.normpath(d)) for d in runs]
    print("porous impact, %s (t = %s)" % (fname, ", ".join("%.4g" % r["t"] for r in res)))
    w = max(len(k) for k in res[0])
    cw = max([16] + [len(n) + 2 for n in names])
    dw = max([16] + [len(n) + 7 for n in names[1:]])
    print("%-*s" % (w, "") + "".join("%*s" % (cw, n) for n in names) + "".join("%*s" % (dw, "diff " + n)
                                                                               for n in names[1:]))
    for k in res[0]:
        if k == "t":
            continue
        vals = [r[k] for r in res]
        line = "%-*s" % (w, k) + "".join("%*.5g" % (cw, v) for v in vals)
        ref = vals[0]
        for v in vals[1:]:
            if k.endswith("rel. change"):
                line += "%*s" % (dw, "")
            elif ref != 0 and np.isfinite(ref):
                line += "%*.2f%%" % (dw - 1, 100 * (v - ref) / abs(ref))
            else:
                line += "%*.3g" % (dw, v - ref)
        print(line)


if __name__ == "__main__":
    main()
