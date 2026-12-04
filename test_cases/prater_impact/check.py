#!/usr/bin/env python3
"""
Checks of test_cases/prater_impact: crater of run/ against the experiments of Prater (1970, AFML-TR-70-295), 6061-T6
target, aluminium projectile of diameter d = 0.635 cm at 7.0 km/s nominal velocity. Prater (Table V, case 6) fits the
crater growth measured on flash x-radiographs as
    D/d = A - B exp(-(t/d)/tau)        diameter:     A = 4.14, B = 3.14, tau = 8.6 us/cm
    p/d = A - B exp(-(t/d)/tau)        penetration:  A = 2.07, B = 1.57, tau = 7.7 us/cm (std. deviation 0.08)
with t/d in us/cm, i.e. final crater D = 4.14 d = 2.63 cm and p = 2.07 d = 1.31 cm.

Crater profile h(r) (z = 0 is the original target surface, the run is in the centre-of-mass frame): annuli of width
2 dx around the impact axis (with width dx the central annulus holds only about four particle columns); in each
annulus, start at the particle closest to the middle of the target and go upwards through the particles as long as
the gap to the next one is below 2 dx; h is the last particle + dx/2. Ejecta and spall are thus not counted. Penetration p = -h of the central annulus (r < 2 dx). Material of the projectile that lines the crater is counted as
crater floor.

Diameter D at the original surface: in the slab -dx <= z < 0, the smallest distance of a particle from the axis in
each of 16 sectors, D = 2 x median. Material above z = 0 (rim, ejecta curtain, an inward-leaning lip) does not enter.
(D from the crossing h(r) = 0 does not work: a thin, steep ejecta curtain still attached to the rim raises h of the
annuli at the crater edge.) For information, the diameter of the rim crest (highest point of h), the rim height and
D from h(r) = 0 are printed, and the plot shows the cavity radius in slabs of thickness dx down to the floor.

Checks (PASS/FAIL), last output:
    finished     the run reached t_end
    p/d          penetration within +-20 % of 2.07
    D/d          diameter within +-20 % of 4.14
The tolerance is that of the codes in Pierazzo et al. (2008), which differ from the experiments by 10-20 %.
Writes prater_impact.png (crater growth and final profile) and exits with status 1 if a check fails.

Reference values of miluphcuda (cms_devel, Dec 2026, defaults: kdk, res 6.35, target 10 x 10 x 5 cm, sml 2.3 dx):
p/d = 2.207 (+6.6 %), D/d = 3.978 (-3.9 %).
"""
import glob
import math
import os
import sys

import numpy as np
import h5py

P_EXP = (2.07, 1.57, 7.7)    # A, B, tau [us/cm], Prater (1970), Table V, case 6
D_EXP = (4.14, 3.14, 8.6)
TOL = 0.20
WBIN = 2       # width of the annuli in dx
RUN = "run"


def read_setup(d):
    s = {}
    for line in open(os.path.join(d, "setup.txt")):
        if " = " in line:
            k, v = line.rstrip("\n").split(" = ", 1)
            try:
                s[k] = float(v)
            except ValueError:
                s[k] = v
    return s


def profile(x, dx, rmax, zstart, w):
    """h(r) in annuli of width w, see the doc string"""
    r = np.hypot(x[:, 0], x[:, 1])
    nb = int(rmax / w)
    rc = (np.arange(nb) + 0.5) * w
    h = np.full(nb, np.nan)
    ib = (r / w).astype(int)
    for i in range(nb):
        z = np.sort(x[ib == i, 2])
        if len(z) == 0:
            continue
        k = int(np.argmin(np.abs(z - zstart)))
        gaps = np.nonzero(np.diff(z[k:]) > 2 * dx)[0]
        top = z[k + gaps[0]] if len(gaps) else z[-1]
        h[i] = top + 0.5 * dx
    return rc, h


def cavity_radius(x, dx, z0, z1, nsec=16):
    """radius of the cavity in the slab z0 <= z < z1: median over nsec sectors of the smallest distance of a
    particle from the axis"""
    sl = (x[:, 2] >= z0) & (x[:, 2] < z1)
    if not sl.any():
        return float("nan")
    r = np.hypot(x[sl, 0], x[sl, 1])
    k = ((np.arctan2(x[sl, 1], x[sl, 0]) + math.pi) / (2 * math.pi) * nsec).astype(int) % nsec
    rs = np.full(nsec, np.nan)
    for j in range(nsec):
        if (k == j).any():
            rs[j] = r[k == j].min()
    return float(np.nanmedian(rs))


def crater(rc, h):
    """penetration and diameter from the profile"""
    p = max(-h[0], 0.0)
    D = 0.0
    ro = rc + 0.5 * (rc[1] - rc[0])    # h of an annulus is set by its outer edge where the crater wall rises
    if h[0] < 0:
        for i in range(1, len(h)):
            if h[i] >= 0:
                D = 2 * (ro[i - 1] + (0 - h[i - 1]) / (h[i] - h[i - 1]) * (ro[i] - ro[i - 1]))
                break
        else:
            D = float("nan")    # crater reaches the side of the target
    i = int(np.nanargmax(h))
    D_rim = 2 * rc[i] if h[i] > 0 else float("nan")
    return p, D, D_rim


def growth(t_over_d, A, B, tau):
    return A - B * np.exp(-t_over_d / tau)


def main():
    s = read_setup(RUN)
    dx, d = s["dx"], s["d"]
    fs = sorted(glob.glob(os.path.join(RUN, "impact.[0-9][0-9][0-9][0-9].h5")))
    if not fs:
        print("FAIL output: no output files in %s/" % RUN)
        sys.exit(1)
    rmax = 0.5 * s["width"] - 2 * dx
    zstart = -0.5 * s["thickness"]
    w = WBIN * dx
    t, p, D, Dr, Dh = [], [], [], [], []
    for fn in fs:
        with h5py.File(fn, "r") as f:
            x = f["x"][...]
            mt = f["material_type"][...]
            ti = float(f["time"][0])
        xa = x[mt >= 0]
        rc, h = profile(xa, dx, rmax, zstart, w)
        pi, Dhi, Dri = crater(rc, h)
        Di = 2 * cavity_radius(xa, dx, -dx, 0.0) if pi > dx else 0.0
        t.append(ti)
        p.append(pi)
        D.append(Di)
        Dh.append(Dhi)
        Dr.append(Dri)
    t, p, D, Dr = np.array(t), np.array(p), np.array(D), np.array(Dr)
    zc = -(np.arange(max(int(p[-1] / dx), 1)) + 0.5) * dx    # cavity profile of the last output
    Rz = np.array([cavity_radius(xa, dx, z - 0.5 * dx, z + 0.5 * dx) for z in zc])
    tod = t * 1e6 / (d * 100)    # t/d in us/cm

    res = [("finished", t[-1] >= 0.999 * s["t_end"], "t = %.4g us, t_end = %.4g us" % (t[-1] * 1e6, s["t_end"] * 1e6))]
    for name, val, A in (("p/d", p[-1] / d, P_EXP[0]), ("D/d", D[-1] / d, D_EXP[0])):
        ok = bool(np.isfinite(val) and abs(val / A - 1) <= TOL)
        res.append((name, ok, "%.3f, experiment %.2f (%+.1f %%), tolerance +-%d %%"
                    % (val, A, 100 * (val / A - 1), 100 * TOL)))
    print("prater_impact: res %g, dx = %.4g mm, %d outputs, last t = %.4g us" % (s["res"], dx * 1e3, len(fs), t[-1] * 1e6))
    print("  final crater: p = %.3f cm, D = %.3f cm (experiment 1.31 cm, 2.63 cm), rim crest diameter %.3f cm, "
          "rim height %.3f cm, D from h(r) = 0: %.3f cm"
          % (p[-1] * 100, D[-1] * 100, Dr[-1] * 100, np.nanmax(h) * 100, Dh[-1] * 100))
    for name, ok, msg in res:
        print("  %-9s %s  %s" % (name, "PASS" if ok else "FAIL", msg))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        tt = np.linspace(0, max(tod.max(), 1e-9), 200)
        ax[0].plot(tt, growth(tt, *D_EXP), color="#f47230", lw=1.5, label="D/d, Prater (1970) fit")
        ax[0].plot(tt, growth(tt, *P_EXP), color="#1a9e77", lw=1.5, label="p/d, Prater (1970) fit")
        ax[0].plot(tod, D / d, "o", ms=3, color="#f47230", label="D/d, miluphcuda")
        ax[0].plot(tod, p / d, "o", ms=3, color="#1a9e77", label="p/d, miluphcuda")
        ax[0].set_xlabel("t/d [us/cm]")
        ax[0].set_ylabel("D/d, p/d")
        ax[0].legend(frameon=False, fontsize=8)
        ax[1].plot(rc * 100, h * 100, color="k", lw=1.2, label="miluphcuda, t = %.3g us" % (t[-1] * 1e6))
        ax[1].plot(-rc * 100, h * 100, color="k", lw=1.2)
        ax[1].plot(np.r_[-Rz[::-1], Rz] * 100, np.r_[zc[::-1], zc] * 100, ".", ms=3, color="#3060c0",
                   label="cavity radius in slabs of dx")
        R, P = 0.5 * D_EXP[0] * d * 100, P_EXP[0] * d * 100
        ax[1].plot([-R, R], [0, 0], "s", color="#f47230", label="experiment, D = %.2f cm" % (2 * R))
        ax[1].plot([0], [-P], "s", color="#1a9e77", label="experiment, p = %.2f cm" % P)
        ax[1].axhline(0, color="0.7", lw=0.8)
        ax[1].set_xlabel("r [cm]")
        ax[1].set_ylabel("h [cm]")
        ax[1].set_aspect("equal")
        ax[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig("prater_impact.png", dpi=150)
        print("  wrote prater_impact.png")
    except ImportError:
        print("  no matplotlib, no plot")

    sys.exit(0 if all(ok for _, ok, _ in res) else 1)


if __name__ == "__main__":
    main()
