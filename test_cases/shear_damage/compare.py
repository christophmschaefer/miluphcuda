#!/usr/bin/env python3
"""Compares runs of the shear damage test with the material-point reference solution (reference.py).

For every HDF5 output of a run directory, the particles of the central cube (initially |x|, |y|, |z| <= rc, moved
with the homogeneous flow x = x0 exp(epsdot t), y = y0 exp(-epsdot t)) are compared with the reference at the same
time:
    D_s        mean of /damage_shear (absolute error) and its spread max - min in the cube (homogeneity)
    sqrt(J2)   mean of sqrt(S:S/2) from /deviatoric_stress (error relative to the stress scale, see below)
    P          mean of /p (error relative to the stress scale)
    ep         mean of /total_plastic_strain, von Mises equivalent = 2/sqrt(3) eps_p (relative, with a floor)
    rho        largest relative change of /rho in the cube (the flow is isochoric)
    D_t        largest DIM_root_of_damage_tensile (the flaws must never activate)
    D_tot      largest |/damage_total - min(1, D_s)| (total damage = shear damage here)
The stress scale is max(P_ref, sqrt(J2)_ref, Y_0). PASS or FAIL against TOL, for the largest error over all outputs.

usage: ./compare.py [--plot shear_damage.png] run_dir [run_dir ...]
"""
import argparse
import glob
import math
import os
import sys

import h5py
import numpy as np

import reference as ref

TOL = dict(D=0.02, spread=0.02, sqrtJ2=0.02, P=0.01, ep=0.03, rho=1e-3, D_t=1e-12, D_tot=1e-12)
EP_FLOOR = 2e-3     # absolute floor of the ep error


def read_setup(d):
    setup = {}
    with open(os.path.join(d, "setup.txt")) as f:
        for line in f:
            k, v = (s.strip() for s in line.split("=", 1))
            try:
                setup[k] = float(v)
            except ValueError:
                setup[k] = v
    return setup


def read_output(fn, setup):
    with h5py.File(fn, "r") as f:
        t = float(np.ravel(f["time"][()])[0])
        x = f["x"][()]
        ed = setup["epsdot"]
        rc = setup["rc"] * (1.0 + 1e-9)
        sel = ((np.abs(x[:, 0]) <= rc * math.exp(ed * t)) & (np.abs(x[:, 1]) <= rc * math.exp(-ed * t))
               & (np.abs(x[:, 2]) <= rc))
        S = f["deviatoric_stress"][()][sel].reshape(-1, 3, 3)
        out = dict(t=t, n=int(sel.sum()),
                   D=f["damage_shear"][()][sel],
                   sqrtJ2=np.sqrt(0.5 * np.einsum("nij,nij->n", S, S)),
                   P=f["p"][()][sel],
                   ep=f["total_plastic_strain"][()][sel],
                   rho=f["rho"][()][sel],
                   D_t=f["DIM_root_of_damage_tensile"][()][sel],
                   D_tot=f["damage_total"][()][sel])
    return out


def compare_run(d):
    setup = read_setup(d)
    files = sorted(glob.glob(os.path.join(d, "impact.[0-9][0-9][0-9][0-9].h5")))
    if not files:
        print("%s: no HDF5 outputs" % d)
        return None
    P0 = ref.CASES[setup["case"]]
    sol = ref.solve(P0, setup["epsdot"], setup["t_end"])
    print("\n%s: case %s, P0 = %g Pa, dx = %g m, epsdot = %.1f 1/s, t_end = %.4e s"
          % (d, setup["case"], P0, setup["dx"], setup["epsdot"], setup["t_end"]))
    print("%11s %5s | %8s %8s %8s | %10s %10s %7s | %10s %7s | %8s %8s %7s"
          % ("t", "n", "D_s", "D_s ref", "spread", "sqrtJ2", "ref", "err", "P", "err", "ep", "ref", "err"))
    err = {k: 0.0 for k in TOL}
    series = []
    for fn in files:
        o = read_output(fn, setup)
        if o["n"] == 0:
            print("%s: no particles in the central cube" % fn)
            continue
        r = {k: float(v[0]) for k, v in ref.interpolate(sol, np.array([o["t"]])).items()}
        scale = max(r["P"], r["sqrtJ2"], ref.MAT["Y_0"])
        e = dict(D=abs(o["D"].mean() - r["D"]),
                 spread=o["D"].max() - o["D"].min(),
                 sqrtJ2=abs(o["sqrtJ2"].mean() - r["sqrtJ2"]) / scale,
                 P=abs(o["P"].mean() - r["P"]) / scale,
                 ep=abs(o["ep"].mean() - r["ep"]) / max(r["ep"], EP_FLOOR / TOL["ep"]),
                 rho=np.abs(o["rho"] / setup["rho"] - 1.0).max(),
                 D_t=np.abs(o["D_t"]).max(),
                 D_tot=np.abs(o["D_tot"] - np.minimum(1.0, o["D"])).max())
        for k in err:
            err[k] = max(err[k], e[k])
        print("%11.4e %5d | %8.5f %8.5f %8.1e | %10.4e %10.4e %7.1e | %10.4e %7.1e | %8.5f %8.5f %7.1e"
              % (o["t"], o["n"], o["D"].mean(), r["D"], e["spread"], o["sqrtJ2"].mean(), r["sqrtJ2"], e["sqrtJ2"],
                 o["P"].mean(), e["P"], o["ep"].mean(), r["ep"], e["ep"]))
        series.append((o["t"], o["D"].mean(), o["sqrtJ2"].mean(), o["P"].mean(), o["ep"].mean()))
    ok = True
    for k in TOL:
        passed = err[k] <= TOL[k]
        ok &= passed
        print("    %-7s max. error %9.3e   tolerance %7.1e   %s" % (k, err[k], TOL[k], "PASS" if passed else "FAIL"))
    print("%s: %s" % (d, "PASS" if ok else "FAIL"))
    return dict(setup=setup, sol=sol, series=np.array(series), ok=ok)


def plot(results, fn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for k, res in enumerate(results):
        c = "C%d" % k
        sol, s, lab = res["sol"], res["series"], os.path.basename(os.path.normpath(res["dir"]))
        t = sol["t"] * 1e6
        ax[0].plot(t, sol["D"], color=c, lw=1)
        ax[1].plot(t, sol["sqrtJ2"] / 1e9, color=c, lw=1)
        ax[2].plot(t, sol["P"] / 1e9, color=c, lw=1)
        if len(s):
            ax[0].plot(s[:, 0] * 1e6, s[:, 1], "o", color=c, ms=4, label=lab)
            ax[1].plot(s[:, 0] * 1e6, s[:, 2] / 1e9, "o", color=c, ms=4)
            ax[2].plot(s[:, 0] * 1e6, s[:, 3] / 1e9, "o", color=c, ms=4)
    for a, yl in zip(ax, ("shear damage $D_s$", r"$\sqrt{J_2}$ [GPa]", "$P$ [GPa]")):
        a.set_xlabel(r"$t$ [$\mu$s]")
        a.set_ylabel(yl)
    ax[0].legend(fontsize=8)
    fig.suptitle("shear damage test: SPH (central cube, symbols) vs. material point (lines)")
    fig.tight_layout()
    fig.savefig(fn, dpi=150)
    print("plot written to %s" % fn)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="run directories")
    ap.add_argument("--plot", help="file name of a plot of D_s, sqrt(J2) and P over time")
    a = ap.parse_args()
    results = []
    for d in a.dirs:
        res = compare_run(d)
        if res is not None:
            res["dir"] = d
            results.append(res)
    if a.plot and results:
        plot(results, a.plot)
    sys.exit(0 if results and all(r["ok"] for r in results) else 1)


if __name__ == "__main__":
    main()
