#!/usr/bin/env python3
"""
Checks of test_cases/granular_collapse: final deposit of run_inviscid/ and run_standard/ (if present) against the
experiment of Bui et al. (2008), final free surface digitised from Schaefer et al. (2017, Planet. Space Sci. 141, 35,
Fig. 1): bui2008_exp_final_surface.txt (x, y in cm).

Free surface: bins of width 2 dx for x >= 0, height of a bin = highest particle centre + dx/2 (0 if empty).
Checks per run (PASS/FAIL), last output:
    finished     the run reached t_end
    contained    no bar particle behind the back wall or below the floor (x, y > -dx/2)
    at rest      kinetic energy of the bars below 1e-6 M g H0 (99th percentile of the speed for information)
    h_wall       height of the deposit at the back wall, experiment 10.0 cm
    x_1cm        runout: end of the last bin with h >= 1 cm, experiment 36.1 cm
    rms          rms difference of the free surface for x <= 40 cm
Writes granular_collapse.png and exits with status 1 if a check fails.

Reference values (rk2_adaptive, Wendland C2), h_wall, x_1cm, rms:
    res 100, this test        constant alpha  9.99 cm, 37.2 cm, 0.21 cm;  INVISCID_SPH  9.99 cm, 40.8 cm, 0.53 cm
    res 200, three seeds      constant alpha  10.0 cm, 37.4 cm, 0.25 cm;  INVISCID_SPH  10.0 cm, 39.8 cm, 0.52 cm
At res 100 the deposit is at rest (E_kin < 1e-6 M g H0) after about 0.6 s with constant alpha and after about 1.3 s with
INVISCID_SPH, whose post-flow decays more slowly; t_end = 15 sqrt(H0/g) = 1.5 s.
"""
import glob
import math
import os
import sys

import numpy as np
import h5py

TOL = dict(h_wall=(9.5, 10.3), x_1cm=(36.1 * 0.85, 36.1 * 1.15), rms=(0.0, 0.8))
RUNS = (("run_inviscid", "INVISCID_SPH", "#1a9e77"), ("run_standard", "constant alpha", "#f47230"))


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


def profile(x, y, dx):
    w = 2 * dx
    nb = int(math.ceil(max(x.max(), w) / w)) + 1
    h = np.zeros(nb)
    ok = x >= 0
    np.maximum.at(h, (x[ok] / w).astype(int), y[ok] + dx / 2)
    return (np.arange(nb) + 0.5) * w, h


def check_run(d, exp):
    s = read_setup(d)
    fs = sorted(glob.glob(os.path.join(d, "column.[0-9][0-9][0-9][0-9].h5")))
    if not fs:
        return None, [("output", False, "no output files")]
    with h5py.File(fs[-1], "r") as f:
        x = f["x"][...]
        v = f["v"][...]
        mt = f["material_type"][...]
        t = float(f["time"][0])
    bars = mt == 1
    x, v = x[bars], v[bars]
    dx, H0 = s["dx"], s["H0"]
    xc, h = profile(x[:, 0], x[:, 1], dx)
    w = xc[1] - xc[0]
    h_wall = h[0] * 100
    k = np.nonzero(h >= 0.01)[0]
    x_1cm = (k.max() + 1) * w * 100 if len(k) else 0.0
    m = exp[:, 0] <= 40.0
    rms = math.sqrt(np.mean((np.interp(exp[m, 0] / 100, xc, h) * 100 - exp[m, 1]) ** 2))
    speed = np.sqrt((v ** 2).sum(axis=1))
    v99 = np.percentile(speed, 99) / math.sqrt(s["g"] * H0)
    ekin = 0.5 * np.mean(speed ** 2) / (s["g"] * H0)   # E_kin / (M g H0), equal particle masses
    res = [("finished", t >= 0.999 * s["t_end"], f"t = {t:.4g} s, t_end = {s['t_end']:.4g} s"),
           ("contained", bool((x[:, 0] > -dx / 2).all() and (x[:, 1] > -dx / 2).all()),
            f"min x = {x[:, 0].min() * 100:.2f} cm, min y = {x[:, 1].min() * 100:.2f} cm"),
           ("at rest", ekin < 1e-6, f"E_kin = {ekin:.3g} M g H0 (99th percentile of the speed {v99:.3g} sqrt(g H0))")]
    for key, val, unit in (("h_wall", h_wall, "cm"), ("x_1cm", x_1cm, "cm"), ("rms", rms, "cm")):
        lo, hi = TOL[key]
        res.append((key, lo <= val <= hi, f"{val:.2f} {unit} (allowed {lo:.2f} to {hi:.2f})"))
    return dict(xc=xc, h=h, res_per_H0=s["res"]), res


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    exp = np.loadtxt(os.path.join(here, "bui2008_exp_final_surface.txt"))
    ok_all, profiles = True, []
    for d, label, col in RUNS:
        d = os.path.join(here, d)
        if not os.path.isdir(d):
            continue
        prof, res = check_run(d, exp)
        print(f"{os.path.basename(d)} ({label}):")
        for name, ok, msg in res:
            print(f"    {'PASS' if ok else 'FAIL'}  {name:10s} {msg}")
            ok_all &= ok
        if prof:
            profiles.append((label, col, prof))
    if not profiles:
        print("no runs found, run ./run.sh first")
        sys.exit(1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.fill_between([0, 20], 0, 10, color="0.92", lw=0, label="initial column")
    for label, col, p in profiles:
        ax.plot(p["xc"] * 100, p["h"] * 100, color=col, lw=2, label=f"miluphcuda, {label} (res {p['res_per_H0']:g})")
    ax.plot(exp[:, 0], exp[:, 1], "o", color="k", ms=3.5, label="Bui et al. 2008, experiment")
    ax.set_xlim(0, 50)
    ax.set_ylim(0, 11)
    ax.set_aspect("equal")
    ax.set_xlabel("x [cm]")
    ax.set_ylabel("y [cm]")
    ax.set_title("Granular collapse: final free surface", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(here, "granular_collapse.png"), dpi=150, bbox_inches="tight")
    print(f"written {os.path.join(here, 'granular_collapse.png')}")
    print("all checks passed" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
