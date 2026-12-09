#!/usr/bin/env python3
"""Compare runs of the porous shock test with the analytical solution (analytic.py).

Usage: compare.py [--plot file.png] <run dir> [<run dir> ...]
       compare.py --hugoniot [--plot file.png] [--data file] <run dir> [<run dir> ...]

For the last output of each run (both slabs, the left one mirrored), with x_c the analytical position of the
compaction front:
- state 2 behind the compaction front (0.2 x_c < |x| < 0.6 x_c, away from the wall and the front): mean P, rho, e,
  v (relative errors), alpha (error in units of alpha_0 - 1) against the analytical values;
- speed of the compaction front (alpha = (alpha_0 + alpha_2)/2) between the output closest to half the run time and
  the last one, against U_2 - u_p; this is independent of a constant offset of the smeared front;
- state 1 between the fronts (2 x_c < |x| < 0.9 x_p, or 0.9 times the position of the precursor reflected at the
  free end): mean P against p_e, maximum change of alpha (must be 0, elastic);
- maximum of alpha - alpha_cc(P) over all particles: the particles must lie on or below the crush curve;
- total energy E_kin + E_inn against the start (conserved_quantities.log);
- for information: the position of the front, the width of a viscous shock with the linear artificial viscosity,
  alpha_AV c sml / u_p, the asymmetry of the two slabs, and the wall region |x| < 0.2 x_c (wall heating of the SPH
  shock at the contact): minimum rho, maximum e.
PASS/FAIL against the tolerances TOL, or TOL_SMEARED if the estimated front width is larger than 0.1 x_c: the
compacted material behind such a front was compacted while the front was still forming, which shifts its state (the
compaction depends on the path); the exit code is the number of runs that fail or did not reach their end time.

With --hugoniot: a table of P_2 and the front speed against the analytical Hugoniot for runs with different u_p
(e.g. CASE=pumice50, pumice100, ...), and with --plot the Hugoniot P(u_p). --data adds measured points, a file with
the columns u_p [m/s] and P [Pa] (e.g. from the shock wave data for pumice of Ahrens and Johnson 1995).
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

import analytic as an

try:
    import h5py
except ImportError:
    sys.exit("compare.py needs h5py")

# tolerances: relative, alpha_2 in units of alpha_0 - 1
TOL = {"P_2": 0.01, "alpha_2": 0.01, "rho_2": 0.01, "e_2": 0.03, "v_2": 0.01, "front speed": 0.02, "P_1": 0.05,
       "alpha_1": 1e-6, "above crush curve": 1e-3, "energy": 1e-3}
# smeared fronts, from the partial case of the DART matrix at dx = 0.25 mm (first runs of patch 0038)
TOL_SMEARED = dict(TOL, **{"P_2": 0.02, "alpha_2": 0.015, "rho_2": 0.015, "e_2": 0.1, "front speed": 0.03})


def setup(d):
    s = {}
    for line in open(os.path.join(d, "setup.txt")):
        if " = " in line:
            k, v = (w.strip() for w in line.split(" = ", 1))
            try:
                s[k] = float(v)
            except ValueError:
                s[k] = v
    s.setdefault("material", "dart")
    return s


def load(fname):
    with h5py.File(fname, "r") as h:
        f = {k: np.ravel(h[k][...]) for k in ("x", "v", "rho", "p", "e", "alpha_jutzi")}
        f["t"] = float(np.ravel(h["time"][...])[0])
    return f


def energy(d, t):
    f = os.path.join(d, "conserved_quantities.log")
    if not os.path.exists(f):
        return np.nan
    a = np.loadtxt(f, ndmin=2)
    e = a[:, 5] + a[:, 6]
    k = np.argmin(np.abs(a[:, 0] - t))
    return e[k] / e[0] - 1


def front(x, alpha, mid):
    """outermost position where alpha falls below mid, linearly interpolated (x sorted ascending, x > 0)"""
    below = np.nonzero(alpha < mid)[0]
    if len(below) == 0:
        return 0.0
    k = below[-1]
    if k + 1 >= len(x):
        return x[k]
    return x[k] + (x[k + 1] - x[k]) * (mid - alpha[k]) / (alpha[k + 1] - alpha[k])


def halves(f):
    """right and left slab (mirrored), each sorted by |x|"""
    out = []
    for sign in (1.0, -1.0):
        m = sign * f["x"] > 0
        o = np.argsort(sign * f["x"][m])
        out.append({k: (sign * f[k][m][o] if k in ("x", "v") else f[k][m][o])
                    for k in ("x", "v", "rho", "p", "e", "alpha_jutzi")})
    return out


def front_position(f, mid):
    r, l = halves(f)
    return 0.5 * (front(r["x"], r["alpha_jutzi"], mid) + front(l["x"], l["alpha_jutzi"], mid))


def analyse(d):
    s = setup(d)
    an.set_material(s["material"])
    files = sorted(glob.glob(os.path.join(d, "impact.[0-9][0-9][0-9][0-9].h5")))
    if not files:
        raise RuntimeError("no output in %s" % d)
    f = load(files[-1])
    t, up = f["t"], s["up"]
    if t < 0.99 * s["t_end"]:
        raise RuntimeError("run incomplete, last output at t = %g s of t_end = %g s" % (t, s["t_end"]))
    sol = an.solve(up)
    s1, s2 = sol["s1"], sol["s2"]
    xc = (sol["U2"] - up) * t
    if s1 is not None:
        # precursor, or its release wave reflected at the free end (material frame: X = x + up t, free end at L)
        xp = min((sol["U1"] - up) * t, 2.0 * s["L"] - (sol["U1"] + up) * t)
    res = {"file": os.path.basename(files[-1]), "t": t, "material": s["material"], "up": up}
    r, l = halves(f)
    n = min(len(r["x"]), len(l["x"]))
    res["asymmetry"] = max(np.max(np.abs(r[k][:n] - l[k][:n])) / max(np.max(np.abs(r[k])), 1e-300)
                           for k in ("x", "v", "p", "alpha_jutzi"))
    a = {k: np.concatenate((r[k], l[k])) for k in r}
    x, al = a["x"], a["alpha_jutzi"]
    plat = (x > 0.2 * xc) & (x < 0.6 * xc)
    res["n plateau"] = int(plat.sum())
    res["P_2"] = (np.mean(a["p"][plat]), s2.p)
    res["alpha_2"] = (np.mean(al[plat]), s2.alpha)
    res["rho_2"] = (np.mean(a["rho"][plat]), s2.rho)
    res["e_2"] = (np.mean(a["e"][plat]), s2.e)
    res["v_2"] = (np.mean(a["v"][plat]) + up, up)      # piston velocity in the frame of the material
    mid = 0.5 * (an.CRUSH["alpha_0"] + s2.alpha)
    x1 = front_position(f, mid)
    res["front position"] = (x1, xc)
    times = []
    for fn in files[:-1]:
        with h5py.File(fn, "r") as h:
            times.append(float(np.ravel(h["time"][...])[0]))
    if times:
        k = int(np.argmin(np.abs(np.array(times) - 0.5 * t)))
        f0 = load(files[k])
        if f0["t"] > 0:
            res["front speed"] = ((x1 - front_position(f0, mid)) / (t - f0["t"]), sol["U2"] - up)
    if s1 is not None:
        pre = (x > 2.0 * xc) & (x < 0.9 * xp)
        if pre.any():
            res["P_1"] = (np.mean(a["p"][pre]), s1.p)
            res["alpha_1"] = np.max(np.abs(al[pre] - an.CRUSH["alpha_0"]))
    acc = np.array([an.crushcurve_alpha(p) for p in a["p"]])
    res["above crush curve"] = float(np.max(al - acc))
    res["energy"] = energy(d, t)
    res["front width (AV)"] = s["av_alpha"] * math.sqrt(an.MATRIX["A"] / an.MATRIX["rho_0"]) * s["sml"] / up
    res["smeared"] = res["front width (AV)"] > 0.1 * xc
    wall = x < 0.2 * xc
    res["wall: min rho / rho_2"] = np.min(a["rho"][wall]) / s2.rho
    res["wall: max e / e_2"] = np.max(a["e"][wall]) / s2.e
    return res, a, sol, t


def report(name, res):
    fail = 0
    tol = TOL_SMEARED if res["smeared"] else TOL
    print("%s, %s, u_p = %g m/s, %s, t = %.6g s, %d particles in the plateau%s"
          % (name, res["material"], res["up"], res["file"], res["t"], res["n plateau"],
             ", smeared front (TOL_SMEARED)" if res["smeared"] else ""))
    for k in ("P_2", "alpha_2", "rho_2", "e_2", "v_2", "front speed", "P_1"):
        if k not in res:
            continue
        num, ana = res[k]
        err = (num - ana) / (an.CRUSH["alpha_0"] - 1.0 if k == "alpha_2" else ana)
        ok = abs(err) <= tol[k]
        fail += not ok
        print("  %-22s %14.7g   analytical %14.7g   error %+10.3e   %s" % (k, num, ana, err, "PASS" if ok else "FAIL"))
    for k in ("alpha_1", "above crush curve", "energy"):
        if k not in res:
            continue
        v = res[k]
        ok = abs(v) <= tol[k] if np.isfinite(v) else True
        fail += not ok
        print("  %-22s %14.7g   tolerance  %14.7g   %s" % (k, v, tol[k], "PASS" if ok else "FAIL"))
    num, ana = res["front position"]
    print("  %-22s %14.7g   analytical %14.7g   (information)" % ("front position", num, ana))
    for k in ("front width (AV)", "asymmetry", "wall: min rho / rho_2", "wall: max e / e_2"):
        print("  %-22s %14.7g   (information)" % (k, res[k]))
    print("  %s" % ("all checks passed" if fail == 0 else "%d check(s) FAILED" % fail))
    return fail


def plot(fname, runs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no matplotlib, no plot")
        return
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    keys = (("p", "P [Pa]"), ("alpha_jutzi", "alpha"), ("rho", "rho [kg/m^3]"), ("v", "v [m/s]"))
    for name, (res, a, sol, t) in runs:
        o = np.argsort(a["x"])
        for axi, (k, lab) in zip(ax.flat, keys):
            axi.plot(a["x"][o], a[k][o], ".", ms=2, label=name)
    name, (res, a, sol, t) = runs[0]
    an.set_material(res["material"])
    up = res["up"]
    xmax = 1.5 * res["front position"][1]
    xa = np.linspace(0.0, xmax, 2000)
    prof = np.array([an.profile(sol, up, xi, t) for xi in xa])
    for axi, (k, lab), col in zip(ax.flat, keys, (2, 4, 0, 1)):
        axi.plot(xa, prof[:, col], "k-", lw=1, label="analytical")
        axi.set_ylabel(lab)
        axi.set_xlim(0.0, xmax)
    for axi in ax[1]:
        axi.set_xlabel("|x| [m]")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("porous shock, %s, u_p = %g m/s, t = %.4g s" % (res["material"], up, t))
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    print("plot: %s" % fname)


def hugoniot(runs, fname, data):
    print("%-36s %8s %13s %13s %10s %10s %10s %10s" % ("run", "u_p", "P_2", "P_2 anal.", "error", "U-u_p", "anal.",
                                                       "error"))
    pts = []
    for name, (res, a, sol, t) in sorted(runs, key=lambda r: r[1][0]["up"]):
        num, ana = res["P_2"]
        fs = res.get("front speed", (np.nan, np.nan))
        print("%-36s %8.4g %13.6g %13.6g %+10.3e %10.5g %10.5g %+10.3e" % (name, res["up"], num, ana, (num - ana) / ana,
                                                                           fs[0], fs[1], (fs[0] - fs[1]) / fs[1]))
        pts.append((res["up"], num, res["material"]))
    if not fname:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no matplotlib, no plot")
        return
    an.set_material(pts[0][2])
    ups = np.geomspace(min(p[0] for p in pts) / 2, max(p[0] for p in pts) * 1.5, 200)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.loglog(ups, [an.solve(u)["s2"].p for u in ups], "k-", lw=1, label="Hugoniot (analytic.py)")
    ax.loglog([p[0] for p in pts], [p[1] for p in pts], "o", label="SPH")
    if data:
        dd = np.loadtxt(data, ndmin=2)
        ax.loglog(dd[:, 0], dd[:, 1], "s", mfc="none", label=os.path.basename(data))
    ax.set_xlabel("u_p [m/s]")
    ax.set_ylabel("P [Pa]")
    ax.set_title("Hugoniot, %s" % pts[0][2])
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    print("plot: %s" % fname)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--plot", help="plot to this file (profiles, or with --hugoniot the Hugoniot)")
    ap.add_argument("--hugoniot", action="store_true", help="Hugoniot table and plot of runs with different u_p")
    ap.add_argument("--data", help="measured Hugoniot points, columns u_p [m/s], P [Pa]")
    a = ap.parse_args()
    fails, runs = 0, []
    for d in a.runs:
        name = os.path.basename(os.path.normpath(d))
        try:
            out = analyse(d)
        except Exception as e:
            print("%s: %s" % (name, e))
            fails += 1
            continue
        if not a.hugoniot:
            fails += report(name, out[0]) > 0
            print()
        runs.append((name, out))
    if a.hugoniot and runs:
        hugoniot(runs, a.plot, a.data)
    elif a.plot and runs:
        plot(a.plot, runs)
    sys.exit(fails)


if __name__ == "__main__":
    main()
