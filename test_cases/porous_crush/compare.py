#!/usr/bin/env python3
"""Compare runs of the crush-curve test with the crush curve of the model (Jutzi et al. 2008, Sect. 5.2).

Usage: compare.py [--plot file.png] <run dir> [<run dir> ...]

For every output: the applied pressure P_m, the mean pressure of the sample, and the distention from the length of
the sample, alpha_m = alpha_0 l / l_0 with l = l_0 - v t (as in the experiment, which assumes a constant matrix
density), and the mean distention of the sample particles, alpha_mean (the true alpha = rho_s / rho).
Checks, for the outputs with P_m > 2 p_e (in units of alpha_0 - 1):
- largest deviation of alpha_m and of alpha_mean from the crush curve alpha_cc(P_m);
- over all sample particles and outputs, the largest distance above the crush curve, alpha - alpha_cc(P) (must not
  be positive);
- the largest number of sample particles beyond the face of a piston, |x| > l (must be 0);
- that the run reached its end time;
- for information: the largest distance below the crush curve at the end, alpha_cc(P) - alpha (over-compaction, e.g.
  by ratcheting of an integrated alpha in a noisy flow, but also unloading of a particle below its largest pressure)
  and the largest relative standard deviation of alpha in the sample (Jutzi et al.: about 1 %);
- for information: the total variation of P_m over the outputs relative to its net change (1 for a monotonic rise,
  larger for oscillations of the pressure, which an integrated alpha can rectify into compaction; resolved only with
  outputs shorter than the acoustic period of the sample, 2 l_0 / c = 3 microseconds for pumice, e.g. NOUT=4000).
--timeseries plots P_m(t) and alpha_m(t) - alpha_cc(P_m(t)) of all runs.
PASS/FAIL against the tolerances TOL (preliminary); the exit code is the number of runs that fail.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "porous_shock"))
import analytic as an  # noqa: E402

try:
    import h5py
except ImportError:
    sys.exit("compare.py needs h5py")

TOL = {"alpha_m": 0.03, "alpha_mean": 0.03, "above crush curve": 1e-3, "sample beyond piston": 0}


def setup(d):
    s = {}
    for line in open(os.path.join(d, "setup.txt")):
        if " = " in line:
            k, v = (w.strip() for w in line.split(" = ", 1))
            try:
                s[k] = float(v)
            except ValueError:
                s[k] = v
    return s


def analyse(d):
    s = setup(d)
    an.set_material(s["material"])
    c = an.CRUSH
    a0 = c["alpha_0"]
    files = sorted(glob.glob(os.path.join(d, "impact.[0-9][0-9][0-9][0-9].h5")))
    if not files:
        raise RuntimeError("no output in %s" % d)
    rows = []
    above = 0.0
    beyond = 0
    final = None
    for fn in files:
        with h5py.File(fn, "r") as h:
            t = float(np.ravel(h["time"][...])[0])
            mt = np.ravel(h["material_type"][...])
            p = np.ravel(h["p"][...])[mt == 0]
            al = np.ravel(h["alpha_jutzi"][...])[mt == 0]
            x = np.ravel(h["x"][...])[mt == 0]
        l = s["l0"] - s["v"] * t
        beyond = max(beyond, int(np.sum(np.abs(x) > l)))
        pm = np.mean(p)
        am = a0 * l / s["l0"]
        amean = np.mean(al)
        rows.append((t, pm, am, amean, np.std(al) / amean))
        if pm > 2.0 * c["p_e"]:
            acc = np.array([an.crushcurve_alpha(pi) for pi in p])
            above = max(above, float(np.max(al - acc)))
        final = (p, al)
    rows = np.array(rows)
    if rows[-1, 0] < 0.99 * s["t_end"]:
        raise RuntimeError("run incomplete, last output at t = %g s of t_end = %g s" % (rows[-1, 0], s["t_end"]))
    plastic = rows[:, 1] > 2.0 * c["p_e"]
    res = {"material": s["material"], "v": s["v"], "t": rows[-1, 0], "P_m end": rows[-1, 1],
           "alpha_m end": rows[-1, 2], "n plastic": int(plastic.sum())}
    if plastic.any():
        acc = np.array([an.crushcurve_alpha(pm) for pm in rows[plastic, 1]])
        for k, col in (("alpha_m", 2), ("alpha_mean", 3)):
            dev = (rows[plastic, col] - acc) / (a0 - 1.0)
            res[k] = float(dev[np.argmax(np.abs(dev))])
    res["above crush curve"] = above / (a0 - 1.0)
    res["sample beyond piston"] = beyond
    acc = np.array([an.crushcurve_alpha(pi) for pi in final[0]])
    res["below crush curve at end"] = float(np.max(acc - final[1])) / (a0 - 1.0)
    res["max std(alpha) / alpha"] = float(np.max(rows[:, 4]))
    res["P_m variation / change"] = float(np.sum(np.abs(np.diff(rows[:, 1]))) / abs(rows[-1, 1] - rows[0, 1]))
    return res, rows, final


def report(name, res):
    fail = 0
    print("%s, %s, piston %g m/s, t = %.5g s, P_m = %.4g Pa, alpha_m = %.4g at the end, %d outputs with P_m > 2 p_e"
          % (name, res["material"], res["v"], res["t"], res["P_m end"], res["alpha_m end"], res["n plastic"]))
    for k in ("alpha_m", "alpha_mean", "above crush curve", "sample beyond piston"):
        if k not in res:
            continue
        ok = abs(res[k]) <= TOL[k]
        fail += not ok
        print("  %-24s %+12.4e   tolerance %10.3g   %s" % (k, res[k], TOL[k], "PASS" if ok else "FAIL"))
    for k in ("below crush curve at end", "max std(alpha) / alpha", "P_m variation / change"):
        print("  %-24s %12.4e   (information)" % (k, res[k]))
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
    an.set_material(runs[0][1][0]["material"])
    c = an.CRUSH
    fig, ax = plt.subplots(figsize=(8, 6))
    pp = np.geomspace(c["p_e"] / 2, 1.2 * c["p_s"], 400)
    ax.semilogx(pp, [an.crushcurve_alpha(x) for x in pp], "k-", lw=1.5, label="crush curve (input)")
    for name, (res, rows, final) in runs:
        line, = ax.semilogx(rows[:, 1], rows[:, 2], "-", lw=1, label=name + ": alpha_m")
        ax.semilogx(rows[:, 1], rows[:, 3], "--", lw=1, color=line.get_color())
        ax.semilogx(np.maximum(final[0], c["p_e"] / 2), final[1], ".", ms=2, color=line.get_color())
    ax.set_xlabel("P [Pa]")
    ax.set_ylabel("alpha")
    ax.set_ylim(1.0, c["alpha_0"] * 1.05)
    ax.set_title("crush curve, %s: alpha_m (solid), mean alpha (dashed), particles at the end (dots)"
                 % runs[0][1][0]["material"], fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    print("plot: %s" % fname)


def timeseries(fname, runs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no matplotlib, no plot")
        return
    an.set_material(runs[0][1][0]["material"])
    a0 = an.CRUSH["alpha_0"]
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for name, (res, rows, final) in runs:
        ax[0].plot(rows[:, 0] * 1e3, rows[:, 1], "-", lw=0.8, label=name)
        dev = (rows[:, 2] - np.array([an.crushcurve_alpha(pm) for pm in rows[:, 1]])) / (a0 - 1.0)
        ax[1].plot(rows[:, 0] * 1e3, dev, "-", lw=0.8, label=name)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("P_m [Pa]")
    ax[1].set_ylabel("(alpha_m - alpha_cc(P_m)) / (alpha_0 - 1)")
    ax[1].set_xlabel("t [ms]")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    print("plot: %s" % fname)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--plot", help="plot alpha(P) of all runs and the crush curve to this file")
    ap.add_argument("--timeseries", help="plot P_m(t) and the deviation of alpha_m from the crush curve to this file")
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
        fails += report(name, out[0]) > 0
        print()
        runs.append((name, out))
    if a.plot and runs:
        plot(a.plot, runs)
    if a.timeseries and runs:
        timeseries(a.timeseries, runs)
    sys.exit(fails)


if __name__ == "__main__":
    main()
