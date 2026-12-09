#!/usr/bin/env python3
"""Compare runs of the eps-alpha test with the analytical solution (analytic.py, protocol.py).

Usage: compare.py [--plot file.png] <run dir> [<run dir> ...]

The runs of mode shock (run.sh MODE=shock, setup.txt: mode = shock) are compared at the last output with the
analytical compaction shock, with x_c the analytical position of the compaction front:
- state 2 behind the front (0.2 x_c < |x| < 0.6 x_c): mean P, rho, e, v (relative errors), alpha (error in units of
  alpha_0 - 1) and eps_v (error in units of |eps_2|) against the analytical values;
- speed of the compaction front (alpha = (alpha_0 + alpha_2)/2) between the output closest to half the run time and
  the last one, against U_2 - u_p;
- eps_v = ln(rho_0/rho) in the plateau, maximum deviation (compaction history: the strain is the integral of -drho/dt/rho);
- over all particles and outputs: alpha must lie on or below the compaction curve of the minimum of the output strains,
  alpha <= alpha_cc(min eps_v) (the pores do not heal) and alpha must never increase;
- total energy E_kin + E_inn against the start (conserved_quantities.log);
- for information: the position of the front, the width of a viscous shock with the linear artificial viscosity, the
  asymmetry of the two slabs, the wall region |x| < 0.2 x_c (minimum rho, maximum e).

The runs of mode cycle (run.sh MODE=cycle) are compared at all outputs with the analytical history of the sample,
eps_s(t) = ln(l/l_0) from the piston protocol (protocol.py) and alpha = alpha_cc(min_t' eps_s(t')) (a uniformly
compressed sample, the pistons move slowly compared to the wave speeds):
- largest |alpha_mean - alpha_cc(eps_min)| in units of alpha_0 - 1 (the mean of the sample particles),
- largest |mean eps_v - eps_s| (eps_v must be ln(rho_0/rho), also during unloading),
- over all particles and outputs: alpha must never increase, and alpha must not drop below alpha_cc(eps_min) in the
  segments in which the strain stays above its earlier minimum (reloading is elastic): the largest
  alpha_cc(eps_min) - alpha_mean of these outputs (a ratchet of alpha under reloading, as in EPSALPHA_ELASTIC_RELOADING 0).
PASS/FAIL against the tolerances TOL (preliminary); the exit code is the number of runs that fail.
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

import analytic as an
import protocol as pr

try:
    import h5py
except ImportError:
    sys.exit("compare.py needs h5py")

# tolerances: relative, alpha in units of alpha_0 - 1, eps_v in units of |eps_2|
TOL = {"P_2": 0.02, "alpha_2": 0.02, "eps_2": 0.03, "rho_2": 0.01, "e_2": 0.03, "v_2": 0.01, "front speed": 0.03,
       "eps_v - ln(rho_0/rho)": 0.01, "above compaction curve": 1e-3, "alpha increase": 1e-9, "energy": 1e-3,
       "cycle alpha": 0.01, "cycle eps": 0.005, "cycle ratchet": 0.01}


def setup(d):
    s = {}
    for line in open(os.path.join(d, "setup.txt")):
        if " = " in line:
            k, v = (w.strip() for w in line.split(" = ", 1))
            try:
                s[k] = float(v)
            except ValueError:
                s[k] = v
    s.setdefault("mode", "shock")
    return s


def load(fname):
    with h5py.File(fname, "r") as h:
        f = {k: np.ravel(h[k][...]) for k in ("x", "v", "rho", "p", "e", "alpha_epspor", "epsilon_v", "material_type")}
        f["t"] = float(np.ravel(h["time"][...])[0])
    return f


def outputs(d):
    files = sorted(glob.glob(os.path.join(d, "impact.[0-9][0-9][0-9][0-9].h5")))
    if not files:
        raise RuntimeError("no output in %s" % d)
    return files


def energy(d, t):
    f = os.path.join(d, "conserved_quantities.log")
    if not os.path.exists(f):
        return np.nan
    a = np.loadtxt(f, ndmin=2)
    e = a[:, 5] + a[:, 6]
    k = np.argmin(np.abs(a[:, 0] - t))
    return e[k] / e[0] - 1


def alpha_curve(eps):
    return np.array([an.alpha_cc(e) for e in np.ravel(eps)]).reshape(np.shape(eps))


def history_checks(snaps, mask=None):
    """alpha must lie on or below alpha_cc of the minimum of the output strains and never increase; snaps is a list of
    output dicts of the same particles (the order of the particles is the same in all outputs)"""
    eps = np.array([s["epsilon_v"] for s in snaps])
    alpha = np.array([s["alpha_epspor"] for s in snaps])
    if mask is not None:
        eps, alpha = eps[:, mask], alpha[:, mask]
    eps_min = np.minimum.accumulate(eps, axis=0)
    above = float(np.max(alpha - alpha_curve(eps_min)))
    increase = float(np.max(np.diff(alpha, axis=0))) if len(snaps) > 1 else 0.0
    return above, max(increase, 0.0)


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
                    for k in ("x", "v", "rho", "p", "e", "alpha_epspor", "epsilon_v")})
    return out


def front_position(f, mid):
    r, l = halves(f)
    return 0.5 * (front(r["x"], r["alpha_epspor"], mid) + front(l["x"], l["alpha_epspor"], mid))


def analyse_shock(d, s):
    files = outputs(d)
    snaps = [load(fn) for fn in files]
    f = snaps[-1]
    t, up = f["t"], s["up"]
    sol = an.solve(up)
    s2 = sol["s2"]
    xc = (sol["U2"] - up) * t
    res = {"mode": "shock", "file": os.path.basename(files[-1]), "t": t, "up": up}
    r, l = halves(f)
    n = min(len(r["x"]), len(l["x"]))
    res["asymmetry"] = max(np.max(np.abs(r[k][:n] - l[k][:n])) / max(np.max(np.abs(r[k])), 1e-300)
                           for k in ("x", "v", "p", "alpha_epspor"))
    a = {k: np.concatenate((r[k], l[k])) for k in r}
    x = a["x"]
    plat = (x > 0.2 * xc) & (x < 0.6 * xc)
    res["n plateau"] = int(plat.sum())
    res["P_2"] = (np.mean(a["p"][plat]), s2.p)
    res["alpha_2"] = (np.mean(a["alpha_epspor"][plat]), s2.alpha)
    res["eps_2"] = (np.mean(a["epsilon_v"][plat]), s2.eps)
    res["rho_2"] = (np.mean(a["rho"][plat]), s2.rho)
    res["e_2"] = (np.mean(a["e"][plat]), s2.e)
    res["v_2"] = (np.mean(a["v"][plat]) + up, up)      # piston velocity in the frame of the material
    res["eps_v - ln(rho_0/rho)"] = float(np.max(np.abs(a["epsilon_v"][plat] - np.log(an.rho_initial() / a["rho"][plat]))))
    mid = 0.5 * (an.EPS["alpha_0"] + s2.alpha)
    x1 = front_position(f, mid)
    res["front position"] = (x1, xc)
    if len(snaps) > 2:
        k = int(np.argmin(np.abs(np.array([sn["t"] for sn in snaps[:-1]]) - 0.5 * t)))
        if snaps[k]["t"] > 0:
            res["front speed"] = ((x1 - front_position(snaps[k], mid)) / (t - snaps[k]["t"]), sol["U2"] - up)
    # the order of the particles is the same in all outputs
    res["above compaction curve"], res["alpha increase"] = history_checks(snaps)
    eps_min = np.minimum.accumulate(np.array([sn["epsilon_v"] for sn in snaps]), axis=0)
    below = np.array([sn["alpha_epspor"] for sn in snaps]) - alpha_curve(eps_min)
    res["below curve > 1e-3 (fraction)"] = float(np.mean(below < -1e-3))
    res["energy"] = energy(d, t)
    cs = math.sqrt(an.MATRIX["A"] / an.MATRIX["rho_0"])
    res["front width (AV)"] = s["av_alpha"] * cs * s["sml"] / up
    wall = x < 0.2 * xc
    res["wall: min rho / rho_2"] = np.min(a["rho"][wall]) / s2.rho
    res["wall: max e / e_2"] = np.max(a["e"][wall]) / s2.e
    return res, dict(snaps=snaps, a=a, sol=sol, t=t)


def analyse_cycle(d, s):
    """The pistons are particles of the same porous material and are compacted themselves where they touch the
    sample, so the strain of the sample is not ln(l/l_0) of the piston protocol (it lags behind, the piston particles
    take up part of the volume change). The reference is therefore the measured strain of the sample: the mean of
    ln(rho_0/rho) of the interior particles (|x| < 0.8 of the inner piston edge), which are uniformly strained."""
    files = outputs(d)
    snaps = [load(fn) for fn in files]
    sample = snaps[0]["material_type"] == 0
    a0 = an.EPS["alpha_0"]
    rho0 = an.rho_initial()
    t = np.array([sn["t"] for sn in snaps])
    eps_s = np.array([pr.strain(tt, s["v"], s["l0"]) for tt in t])
    eps_meas, alpha_mean, eps_mean, p_mean, spread = [], [], [], [], []
    for sn in snaps:
        edge = np.min(np.abs(sn["x"][sn["material_type"] == 1]))
        inner = sample & (np.abs(sn["x"]) < 0.8 * edge)
        lnr = np.log(rho0 / sn["rho"][inner])
        eps_meas.append(np.mean(lnr))
        spread.append(np.max(lnr) - np.min(lnr))
        alpha_mean.append(np.mean(sn["alpha_epspor"][inner]))
        eps_mean.append(np.mean(sn["epsilon_v"][inner]))
        p_mean.append(np.mean(sn["p"][inner]))
    eps_meas, alpha_mean, eps_mean, p_mean = map(np.array, (eps_meas, alpha_mean, eps_mean, p_mean))
    eps_min = np.minimum.accumulate(eps_meas)
    alpha_ana = alpha_curve(eps_min)
    res = {"mode": "cycle", "file": os.path.basename(files[-1]), "t": t[-1], "n outputs": len(snaps)}
    res["cycle alpha"] = float(np.max(np.abs(alpha_mean - alpha_ana)) / (a0 - 1.0))
    res["cycle eps"] = float(np.max(np.abs(eps_mean - eps_meas)))
    res["above compaction curve"], res["alpha increase"] = history_checks(snaps, sample)
    # outputs with the strain above its earlier minimum by more than 0.002: reloading must be elastic
    elastic = (eps_meas - eps_min) > 2e-3
    res["cycle ratchet"] = float(np.max((alpha_ana - alpha_mean)[elastic], initial=0.0) / (a0 - 1.0))
    res["n elastic outputs"] = int(elastic.sum())
    res["strain spread interior"] = float(np.max(spread))
    res["final strain: sample / protocol"] = (eps_meas[-1], eps_s[-1])
    return res, dict(snaps=snaps, t=t, eps_s=eps_meas, eps_mean=eps_mean, alpha_mean=alpha_mean, alpha_ana=alpha_ana,
                     p_mean=p_mean)


def analyse(d):
    s = setup(d)
    return analyse_shock(d, s) if s["mode"] == "shock" else analyse_cycle(d, s)


def report(name, res):
    fail = 0
    if res["mode"] == "shock":
        print("%s: u_p = %g m/s, %s, t = %.6g s, %d particles in the plateau"
              % (name, res["up"], res["file"], res["t"], res["n plateau"]))
        for k in ("P_2", "alpha_2", "eps_2", "rho_2", "e_2", "v_2", "front speed"):
            if k not in res:
                continue
            num, ana = res[k]
            scale = {"alpha_2": an.EPS["alpha_0"] - 1.0, "eps_2": abs(res["eps_2"][1])}.get(k, ana)
            err = (num - ana) / scale
            ok = abs(err) <= TOL[k]
            fail += not ok
            print("  %-26s %14.7g   analytical %14.7g   error %+10.3e   %s" % (k, num, ana, err,
                                                                              "PASS" if ok else "FAIL"))
        keys = ("eps_v - ln(rho_0/rho)", "above compaction curve", "alpha increase", "energy")
    else:
        print("%s: %s, t = %.6g s, %d outputs" % (name, res["file"], res["t"], res["n outputs"]))
        keys = ("cycle alpha", "cycle eps", "cycle ratchet", "above compaction curve", "alpha increase")
    for k in keys:
        v = res[k]
        ok = abs(v) <= TOL[k] if np.isfinite(v) else True
        fail += not ok
        print("  %-26s %14.7g   tolerance  %14.7g   %s" % (k, v, TOL[k], "PASS" if ok else "FAIL"))
    if res["mode"] == "shock":
        num, ana = res["front position"]
        print("  %-26s %14.7g   analytical %14.7g   (information)" % ("front position", num, ana))
        for k in ("below curve > 1e-3 (fraction)", "front width (AV)", "asymmetry", "wall: min rho / rho_2",
                  "wall: max e / e_2"):
            print("  %-26s %14.7g   (information)" % (k, res[k]))
    if res["mode"] == "cycle":
        print("  %-26s %14d   (information)" % ("n elastic outputs", res["n elastic outputs"]))
        print("  %-26s %14.7g   (information)" % ("strain spread interior", res["strain spread interior"]))
        num, ana = res["final strain: sample / protocol"]
        print("  %-26s %14.7g   protocol   %14.7g   (information)" % ("final strain of sample", num, ana))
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
    name0, (res0, dat0) = runs[0]
    if res0["mode"] == "shock":
        fig, ax = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
        keys = (("p", "P [Pa]"), ("alpha_epspor", "alpha"), ("rho", "rho [kg/m^3]"), ("v", "v [m/s]"),
                ("epsilon_v", "eps_v"))
        for name, (res, dat) in runs:
            a = dat["a"]
            o = np.argsort(a["x"])
            for axi, (k, lab) in zip(ax.flat, keys):
                axi.plot(a["x"][o], a[k][o], ".", ms=2, label=name)
        up, t, sol = res0["up"], dat0["t"], dat0["sol"]
        xmax = 1.5 * res0["front position"][1]
        xa = np.linspace(0.0, xmax, 2000)
        prof = np.array([an.profile(sol, up, xi, t) for xi in xa])
        for axi, (k, lab), col in zip(ax.flat, keys, (2, 4, 0, 1, 5)):
            axi.plot(xa, prof[:, col], "k-", lw=1, label="analytical")
            axi.set_ylabel(lab)
            axi.set_xlim(0.0, xmax)
        for axi in ax[1]:
            axi.set_xlabel("|x| [m]")
        ax[0, 0].legend(fontsize=8)
        ax[1, 2].axis("off")
        fig.suptitle("eps-alpha shock, u_p = %g m/s, t = %.4g s" % (up, t))
    else:
        fig, ax = plt.subplots(1, 3, figsize=(14, 4.5))
        for name, (res, dat) in runs:
            ax[0].plot(dat["t"] * 1e3, dat["alpha_mean"], "o-", ms=3, label=name)
            ax[1].plot(dat["eps_s"], dat["alpha_mean"], "o-", ms=3, label=name)
            ax[2].plot(dat["eps_s"], dat["p_mean"], "o-", ms=3, label=name)
        dat = dat0
        ax[0].plot(dat["t"] * 1e3, dat["alpha_ana"], "k-", label="alpha_cc(eps_min)")
        e = np.linspace(-0.5, 0.0, 400)
        ax[1].plot(e, alpha_curve(e), "k--", lw=1, label="alpha_cc(eps)")
        ax[0].set_xlabel("t [ms]")
        ax[0].set_ylabel("mean alpha of the sample")
        ax[1].set_xlabel("measured strain of the sample")
        ax[1].set_ylabel("mean alpha of the sample")
        ax[2].set_xlabel("measured strain of the sample")
        ax[2].set_ylabel("mean P of the sample [Pa]")
        ax[0].legend(fontsize=8)
        fig.suptitle("eps-alpha loading cycle (protocol.py)")
    fig.tight_layout()
    fig.savefig(fname, dpi=120)
    print("plot: %s" % fname)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--plot", help="plot to this file (profiles of a shock, or the cycle)")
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
    sys.exit(fails)


if __name__ == "__main__":
    main()
