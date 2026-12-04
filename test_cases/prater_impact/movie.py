#!/usr/bin/env python3
"""
Movie of test_cases/prater_impact (run/impact.NNNN.h5), two panels per frame:
    left   3D cutaway of the half y >= 0, seen obliquely from the cut: the cut face (0 <= y < 2 dx), the top surface
           with rim and crater wall (particles less than 3 dx below the free surface of their column, approximately)
           and everything above z = 0
    right  x-z slice |y - y0| < dx/2, y0 the lattice layer of the target closest to y = 0 in the first output
           (the layers lie at y = 0 or y = +-dx/2, depending on res)
Target coloured by density, diverging around rho0 (compression red, expansion blue, undisturbed light grey, range
--rho-range), or by --quantity (plasma, 1st to 99th percentile of the last output); projectile material in green.
Frames are piped to ffmpeg (H.264, yuv420p). Needs h5py, matplotlib, ffmpeg.

usage: ./movie.py [--rundir run] [--out prater_impact.mp4] [--quantity rho|p|e|...] [--rho-range 0.2] [--every 1]
                  [--stride 1] [--zoom 2.5]
"""
import argparse
import glob
import os
import subprocess

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize

PROJ = "#2bd95b"   # projectile material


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rundir", default="run")
    ap.add_argument("--out", default="prater_impact.mp4")
    ap.add_argument("--quantity", default="rho", help="HDF5 dataset for the colour (default rho)")
    ap.add_argument("--every", type=int, default=1, help="use every n-th output")
    ap.add_argument("--stride", type=int, default=1, help="plot every n-th particle in the 3D panel")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--rho-range", type=float, default=0.2,
                    help="colour range of the density: rho0 (1 +- rho-range), clipped beyond")
    ap.add_argument("--zoom", type=float, default=2.5, help="half width of the view in cm")
    a = ap.parse_args()

    s = read_setup(a.rundir)
    dx = s["dx"]
    L = a.zoom / 100
    fs = sorted(glob.glob(os.path.join(a.rundir, "impact.[0-9][0-9][0-9][0-9].h5")))[::a.every]
    if not fs:
        raise SystemExit("no output in %s/" % a.rundir)
    with h5py.File(fs[0], "r") as f:
        y = f["x"][:, 1]
    y0 = y[np.argmin(np.abs(y))]
    with h5py.File(fs[-1], "r") as f:
        q = f[a.quantity][...]
    if a.quantity == "rho":
        # diverging around the reference density: compression red, expansion blue, undisturbed light grey
        r0 = s["rho0"]
        norm = TwoSlopeNorm(vmin=(1 - a.rho_range) * r0, vcenter=r0, vmax=(1 + a.rho_range) * r0)
        cmap = "RdBu_r"
    else:
        vmin, vmax = np.percentile(q, [1, 99])
        norm = Normalize(vmin=vmin, vmax=vmax)
        cmap = "plasma"

    w, h, dpi = 1600, 800, 100
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(a.fps),
                           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", a.out],
                          stdin=subprocess.PIPE)
    for n, fn in enumerate(fs):
        with h5py.File(fn, "r") as f:
            x = f["x"][...]
            mt = f["material_type"][...]
            c = f[a.quantity][...]
            t = float(f["time"][0])
        ok = mt >= 0
        x, mt, c = x[ok], mt[ok], c[ok]
        fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="black")

        ax = fig.add_axes((0.0, 0.0, 0.5, 0.95), projection="3d", facecolor="black")
        sel = (x[:, 1] >= 0) & (np.abs(x[:, 0]) < L) & (x[:, 1] < L) & (x[:, 2] > -L) & (x[:, 2] < L)
        # surface particles: highest particles of columns of size 1.5 dx, minus 3 dx
        ix = np.floor(x[:, 0] / (1.5 * dx)).astype(int)
        iy = np.floor(x[:, 1] / (1.5 * dx)).astype(int)
        key = (ix + 100000) * 200001 + (iy + 100000)
        top = np.full(len(x), -np.inf)
        u, inv = np.unique(key, return_inverse=True)
        zt = np.full(len(u), -np.inf)
        np.maximum.at(zt, inv, x[:, 2])
        top = zt[inv]
        sel &= (x[:, 1] < 2 * dx) | (x[:, 2] > top - 3 * dx) | (x[:, 2] > 0)
        sel &= (np.arange(len(x)) % a.stride == 0) | (mt == 1)
        tg = sel & (mt == 0)
        pr = sel & (mt == 1)
        ax.scatter(x[tg, 0] * 100, x[tg, 1] * 100, x[tg, 2] * 100, c=c[tg], cmap=cmap, norm=norm,
                   s=1.5, linewidths=0, depthshade=False)
        ax.scatter(x[pr, 0] * 100, x[pr, 1] * 100, x[pr, 2] * 100, c=PROJ, s=4, linewidths=0, depthshade=False)
        ax.set_xlim(-a.zoom, a.zoom)
        ax.set_ylim(0, 2 * a.zoom)
        ax.set_zlim(-a.zoom, a.zoom)
        ax.set_box_aspect((2, 2, 2), zoom=1.2)
        ax.view_init(elev=20, azim=-70)
        ax.set_axis_off()

        ax2 = fig.add_axes((0.56, 0.1, 0.36, 0.78), facecolor="black")
        sl = np.abs(x[:, 1] - y0) < 0.5 * dx
        im = ax2.scatter(x[sl & (mt == 0), 0] * 100, x[sl & (mt == 0), 2] * 100, c=c[sl & (mt == 0)], cmap=cmap,
                         norm=norm, s=5, linewidths=0)
        ax2.scatter(x[sl & (mt == 1), 0] * 100, x[sl & (mt == 1), 2] * 100, c=PROJ, s=8, linewidths=0)
        ax2.axhline(0, color="0.5", lw=0.6, ls=":")
        ax2.set_xlim(-a.zoom, a.zoom)
        ax2.set_ylim(-a.zoom, a.zoom)
        ax2.set_aspect("equal")
        ax2.tick_params(colors="0.8")
        for sp in ax2.spines.values():
            sp.set_color("0.5")
        ax2.set_xlabel("x [cm]", color="0.8")
        ax2.set_ylabel("z [cm]", color="0.8")
        cb = fig.colorbar(im, cax=fig.add_axes((0.93, 0.1, 0.012, 0.78)), extend="both")
        cb.set_label("density [kg/m$^3$]" if a.quantity == "rho" else a.quantity, color="0.8")
        cb.ax.tick_params(colors="0.8")
        fig.suptitle("Prater impact, res %g, t = %.2f us" % (s["res"], t * 1e6), color="white")
        fig.savefig(ff.stdin, format="png", facecolor="black")
        plt.close(fig)
        print("\r%d/%d" % (n + 1, len(fs)), end="", flush=True)
    ff.stdin.close()
    ff.wait()
    print("\nwrote %s" % a.out)


if __name__ == "__main__":
    main()
