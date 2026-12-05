#!/usr/bin/env python3

"""
Initial conditions for the viscously spreading ring (Speith & Kley 2003) in 2D.

The surface density is the analytic solution of Lynden-Bell & Pringle (1974) for a ring of mass M at R0 around a
central mass, with constant kinematic viscosity nu,

    Sigma(x, tau) = M / (pi R0^2) tau^-1 x^-1/4 exp(-(1 + x^2)/tau) I_1/4(2x/tau),  x = R/R0,  tau = 12 nu t / R0^2,

taken at tau0 > 0 (at tau = 0 it is a delta ring). The particles are placed on concentric rings with the spacing dr,
their mass is Sigma times their area. The velocity is Keplerian around the central mass, plus the radial velocity of
the analytic solution, v_R = -3 nu / (Sigma sqrt(R)) d(Sigma sqrt(R))/dR (switch off with --no_vr).

Units are SI, R0 = 1 Rsun. GM of the central mass is the one in boundary.cu, nu the one in
material_viscously_spreading_ring.cfg. The pressure is zero (polytropic_K = 0) and there is no self-gravity, so the
total mass M only scales the density.

Input file format (check with ./miluphcuda -Y): x y vx vy mass material-type

With --analytic t1 t2 ..., the analytic Sigma(R) at the simulation times t1, t2, ... (t = 0 is the initial state at
tau0) is written to sigma_analytic.txt for the comparison with the output files.
"""

import argparse
import sys

import numpy as np
from scipy.special import ive

RSUN = 6.955e8              # m, sml = 62595000 = 0.09 Rsun in the material config
GM = 1.327474512e20         # m^3/s^2, central star in boundary.cu
NU = 1.45116074999999981e10 # m^2/s, 3e-8 Rsun^2/s, material config


def sigma(R, tau, M, R0):
    """analytic surface density; ive(n, z) = I_n(z) exp(-z), so exp(-(1 + x^2)/tau) I(2x/tau) = exp(-(1 - x)^2/tau) ive"""
    x = R / R0
    return M / (np.pi * R0**2) / tau * x**-0.25 * np.exp(-(1.0 - x)**2 / tau) * ive(0.25, 2.0 * x / tau)


def radial_velocity(R, tau, M, R0):
    dR = 1e-6 * R0
    f = lambda r: sigma(r, tau, M, R0) * np.sqrt(r)
    return -3.0 * NU / f(R) * (f(R + dR) - f(R - dR)) / (2.0 * dR)


def main():
    parser = argparse.ArgumentParser(description="initial conditions for the viscously spreading ring")
    parser.add_argument("--tau0", type=float, default=0.018, help="dimensionless start time tau0 = 12 nu t0 / R0^2 [0.018]")
    parser.add_argument("--dr", type=float, default=0.03, help="particle spacing in units of R0 [0.03], sml is 0.09 R0")
    parser.add_argument("--cut", type=float, default=1e-3,
                        help="no particles where Sigma < cut * max(Sigma) [1e-3]")
    parser.add_argument("--mass", type=float, default=1e24, help="total mass of the ring in kg [1e24]")
    parser.add_argument("--no_vr", action="store_true", help="start without the radial velocity of the analytic solution")
    parser.add_argument("-o", "--output", default="viscous_ring.0000", help="output file [viscous_ring.0000]")
    parser.add_argument("--analytic", type=float, nargs="+", metavar="t",
                        help="write the analytic Sigma(R) at these simulation times to sigma_analytic.txt")
    args = parser.parse_args()

    R0 = RSUN
    dr = args.dr * R0
    tau0 = args.tau0

    # radial range of the rings
    Rgrid = np.linspace(0.05 * R0, 3.0 * R0, 100000)
    sgrid = sigma(Rgrid, tau0, args.mass, R0)
    inside = Rgrid[sgrid >= args.cut * sgrid.max()]
    Rmin, Rmax = inside[0], inside[-1]
    nrings = int(np.ceil((Rmax - Rmin) / dr))
    Rmin = 0.5 * (Rmin + Rmax) - 0.5 * nrings * dr

    lines = []
    mtot = 0.0
    for j in range(nrings):
        R = Rmin + (j + 0.5) * dr
        n = max(1, int(round(2.0 * np.pi * R / dr)))
        m = sigma(R, tau0, args.mass, R0) * 2.0 * np.pi * R * dr / n
        vphi = np.sqrt(GM / R)
        vR = 0.0 if args.no_vr else radial_velocity(R, tau0, args.mass, R0)
        phi = 2.0 * np.pi * (np.arange(n) + 0.5 * (j % 2)) / n
        c, s = np.cos(phi), np.sin(phi)
        for k in range(n):
            lines.append("%.17e %.17e %.17e %.17e %.17e 0\n"
                         % (R * c[k], R * s[k], vR * c[k] - vphi * s[k], vR * s[k] + vphi * c[k], m))
        mtot += n * m

    with open(args.output, "w") as f:
        f.writelines(lines)

    torb = 2.0 * np.pi * np.sqrt(R0**3 / GM)
    tvisc = R0**2 / (12.0 * NU)
    print("wrote %d particles in %d rings between %.3f and %.3f R0 to %s"
          % (len(lines), nrings, Rmin / R0, (Rmin + nrings * dr) / R0, args.output))
    print("tau0 = %g, total mass %.6e kg (%.4f of M)" % (tau0, mtot, mtot / args.mass))
    print("orbital period at R0: %.4e s, R0^2/(12 nu): %.4e s, i.e. tau = tau0 + t / %.4e s" % (torb, tvisc, tvisc))

    if args.analytic:
        R = np.linspace(0.05 * R0, 3.0 * R0, 2000)
        cols = [R / R0] + [sigma(R, tau0 + t / tvisc, args.mass, R0) for t in args.analytic]
        header = "R/R0 " + " ".join("Sigma(t=%g s, tau=%g)" % (t, tau0 + t / tvisc) for t in args.analytic)
        np.savetxt("sigma_analytic.txt", np.column_stack(cols), header=header)
        print("wrote sigma_analytic.txt")


if __name__ == "__main__":
    sys.exit(main())
