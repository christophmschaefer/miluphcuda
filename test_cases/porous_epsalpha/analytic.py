#!/usr/bin/env python3
"""Analytical solution of the eps-alpha porous shock test: a piston that moves with u_p into porous material at rest.

eps-alpha model (Wuennemann et al. 2006, Icarus 180, 514) with the Tillotson matrix EOS of miluphcuda (src/pressure.cu,
EOS type 11, EPSALPHA_POROSITY, no strength):
    P = P_s(alpha rho, e) / alpha,    alpha = alpha_cc(eps_min),    eps_v = ln(rho_ref / rho),
with the compaction curve alpha_cc(eps) of include/epsalpha.h and eps_min the minimum of the volumetric strain over
the history of the material (compaction is irreversible). The strain follows from the continuity equation, d eps_v/dt =
div v = -(1/rho) d rho/dt, so that a particle that was compressed from the initial state (rho_0 = rho_s0/alpha_0, eps_v
= 0) to the density rho has eps_v = ln(rho_0/rho).

Since eps_e = 0, the material compacts under any compression: there is no elastic limit and no elastic precursor,
and a piston with u_p > 0 drives a single compaction shock from the initial state (P = 0, e = 0, alpha = alpha_0) to
state 2 with
    rho_0 U = rho_2 (U - u_p),   P_2 = rho_0 U u_p,   e_2 = u_p^2 / 2,   alpha_2 = alpha_cc(ln(rho_0/rho_2)),
and P_2 = P_s(alpha_2 rho_2, e_2)/alpha_2. The unknown is rho_2 (first root of this equation above rho_0). The compaction
wave is a single steady shock only if its Hugoniot lies below the Rayleigh line between state 0 and state 2; this is
checked (otherwise the wave is a ramp and there is no such simple solution).

Material (--material): dart, the Tillotson matrix of the DART runs (as ../porous_shock/analytic.py) with alpha_0 =
1.818182 (45 % porosity) and the parameters of Wuennemann et al. (2006) for porous basalt, kappa = 0.9, eps_e = 0,
eps_x = -0.4; eps_c follows from the continuity of the slope at eps_x (as in src/config_parameter.cu).

Usage: analytic.py [--up 40]                        prints the states and the shock speed
       analytic.py --hugoniot 20 50 100 200 500     prints P_2 and U_2 for these piston velocities
"""
import argparse
import importlib.util
import math
import os

# the Tillotson EOS and the root finder of the p-alpha test (a module of the same name, hence loaded by path)
_spec = importlib.util.spec_from_file_location(
    "porous_shock_analytic", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "porous_shock", "analytic.py"))
pa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pa)

MATRIX = pa.MATERIALS["dart"][0]
EPS = dict(alpha_0=1.818182, kappa=0.9, eps_e=0.0, eps_x=-0.4)


def alpha_x(c=None):
    c = c or EPS
    return c["alpha_0"] * math.exp(c["kappa"] * (c["eps_x"] - c["eps_e"]))


def eps_c(c=None):
    """strain of full compaction for the continuous slope of alpha_cc at eps_x"""
    c = c or EPS
    ax = alpha_x(c)
    return c["eps_x"] + 2.0 * (1.0 - ax) / (c["kappa"] * ax)


def alpha_cc(eps, c=None):
    """alpha_cc(eps) as epsalpha_crushcurve() in include/epsalpha.h"""
    c = c or EPS
    if eps >= c["eps_e"]:
        return c["alpha_0"]
    ax, ec = alpha_x(c), eps_c(c)
    if eps >= c["eps_x"]:
        return c["alpha_0"] * math.exp(c["kappa"] * (eps - c["eps_e"]))
    if eps > ec:
        return 1.0 + (ax - 1.0) * ((ec - eps) / (ec - c["eps_x"])) ** 2
    return 1.0


def rho_initial(c=None):
    c = c or EPS
    return MATRIX["rho_0"] / c["alpha_0"]


def pressure(rho, e, alpha):
    return pa.tillotson(alpha * rho, e) / alpha


class State:
    def __init__(self, rho, u, p, e, alpha, eps):
        self.rho, self.u, self.p, self.e, self.alpha, self.eps = rho, u, p, e, alpha, eps

    def __repr__(self):
        return "rho = %.8g kg/m^3, u = %.8g m/s, P = %.8g Pa, e = %.8g J/kg, alpha = %.8g, eps_v = %.8g" % (
            self.rho, self.u, self.p, self.e, self.alpha, self.eps)


def shock_residual(rho, up):
    """P_Tillotson(rho, e_2, alpha_cc) - P_RH for the density rho behind a shock of the piston velocity up"""
    rho0 = rho_initial()
    U = rho * up / (rho - rho0)
    return pressure(rho, 0.5 * up * up, alpha_cc(math.log(rho0 / rho))) - rho0 * U * up


def solve(up):
    """State 0 and 2 and the shock speed U (frame of the material at rest) for the piston velocity up"""
    rho0 = rho_initial()
    s0 = State(rho0, 0.0, 0.0, 0.0, EPS["alpha_0"], 0.0)
    # first sign change of the residual (negative at rho -> rho_0 where P_RH diverges), scanned on a geometric grid
    lo, flo = rho0 * (1.0 + 1e-9), None
    flo = shock_residual(lo, up)
    hi, fhi = None, None
    rho = lo
    while rho < 1.6 * MATRIX["rho_0"]:
        rho_next = rho0 + (rho - rho0) * 1.02 + 1e-9 * rho0
        f = shock_residual(rho_next, up)
        if flo < 0.0 <= f:
            hi, fhi = rho_next, f
            lo = rho
            break
        rho, flo = rho_next, f
    if hi is None:
        raise ValueError("no compaction shock for u_p = %g m/s" % up)
    rho2 = pa.bisect(lambda r: shock_residual(r, up), lo, hi)
    U = rho2 * up / (rho2 - rho0)
    s2 = State(rho2, up, rho0 * U * up, 0.5 * up * up, alpha_cc(math.log(rho0 / rho2)), math.log(rho0 / rho2))
    check_single_shock(s2, U)
    return dict(s0=s0, s2=s2, U2=U)


def hugoniot_pressure(rho):
    """pressure on the Hugoniot of state 0 at the density rho (e = P/2 (1/rho_0 - 1/rho), alpha_cc(ln(rho_0/rho)))"""
    rho0 = rho_initial()
    alpha = alpha_cc(math.log(rho0 / rho))

    def g(p):
        return pressure(rho, 0.5 * p * (1.0 / rho0 - 1.0 / rho), alpha) - p
    return pa.bisect(g, 0.0, 1e13)


def check_single_shock(s2, U, n=200):
    """Raise if the Hugoniot lies above the Rayleigh line from state 0 to state 2 for a density between them."""
    rho0 = rho_initial()
    j2 = s2.p / (1.0 / rho0 - 1.0 / s2.rho)
    worst = 0.0
    for k in range(1, n):
        rho = rho0 + (s2.rho - rho0) * k / n
        p_rayleigh = j2 * (1.0 / rho0 - 1.0 / rho)
        worst = min(worst, (p_rayleigh - hugoniot_pressure(rho)) / s2.p)
    if worst < -1e-9:
        raise ValueError("the compaction wave for u_p = %g m/s is not a single shock (Hugoniot above the Rayleigh line "
                         "by %.3g of P_2)" % (s2.u, -worst))


def profile(sol, up, x, t):
    """Fields at position x > 0 and time t for the right half of the symmetric collision (contact plane at x = 0,
    material initially moving with -up): returns rho, v, P, e, alpha, eps_v."""
    s0, s2 = sol["s0"], sol["s2"]
    s = s2 if x <= (sol["U2"] - up) * t else s0
    return s.rho, s.u - up, s.p, s.e, s.alpha, s.eps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--up", type=float, default=40.0, help="piston velocity [m/s]")
    ap.add_argument("--hugoniot", type=float, nargs="+", help="piston velocities for a table of P_2 and U_2")
    a = ap.parse_args()
    print("eps-alpha: alpha_0 = %g, kappa = %g, eps_e = %g, eps_x = %g, alpha_x = %.8g, eps_c = %.8g"
          % (EPS["alpha_0"], EPS["kappa"], EPS["eps_e"], EPS["eps_x"], alpha_x(), eps_c()))
    if a.hugoniot:
        print("# u_p [m/s], P_2 [Pa], U_2 [m/s], alpha_2, eps_v, rho_2 [kg/m^3], e_2 [J/kg]")
        for up in a.hugoniot:
            try:
                sol = solve(up)
            except ValueError as err:
                print("%10.6g  %s" % (up, err))
                continue
            s2 = sol["s2"]
            print("%10.6g %14.8g %12.8g %10.6g %10.6g %12.8g %12.8g" % (up, s2.p, sol["U2"], s2.alpha, s2.eps, s2.rho,
                                                                        s2.e))
        return
    sol = solve(a.up)
    print("piston velocity %g m/s, frame of the material at rest" % a.up)
    print("state 0:", sol["s0"])
    print("state 2:", sol["s2"])
    print("compaction shock speed U_2 = %.8g m/s (front in the lab frame: %.8g m/s), matrix sound speed %.8g m/s"
          % (sol["U2"], sol["U2"] - a.up, math.sqrt(MATRIX["A"] / MATRIX["rho_0"])))


if __name__ == "__main__":
    main()
