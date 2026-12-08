#!/usr/bin/env python3
"""Analytical solution of the porous shock test: a piston that moves with u_p into porous material at rest.

p-alpha model (Herrmann 1969, Jutzi et al. 2008) with the Tillotson matrix EOS and crush curve style 0 or 1 of
miluphcuda (src/pressure.cu: tillotson_eos(), crushcurve_alpha()), [dalpha/dP]_elastic = 0, no strength:
    P = P_s(alpha rho, e) / alpha,   alpha = alpha_cc(P_max) on loading (crush curve), constant below p_e.

With [dalpha/dP]_elastic = 0, the porous material at alpha_0 is elastic with the sound speed of the matrix,
c_e^2 = dP/drho|_alpha = dP_s/drho_s, up to p_e. A piston pressure above p_e therefore gives two waves:
  0 -> 1  elastic precursor with P_1 = p_e at speed U_1, alpha = alpha_0,
  1 -> 2  compaction shock with P_2 > p_e at speed U_2 < U_1, alpha_2 = alpha_cc(P_2), u_2 = u_p,
each a steady shock with the Rankine-Hugoniot conditions
  rho_a (U - u_a) = rho_b (U - u_b),   P_b - P_a = rho_a (U - u_a)(u_b - u_a),
  e_b - e_a = (P_a + P_b)/2 (1/rho_a - 1/rho_b).
If U_2 >= U_1 the compaction shock overruns the precursor (single shock 0 -> 2). The compaction wave is a single
steady shock only if its Hugoniot lies below the Rayleigh line between P_1 and P_2; this is checked (otherwise the
wave is a ramp and there is no such simple solution).

Materials (--material): dart, the matrix of the DART runs (material_seg1.cfg, segment A); pumice, the porous pumice of
Jutzi et al. (2009), Tables 1 and 2: crush curve fitted to the measurement of Nakamura and Hiraoka, Tillotson
parameters of basalt with the matrix density of pumice.

Usage: analytic.py [--material dart] [--up 40]   prints the states and wave speeds (frame of the material at rest)
       analytic.py --material pumice --hugoniot 50 100 200   prints P_2 and U_2 for these piston velocities
"""
import argparse
import math

MATERIALS = {
    # matrix of the DART runs (Raducan et al. 2026, Table A.1), Tillotson; crush curve style 1 with p_t = p_s and
    # alpha_t = 1, i.e. the quadratic curve from p_e to p_s
    "dart": (dict(rho_0=3200.0, A=35.9e9, B=35.9e9, E_0=4.87e8, E_iv=4.72e6, E_cv=1.82e7, a=0.5, b=1.5, alpha=5.0,
                  beta=5.0),
             dict(style=1, p_e=1e6, p_t=2e7, p_s=2e7, alpha_0=1.818182, alpha_e=1.818182, alpha_t=1.0, n1=2.0,
                  n2=2.0)),
    # pumice, Jutzi et al. (2009), Table 2 (Tillotson, basalt parameters with the matrix density of pumice) and
    # Table 1 (crush curve, Eq. 4 = Jutzi et al. 2008, Eq. 21 = style 1; the 2008 paper has p_t = 6.8e9 dyn/cm^2 > p_s,
    # a typo)
    "pumice": (dict(rho_0=2327.0, A=2.67e10, B=2.67e10, E_0=4.87e8, E_iv=4.72e6, E_cv=1.82e7, a=0.5, b=1.5,
                    alpha=5.0, beta=5.0),
               dict(style=1, p_e=1e6, p_t=6.8e7, p_s=2.13e8, alpha_0=4.64, alpha_e=4.64, alpha_t=1.90, n1=12.0,
                    n2=3.0)),
}
MATRIX, CRUSH = MATERIALS["dart"]


def set_material(name):
    """select the material for all functions of this module"""
    global MATRIX, CRUSH
    MATRIX, CRUSH = MATERIALS[name]


def tillotson(rho, e, m=None):
    """Pressure of the matrix as tillotson_eos() in src/pressure.cu (rho_limit = 0, no ideal gas)."""
    m = m or MATRIX
    eta = rho / m["rho_0"]
    mu = eta - 1.0
    x = e / (m["E_0"] * eta * eta)
    p_c = (m["a"] + m["b"] / (x + 1.0)) * rho * e + m["A"] * mu + m["B"] * mu * mu
    if e <= m["E_iv"] or eta >= 1.0:
        return p_c
    z = m["rho_0"] / rho - 1.0
    p_e = m["a"] * rho * e + (m["b"] * rho * e / (x + 1.0) + m["A"] * mu * math.exp(-m["beta"] * z)) \
        * math.exp(-m["alpha"] * z * z)
    if e >= m["E_cv"]:
        return p_e
    w = (e - m["E_iv"]) / (m["E_cv"] - m["E_iv"])
    return (1.0 - w) * p_c + w * p_e


def crushcurve_alpha(p, c=None):
    """alpha_cc(P) as crushcurve_alpha() in src/pressure.cu, styles 0 and 1."""
    c = c or CRUSH
    if p <= c["p_e"]:
        return c["alpha_0"]
    if p >= c["p_s"]:
        return 1.0
    if c["style"] == 0:
        return 1.0 + (c["alpha_0"] - 1.0) * (c["p_s"] - p) ** 2 / (c["p_s"] - c["p_e"]) ** 2
    scale = (c["alpha_0"] - 1.0) / (c["alpha_e"] - 1.0)
    alpha = 1.0 + scale * (c["alpha_t"] - 1.0) * ((c["p_s"] - p) / (c["p_s"] - c["p_e"])) ** c["n2"]
    if p < c["p_t"]:
        alpha += scale * (c["alpha_e"] - c["alpha_t"]) * ((c["p_t"] - p) / (c["p_t"] - c["p_e"])) ** c["n1"]
    return alpha


def pressure(rho, e, alpha):
    return tillotson(alpha * rho, e) / alpha


def bisect(f, lo, hi, tol=1e-14, maxiter=300):
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        raise ValueError("no sign change in [%g, %g]: %g %g" % (lo, hi, flo, fhi))
    for _ in range(maxiter):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm == 0 or (hi - lo) <= tol * abs(mid):
            return mid
        if (fm > 0) == (fhi > 0):
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


class State:
    def __init__(self, rho, u, p, e, alpha):
        self.rho, self.u, self.p, self.e, self.alpha = rho, u, p, e, alpha

    def __repr__(self):
        return "rho = %.8g kg/m^3, u = %.8g m/s, P = %.8g Pa, e = %.8g J/kg, alpha = %.8g" % (
            self.rho, self.u, self.p, self.e, self.alpha)


def hugoniot(a, p, alpha):
    """State b on the Hugoniot of state a with pressure p and distention alpha, and the shock speed."""
    def f(rho):
        e = a.e + 0.5 * (a.p + p) * (1.0 / a.rho - 1.0 / rho)
        return pressure(rho, e, alpha) - p
    # rho_b between a.rho (no compression, P <= P_a for alpha <= alpha_a) and the matrix density 1.5 rho_0
    rho = bisect(f, a.rho, 1.5 * MATRIX["rho_0"] / alpha)
    e = a.e + 0.5 * (a.p + p) * (1.0 / a.rho - 1.0 / rho)
    du = math.sqrt((p - a.p) * (1.0 / a.rho - 1.0 / rho))
    b = State(rho, a.u + du, p, e, alpha)
    U = (b.rho * b.u - a.rho * a.u) / (b.rho - a.rho)
    return b, U


def solve(up, c=None):
    """States 0, 1, 2 and wave speeds U_1 (precursor, None if absent), U_2 for the piston velocity up."""
    c = c or CRUSH
    s0 = State(MATRIX["rho_0"] / c["alpha_0"], 0.0, 0.0, 0.0, c["alpha_0"])
    s1, U1 = hugoniot(s0, c["p_e"], c["alpha_0"])
    if up <= s1.u:
        # elastic wave only
        p = bisect(lambda p: hugoniot(s0, p, c["alpha_0"])[0].u - up, 1e-6 * c["p_e"], c["p_e"])
        s2, U2 = hugoniot(s0, p, c["alpha_0"])
        return dict(s0=s0, s1=None, U1=None, s2=s2, U2=U2, two_waves=False)

    def u2(p, a):
        return hugoniot(a, p, crushcurve_alpha(p, c))[0].u - up
    two = True
    phi = 2.0 * c["p_s"]
    while u2(phi, s1) < 0:
        phi *= 2.0
    p2 = bisect(lambda p: u2(p, s1), c["p_e"] * (1.0 + 1e-9), phi)
    s2, U2 = hugoniot(s1, p2, crushcurve_alpha(p2, c))
    if U2 >= U1:
        # the compaction shock overruns the precursor: single shock from state 0
        two = False
        p2 = bisect(lambda p: u2(p, s0), c["p_e"] * (1.0 + 1e-9), phi)
        s2, U2 = hugoniot(s0, p2, crushcurve_alpha(p2, c))
    a = s1 if two else s0
    check_single_shock(a, s2, c)
    return dict(s0=s0, s1=s1 if two else None, U1=U1 if two else None, s2=s2, U2=U2, two_waves=two)


def check_single_shock(a, b, c, n=200):
    """Raise if the Hugoniot from a lies above the Rayleigh line from a to b anywhere between a.p and b.p."""
    j2 = (b.p - a.p) / (1.0 / a.rho - 1.0 / b.rho)
    worst = 0.0
    for k in range(1, n):
        p = a.p + (b.p - a.p) * k / n
        h, _ = hugoniot(a, p, crushcurve_alpha(p, c))
        p_rayleigh = a.p + j2 * (1.0 / a.rho - 1.0 / h.rho)
        worst = min(worst, (p_rayleigh - p) / (b.p - a.p))
    if worst < -1e-9:
        raise ValueError("the compaction wave to P = %g is not a single shock (Hugoniot above the Rayleigh line by "
                         "%.3g of the jump)" % (b.p, -worst))


def profile(sol, up, x, t):
    """Fields at position x > 0 and time t for the right half of the symmetric collision (contact plane at x = 0,
    material initially moving with -up): returns rho, v, P, e, alpha."""
    s0, s1, s2 = sol["s0"], sol["s1"], sol["s2"]
    xc = (sol["U2"] - up) * t          # compaction front (lab frame); the wall is at 0
    if x <= xc:
        s = s2
    elif s1 is not None and x <= (sol["U1"] - up) * t:
        s = s1
    else:
        s = s0
    return s.rho, s.u - up, s.p, s.e, s.alpha


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--material", default="dart", choices=sorted(MATERIALS))
    ap.add_argument("--up", type=float, default=40.0, help="piston velocity [m/s]")
    ap.add_argument("--hugoniot", type=float, nargs="+", help="piston velocities for a table of P_2 and U_2")
    a = ap.parse_args()
    set_material(a.material)
    if a.hugoniot:
        print("# %s: u_p [m/s], P_2 [Pa], U_2 [m/s], alpha_2, rho_2 [kg/m^3], e_2 [J/kg], waves" % a.material)
        for up in a.hugoniot:
            sol = solve(up)
            s2 = sol["s2"]
            print("%10.6g %14.8g %12.8g %10.6g %12.8g %12.8g %d" % (up, s2.p, sol["U2"], s2.alpha, s2.rho, s2.e,
                                                                    2 if sol["two_waves"] else 1))
        return
    sol = solve(a.up)
    print("%s, piston velocity %g m/s, frame of the material at rest" % (a.material, a.up))
    print("state 0:", sol["s0"])
    if sol["s1"] is not None:
        print("state 1:", sol["s1"])
        print("precursor speed U_1 = %.8g m/s (matrix sound speed %.8g m/s)"
              % (sol["U1"], math.sqrt(MATRIX["A"] / MATRIX["rho_0"])))
    print("state 2:", sol["s2"])
    print("alpha_cc(P_2) = %.8g" % crushcurve_alpha(sol["s2"].p))
    print("compaction shock speed U_2 = %.8g m/s, %s" % (sol["U2"], "two waves" if sol["two_waves"] else
                                                          "single wave"))


if __name__ == "__main__":
    main()
