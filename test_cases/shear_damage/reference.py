#!/usr/bin/env python3
"""Reference solution of the shear damage test (SHEAR_DAMAGE, Collins et al. 2004): one material point.

Homogeneous isochoric pure shear, v = epsdot (x, -y, 0), of granite-like material pre-compressed to the pressure P0
(Tillotson, e = 0). The strain rate tensor diag(epsdot, -epsdot, 0) is deviatoric and has no rotation, so the density
stays constant and the deviator is S = s diag(1, -1, 0), with sqrt(J2) = |s|. The model equations, as implemented in
miluphcuda (COLLINS_PLASTICITY, FRAGMENTATION, SHEAR_DAMAGE, no tensile damage since the flaws never activate):

    ds/dt = 2 G epsdot                   elastic, while |s| < Y(P, D)
    s = Y(P, D)                          plastic (radial return), plastic strain rate tensor
                                         (epsdot - ds/dt / 2G) diag(1, -1, 0)
    d(eps_p)/dt = epsdot - (dY/dt)/2G    plastic strain as sqrt(J2) of the plastic strain tensor (Collins)
    d(ep)/dt = 2/sqrt(3) d(eps_p)/dt     von Mises equivalent plastic strain (/total_plastic_strain)
    dD/dt = d(eps_p)/dt / eps_f(P)       shear damage
    de/dt = 2 s epsdot / rho             plastic and elastic work, no compression work (isochoric)
    P = P_Tillotson(rho, e)              compressed form (rho >= rho_0)
    Y = min((1-D) Y_i + D Y_d, Y_i),  Y_i = Y_0 + mu_i P / (1 + mu_i P / (Y_M - Y_0)),  Y_d = Y_0d + mu_d P

It is integrated with an elastic predictor / radial return with many small steps (converged to the ODE solution).

usage: ./reference.py [--case p1.8] [--times 1e-5 2e-5 ...]   prints the solution of a case (see CASES)
"""
import argparse
import math

import numpy as np

# granite-like material (Tillotson: Benz & Asphaug 1999, granite), strength and shear damage parameters of Collins
# et al. (2004), Table A1 (Y_0, Y_M, mu_i, mu_d, P_bd, P_bp); cohesion_damaged = 0 as in their eq. A3
MAT = dict(rho_0=2680.0, A=1.8e10, B=1.8e10, E_0=1.6e7, E_iv=3.5e6, E_cv=1.8e7, a=0.5, b=1.3, alpha=5.0, beta=5.0,
           G=1.0e10, K=1.8e10, Y_0=9.0e7, mu_i=2.0, Y_M=1.5e9, Y_0d=0.0, mu_d=0.8, P_bd=1.23e9, P_bp=2.35e9)

# initial pressure P0 [Pa] of the cases: P = 0 and one case in each regime of eps_f(P)
CASES = {"p0.0": 0.0,       # eps_f = 0.01
         "p0.6": 0.6e9,     # brittle, 0 < P < P_bd
         "p1.8": 1.8e9,     # semi-brittle, P_bd < P < P_bp (Y_d > Y_i: damage does not reduce Y)
         "p3.5": 3.5e9,     # plastic, P_bp < P < 2 P_bp
         "p6.0": 6.0e9}     # eps_f = 1

EPS_TOTAL = 0.2     # total strain epsdot t_end of the runs


def compression(P0, m=MAT):
    """mu = rho/rho_0 - 1 with P_Tillotson(rho, e = 0) = A mu + B mu^2 = P0"""
    if P0 <= 0.0:
        return 0.0
    return (-m["A"] + math.sqrt(m["A"] ** 2 + 4.0 * m["B"] * P0)) / (2.0 * m["B"])


def tillotson(rho, e, m=MAT):
    """pressure, compressed form only (eta >= 1), as tillotson_eos() in src/pressure.cu"""
    eta = rho / m["rho_0"]
    assert eta >= 1.0 - 1e-12, "only compressed states"
    e = max(e, 0.0)
    mu = eta - 1.0
    x = e / (m["E_0"] * eta * eta)
    return (m["a"] + m["b"] / (x + 1.0)) * rho * e + m["A"] * mu + m["B"] * mu * mu


def longitudinal_soundspeed(rho, m=MAT):
    """elastic longitudinal wave speed at e = 0: sqrt(dP/drho + 4 G / (3 rho))"""
    mu = rho / m["rho_0"] - 1.0
    return math.sqrt((m["A"] + 2.0 * m["B"] * mu) / m["rho_0"] + 4.0 * m["G"] / (3.0 * rho))


def yield_strength(P, D, m=MAT):
    """COLLINS_PLASTICITY in src/plasticity.cu (no melt energy, no low-density or strain weakening)"""
    y0, y0d = m["Y_0"], m["Y_0d"]
    y_i = y0
    if P > 0.0:
        y_i += m["mu_i"] * P / (1.0 + m["mu_i"] * P / (m["Y_M"] - y0))
    if P > 0.0:
        y_d = y0d + m["mu_d"] * P
    elif P > -y0d:
        y_d = y0d + P
    else:
        y_d = 0.0
    y_d = max(y_d, 0.0)
    y = (1.0 - D) * y_i + D * y_d
    return max(min(y, y_i), 0.0)


def failure_strain(P, m=MAT):
    """eps_f(P), shearDamageFailureStrain() in src/plasticity.cu"""
    p_bd, p_bp = m["P_bd"], m["P_bp"]
    if P <= 0.0:
        return 0.01
    if P < p_bd:
        return 0.01 + 0.04 * P / p_bd
    if P < p_bp:
        return 0.05 + 0.05 * (P - p_bd) / (p_bp - p_bd)
    if P < 2.0 * p_bp:
        return 0.1 + 0.9 * (P - p_bp) / p_bp
    return 1.0


def solve(P0, epsdot, t_end, nsteps=200000, m=MAT):
    """material point solution; returns dict of arrays t, sqrtJ2, P, e, D, eps_p, ep (nsteps+1 entries)"""
    rho = m["rho_0"] * (1.0 + compression(P0, m))
    G = m["G"]
    dt = t_end / nsteps
    s = e = D = eps_p = 0.0
    out = {k: np.empty(nsteps + 1) for k in ("t", "sqrtJ2", "P", "e", "D", "eps_p", "ep")}

    def store(k, P):
        out["t"][k] = k * dt
        out["sqrtJ2"][k] = abs(s)
        out["P"][k] = P
        out["e"][k] = e
        out["D"][k] = D
        out["eps_p"][k] = eps_p
        out["ep"][k] = 2.0 / math.sqrt(3.0) * eps_p

    store(0, tillotson(rho, e, m))
    for k in range(1, nsteps + 1):
        e += 2.0 * s * epsdot / rho * dt
        P = tillotson(rho, e, m)
        y = yield_strength(P, D, m)
        s_trial = s + 2.0 * G * epsdot * dt
        if abs(s_trial) > y:
            deps = (abs(s_trial) - y) / (2.0 * G)
            s = math.copysign(y, s_trial)
            eps_p += deps
            D = min(1.0, D + deps / failure_strain(P, m))
        else:
            s = s_trial
        store(k, P)
    return out


def interpolate(sol, t):
    """reference values at the times t (array)"""
    return {k: np.interp(t, sol["t"], v) for k, v in sol.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", default="p1.8", choices=sorted(CASES))
    ap.add_argument("--epsdot", type=float, default=1000.0, help="strain rate [1/s]")
    ap.add_argument("--nout", type=int, default=10, help="number of printed times up to EPS_TOTAL/epsdot")
    a = ap.parse_args()

    P0 = CASES[a.case]
    t_end = EPS_TOTAL / a.epsdot
    sol = solve(P0, a.epsdot, t_end)
    rho = MAT["rho_0"] * (1.0 + compression(P0))
    print("case %s: P0 = %g Pa, rho = %.2f kg/m^3, eps_f(P0) = %g, Y_i(P0) = %g Pa, Y_d(P0) = %g Pa"
          % (a.case, P0, rho, failure_strain(P0), yield_strength(P0, 0.0), yield_strength(P0, 1.0)))
    t = np.linspace(0.0, t_end, a.nout + 1)
    r = interpolate(sol, t)
    print("%12s %12s %12s %12s %12s %12s" % ("t", "sqrt(J2)", "P", "eps_p", "ep", "D_s"))
    for k in range(len(t)):
        print("%12.5e %12.5e %12.5e %12.5e %12.5e %12.5e"
              % (t[k], r["sqrtJ2"][k], r["P"][k], r["eps_p"][k], r["ep"][k], r["D"][k]))


if __name__ == "__main__":
    main()
