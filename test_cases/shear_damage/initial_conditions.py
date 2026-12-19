#!/usr/bin/env python3
"""Initial conditions of the shear damage test (3D): a cube in homogeneous pure shear.

Cube [-L, L]^3 on a cubic lattice with spacing --dx, pre-compressed to the density with P_Tillotson(rho, 0) = P0 of
the case (reference.CASES), e = 0, S = 0, velocity v = epsdot (x, -y, 0), which the particles keep: the flow is
isochoric only at t = 0, the density rises as 1/((1 + epsdot t)(1 - epsdot t)). The free surfaces send release waves
into the cube; the material within --rc of the centre stays in the homogeneous state of reference.py until the fastest
(elastic longitudinal) wave arrives. The run ends before that, at t_end = (L - rc) / (SAFETY c_L), and epsdot is
chosen such that epsdot t_end = reference.EPS_TOTAL.

Each particle has one flaw with an activation threshold that is never reached (no tensile damage). The artificial
viscosity is off: the flow is homogeneous, without shocks, and the linear term would act on the compressive y
direction as an additional (unphysical) viscous stress.

Writes into --outdir: impact.0000 (ASCII: x v m rho e material_id number_of_flaws DIM_root_of_damage S flaw),
material.cfg, setup.txt.
"""
import argparse
import math
import os

import numpy as np

import reference as ref

SAFETY = 1.5

MATERIAL_CFG = """# miluphcuda material config of test_cases/shear_damage (see reference.py)
materials = (
    {{
        ID = 0
        name = "granite-like, Collins strength with shear damage"
        sml = {sml!r}
        artificial_viscosity = {{ alpha = 0.0; beta = 0.0; }};
        eos = {{
            type = 2
            shear_modulus = {G!r}
            bulk_modulus = {K!r}
            till_rho_0 = {rho_0!r}
            till_A = {A!r}
            till_B = {B!r}
            till_E_0 = {E_0!r}
            till_E_iv = {E_iv!r}
            till_E_cv = {E_cv!r}
            till_a = {a!r}
            till_b = {b!r}
            till_alpha = {alpha!r}
            till_beta = {beta!r}
            rho_limit = 0.9
            cohesion = {Y_0!r}
            friction_coefficient = {mu_i!r}
            yield_stress = {Y_M!r}
            cohesion_damaged = {Y_0d!r}
            friction_coefficient_damaged = {mu_d!r}
            brittle_ductile_pressure = {P_bd!r}
            brittle_plastic_pressure = {P_bp!r}
        }};
    }}
);
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=".", help="output directory")
    ap.add_argument("--case", default="p1.8", choices=sorted(ref.CASES))
    ap.add_argument("--L", type=float, default=1.0, help="half side length of the cube [m]")
    ap.add_argument("--rc", type=float, default=0.25, help="half side length of the checked central cube [m]")
    ap.add_argument("--dx", type=float, default=0.04, help="particle spacing [m]")
    ap.add_argument("--sml-factor", type=float, default=2.1, help="sml in units of dx")
    a = ap.parse_args()

    m = ref.MAT
    P0 = ref.CASES[a.case]
    rho = m["rho_0"] * (1.0 + ref.compression(P0))
    c_l = ref.longitudinal_soundspeed(rho)
    t_end = (a.L - a.rc) / (SAFETY * c_l)
    epsdot = ref.EPS_TOTAL / t_end

    n = int(round(2.0 * a.L / a.dx))
    dx = 2.0 * a.L / n
    q = -a.L + (np.arange(n) + 0.5) * dx
    x, y, z = (g.ravel() for g in np.meshgrid(q, q, q, indexing="ij"))
    N = x.size
    mass = rho * dx ** 3

    os.makedirs(a.outdir, exist_ok=True)
    cols = [x, y, z, epsdot * x, -epsdot * y, np.zeros(N), np.full(N, mass), np.full(N, rho), np.zeros(N),
            np.zeros(N), np.ones(N), np.zeros(N)] + [np.zeros(N)] * 9 + [np.full(N, 1e10)]
    fmt = ["%.12e"] * 9 + ["%d", "%d"] + ["%.1f"] * 10 + ["%.1e"]
    np.savetxt(os.path.join(a.outdir, "impact.0000"), np.column_stack(cols), fmt=fmt, delimiter="\t")

    with open(os.path.join(a.outdir, "material.cfg"), "w") as f:
        f.write(MATERIAL_CFG.format(sml=a.sml_factor * dx, **m))

    setup = dict(case=a.case, P0=P0, rho=rho, L=a.L, rc=a.rc, dx=dx, sml=a.sml_factor * dx, N=N, c_l=c_l,
                 t_end=t_end, epsdot=epsdot, eps_total=ref.EPS_TOTAL)
    with open(os.path.join(a.outdir, "setup.txt"), "w") as f:
        for k, v in setup.items():
            f.write("%s = %s\n" % (k, repr(v) if isinstance(v, float) else v))
    print("case %s: P0 = %g Pa, rho = %.2f kg/m^3, %d particles, c_L = %.1f m/s, t_end = %.4e s, epsdot = %.1f 1/s"
          % (a.case, P0, rho, N, c_l, t_end, epsdot))


if __name__ == "__main__":
    main()
