#!/usr/bin/env python3
"""Initial conditions of the crush-curve test (1D): uniaxial compression of a porous sample by a piston.

Jutzi et al. (2008), Sect. 5.2: a sample of pumice in a steel cylinder is compressed by a piston, and the applied
pressure P_m and the distention alpha_m = alpha_0 l / l_0 from the actual length l of the sample give the measured
crush curve (Nakamura and Hiraoka), to which the crush curve of the model is fitted (Jutzi et al. 2009, Table 1).
The simulation of this experiment with the fitted curve as input must reproduce it.

Here: the sample [-l_0, l_0] of the porous material (material 0) between two pistons of material 1, which move with
constant velocity v towards x = 0 (boundary condition in the build of build.sh). By symmetry, x = 0 is the fixed
bottom of a sample of length l_0. The run ends at alpha_m = --alpha-end. Materials from ../porous_shock/analytic.py
(--material pumice or dart), cs_porous = matrix sound speed. The pistons are the non-porous matrix (Tillotson,
rho_s0) with the particle mass of the sample, so their particle spacing is dx / alpha_0, smaller than that of the
sample at any time: with pistons of porous material at the initial spacing, sample particles passed through them once
the sample was compressed by a factor of 2 (first runs of this test).

Writes into --outdir: impact.0000 (x v m rho e material alpha_jutzi p), material.cfg, setup.txt.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "porous_shock"))
import analytic as an                     # noqa: E402
from initial_conditions import material_cfg  # noqa: E402

PISTON = """    {{
        ID = 1
        name = "piston, non-porous matrix"
        sml = {sml}
        artificial_viscosity = {{ alpha = {av_alpha}; beta = {av_beta}; }};
        eos =
        {{
            type = 2
            till_rho_0 = {rho_0}
            till_A = {A}
            till_B = {B}
            till_E_0 = {E_0}
            till_E_iv = {E_iv}
            till_E_cv = {E_cv}
            till_a = {a}
            till_b = {b}
            till_alpha = {alpha}
            till_beta = {beta}
            rho_limit = 0.0
            cs_limit = 1.0
        }};
    }}"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=".", help="output directory")
    ap.add_argument("--material", default="pumice", choices=sorted(an.MATERIALS))
    ap.add_argument("--v", type=float, default=1.0, help="piston velocity [m/s]")
    ap.add_argument("--l0", type=float, default=5e-3, help="initial length of the sample (half of [-l_0, l_0]) [m]")
    ap.add_argument("--n", type=int, default=100, help="number of particles in the sample length l_0")
    ap.add_argument("--sml-factor", type=float, default=3.0, help="sml in units of the initial spacing")
    ap.add_argument("--alpha-end", type=float, default=1.2, help="alpha_m at the end of the run")
    ap.add_argument("--av", type=float, nargs=2, default=(1.0, 2.0), help="artificial viscosity alpha, beta")
    a = ap.parse_args()

    an.set_material(a.material)
    m, c = an.MATRIX, an.CRUSH
    rho0 = m["rho_0"] / c["alpha_0"]
    dx = a.l0 / a.n
    sml = a.sml_factor * dx
    dxp = dx / c["alpha_0"]
    npiston = int(math.ceil(sml / dxp)) + 2
    t_end = a.l0 * (1.0 - a.alpha_end / c["alpha_0"]) / a.v
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "impact.0000"), "w") as f:
        rows = [((i + 0.5) * dx, 0.0, rho0, 0, c["alpha_0"]) for i in range(a.n)]
        rows += [(a.l0 + (k + 0.5) * dxp, a.v, m["rho_0"], 1, 1.0) for k in range(npiston)]
        for x, v, rho, mat, alpha in rows:
            for s in (-1.0, 1.0):
                f.write("%.17e %.17e %.17e %.17e %.17e %d %.17e %.17e\n"
                        % (s * x, -s * v, rho0 * dx, rho, 0.0, mat, alpha, 0.0))
    cfg = material_cfg(a.material, sml, a.av, ["sample"]).rstrip()
    assert cfg.endswith(");")
    piston = PISTON.format(sml=sml, av_alpha=a.av[0], av_beta=a.av[1], **m)
    with open(os.path.join(a.outdir, "material.cfg"), "w") as f:
        f.write(cfg[:-2].rstrip() + ",\n" + piston + "\n);\n")
    with open(os.path.join(a.outdir, "setup.txt"), "w") as f:
        f.write("material = %s\n" % a.material)
        for k, v in (("v", a.v), ("l0", a.l0), ("n", a.n), ("dx", dx), ("sml", sml), ("npiston", npiston), ("dxp", dxp),
                     ("t_end", t_end), ("alpha_end", a.alpha_end), ("rho0", rho0)):
            f.write("%s = %.17g\n" % (k, v))
    print("%s: %d sample and %d piston particles, piston %g m/s, t_end = %.4g s"
          % (a.material, 2 * a.n, 2 * npiston, a.v, t_end))


if __name__ == "__main__":
    main()
