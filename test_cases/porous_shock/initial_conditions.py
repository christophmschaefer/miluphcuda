#!/usr/bin/env python3
"""Initial conditions of the porous shock test (1D): symmetric collision of two slabs of porous matrix material.

The slabs [-L, 0] and [0, L] move with +u_p and -u_p towards each other. The contact plane x = 0 stays at rest by
symmetry and acts as a rigid piston for both slabs: an elastic precursor and a compaction shock run outwards, with
the analytical states of analytic.py. Matrix and crush curve of the DART runs (material_seg1.cfg, see analytic.py);
cs_porous is the matrix sound speed, the actual speed of elastic waves for [dalpha/dP]_elastic = 0 (see README.md).

Writes into --outdir: impact.0000 (x v m rho e material alpha_jutzi p), material.cfg, setup.txt.
L is chosen such that the precursor, reflected at the free ends, does not reach the compaction front before t_end.
"""
import argparse
import math
import os

import analytic as an

MATERIAL = """# miluphcuda material config, porous shock test: matrix of the DART runs (segment A), no strength
materials = (
    {{
        ID = 0
        name = "porous matrix"
        sml = {sml}
        artificial_viscosity = {{ alpha = {av_alpha}; beta = {av_beta}; }};
        eos =
        {{
            type = 5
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
            crushcurve_style = {style}
            porjutzi_p_elastic = {p_e}
            porjutzi_p_transition = {p_t}
            porjutzi_p_compacted = {p_s}
            porjutzi_alpha_0 = {alpha_0}
            porjutzi_alpha_e = {alpha_e}
            porjutzi_alpha_t = {alpha_t}
            porjutzi_n1 = {n1}
            porjutzi_n2 = {n2}
            cs_porous = {cs_porous}
        }};
    }}
);
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=".", help="output directory")
    ap.add_argument("--up", type=float, default=40.0, help="piston velocity, i.e. speed of each slab [m/s]")
    ap.add_argument("--dx", type=float, default=1e-3, help="particle spacing at rest [m]")
    ap.add_argument("--sml-factor", type=float, default=3.0, help="sml in units of dx")
    ap.add_argument("--t-end", type=float, default=1.2e-3, help="end time of the run [s], sets L")
    ap.add_argument("--av", type=float, nargs=2, default=(1.0, 2.0), help="artificial viscosity alpha, beta")
    a = ap.parse_args()

    sol = an.solve(a.up)
    m, c = an.MATRIX, an.CRUSH
    rho0 = m["rho_0"] / c["alpha_0"]
    cs = math.sqrt(m["A"] / m["rho_0"])
    U1 = sol["U1"] if sol["U1"] is not None else sol["U2"]
    # reflected precursor meets the compaction front at t = 2 L / (U_1 + U_2) (material frame), with 50 % margin
    L = 1.5 * a.t_end * (U1 + sol["U2"]) / 2.0
    n = int(math.ceil(L / a.dx))
    L = n * a.dx
    mass = rho0 * a.dx
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "impact.0000"), "w") as f:
        for i in range(n):
            x = (i + 0.5) * a.dx
            for s in (-1.0, 1.0):
                f.write("%.17e %.17e %.17e %.17e %.17e %d %.17e %.17e\n"
                        % (s * x, -s * a.up, mass, rho0, 0.0, 0, c["alpha_0"], 0.0))
    with open(os.path.join(a.outdir, "material.cfg"), "w") as f:
        f.write(MATERIAL.format(sml=a.sml_factor * a.dx, av_alpha=a.av[0], av_beta=a.av[1], cs_porous=cs, **m, **c))
    with open(os.path.join(a.outdir, "setup.txt"), "w") as f:
        for k, v in (("up", a.up), ("dx", a.dx), ("sml", a.sml_factor * a.dx), ("L", L), ("particles", 2 * n),
                     ("t_end", a.t_end), ("rho0", rho0), ("av_alpha", a.av[0]), ("av_beta", a.av[1])):
            f.write("%s = %.17g\n" % (k, v))
    print("%d particles, L = %g m, P_2 = %g Pa, alpha_2 = %g, front at t_end %g m from the contact"
          % (2 * n, L, sol["s2"].p, sol["s2"].alpha, (sol["U2"] - a.up) * a.t_end))


if __name__ == "__main__":
    main()
