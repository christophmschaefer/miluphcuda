#!/usr/bin/env python3
"""Initial conditions of the porous shock test (1D): symmetric collision of two slabs of porous material.

The slabs [-L, 0] and [0, L] move with +u_p and -u_p towards each other. The contact plane x = 0 stays at rest by
symmetry and acts as a rigid piston for both slabs: an elastic precursor and a compaction shock run outwards, with
the analytical states of analytic.py. Materials (--material, see analytic.py): dart, the matrix of the DART runs;
pumice, the pumice of Jutzi et al. (2009). cs_porous is the matrix sound speed, the actual speed of elastic waves for
[dalpha/dP]_elastic = 0 (see README.md).

The run ends when the compaction front is --front (default 0.25 m) from the contact. L is chosen such that the
precursor, reflected at the free ends, does not reach the compaction front before the end.

Writes into --outdir: impact.0000 (x v m rho e material alpha_jutzi p), material.cfg, setup.txt.
"""
import argparse
import math
import os

import analytic as an

MATERIAL = """    {{
        ID = {ID}
        name = "{name}"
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
    }}"""


def material_cfg(material, sml, av, names):
    """material.cfg with the porous material of analytic.py once for each entry of names (IDs 0, 1, ...), no
    strength, cs_porous = matrix sound speed"""
    an.set_material(material)
    m, c = an.MATRIX, an.CRUSH
    cs = math.sqrt(m["A"] / m["rho_0"])
    blocks = [MATERIAL.format(ID=k, name=n, sml=sml, av_alpha=av[0], av_beta=av[1], cs_porous=cs, **m, **c)
              for k, n in enumerate(names)]
    return ("# miluphcuda material config: %s (test_cases/porous_shock/analytic.py), no strength\nmaterials = (\n"
            % material + ",\n".join(blocks) + "\n);\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=".", help="output directory")
    ap.add_argument("--material", default="dart", choices=sorted(an.MATERIALS))
    ap.add_argument("--up", type=float, default=40.0, help="piston velocity, i.e. speed of each slab [m/s]")
    ap.add_argument("--dx", type=float, default=2.5e-4, help="particle spacing at rest [m]")
    ap.add_argument("--sml-factor", type=float, default=3.0, help="sml in units of dx")
    ap.add_argument("--front", type=float, default=0.25, help="distance of the compaction front at the end [m]")
    ap.add_argument("--av", type=float, nargs=2, default=(1.0, 2.0), help="artificial viscosity alpha, beta")
    a = ap.parse_args()

    an.set_material(a.material)
    sol = an.solve(a.up)
    m, c = an.MATRIX, an.CRUSH
    rho0 = m["rho_0"] / c["alpha_0"]
    cs = math.sqrt(m["A"] / m["rho_0"])
    t_end = a.front / (sol["U2"] - a.up)
    U1 = sol["U1"] if sol["U1"] is not None else sol["U2"]
    # reflected precursor meets the compaction front at t = 2 L / (U_1 + U_2) (material frame), with 50 % margin
    L = 1.5 * t_end * (U1 + sol["U2"]) / 2.0
    n = int(math.ceil(L / a.dx))
    L = n * a.dx
    mass = rho0 * a.dx
    sml = a.sml_factor * a.dx
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "impact.0000"), "w") as f:
        for i in range(n):
            x = (i + 0.5) * a.dx
            for s in (-1.0, 1.0):
                f.write("%.17e %.17e %.17e %.17e %.17e %d %.17e %.17e\n"
                        % (s * x, -s * a.up, mass, rho0, 0.0, 0, c["alpha_0"], 0.0))
    with open(os.path.join(a.outdir, "material.cfg"), "w") as f:
        f.write(material_cfg(a.material, sml, a.av, ["porous " + a.material]))
    with open(os.path.join(a.outdir, "setup.txt"), "w") as f:
        f.write("material = %s\n" % a.material)
        for k, v in (("up", a.up), ("dx", a.dx), ("sml", sml), ("L", L), ("particles", 2 * n), ("t_end", t_end),
                     ("rho0", rho0), ("av_alpha", a.av[0]), ("av_beta", a.av[1])):
            f.write("%s = %.17g\n" % (k, v))
    # width of a viscous shock with the linear term of the artificial viscosity, nu = alpha_AV c h: nu / u_p
    print("%s, u_p = %g m/s: %d particles, L = %g m, t_end = %.4g s, P_2 = %g Pa, alpha_2 = %g, estimated front "
          "width %.3g m" % (a.material, a.up, 2 * n, L, t_end, sol["s2"].p, sol["s2"].alpha, a.av[0] * cs * sml / a.up))


if __name__ == "__main__":
    main()
