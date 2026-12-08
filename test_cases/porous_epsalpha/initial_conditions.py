#!/usr/bin/env python3
"""Initial conditions of the eps-alpha tests (1D): the compaction shock and the loading cycle.

--mode shock (default): symmetric collision of two slabs [-L, 0] and [0, L] of porous material, which move with
+-u_p towards each other and touch at x = 0. By symmetry the contact plane stays at rest and acts as a rigid piston
for both slabs, which drives a single compaction shock (analytic.py). The run ends when the compaction front is
--front (default 0.25 m) from the contact; L is chosen such that the shock does not reach the free ends before.

--mode cycle: a sample [-l_0, l_0] between two pistons (material 1, boundary condition patched in by build.sh), which
compress it, unload it, reload it and compress it further (protocol.py), see README.md.

The material (material.cfg) is the matrix of the DART runs (Tillotson, ../porous_shock/analytic.py) with the eps-alpha
model of analytic.py (EOS type 11); the sound speed of the uncompacted material is the matrix sound speed (cs_porous),
the speed of elastic waves at constant alpha. porepsilon_epsilon_c is not set: it follows from the continuity of the
slope at epsilon_x (src/config_parameter.cu).

Writes into --outdir: impact.0000 (x v m rho e material alpha_epspor epsilon_v), material.cfg, setup.txt.
"""
import argparse
import math
import os

import analytic as an
import protocol as pr

MATERIAL = """    {{
        ID = {ID}
        name = "{name}"
        sml = {sml}
        artificial_viscosity = {{ alpha = {av_alpha}; beta = {av_beta}; }};
        eos =
        {{
            type = 11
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
            porepsilon_kappa = {kappa}
            porepsilon_alpha_0 = {alpha_0}
            porepsilon_epsilon_e = {eps_e}
            porepsilon_epsilon_x = {eps_x}
            cs_porous = {cs_porous}
        }};
    }}"""


def material_cfg(sml, av, names):
    """material.cfg with the eps-alpha material once for each entry of names (IDs 0, 1, ...), no strength"""
    cs = math.sqrt(an.MATRIX["A"] / an.MATRIX["rho_0"])
    blocks = [MATERIAL.format(ID=k, name=n, sml=sml, av_alpha=av[0], av_beta=av[1], cs_porous=cs, **an.MATRIX, **an.EPS)
              for k, n in enumerate(names)]
    return ("# miluphcuda material config: eps-alpha model (test_cases/porous_epsalpha/analytic.py), no strength\n"
            "materials = (\n" + ",\n".join(blocks) + "\n);\n")


def write_setup(outdir, items):
    with open(os.path.join(outdir, "setup.txt"), "w") as f:
        for k, v in items:
            f.write("%s = %s\n" % (k, v if isinstance(v, str) else "%.17g" % v))


def shock(a):
    sol = an.solve(a.up)
    rho0 = an.rho_initial()
    cs = math.sqrt(an.MATRIX["A"] / an.MATRIX["rho_0"])
    t_end = a.front / (sol["U2"] - a.up)
    # the material that has been compacted at t_end was initially at 0 < X < U_2 t_end; 30 % margin and 20 sml
    L = 1.3 * sol["U2"] * t_end + 20.0 * a.sml_factor * a.dx
    n = int(math.ceil(L / a.dx))
    L = n * a.dx
    sml = a.sml_factor * a.dx
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "impact.0000"), "w") as f:
        for i in range(n):
            x = (i + 0.5) * a.dx
            for s in (-1.0, 1.0):
                f.write("%.17e %.17e %.17e %.17e %.17e %d %.17e %.17e\n"
                        % (s * x, -s * a.up, rho0 * a.dx, rho0, 0.0, 0, an.EPS["alpha_0"], 0.0))
    with open(os.path.join(a.outdir, "material.cfg"), "w") as f:
        f.write(material_cfg(sml, a.av, ["porous"]))
    write_setup(a.outdir, [("mode", "shock"), ("up", a.up), ("dx", a.dx), ("sml", sml), ("L", L), ("particles", 2 * n),
                           ("t_end", t_end), ("rho0", rho0), ("av_alpha", a.av[0]), ("av_beta", a.av[1])])
    # width of a viscous shock with the linear term of the artificial viscosity, nu = alpha_AV c h: nu / u_p
    print("shock, u_p = %g m/s: %d particles, L = %g m, t_end = %.4g s, P_2 = %g Pa, alpha_2 = %g, estimated front "
          "width %.3g m" % (a.up, 2 * n, L, t_end, sol["s2"].p, sol["s2"].alpha, a.av[0] * cs * sml / a.up))


def cycle(a):
    rho0 = an.rho_initial()
    dx = pr.L0 / a.n
    sml = a.sml_factor * dx
    npiston = int(math.ceil(a.sml_factor)) + 2
    v = pr.V
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "impact.0000"), "w") as f:
        for i in range(a.n + npiston):
            x = (i + 0.5) * dx
            mat, vel = (0, 0.0) if i < a.n else (1, v)
            for s in (-1.0, 1.0):
                f.write("%.17e %.17e %.17e %.17e %.17e %d %.17e %.17e\n"
                        % (s * x, -s * vel, rho0 * dx, rho0, 0.0, mat, an.EPS["alpha_0"], 0.0))
    with open(os.path.join(a.outdir, "material.cfg"), "w") as f:
        f.write(material_cfg(sml, a.av, ["sample", "piston"]))
    write_setup(a.outdir, [("mode", "cycle"), ("v", v), ("l0", pr.L0), ("n", a.n), ("dx", dx), ("sml", sml),
                           ("npiston", npiston), ("t_end", pr.t_end()), ("rho0", rho0), ("av_alpha", a.av[0]),
                           ("av_beta", a.av[1])])
    print("cycle: %d sample and %d piston particles, piston %g m/s, t_end = %.4g s"
          % (2 * a.n, 2 * npiston, v, pr.t_end()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default=".", help="output directory")
    ap.add_argument("--mode", default="shock", choices=("shock", "cycle"))
    ap.add_argument("--up", type=float, default=300.0, help="shock: piston velocity, i.e. speed of each slab [m/s]")
    ap.add_argument("--dx", type=float, default=2.5e-4, help="shock: particle spacing at rest [m]")
    ap.add_argument("--front", type=float, default=0.25, help="shock: distance of the compaction front at the end [m]")
    ap.add_argument("--n", type=int, default=100, help="cycle: number of particles in the sample length l_0")
    ap.add_argument("--sml-factor", type=float, default=3.0, help="sml in units of the particle spacing")
    ap.add_argument("--av", type=float, nargs=2, default=(1.0, 2.0), help="artificial viscosity alpha, beta")
    a = ap.parse_args()
    (shock if a.mode == "shock" else cycle)(a)


if __name__ == "__main__":
    main()
