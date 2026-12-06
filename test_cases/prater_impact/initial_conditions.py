#!/usr/bin/env python3
"""
Initial conditions of test_cases/prater_impact: normal impact of an aluminium sphere into an Al 6061-T6 target at
7 km/s, the hypervelocity cratering experiments of Prater (1970, AFML-TR-70-295, Table IV: rounds 2684-2694,
projectile diameter d = 0.635 cm, 2017 Al, 6.6-7.0 km/s, 6061-T6 plates 2.5-4.1 cm thick), see also Pierazzo et al.
(2008, Meteorit. Planet. Sci. 43, 1917) and Schaefer et al. (2016, A&A 590, A19, Sect. 4.3).

Writes into the current directory (or --outdir):
    impact.0000     particle file: x y z vx vy vz m rho e material Sxx Sxy Sxz Syx Syy Syz Szx Szy Szz
                    (parameter.h of this directory: SOLID, INTEGRATE_DENSITY, INTEGRATE_ENERGY, no sml column)
    material.cfg    material 0: target (Al 6061-T6), material 1: projectile (aluminium, same parameters)
    setup.txt       parameters and derived quantities, read by check.py and run.sh

Geometry (z up): the target is a box |x|, |y| <= L/2, -H <= z <= 0, on a simple cubic lattice with spacing
dx = d/res; the original target surface is z = 0. The projectile is a sphere of diameter d cut from a simple cubic
lattice of the same spacing (the complete shells around the centre whose volume N dx^3 is closest to that of the
sphere) on the axis; the target lattice is shifted laterally so that the columns of the projectile are offset by
--offset dx from the columns of the target (default 0.5 0.5: midway between them). The projectile is displaced at
random by up to +-jitter dx per coordinate and placed so that its lowest particle lies dx above the top layer of the
target, i.e. the two surfaces touch at t = 0. The masses of the projectile particles are scaled so that the
projectile has the mass of the sphere, rho0 pi d^3/6.

Frame: centre of mass. The projectile moves with -v_imp M_t/(M_t + M_p) e_z, the target with +v_imp M_p/(M_t + M_p)
e_z, so that the target does not drift and z = 0 stays the original surface.

Material: Tillotson eos of aluminium (Melosh 1989, as material-config/material_data/aluminum.till.cfg), shear modulus
26.9 GPa, von Mises plasticity with an effective yield stress of 100 MPa as in Schaefer et al. (2016); the static
yield strength of 6061-T6 in Prater (1970, Table II) is 2.76 kbar = 276 MPa, see README.md. No damage model, no
thermal softening, no work hardening.
"""
import argparse
import math
import os

import numpy as np

D_PROJ = 6.35e-3    # projectile diameter [m] (Prater 1970, Table IV: 0.635 cm)
V_IMP = 7.0e3       # impact speed [m/s]
RHO0 = 2.7e3        # Tillotson reference density of aluminium [kg/m^3]
SHEAR = 26.9e9      # shear modulus [Pa]
TILL = dict(till_rho_0=RHO0, till_A=75.2e9, till_B=65.0e9, till_E_0=5.0e6, till_E_iv=3.0e6, till_E_cv=13.9e6,
            till_a=0.5, till_b=1.63, till_alpha=5.0, till_beta=5.0)


def lattice(n, dx):
    """n points with spacing dx, symmetric about 0"""
    return (np.arange(n) - 0.5 * (n - 1)) * dx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=float, default=6.35,
                    help="particles per projectile diameter (dx = d/res); 6.35: dx = 1 mm as in Schaefer et al. 2016")
    ap.add_argument("--width", type=float, default=0.10, help="lateral size L of the target [m]")
    ap.add_argument("--thickness", type=float, default=0.05, help="thickness H of the target [m]")
    ap.add_argument("--speed", type=float, default=V_IMP, help="impact speed [m/s]")
    ap.add_argument("--yield-stress", type=float, default=100e6, help="von Mises yield stress [Pa]")
    ap.add_argument("--sml-factor", type=float, default=2.3, help="sml = factor dx (radius of the kernel support)")
    ap.add_argument("--jitter", type=float, default=0.1,
                    help="random displacement of the projectile lattice, uniform in +-jitter dx per coordinate")
    ap.add_argument("--offset", type=float, nargs=2, default=(0.5, 0.5), metavar=("FX", "FY"),
                    help="lateral offset of the projectile columns from the target columns in dx (0 0: head-on; "
                         "the input of 2015 had 0.825 0.825)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--t-end", type=float, default=100e-6, help="end time [s]")
    ap.add_argument("--nout", type=int, default=100, help="number of outputs")
    ap.add_argument("--av-alpha", type=float, default=1.0)
    ap.add_argument("--av-beta", type=float, default=2.0)
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    d = D_PROJ
    dx = d / a.res
    sml = a.sml_factor * dx
    rng = np.random.default_rng(a.seed)

    # target: simple cubic lattice, top layer at z = -dx/2, surface z = 0
    nxy = int(round(a.width / dx))
    nz = int(round(a.thickness / dx))
    gx = lattice(nxy, dx)
    gz = -(np.arange(nz) + 0.5) * dx
    X, Y, Z = np.meshgrid(gx, gx, gz, indexing="ij")
    xt = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
    mt = np.full(len(xt), RHO0 * dx ** 3)

    # projectile: complete shells of lattice points around the centre (a lattice point or the centre of a lattice
    # cell, n odd or even) whose number times dx^3 is closest to the volume of the sphere; lowest particle at dx/2
    nideal = math.pi * a.res ** 3 / 6
    best = None
    nr = int(math.ceil(a.res))
    for n in (nr + 3, nr + 4):
        g = lattice(n, dx)
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        xs = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
        r2 = np.round((xs ** 2).sum(axis=1) / dx ** 2, 6)
        for q in np.unique(r2):
            k = int((r2 <= q).sum())
            if q > (0.5 * a.res + 1.5) ** 2:
                break
            if best is None or abs(k - nideal) < abs(best[0] - nideal):
                best = (k, xs[r2 <= q])
    xp = best[1].copy()
    # shift the target laterally so that the columns of the projectile, centred on the axis, are offset by
    # --offset dx from the columns of the target (default 0.5 0.5: midway, no head-on collisions); then the jitter
    sh = np.mod(xp[0, :2] - np.array(a.offset) * dx - xt[0, :2], dx)
    sh[sh > 0.5 * dx + 1e-12 * dx] -= dx
    xt[:, :2] += sh
    xp += rng.uniform(-a.jitter * dx, a.jitter * dx, size=3)
    xp[:, 2] += 0.5 * dx - xp[:, 2].min()
    mass_p = RHO0 * math.pi * d ** 3 / 6
    mp = np.full(len(xp), mass_p / len(xp))

    M_t, M_p = float(mt.sum()), float(mp.sum())
    v_p = -a.speed * M_t / (M_t + M_p)
    v_t = a.speed * M_p / (M_t + M_p)

    x = np.vstack((xt, xp))
    v = np.zeros_like(x)
    v[: len(xt), 2] = v_t
    v[len(xt):, 2] = v_p
    m = np.concatenate((mt, mp))
    mat = np.concatenate((np.zeros(len(xt), dtype=int), np.ones(len(xp), dtype=int)))
    N = len(x)

    os.makedirs(a.outdir, exist_ok=True)
    cols = np.column_stack((x, v, m, np.full(N, RHO0), np.zeros(N)))   # x v m rho e
    with open(os.path.join(a.outdir, "impact.0000"), "w") as f:
        S = " ".join(["0"] * 9)
        for row, k in zip(cols, mat):
            f.write("%.10e %.10e %.10e %.10e %.10e %.10e %.10e %.6e %.1f %d %s\n" % (*row, k, S))

    eos = "\n".join("            %s = %.6g" % kv for kv in TILL.items())
    blocks = []
    for ID, name in ((0, "Al 6061-T6 target (Tillotson, von Mises)"), (1, "Al projectile (Tillotson, von Mises)")):
        blocks.append("""    {
        ID = %d
        name = "%s"
        sml = %.8e
        artificial_viscosity = { alpha = %g; beta = %g; };
        eos =
        {
            type = 2
            shear_modulus = %.6g
            bulk_modulus = %.6g
%s
            rho_limit = 0.9
            cs_limit = 50.0
            yield_stress = %.6g
        };
    }""" % (ID, name, sml, a.av_alpha, a.av_beta, SHEAR, TILL["till_A"], eos, a.yield_stress))
    with open(os.path.join(a.outdir, "material.cfg"), "w") as f:
        f.write("# written by test_cases/prater_impact/initial_conditions.py\nmaterials = (\n%s\n);\n"
                % ",\n".join(blocks))

    setup = dict(d=d, res=a.res, dx=dx, sml=sml, width=nxy * dx, thickness=nz * dx, speed=a.speed,
                 yield_stress=a.yield_stress, rho0=RHO0, n_target=len(xt), n_projectile=len(xp), n=N,
                 mass_projectile=mass_p, mass_target=M_t, v_projectile=v_p, v_target=v_t,
                 t_end=a.t_end, nout=a.nout, dt_out=a.t_end / a.nout, av_alpha=a.av_alpha, av_beta=a.av_beta,
                 seed=a.seed, jitter=a.jitter, offset_x=a.offset[0], offset_y=a.offset[1])
    with open(os.path.join(a.outdir, "setup.txt"), "w") as f:
        for k, val in setup.items():
            f.write("%s = %s\n" % (k, repr(val) if isinstance(val, float) else val))
    print("prater_impact: %d target + %d projectile particles, dx = %.4g mm, sml = %.4g mm, "
          "projectile mass %.4g g (lattice volume ratio %.3f)"
          % (len(xt), len(xp), dx * 1e3, sml * 1e3, mass_p * 1e3, len(xp) * dx ** 3 / (math.pi * d ** 3 / 6)))


if __name__ == "__main__":
    main()
