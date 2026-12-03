#!/usr/bin/env python3
"""
Initial conditions of test_cases/granular_collapse: 2D collapse of a column of aluminium bars, Bui et al. (2008, Int. J.
Numer. Anal. Meth. Geomech. 32, 1537): width L0 = 0.2 m, height H0 = 0.1 m (a = H0/L0 = 0.5), bulk density 2650 kg/m^3,
friction angle 19.8 deg, no cohesion, Poisson ratio 0.3, plane strain.

Writes into the current directory (or --outdir):
    column.0000     particle file: x y vx vy m rho material Sxx Sxy Syx Syy (parameter.h of this directory)
    material.cfg    material 0: wall (floor and back wall, VIRTUAL_WALLS, no-slip), material 1: aluminium bars
    setup.txt       parameters and derived quantities, read by check.py

The column stands on the floor (y < 0) at the back wall (x < 0) and is released at t = 0 (no gate). Initial state:
geostatic stress sigma_v = rho0 g (H0 - y), sigma_h = K0 sigma_v with K0 = 1 - sin(phi), density from the linear
Murnaghan eos (n = 1). Sound speed c = cfac sqrt(2 g H0), bulk modulus K = rho0 c^2 (a stiff granular material; the
result does not depend on cfac as long as c is much larger than the flow velocity).

Yield strength: COLLINS_PLASTICITY_SIMPLE, sqrt(J2) <= mu p with friction_coefficient mu = sin(phi). This is Mohr-Coulomb
in plane strain (sqrt(J2) and p are radius and centre of the Mohr circle, the intermediate principal stress lies midway).
Note: friction_angle = phi would give mu = tan(phi), i.e. a plane-strain Mohr-Coulomb angle arcsin(tan(phi)) = 21.1 deg
instead of 19.8 deg.
"""
import argparse
import math
import os

import numpy as np

H0 = 0.1            # column height [m]
L0 = 0.2            # column width [m]
RHO0 = 2650.0       # bulk density [kg/m^3]
PHI = 19.8          # friction angle [deg]
NU = 0.3            # Poisson ratio
G = 9.81            # gravity [m/s^2], must match GRANULAR_COLLAPSE_GRAVITY in boundary.cu


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", type=int, default=100, help="particles per H0 (dx = H0/res)")
    ap.add_argument("--cfac", type=float, default=10.0, help="sound speed c = cfac sqrt(2 g H0)")
    ap.add_argument("--sml-factor", type=float, default=2.5, help="sml = factor dx (kernel support)")
    ap.add_argument("--wall-layers", type=int, default=3, help="rows of wall particles (at least sml/dx)")
    ap.add_argument("--floor-length", type=float, default=1.0, help="floor from x = 0 to this x [m]")
    ap.add_argument("--jitter", type=float, default=0.05,
                    help="random displacement of the bars particles, uniform in +-jitter dx per coordinate")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tfac", type=float, default=10.0, help="end time t_end = tfac sqrt(H0/g)")
    ap.add_argument("--nout", type=int, default=50, help="number of outputs")
    ap.add_argument("--av-alpha", type=float, default=1.0, help="alpha (with INVISCID_SPH: alpha_max)")
    ap.add_argument("--av-beta", type=float, default=2.0)
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()

    dx = H0 / a.res
    sml = a.sml_factor * dx
    if a.wall_layers < a.sml_factor:
        ap.error("--wall-layers must be at least sml/dx")
    c = a.cfac * math.sqrt(2 * G * H0)
    K = RHO0 * c ** 2
    Gm = 3 * K * (1 - 2 * NU) / (2 * (1 + NU))
    mu = math.sin(math.radians(PHI))
    K0 = 1 - math.sin(math.radians(PHI))
    m = RHO0 * dx ** 2
    t_end = a.tfac * math.sqrt(H0 / G)
    nl = a.wall_layers
    rng = np.random.default_rng(a.seed)

    def geostatic(depth):
        sv = RHO0 * G * depth
        p = sv * (1 + K0) / 2
        sxx = sv * (1 - K0) / 2
        return p, (sxx, 0.0, 0.0, -sxx)

    rho_base = RHO0 * (1 + geostatic(H0)[0] / K)
    rows = []
    # wall (material 0): floor y < 0 for x from -nl dx to floor_length, back wall x < 0 up to 1.2 H0
    for i in range(-nl, int(math.ceil(a.floor_length / dx))):
        for k in range(1, nl + 1):
            x, y = (i + 0.5) * dx, -(k - 0.5) * dx
            rows.append((x, y, m, rho_base if 0 <= x <= L0 else RHO0, 0, (0.0, 0.0, 0.0, 0.0)))
    for i in range(1, nl + 1):
        for k in range(int(math.ceil(1.2 * H0 / dx))):
            x, y = -(i - 0.5) * dx, (k + 0.5) * dx
            rows.append((x, y, m, RHO0 * (1 + geostatic(max(H0 - y, 0.0))[0] / K), 0, (0.0, 0.0, 0.0, 0.0)))
    n_wall = len(rows)
    # aluminium bars (material 1)
    for i in range(int(round(L0 / dx))):
        for k in range(a.res):
            x = (i + 0.5) * dx + a.jitter * dx * rng.uniform(-1, 1)
            y = (k + 0.5) * dx + a.jitter * dx * rng.uniform(-1, 1)
            p, S = geostatic(max(H0 - y, 0.0))
            rows.append((x, y, m, RHO0 * (1 + p / K), 1, S))

    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "column.0000"), "w") as f:
        for x, y, mm, rho, mat, S in rows:
            f.write(f"{x:.15e} {y:.15e} 0.0 0.0 {mm:.15e} {rho:.15e} {mat} " + " ".join(f"{s:.15e}" for s in S) + "\n")

    eos = f"""        eos = {{
            type = 1
            rho_0 = {RHO0}
            bulk_modulus = {K:.10e}
            n = 1.0
            rho_limit = 1.0                  # no tension: p = 0 for rho < rho_0
            shear_modulus = {Gm:.10e}
            yield_stress = 1.0e20            # no saturation (Y_M of COLLINS_PLASTICITY_SIMPLE)
            cohesion = 0.0
            friction_coefficient = {mu:.10f}  # sin(phi), phi = {PHI} deg: Mohr-Coulomb in plane strain
        }};"""
    mat = f"""# test_cases/granular_collapse, written by initial_conditions.py (see setup.txt)
materials = (
    {{
        ID = 0
        name = "floor and back wall"
        sml = {sml:.10e}
        interactions = 30
        artificial_viscosity = {{ alpha = {a.av_alpha}; beta = {a.av_beta}; }};
        wall = {{ type = 1; gravity = [0.0, {-G}]; }};   # VIRTUAL_WALLS, no-slip
{eos}
    }},
    {{
        ID = 1
        name = "aluminium bars (Bui et al. 2008)"
        sml = {sml:.10e}
        interactions = 30
        density_floor = {RHO0:.10e}           # rho >= rho_0: the pressure returns as soon as the bars are compressed
        artificial_viscosity = {{ alpha = {a.av_alpha}; beta = {a.av_beta}; }};
{eos}
    }}
);
"""
    open(os.path.join(a.outdir, "material.cfg"), "w").write(mat)

    info = dict(H0=H0, L0=L0, aspect=H0 / L0, rho0=RHO0, phi=PHI, mu=mu, K0=K0, poisson=NU, g=G, res=a.res, dx=dx,
                sml=sml, c=c, K=K, shear_modulus=Gm, mass=m, cfac=a.cfac, jitter=a.jitter, seed=a.seed,
                floor_length=a.floor_length, wall_layers=nl, n_wall=n_wall, n_bars=len(rows) - n_wall,
                t_collapse=math.sqrt(H0 / G), t_end=t_end, nout=a.nout, dt_out=t_end / a.nout,
                av_alpha=a.av_alpha, av_beta=a.av_beta)
    with open(os.path.join(a.outdir, "setup.txt"), "w") as f:
        for k, v in info.items():
            f.write(f"{k} = {v}\n")
    print(f"{len(rows) - n_wall} bar + {n_wall} wall particles, dx = {dx:g} m, c = {c:.3g} m/s, "
          f"t_end = {t_end:.4g} s in {a.nout} outputs")


if __name__ == "__main__":
    main()
