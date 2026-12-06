#!/usr/bin/env python3
"""Initial conditions for the porous impact test (DART-like impact into a porous, pre-damaged regolith matrix with
embedded boulders), with the materials of the DART runs of December 2026 (Raducan et al. 2026, A&A 715, L2, Table A.1,
segment A of the fast integration scheme, i.e. the full moduli).

Writes into --outdir:
    impact.0000       particles (ascii, format for the parameter.h of this directory, see below)
    impact.0000.mass  one gravitating point mass above the impact point, whose rmin removes the fast ejecta
    material.cfg      materials 0 matrix, 1 boulders, 2 projectile
    setup.txt         the parameters

Target: box of --width x --width x --depth m, simple cubic lattice with spacing --dx, surface at z = 0, porous matrix
(alpha_0 = 1.818182, fully damaged, Collins strength) with three boulders (spheres of 1 m radius, alpha_0 = 1.11,
Weibull flaws m = 9.5, k = 4.5e27 m^-3), one of them below the impact point.
Projectile: sphere of 579.4 kg, rho = 1000 kg/m^3 (r = 0.517 m), 6145 m/s vertical, touching the target at t = 0,
lattice columns midway between those of the target, shifted at random by up to 0.1 dx.
Point mass: Didymos mass 5.28e11 kg at z = --pm-height above the impact point, rmin = --pm-rmin: SPH particles that
get closer are removed (REMOVAL_LOG), i.e. the ejecta above about --pm-height - --pm-rmin. Its gravity, about 0.01
m/s^2, does not matter here.

Input format (DIM 3, SOLID, INTEGRATE_DENSITY, INTEGRATE_ENERGY, READ_INITIAL_SML_FROM_PARTICLE_FILE, FRAGMENTATION,
PALPHA_POROSITY): x y z vx vy vz m rho e sml material numflaws D^(1/3) S(9) alpha_jutzi p flaws...
"""
import argparse
import os

import numpy as np

RHO_GRAIN = 3200.0
ALPHA_MATRIX = 1.818182
ALPHA_BOULDER = 1.11
M_PROJ = 579.4
RHO_PROJ = 1000.0
V_IMP = 6145.0
WEIBULL_M = 9.5
WEIBULL_K = 4.5e27       # m^-3
BOULDERS = [(0.8, 0.0, -1.7), (-3.0, 1.5, -1.3), (1.0, -3.5, -1.5)]   # centres [m], radius BOULDER_R
BOULDER_R = 1.0
MAX_NUM_FLAWS = 48       # as in parameter.h

MATERIAL = """# miluphcuda material config, porous impact test (materials of the DART runs, segment A: full moduli)
# IDs: 0 matrix, 1 boulders, 2 projectile; fast_integration: switch at transition_time to the reduced bulk modulus
materials = (
    {{
        ID = 0
        name = "matrix (granular, pre-damaged)"
        sml = {sml}
        interactions = 30
        factor_sml_min = 0.5
        factor_sml_max = 2.0
        artificial_viscosity = {{ alpha = 1.0; beta = 2.0; }};
        fast_integration = {{ transition_time = {tt}; bulk_modulus = {kfast}; }};
        eos =
        {{
            type = 5
            shear_modulus = 20980000000.0
            bulk_modulus = 35900000000.0
            till_rho_0 = 3200.0
            till_A = 35900000000.0
            till_B = 35900000000.0
            till_E_0 = 487000000.0
            till_E_iv = 4720000.0
            till_E_cv = 18200000.0
            till_a = 0.5
            till_b = 1.5
            till_alpha = 5.0
            till_beta = 5.0
            rho_limit = 0.0
            cs_limit = 1000.0
            crushcurve_style = 1
            porjutzi_p_elastic = 1000000.0
            porjutzi_p_transition = 20000000.0
            porjutzi_p_compacted = 20000000.0
            porjutzi_alpha_0 = 1.818182
            porjutzi_alpha_e = 1.818182
            porjutzi_alpha_t = 1.0
            porjutzi_n1 = 2.0
            porjutzi_n2 = 2.0
            cs_porous = 1000.0
            yield_stress = 100000000.0
            cohesion = 0.1
            friction_coefficient = 0.65
            cohesion_damaged = 0.1
            friction_coefficient_damaged = 0.65
            melt_energy = 3400000.0
        }};
    }},
    {{
        ID = 1
        name = "boulders (Weibull flaws)"
        sml = {sml}
        interactions = 30
        factor_sml_min = 0.5
        factor_sml_max = 2.0
        artificial_viscosity = {{ alpha = 1.0; beta = 2.0; }};
        fast_integration = {{ transition_time = {tt}; bulk_modulus = {kfast}; }};
        eos =
        {{
            type = 5
            shear_modulus = 20980000000.0
            bulk_modulus = 35900000000.0
            till_rho_0 = 3200.0
            till_A = 35900000000.0
            till_B = 35900000000.0
            till_E_0 = 487000000.0
            till_E_iv = 4720000.0
            till_E_cv = 18200000.0
            till_a = 0.5
            till_b = 1.5
            till_alpha = 5.0
            till_beta = 5.0
            rho_limit = 0.0
            cs_limit = 1000.0
            crushcurve_style = 1
            porjutzi_p_elastic = 1000000.0
            porjutzi_p_transition = 40000000.0
            porjutzi_p_compacted = 40000000.0
            porjutzi_alpha_0 = 1.11
            porjutzi_alpha_e = 1.11
            porjutzi_alpha_t = 1.0
            porjutzi_n1 = 2.0
            porjutzi_n2 = 2.0
            cs_porous = 3000.0
            yield_stress = 1000000000.0
            cohesion = 10000000.0
            friction_coefficient = 0.8
            cohesion_damaged = 0.0
            friction_coefficient_damaged = 0.8
            melt_energy = 3400000.0
        }};
    }},
    {{
        ID = 2
        name = "projectile"
        sml = {sml}
        interactions = 30
        factor_sml_min = 0.5
        factor_sml_max = 2.0
        artificial_viscosity = {{ alpha = 1.0; beta = 2.0; }};
        fast_integration = {{ transition_time = {tt}; bulk_modulus = {kfast}; }};
        eos =
        {{
            type = 2
            shear_modulus = 1000000000.0
            bulk_modulus = 1000000000.0
            till_rho_0 = 1000.0
            till_A = 1000000000.0
            till_B = 1000000000.0
            till_E_0 = 5000000.0
            till_E_iv = 3000000.0
            till_E_cv = 13900000.0
            till_a = 0.5
            till_b = 1.63
            till_alpha = 5.0
            till_beta = 5.0
            rho_limit = 0.0
            cs_limit = 300.0
            yield_stress = 1000000000.0
            cohesion = 0.0
            friction_coefficient = 0.0
            cohesion_damaged = 0.0
            friction_coefficient_damaged = 0.0
            melt_energy = 1000000.0
        }};
    }}
);
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dx", type=float, default=0.2, help="lattice spacing [m]")
    ap.add_argument("--sml-factor", type=float, default=2.36, help="sml = factor dx (about 55 neighbours)")
    ap.add_argument("--width", type=float, default=14.0, help="lateral size of the target [m]")
    ap.add_argument("--depth", type=float, default=7.0, help="depth of the target [m]")
    ap.add_argument("--transition-time", type=float, default=1e3,
                    help="time of the switch of the fast integration scheme [s], default: no switch")
    ap.add_argument("--fast-bulk-modulus", type=float, default=3.59e8, help="bulk modulus after the switch [Pa]")
    ap.add_argument("--pm-height", type=float, default=60.0, help="height of the point mass above the impact [m]")
    ap.add_argument("--pm-rmin", type=float, default=50.0, help="removal radius of the point mass [m]")
    ap.add_argument("--jitter", type=float, default=0.1, help="random shift of the projectile [dx]")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    dx, sml = a.dx, a.sml_factor * a.dx
    os.makedirs(a.outdir, exist_ok=True)

    # target lattice, columns at x, y = (i + 1/2) dx, layers at z = -(k + 1/2) dx
    n = int(round(a.width / dx))
    nz = int(round(a.depth / dx))
    c = (np.arange(n) + 0.5) * dx - 0.5 * n * dx
    zc = -(np.arange(nz) + 0.5) * dx
    X, Y, Z = np.meshgrid(c, c, zc, indexing="ij")
    xt = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    mat = np.zeros(len(xt), dtype=int)
    for b in BOULDERS:
        mat[np.sum((xt - np.array(b)) ** 2, axis=1) < BOULDER_R ** 2] = 1
    alpha = np.where(mat == 1, ALPHA_BOULDER, ALPHA_MATRIX)
    rho_t = RHO_GRAIN / alpha
    m_t = rho_t * dx ** 3

    # projectile: lattice points with columns midway between those of the target (centre at a target column
    # corner), radius chosen so that N dx^3 is closest to the sphere volume
    rp = (3 * M_PROJ / (4 * np.pi * RHO_PROJ)) ** (1 / 3)
    k = int(np.ceil(rp / dx)) + 2
    g = np.arange(-k, k + 1) * dx
    P = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    r = np.linalg.norm(P, axis=1)
    order = np.sort(np.unique(np.round(r / dx, 6))) * dx
    vol = 4 / 3 * np.pi * rp ** 3
    best = min(order, key=lambda rr: abs(np.sum(r <= rr + 1e-9 * dx) * dx ** 3 - vol))
    xp = P[r <= best + 1e-9 * dx]
    zmin_p = xp[:, 2].min()
    xp = xp + np.array([0.0, 0.0, dx / 2 - zmin_p])          # lowest layer half a spacing above the surface
    xp[:, :2] += rng.uniform(-a.jitter, a.jitter, size=2) * dx
    xp[:, 2] += rng.uniform(0, a.jitter) * dx
    m_p = M_PROJ / len(xp)

    # Weibull flaws for the boulders (Benz & Asphaug 1995): random picks until every particle has one
    ib = np.where(mat == 1)[0]
    nb = len(ib)
    vb = nb * dx ** 3
    flaws = [[] for _ in range(nb)]
    picked = np.zeros(nb, bool)
    npicked, i = 0, 0
    while npicked < nb:
        i += 1
        j = rng.integers(nb)
        if not picked[j]:
            picked[j] = True
            npicked += 1
        flaws[j].append((i / (WEIBULL_K * vb)) ** (1 / WEIBULL_M))
    nmax = max(len(f) for f in flaws)
    if nmax > MAX_NUM_FLAWS:
        raise SystemExit("max. number of flaws per particle %d > MAX_NUM_FLAWS %d" % (nmax, MAX_NUM_FLAWS))
    flaw_of = {p: f for p, f in zip(ib, flaws)}

    fn = os.path.join(a.outdir, "impact.0000")
    zeros9 = " ".join(["0"] * 9)
    with open(fn, "w") as f:
        for q in range(len(xt)):
            fl = flaw_of.get(q, [])
            d = 1.0 if mat[q] == 0 else 0.0       # matrix fully damaged
            f.write("%.10e %.10e %.10e 0 0 0 %.10e %.10e 0 %.6e %d %d %g %s %.7g 0%s\n"
                    % (xt[q, 0], xt[q, 1], xt[q, 2], m_t[q], rho_t[q], sml, mat[q], len(fl), d, zeros9, alpha[q],
                       "".join(" %.10e" % e for e in fl)))
        for q in range(len(xp)):
            f.write("%.10e %.10e %.10e 0 0 %.10e %.10e %.10e 0 %.6e 2 0 0 %s 1 0\n"
                    % (xp[q, 0], xp[q, 1], xp[q, 2], -V_IMP, m_p, RHO_PROJ, sml, zeros9))
    with open(fn + ".mass", "w") as f:
        f.write("0 0 %.6e 0 0 0 5.28e11 %.6e 1e7 0\n" % (a.pm_height, a.pm_rmin))
    with open(os.path.join(a.outdir, "material.cfg"), "w") as f:
        f.write(MATERIAL.format(sml=sml, tt=a.transition_time, kfast=a.fast_bulk_modulus))
    setup = dict(dx=dx, sml=sml, n_target=len(xt), n_matrix=int(np.sum(mat == 0)), n_boulder=nb,
                 n_projectile=len(xp), projectile_mass=M_PROJ, projectile_volume_ratio=len(xp) * dx ** 3 / vol,
                 v_imp=V_IMP, flaws=i, max_flaws_per_particle=nmax, transition_time=a.transition_time,
                 fast_bulk_modulus=a.fast_bulk_modulus, pm_height=a.pm_height, pm_rmin=a.pm_rmin,
                 alpha_matrix=ALPHA_MATRIX, alpha_boulder=ALPHA_BOULDER, seed=a.seed)
    with open(os.path.join(a.outdir, "setup.txt"), "w") as f:
        for kk, v in setup.items():
            f.write("%s = %s\n" % (kk, v))
    print("porous_impact: %d target (%d boulder) + %d projectile particles, dx = %g m, sml = %g m, %d flaws "
          "(max %d per particle)" % (len(xt), nb, len(xp), dx, sml, i, nmax))


if __name__ == "__main__":
    main()
