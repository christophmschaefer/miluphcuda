# Porous shock: 1D compaction shock of the p-alpha model against the analytical solution

This test checks the p-alpha porosity model (`PALPHA_POROSITY`) and the time integrators against an exact solution:
a piston that drives a compaction shock into porous material. It compares the treatments of the distention (return
mapping, integration of dalpha/dt with and without the reloading check) and the integrators, which the 3D comparison
in `test_cases/porous_impact` cannot do (there, kdk and rk2_adaptive differ without the return mapping, but neither
is a reference). With the pumice of Jutzi et al. (2009), a series of piston velocities gives the Hugoniot P(u_p),
which Jutzi et al. (2009, Fig. 2) compare with the shock wave data of pumice (Ahrens and Johnson 1995).
`test_cases/porous_crush` simulates the quasi-static compression experiment from which the crush curve of this pumice
was fitted.

## Physics and analytical solution

Materials (`analytic.py`, `--material`, no strength, HYDRO):
- `dart`: matrix and crush curve of the DART runs (material_seg1.cfg, segment A): Tillotson matrix with
  rho_s0 = 3200 kg/m^3, A = B = 35.9 GPa, alpha_0 = 1.818182 (45 % porosity, rho_0 = 1760 kg/m^3), crush curve
  style 1 with p_t = p_s, i.e. alpha_cc(P) = 1 + (alpha_0 - 1) ((p_s - P)/(p_s - p_e))^2 between p_e = 1 MPa and
  p_s = 20 MPa;
- `pumice`: Jutzi et al. (2009), Tables 1 and 2: Tillotson with basalt parameters and rho_s0 = 2327 kg/m^3,
  alpha_0 = 4.64 (78 % porosity, rho_0 = 502 kg/m^3), crush curve style 1 (Jutzi et al. 2008, Eq. 21) with
  p_e = 1 MPa, p_t = 68 MPa, p_s = 213 MPa, alpha_t = 1.90, n1 = 12, n2 = 3, fitted to the measured crush curve. The
  2008 paper gives p_t = 6.8e9 dyn/cm^2 > p_s, a typo.

With [dalpha/dP]_elastic = 0, the porous material below p_e has the stiffness of the matrix: at constant alpha,
dP/drho = dP_s/drho_s, so elastic waves run with the matrix sound speed c = sqrt(A/rho_s0) (3349 and 3387 m/s), not
with `cs_porous`. A piston faster than u_1 = p_e/(rho_0 c) (0.17 and 0.59 m/s) drives two waves into the material:

1. an elastic precursor to P_1 = p_e at about c, with alpha = alpha_0;
2. a compaction shock to P_2 with alpha_2 = alpha_cc(P_2), u_2 = u_p, at U_2,

both from the Rankine-Hugoniot conditions with the Tillotson matrix EOS, P = P_s(alpha rho, e)/alpha. `analytic.py`
also checks that the compaction wave is a single steady shock (Hugoniot below the Rayleigh line). The thermal term of
the Tillotson EOS is large behind the compaction shock (about half of the matrix pressure for the DART matrix at
u_p = 40 m/s; for pumice above u_p = 500 m/s the density behind the shock decreases with u_p, the anomalous Hugoniot
of highly porous materials).

| case      | u_p      | P_2       | alpha_2 | rho_2 [kg/m^3] | e_2 [J/kg] | U_2 [m/s] | front speed (lab) |
|-----------|----------|-----------|---------|----------------|------------|-----------|-------------------|
| partial   | 40 m/s   | 9.750 MPa | 1.2381  | 2585.0         | 974.6      | 124.98    | 84.98 m/s         |
| full      | 100 m/s  | 39.97 MPa | 1       | 3200.6         | 5238.8     | 221.98    | 121.98 m/s        |
| pumice50  | 50 m/s   | 4.903 MPa | 3.1845  | 730.92         | 1846.4     | 158.08    | 108.08 m/s        |
| pumice200 | 200 m/s  | 31.18 MPa | 1.5699  | 1479.5         | 21200      | 302.28    | 102.28 m/s        |

`./analytic.py --material pumice --hugoniot 50 100 200 500 1000 2000` prints the Hugoniot.

## Set-up

`parameter.h`: the default `include/parameter.h` with `DIM 1`, `HYDRO`, `PALPHA_RETURN_MAPPING 1` (and
`PALPHA_ELASTIC_RELOADING 1`), fixed smoothing length, no tensorial correction, no fast integration scheme.
`build.sh` builds three executables: `miluphcuda_rm` (return mapping), `miluphcuda_reload` (alpha integrated, with
the reloading check) and `miluphcuda_jutzi` (alpha integrated without it, Jutzi et al. 2008, as in the DART runs).

`initial_conditions.py`: two slabs of length L that move with +-u_p towards each other and touch at x = 0. By
symmetry the contact plane stays at rest and acts as a rigid piston for both slabs. dx = 0.25 mm (`--dx`),
sml = 3 dx, artificial viscosity alpha = 1, beta = 2 (`--av`), `cs_porous` = matrix sound speed (the actual elastic
wave speed, see above; with the 1000 m/s of the DART runs, the time step would be too large for the precursor). The
run ends when the compaction front is 0.25 m from the contact (`--front`); L (5 to 8 m) is chosen such that the
precursor, reflected as a release wave at the free ends, does not reach the compaction front before.

The compaction front is slow compared to the sound speed that enters the artificial viscosity, so the linear term
acts like a physical viscosity nu = alpha_AV c sml and smears the front over about nu/u_p (0.25 m at dx = 1 mm for
the partial case, `compare.py` prints this estimate). The first runs (front at 0.1 m, dx = 1 mm) had no plateau
behind the front at all; the errors of the return mapping decreased with the resolution as first order (P_2: -23 %,
-15 %, -7.6 % at dx = 1, 0.5 and 0.25 mm). Hence the smaller dx and the longer run, and the control run with
alpha_AV = 0.2 (`AV="0.2 2"`).

## Running

```
CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_61 ./build.sh     # miluphcuda_rm, _reload, _jutzi
./run.sh                                                          # run_partial_rm_kdk
VARIANT=jutzi INTEGRATOR=rk2_adaptive ./run.sh                    # run_partial_jutzi_rk2_adaptive
CASE=full DX=1e-3 AV="0.2 2" ./run.sh                             # run_full_rm_kdk_dx1e-3_av0.2
CASE=pumice200 ./run.sh                                           # run_pumice200_rm_kdk
./compare.py --plot partial.png run_partial_*
./compare.py --hugoniot --plot hugoniot.png [--data pumice_data.txt] run_pumice*_rm_kdk
```

`compare.py` compares the last output of each run with the analytical solution: the mean P, alpha, rho, e and v of the
compacted state between 0.2 and 0.6 times the front distance (away from the wall and the front), the speed of the
compaction front (alpha halfway between alpha_0 and alpha_2) between half the run time and the end, the pressure and the
(constant) distention of the precursor state, the largest distance of a particle above the crush curve, alpha -
alpha_cc(P), and the total energy. It prints PASS or FAIL against the tolerances `TOL` (preliminary: 1 % for P_2, rho_2,
v_2, and alpha_2 in units of alpha_0 - 1, 3 % for e_2, 2 % for the front speed, 5 % for P_1, 1e-4 for the change of
alpha in the precursor, 1e-3 above the crush curve and in the energy; `TOL_SMEARED` for wide fronts), and for
information the position and the estimated width of the front, the asymmetry of the two slabs and the wall heating at
the contact (the usual SPH start-up error of a shock at a wall, excluded from the comparison). With `--hugoniot`, it
prints P_2 and the front speed of runs with different u_p against the analytical Hugoniot, and plots P(u_p) with
measured points from `--data` (columns u_p [m/s], P [Pa]).

## Results (cpt-endor)

First runs (patch 0037, dx = 1 mm, front at 0.1 m):
- Return mapping: kdk and rk2_adaptive agree to about 1e-4; full compaction passes all state checks but P_2 (-2.6 %),
  the front is within 1 %; no particle above the crush curve; partial compaction limited by the smearing (above).
- alpha integrated (reload, jutzi): at the first contact, the pressure jumps elastically to about rho c u_p, far
  above p_s, where dalpha/dP = 0, and alpha freezes at alpha_0. reload with kdk at u_p = 100 m/s does not compact at
  all (the slabs stop elastically at 280 MPa), jutzi with kdk leaves the first 3 cm at the contact uncompacted, and
  rk2_adaptive with -Q 1e-3 shows particles up to 0.32 above the crush curve. rk2_adaptive with -Q 1e-4 mostly
  avoids it because its error control keeps the first steps small.

Patch 0038 (dx = 0.25 mm, front at 0.25 m):

| run                      | P_2      | alpha_2  | e_2      | front speed | above crush curve | remark                |
|--------------------------|----------|----------|----------|-------------|-------------------|-----------------------|
| full, rm, kdk and rk2    | -0.33 %  | 0        | -0.02 %  | -0.46 %     | 1e-12             | all checks passed     |
| full, jutzi, kdk         | -0.32 %  | 0        | -0.01 %  | -0.46 %     | 0.82              | frozen at the contact |
| full, jutzi, rk2         | -0.32 %  | 7e-6     | -0.01 %  | -0.46 %     | 0.04              |                       |
| full, reload, rk2        | +7.2 %   | +0.066   | -0.42 %  | +12.4 %     | 0.11              | 40 min                |
| full, reload, kdk        | +595 %   | +0.88    | -3.9 %   | -100 %      | 0.82              | no compaction         |
| partial, rm, kdk and rk2 | -1.38 %  | +0.0077  | +8.2 %   | +1.98 %     | 1e-12             | smeared front         |
| partial, reload, kdk     | +0.45 %  | +0.030   | +9.2 %   | +5.3 %      | 0.79              |                       |
| pumice200, rm, kdk       | -0.34 %  | +0.0003  | -0.08 %  | -0.07 %     | 1e-12             | all checks passed     |
| pumice200, jutzi, rk2    | -0.34 %  | +0.0003  | -0.08 %  | -0.07 %     | 0.17              |                       |

(alpha_2 in units of alpha_0 - 1.) For the partial case, reload and jutzi with rk2_adaptive agree with the return
mapping to 1e-6 in the plateau. Control runs of the partial case with rm and kdk: the errors of P_2 decrease with the
resolution (-6.4 %, -2.5 %, -1.4 % at dx = 1, 0.5, 0.25 mm, order about 1.8, extrapolated about -1 %), and dx = 1 mm
with alpha_AV = 0.2 gives the same errors as dx = 0.25 mm with alpha_AV = 1: the smearing comes from the artificial
viscosity. The front is about 0.2 m wide, three times the estimate, so the material behind it was compacted while the
front was still forming (hence TOL_SMEARED). Full compaction with alpha_AV = 0.2 at dx = 1 mm passes all checks.

Hugoniot of pumice with rm and kdk: P_2 -1.3 %, -0.6 %, -0.3 %, +0.3 %, +2.9 %, +4.0 % and front speed +1.9 %, +0.2 %,
-0.1 %, +0.1 %, +1.6 %, +1.6 % at u_p = 50, 100, 200, 500, 1000, 2000 m/s; the larger errors at high u_p are not
understood yet: at 2000 m/s they do not depend on the resolution (P_2 +4.0 %, +4.0 %, +4.1 %, front speed +1.7 %, +1.6
%, +1.7 % at dx = 0.5, 0.25, 0.125 mm), while e_2 and v_2 agree to 1e-4 and rho_2 is 0.57 % too high. In this expanded
Tillotson state (eta = 0.79) the thermal term and A mu nearly cancel, so 0.6 % in rho give about 4 % in P; but the front
speed does not fit the Rankine-Hugoniot conditions with these states. The two slabs are strongly asymmetric (0.5 to
0.7), which points to an interpenetration of the slabs at the contact (closing speed 4 km/s); a run against a rigid wall
would exclude it. jutzi with rk2_adaptive leaves particles 0.12 to 2.1 above the crush curve, and the runs at u_p = 500
and 1000 m/s aborted (`depth < MAXDEPTH` in the tree: particles on top of each other).