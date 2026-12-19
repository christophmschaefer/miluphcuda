# Shear damage: homogeneous pure shear against a material-point solution

This test checks the shear damage of Collins et al. (2004) (`SHEAR_DAMAGE` with `COLLINS_PLASTICITY` and
`FRAGMENTATION`): the accumulation dD_s = d(eps_p)/eps_f(P) from the radial-return plastic strain, the pressure
dependence of the plastic strain at failure eps_f(P), and the feedback of the damage on the yield strength,
Y = min((1-D) Y_i + D Y_d, Y_i). It compares the SPH solution in the interior of a cube in homogeneous pure shear with
the solution of the same constitutive model for one material point (`reference.py`).

## Physics and reference solution

The cube is pre-compressed to a pressure P0 (Tillotson, e = 0) and starts with the velocity field
v = epsdot (x0, -y0, 0). The stress is uniform, so the particles keep their velocities, x = x0 (1 + epsdot t),
y = y0 (1 - epsdot t): the flow is isochoric only at t = 0, the velocity gradient is
L = diag(epsdot/(1 + epsdot t), -epsdot/(1 - epsdot t), 0), and the density rises as 1/((1 + epsdot t)(1 - epsdot t)),
by 4 % at epsdot t = 0.2. The state stays homogeneous and free of rotation until the release waves from the free
surfaces arrive. Elastic loading dS/dt = 2 G d (d deviatoric part of L) up to Y(P, D), then plastic flow with the
plastic strain eps_p (sqrt(J2) of the plastic strain, Collins et al. 2004 eq. A7; the output /total_plastic_strain is
the von Mises equivalent ep = 2/sqrt(3) eps_p). The pressure rises by the compression and by the plastic work
(de/dt = (-P tr L + S:d)/rho), so eps_f(P) changes during the run. `reference.py` integrates these equations with 2e5
steps (elastic predictor, radial return, damage increment, as in `plasticityModel()`).

Material (`reference.py`, `MAT`): granite-like Tillotson (rho_0 = 2680 kg/m^3, A = B = 18 GPa, Benz & Asphaug 1999),
G = 10 GPa, and the strength and shear damage parameters of Collins et al. (2004), Table A1: Y_0 = 90 MPa, mu_i = 2,
Y_M = 1.5 GPa, mu_d = 0.8 (Y_0d = 0, eq. A3), P_bd = 1.23 GPa, P_bp = 2.35 GPa. With these, P_bd is the pressure where
Y_d = Y_i and P_bp the one where P = 2 Y_i. The cases (P0 in GPa) cover the regimes of eps_f(P); total strain
epsdot t_end = 0.2:

| case | P0  | eps_f(P0) | Y_i(P0) [GPa] | Y_d(P0) [GPa] | strain at yield | P(t_end) [GPa] | eps_p(t_end) | D_s(t_end) |
|------|-----|-----------|---------------|---------------|-----------------|----------------|--------------|------------|
| p0.0 | 0   | 0.01      | 0.09          | 0             | 0.0046          | 1.00           | 0.163        | 1          |
| p0.6 | 0.6 | 0.0295    | 0.738         | 0.48          | 0.039           | 2.17           | 0.145        | 1          |
| p1.8 | 1.8 | 0.0754    | 1.103         | 1.10 (= Y_i)  | 0.057           | 3.78           | 0.139        | 0.80       |
| p3.5 | 3.5 | 0.540     | 1.264         | 1.26 (= Y_i)  | 0.064           | 5.88           | 0.136        | 0.154      |
| p6.0 | 6   | 1         | 1.352         | 1.35 (= Y_i)  | 0.068           | 8.91           | 0.133        | 0.133      |

In p0.0 and p0.6 the damage softens the material (Y drops from Y_i towards Y_d = mu_d P); from p1.8 on, Y_d > Y_i and
the damage has no effect on Y (semi-brittle and plastic regime, Collins et al. 2004), the test then checks only the
accumulation. In p1.8 the pressure crosses P_bp during the run; in p0.0 the compression raises P to 1 GPa, after
D_s = 1 the strength is Y_d = mu_d P. p0.6 corresponds to the single-cell simple-shear run of Collins et al.
(2004, Fig. 5): stress peak, decline of the yield strength with the damage, D = 1 at
eps_p = eps_f, then frictional strength (here G is smaller, the peak is at 0.039 instead of 0.01).

## Set-up

`build.sh` builds `miluphcuda` from the default `include/parameter.h` with the switches set by `sed` (3D, SOLID,
COLLINS_PLASTICITY, FRAGMENTATION, SHEAR_DAMAGE, no porosity, fixed sml, no fast integration scheme; the tensorial
correction as in the default). It fails if a switch is not found.

`initial_conditions.py`: cube [-1, 1]^3 m on a cubic lattice, dx = 0.04 m (125000 particles, `--dx`), sml = 2.1 dx,
density for P0, e = 0, S = 0, one flaw per particle with an activation threshold of 1e10 (no tensile damage),
artificial viscosity off (homogeneous flow without shocks; the linear term would act as a viscous stress along the
compressive y direction). The central cube |x|, |y|, |z| <= 0.25 m (`--rc`) is checked; the run ends before the
elastic release waves from the surfaces can reach it, t_end = (L - rc)/(1.5 c_L), and epsdot = 0.2/t_end
(about 1370 to 1510 1/s, edge velocities about 1.4 to 1.5 km/s). c_L is taken at the initial state; the factor 1.5
covers the faster waves in the later, more compressed and heated state (with 1.25, the release reached the central cube
in p6.0 during the last outputs).

The time step is limited to t_end/NSTEPS (`-M`, default NSTEPS = 4000): the plastic strain and the damage are
accumulated once per step, which is first order in dt. With 1000 steps, the material-point scheme itself deviates
from the converged reference by 0.03 in D_s and 6 % in sqrt(J2) for p0.0 (the yield strength collapses within about
70 steps), with 4000 steps by 0.008 and 1.8 %, with 10000 steps by 0.003 and 0.7 %.

## Running

```
CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_61 ./build.sh
./run.sh                                          # run_p1.8_rk2_adaptive
for c in p0.0 p0.6 p1.8 p3.5 p6.0; do CASE=$c ./run.sh; done
CASE=p0.6 INTEGRATOR=monaghan_pc ./run.sh         # run_p0.6_monaghan_pc
CASE=p0.0 NSTEPS=10000 ./run.sh
./compare.py --plot shear_damage.png run_*
./reference.py --case p0.6                        # the reference solution alone
```

`compare.py` compares every output with t > 0 with the reference at the same time (the output at t = 0 is written
before the first rhs, /p is not set there): in the central cube (moved with the flow), the means of /damage_shear,
sqrt(J2) from /deviatoric_stress, /p and /total_plastic_strain, the spread of the damage, the density against
rho_ref(t), the tensile damage (must stay 0) and /damage_total (must equal min(1, D_s)). It prints PASS or FAIL for the
largest errors against the tolerances `TOL` (preliminary: 0.02 absolute for D_s and its spread; 2 % for sqrt(J2) and
1 % for P relative to max(P, sqrt(J2), Y_0), plus the pressure error A 1e-3 of a density error at the tolerance;
3 % for ep with a floor of 2e-3; 1e-3 for rho/rho_ref). Note that a run in which the damage simply does not grow fails
in all cases with D_s(t_end) > 0.02.

The continuity equation uses the raw kernel gradient (TENSORIAL_CORRECTION_FOR_DRHODT 0). On the cubic lattice it
under-estimates the (small, second-order) compression rate by about 5 %: rho/rho_ref - 1 reaches about -5e-4, which
gives pressure errors of 1e7 Pa (5 % in p0.0, < 1.5 % in the other cases).

Since a drift of the pressure (density or energy) changes eps_f(P) and Y(P, D), `compare.py` also checks the
constitutive model on the SPH state itself: D_s integrated from the output, sum of sqrt(3)/2 d(ep) / eps_f(P), against
/damage_shear; sqrt(J2) against Y(P, D) of the SPH state where the material is plastic; P_Tillotson(rho, e) against
/p. It prints the drift of the state (rho/rho_0 - 1, e vs. e_ref) to locate a pressure error.

## Results

cpt-endor (GTX 1080 Ti, sm_61), December 2026, rk2_adaptive, dx = 0.04 m (125000 particles, 1728 in the central
cube), NSTEPS = 4000, 20 outputs; all five cases PASS, against the reference and for the constitutive model on the SPH
state. Largest errors over all outputs:

| case | D_s    | sqrt(J2) | P       | ep      | rho/rho_ref | D_self  | Y_self  |
|------|--------|----------|---------|---------|-------------|---------|---------|
| p0.0 | 7.0e-3 | 5.0e-3   | 6.8e-3  | 4.7e-3  | 7.6e-4      | 2.0e-3  | 1.0e-2  |
| p0.6 | 6.7e-3 | 4.1e-3   | 5.2e-3  | 8.4e-3  | 7.6e-4      | 5.5e-4  | 1.7e-3  |
| p1.8 | 1.2e-2 | 3.2e-4   | 3.7e-3  | 1.2e-3  | 7.6e-4      | 1.4e-3  | 2.8e-4  |
| p3.5 | 6.3e-4 | 1.4e-4   | 3.1e-3  | 5.4e-4  | 7.6e-4      | 8.8e-5  | 2.1e-4  |
| p6.0 | 1.1e-4 | 1.2e-4   | 2.7e-3  | 8.4e-4  | 7.6e-4      | 4e-17   | 1.5e-4  |
| TOL  | 2e-2   | 2e-2     | 1e-2    | 3e-2    | 1e-3        | 3e-2    | 2e-2    |

The spread of D_s in the central cube stays below 2e-4, the tensile damage is 0, /damage_total = min(1, D_s), and
P_Tillotson(rho, e) reproduces /p to machine precision.

- The deviation of the density is the same in all cases (to all printed digits), so it is kinematic: rho/rho_ref - 1
  first falls as about -0.05 (epsdot t)^2, reaches -6.4e-4 at about 65 % of t_end and rises to +7.6e-4 at t_end.
  Most likely the raw kernel gradient in drhodt (TENSORIAL_CORRECTION_FOR_DRHODT 0) on the increasingly distorted
  lattice (not yet checked with TENSORIAL_CORRECTION_FOR_DRHODT 1). It causes the pressure errors of a few 1e-3,
  and the largest damage error, in p1.8, where eps_f(P) is steepest (P_bd < P < P_bp): D_s is 0.011 above the
  reference while D_self, integrated from the SPH state, agrees to 1.4e-3.
- Y_self is largest in p0.0 (1 %, relative to Y_0 = 90 MPa): at the first output, while D_s jumps to 1 within a
  few steps, sqrt(J2) = 8.2 MPa vs. Y(P, D) = 7.3 MPa. Presumably because plasticityModel() uses the damage of the
  previous stage (damageLimit() runs before it); not checked.

Not yet run: the predictor-corrector integrators (monaghan_pc, euler_pc) and a resolution study (DX = 0.02).

With SAFETY = 1.25 (first runs), the release from the surfaces reached the central cube in p6.0 during the last
outputs (spread of D_s up to 3e-3, density falling); hence SAFETY = 1.5.
