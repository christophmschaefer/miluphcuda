# Porous shock: 1D compaction shock of the p-alpha model against the analytical solution

This test checks the p-alpha porosity model (`PALPHA_POROSITY`) and the time integrators against an exact solution:
a piston that drives a compaction shock into porous material. It decides between the treatments of the distention
(return mapping, integration of dalpha/dt with and without the reloading check) and between the integrators, which
the 3D comparison in `test_cases/porous_impact` cannot do (there, kdk and rk2_adaptive differ without the return
mapping, but neither is a reference).

## Physics and analytical solution

Matrix and crush curve of the DART runs (material_seg1.cfg, segment A): Tillotson matrix with rho_s0 = 3200 kg/m^3,
A = B = 35.9 GPa, alpha_0 = 1.818182 (45 % porosity, rho_0 = 1760 kg/m^3), crush curve style 1 with p_t = p_s, i.e.
alpha_cc(P) = 1 + (alpha_0 - 1) ((p_s - P)/(p_s - p_e))^2 between p_e = 1 MPa and p_s = 20 MPa, no strength (HYDRO).

With [dalpha/dP]_elastic = 0, the porous material below p_e has the stiffness of the matrix: at constant alpha,
dP/drho = dP_s/drho_s, so elastic waves run with the matrix sound speed c = sqrt(A/rho_s0) = 3349 m/s, not with
`cs_porous`. A piston with u_p above 0.17 m/s therefore drives two waves into the material at rest (`analytic.py`):

1. an elastic precursor to P_1 = p_e at U_1 = 3350 m/s, with alpha = alpha_0;
2. a compaction shock to P_2 with alpha_2 = alpha_cc(P_2), u_2 = u_p, at U_2,

both from the Rankine-Hugoniot conditions with the Tillotson matrix EOS, P = P_s(alpha rho, e)/alpha. `analytic.py`
also checks that the compaction wave is a single steady shock (Hugoniot below the Rayleigh line). Note that the
thermal term of the Tillotson EOS contributes about half of the matrix pressure behind the compaction shock.

| case    | u_p      | P_2       | alpha_2 | rho_2 [kg/m^3] | e_2 [J/kg] | U_2 [m/s] | front speed (lab) |
|---------|----------|-----------|---------|----------------|------------|-----------|-------------------|
| partial | 40 m/s   | 9.750 MPa | 1.2381  | 2585.0         | 974.6      | 124.98    | 84.98 m/s         |
| full    | 100 m/s  | 39.97 MPa | 1       | 3200.6         | 5238.8     | 221.98    | 121.98 m/s        |

## Set-up

`parameter.h`: the default `include/parameter.h` with `DIM 1`, `HYDRO`, `PALPHA_RETURN_MAPPING 1` (and
`PALPHA_ELASTIC_RELOADING 1`), fixed smoothing length, no tensorial correction, no fast integration scheme.
`build.sh` builds three executables: `miluphcuda_rm` (return mapping), `miluphcuda_reload` (alpha integrated, with
the reloading check) and `miluphcuda_jutzi` (alpha integrated without it, Jutzi et al. 2008, as in the DART runs).

`initial_conditions.py`: two slabs of length L that move with +-u_p towards each other and touch at x = 0. By
symmetry the contact plane stays at rest and acts as a rigid piston for both slabs. dx = 1 mm (`--dx`), sml = 3 dx,
artificial viscosity alpha = 1, beta = 2, `cs_porous` = matrix sound speed (the actual elastic wave speed, see
above; with the 1000 m/s of the DART runs, the time step would be too large for the precursor). L (about 3.1 m) is
chosen such that the precursor, reflected as a release wave at the free ends, does not reach the compaction front
before t_end = 1.2 ms, when the front is about 0.10 m (partial) and 0.15 m (full) from the contact.

## Running

```
CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_61 ./build.sh     # miluphcuda_rm, _reload, _jutzi
./run.sh                                                          # run_partial_rm_kdk
VARIANT=jutzi INTEGRATOR=rk2_adaptive ./run.sh                    # run_partial_jutzi_rk2_adaptive
CASE=full DX=5e-4 ./run.sh                                        # run_full_rm_kdk_dx5e-4
./compare.py --plot partial.png run_partial_*
```

`compare.py` compares the last output of each run with the analytical solution: the mean P, alpha, rho, e and v of
the compacted state between 0.3 and 0.8 times the front distance (away from the wall and the front), the position
of the compaction front (alpha halfway between alpha_0 and alpha_2), the pressure and the (constant) distention of
the precursor state, the largest distance of a particle above the crush curve, alpha - alpha_cc(P), and the total
energy. It prints PASS or FAIL against the tolerances `TOL` (preliminary: 1 % for P_2, rho_2, v_2, and alpha_2 in
units of alpha_0 - 1, 3 % for e_2, 2 % for the front position, 5 % for P_1, 1e-3 above the crush curve and in the
energy), and for information the asymmetry of the two slabs and the wall heating at the contact (the usual
SPH start-up error of a shock at a wall, excluded from the comparison).
