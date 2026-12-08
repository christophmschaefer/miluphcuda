# Porous impact: DART-like impact into a porous regolith target with boulders

This test checks the time integrators on the physics of the DART runs of December 2026, at a resolution that runs in
minutes to an hour on one GPU. It is a comparison test, kdk against rk2_adaptive, not a comparison with an
experiment. It covers together:
- the p-alpha porosity model (`PALPHA_POROSITY`, crush curve style 1, without and with `PALPHA_RETURN_MAPPING`);
- the Collins et al. (2004) strength (`COLLINS_PLASTICITY`) of a fully damaged matrix;
- Grady-Kipp damage (`FRAGMENTATION`) in boulders with Weibull flaws, and material boundaries with different
  distention;
- the fast integration scheme (`FAST_INTEGRATION_SCHEME`), with a switch of the bulk modulus during the run;
- variable smoothing length, self-gravity (`-s -g`) and a gravitating point mass that removes particles
  (`GRAVITATING_POINT_MASSES`, `REMOVAL_LOG`).

## Set-up

`parameter.h` has the compile-time switches of the DART runs (`cms_devel` b3de340 with the removal log): the default
`include/parameter.h` with `GRAVITATING_POINT_MASSES`, `REMOVAL_LOG`, `FRAGMENTATION`, `COLLINS_PLASTICITY` set to 1,
`COLLINS_PLASTICITY_SIMPLE` and `PALPHA_ELASTIC_RELOADING` set to 0, and `MAX_NUM_FLAWS 48`.

`initial_conditions.py` (options with `-h`):
- Materials of the DART runs (Raducan, Karatekin & Popescu 2026, A&A 715, L2, Table A.1), segment A of the fast
  integration scheme (full moduli):
  matrix (ID 0): Tillotson with p-alpha, alpha_0 = 1.818182 (45 % porosity), crush curve 1 to 20 MPa, Collins
  strength with cohesion 0.1 Pa and friction 0.65, fully damaged;
  boulders (ID 1): alpha_0 = 1.11, crush curve 1 to 40 MPa, cohesion 10 MPa (intact), Weibull flaws m = 9.5,
  k = 4.5e27 m^-3;
  projectile (ID 2): Tillotson, rho = 1000 kg/m^3.
- Target 14 m x 14 m x 7 m, simple cubic lattice with dx = 0.2 m (171500 particles), sml = 2.36 dx (about 55
  neighbours, as with the HCP lattice of the DART runs). Three boulders of 1 m radius (1532 particles), one of them
  below the impact point at (0.8, 0, -1.7) m.
- Projectile: 579.4 kg, 81 particles, 6145 m/s vertical, touching the target at t = 0, columns midway between those of
  the target, shifted at random by up to 0.1 dx.
- Point mass of 5.28e11 kg (Didymos) 60 m above the impact point with rmin = 50 m: ejecta that rise more than about
  10 m are removed and logged in `removed_particles.txt`. Its gravity (0.01 m/s^2) does not matter here.
- 20 outputs up to 20 ms.

## Running

```
CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_61 ./build.sh      # miluphcuda and miluphcuda_rm
INTEGRATOR=rk2_adaptive ./run.sh; ./run.sh                           # run_prod_rk2_adaptive, run_prod_kdk
VARIANT=fast ./run.sh                                                # switch of the fast scheme at 10 ms
VARIANT=rm ./run.sh                                                  # PALPHA_RETURN_MAPPING 1
./compare.py run_prod_rk2_adaptive run_prod_kdk
```

`compare.py` prints for the last common output the momentum transferred to the target and lost to the removed
particles (in units of the projectile momentum), the ejecta mass above 10, 100 and 1000 m/s, the compacted matrix
mass, the depth of the compaction front, the mean distention of the compacted matrix, the depth of the projectile
material, the damage of the boulders, the removed particles and the total energy, each with its difference to the
first run. Removed particles and energy refer to the time of that output, so that shorter runs can be compared with
the full ones, e.g. the convergence in the accuracy of rk2_adaptive up to 5 ms:

```
INTEGRATOR=rk2_adaptive Q=1e-5 NOUT=5 ./run.sh                      # run_prod_rk2_adaptive_Q1e-5
./compare.py run_prod_rk2_adaptive run_prod_rk2_adaptive_Q1e-5 run_prod_kdk
```

## Results

cpt-endor, `cms_devel` with patches 0032 - 0035, t = 20 ms, rk2_adaptive with -Q 1e-4 (reference) against kdk_solid:

| quantity                         | prod rk2 | prod kdk | rm rk2  | rm kdk  |
|----------------------------------|----------|----------|---------|---------|
| p_z target / m_p v_imp           | -1.171   | -1.479   | -1.171  | -1.135  |
| p_z removed / m_p v_imp          | 0.157    | 0.464    | 0.152   | 0.086   |
| ejecta mass, v > 10 m/s [kg]     | 21669    | 49998    | 22148   | 20008   |
| ejecta mass, v > 100 m/s [kg]    | 2309     | 13911    | 1619    | 1633    |
| compacted matrix mass [kg]       | 5.77e5   | 9.60e5   | 5.74e5  | 5.56e5  |
| compaction front depth [m]       | 5.83     | 6.56     | 5.83    | 5.82    |
| deepest projectile particle [m]  | 2.49     | 2.53     | 2.25    | 1.85    |
| boulders: mean damage            | 0.0052   | 0.279    | 0.0057  | 0.0080  |
| removed mass [kg]                | 321      | 1511     | 293     | 300     |
| E_kin + E_inn, change            | -19.6 %  | -26.6 %  | -18.2 % | -6.1 %  |

With the switches of the DART runs (prod, `PALPHA_ELASTIC_RELOADING 0`), kdk compacts 1.7 times and ejects 2.3 times the
mass of rk2_adaptive. The integrators discretise the loading criterion of the p-alpha model differently (Sect. 4 of
`doc/porosity.md`): rk2_adaptive integrates alpha only if the pressure increased over the step, kdk compacts in every
compressive phase. With the return mapping (rm) they agree within 3 % in the compaction and 10 % in the ejecta, and
rk2_adaptive gives nearly the same compacted and ejected mass with and without it. Use `PALPHA_RETURN_MAPPING 1` with
kdk. The fast variant behaves like prod; the switch at 10 ms conserves the energy (prod and fast have the same E_kin +
E_inn at 20 ms, all removals happen before the switch). The energy change contains the energy of the removed particles,
which is not logged. With the return mapping, kdk conserves the energy to 2e-8 until 5 ms, when it has removed no
particle, while rk2_adaptive has removed 12 projectile particles (7.15 kg each) moving upwards with a mean vertical
velocity of 3.6 km/s (early jetting), which can account for the -14 % of rk2_adaptive at that time; why rk2_adaptive
ejects them and kdk not, is open.

## Notes

- With the point mass and the removal, E_kin + E_inn is not conserved; the change over the run is printed for
  information.
- dx = 0.2 m resolves the projectile with 81 particles (the DART runs: 41) and the transient crater at 20 ms only
  roughly. The test is about the agreement of the integrators, not about the crater.
