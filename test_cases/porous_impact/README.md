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
particles (in units of the projectile momentum), the ejecta mass above 1, 10 and 100 m/s, the compacted matrix
mass, the depth of the compaction front, the mean distention near the impact point, the depth of the projectile
material, the damage of the boulders, the removed particles and the total energy, each with its difference to the
first run.

## Notes

- With the point mass and the removal, E_kin + E_inn is not conserved; the change over the run is printed for
  information.
- dx = 0.2 m resolves the projectile with 81 particles (the DART runs: 41) and the transient crater at 20 ms only
  roughly. The test is about the agreement of the integrators, not about the crater.
