# Granular collapse: aluminium bars of Bui et al. (2008)

This test covers granular flow under gravity with pressure-dependent plasticity:
- the collapse of a 2D column of aluminium bars (Bui et al. 2008, Int. J. Numer. Anal. Meth. Geomech. 32, 1537);
- the final free surface compared with the experiment.

It tests together:
- `COLLINS_PLASTICITY_SIMPLE` with a friction coefficient;
- `VIRTUAL_WALLS` (floor and back wall, no-slip);
- `INVISCID_SPH`;
- the integrator.

These are the parts that decide the runout of granular flows, slopes and crater collapse.

## Set-up

Experiment (Bui et al. 2008):
- Column of width L0 = 0.2 m and height H0 = 0.1 m, so a = H0/L0 = 0.5.
- Aluminium bars of 1 and 1.5 mm diameter and 50 mm length, bulk density 2650 kg/m^3.
- Friction angle 19.8 deg, no cohesion.
- The bars hardly move out of the plane, so the test is plane strain.

`initial_conditions.py`:
- 2D, dx = H0/res, default res = 100: 20000 bar particles.
- Particles jittered by +-0.05 dx.
- Initial state geostatic (K0 = 1 - sin(phi)), released at t = 0 without a gate.
- Sound speed c = 10 sqrt(2 g H0) = 14 m/s, i.e. K = 0.52 MPa, close to the 0.7 MPa of Bui et al.
- Poisson ratio 0.3.
- Floor (y < 0, up to x = 1 m) and back wall (x < 0): three rows of wall particles each (material 0, `VIRTUAL_WALLS`,
  no-slip, Adami et al. 2012).
- Gravity in `boundary.cu` of this directory: the repository version plus `GRANULAR_COLLAPSE_GRAVITY` for all
  materials except the wall. `build.sh` copies it into the build.
- End time 15 sqrt(H0/g) = 1.51 s, 75 outputs.

Yield strength: `COLLINS_PLASTICITY_SIMPLE`, sqrt(J2) <= mu p, with `friction_coefficient` mu = sin(phi) = 0.339.
- In plane strain this is exactly Mohr-Coulomb. sqrt(J2) and p are the radius and the centre of the Mohr circle, and
  the intermediate principal stress lies midway between the other two.
- `friction_angle` = 19.8 deg would instead give mu = tan(phi) = 0.360. That is a plane-strain Mohr-Coulomb angle of
  21.1 deg (see `include/parameter.h`, plasticity models).

Settings in `parameter.h`:
- `DIM 2`, `SOLID`, `INTEGRATE_DENSITY`, no energy;
- `COLLINS_PLASTICITY_SIMPLE`;
- `TENSORIAL_CORRECTION`;
- `VIRTUAL_WALLS 1`;
- `INVISCID_SPH 1` with `INVISCID_SPH_START_ALPHA_MIN 1` (alpha_max = 1, beta/alpha = 2).

`build.sh` also builds `miluphcuda_standard` with `INVISCID_SPH 0`, i.e. constant alpha = 1, beta = 2.

The runs use the Wendland C2 kernel and, by default, rk2_adaptive (`-Q 1e-4`).

## Experimental data

`bui2008_exp_final_surface.txt` holds the final free surface of the experiment (x, y in cm):
- digitised from the vector figure of Schaefer et al. (2017, Planet. Space Sci. 141, 35, Fig. 1);
- marker centres, accuracy about 0.05 cm.

In the experiment the deposit is 10.0 cm high at the wall and 1 cm high at x = 36.1 cm.

## Running

```
CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_61 ./build.sh     # or: ./build.sh /path/to/miluphcuda
./run.sh                                                          # RES=200, INTEGRATOR=kdk, GPU=1 to change
```

`run.sh` writes `run_inviscid/` and `run_standard/` and then runs `check.py`. `check.py`:
- prints PASS or FAIL for each check;
- plots `granular_collapse.png` (final free surface of both runs and of the experiment);
- exits with status 1 if a check fails.

## Checks

The free surface is computed in bins of width 2 dx. The height of a bin is that of its highest particle plus dx/2.

| check     | criterion                                                                        |
|-----------|----------------------------------------------------------------------------------|
| finished  | the run reached t_end                                                            |
| contained | no bar particle behind the back wall or below the floor (x, y > -dx/2)           |
| at rest   | kinetic energy of the bars below 1e-6 M g H0                                     |
| h_wall    | height at the back wall between 9.5 and 10.3 cm (experiment 10.0 cm)             |
| x_1cm     | end of the last bin with h >= 1 cm between 30.7 and 41.5 cm (experiment 36.1 cm) |
| rms       | rms difference of the free surface to the experiment for x <= 40 cm below 0.8 cm |

Reference values (rk2_adaptive). The res 200 values are from three jittered seeds with the Mohr-Coulomb limit of
`MURDOCH_ENVELOPE`, which is the same yield strength.

| scheme                    | h_wall [cm] | x_1cm [cm]  | rms [cm] |
|---------------------------|-------------|-------------|----------|
| constant alpha, res 100   | 9.99        | 37.2        | 0.21     |
| INVISCID_SPH, res 100     | 9.99        | 40.8        | 0.53     |
| constant alpha, res 200   | 10.0        | 37.4 +- 0.1 | 0.25     |
| INVISCID_SPH, res 200     | 10.0        | 39.8 +- 0.1 | 0.52     |
| experiment                | 10.0        | 36.1        |          |

Both schemes run slightly further than the experiment, the switch by about 10 %.

With INVISCID_SPH the deposit needs about twice as long to come to rest. At res 100, E_kin falls below 1e-6 M g H0
after about 0.6 s with constant alpha and after about 1.3 s with the switch (extrapolated), hence t_end = 15 sqrt(H0/g). The flow
after the front has stopped is slow (mean velocity of the bars about 1 mm/s at t = 1 s) and changes the free surface
by about 0.1 mm.

With `INTEGRATOR=kdk` (for SOLID miluphcuda runs kdk_solid, see `src/kdk.cu`), res 100, December 2026:

| scheme                    | h_wall [cm] | x_1cm [cm]  | rms [cm] |
|---------------------------|-------------|-------------|----------|
| constant alpha            | 9.99        | 37.2        | 0.21     |
| INVISCID_SPH              | 9.99        | 41.0        | 0.53     |

The same as with rk2_adaptive within 0.2 cm, all checks pass. Before kdk_solid, kdk excited the elastic waves
(amplification factor |R| > 1 per step): with INVISCID_SPH the deposit kept creeping (h_wall 7.97 cm), the checks
catch this.

## Notes

- A sticky floor (particles near y = 0 held fixed) instead of `VIRTUAL_WALLS` lets the flowing layer slide over one row
  of particles. With INVISCID_SPH, the runout then roughly doubles: x_1cm 76 to 86 cm at res 100 and 200. The checks
  are meant to catch such a regression.
- The predictor-corrector integrators (`euler_pc`, `pc`) need `av_alphamin` > 0 in `pc_values.dat` with
  INVISCID_SPH, or the lower bound `INVISCID_SPH_DT_ALPHAMIN` (`include/viscosity.h`).
