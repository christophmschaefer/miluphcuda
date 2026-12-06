# Prater impact: aluminium sphere into Al 6061-T6 at 7 km/s

This test covers hypervelocity cratering in a metal target:
- the normal impact of an aluminium sphere into a thick Al 6061-T6 plate at 7 km/s (Prater 1970);
- the growth and final size of the crater (depth and diameter) compared with the experiment.

It tests together:
- the Tillotson eos (`EOS_TYPE_TILLOTSON`) and the energy equation in strong shocks;
- `VON_MISES_PLASTICITY`, which ends the crater growth;
- `TENSORIAL_CORRECTION`;
- the artificial viscosity and the integrator.

It is the reference case of Schaefer et al. (2016, A&A 590, A19, Sect. 4.3) and of the SBI cratering project.

## Experiment

Prater (1970), *Hypervelocity impact: material strength effects on crater formation and shock propagation in three
aluminum alloys*, AFML-TR-70-295 (DTIC AD0718461); also one of the validation cases of Pierazzo et al. (2008,
Meteorit. Planet. Sci. 43, 1917).

Table IV, 6061-T6 targets (projectiles 2017 Al spheres of 0.635 cm diameter):

| round | velocity [km/s] | target thickness [cm] |
|-------|-----------------|-----------------------|
| 2684  | 6.63            | 2.54                  |
| 2685  | 7.0 (estimated) | 4.13                  |
| 2686  | 7.01            | 3.18                  |
| 268?  | 6.70            | 4.01                  |
| 2694  | 6.80            | 3.56                  |

(The number of the fourth round is not legible in the scanned report.)

The crater was measured on flash x-radiographs. Table V (case 6, 6061-T6, 7.0 km/s nominal) fits the growth as
(D/d, p/d) = A - B exp(-(t/d)/tau), with t/d in us/cm:

| quantity         | A    | B    | tau [us/cm] |
|------------------|------|------|-------------|
| diameter D/d     | 4.14 | 3.14 | 8.6         |
| penetration p/d  | 2.07 | 1.57 | 7.7 (std. deviation 0.08) |

For d = 0.635 cm, the final crater is D = 2.63 cm and p = 1.31 cm. The time scales are 5.5 us (D) and 4.9 us
(p), so the crater has reached its final size after about 40 us.

Table II: static yield strength of 6061-T6 40000 psi = 2.76 kbar = 276 MPa.

Note: Schaefer et al. (2016) give the projectile *radius* as 6.35 mm. In Prater (1970) 0.635 cm is the *diameter*.
They also used Y0 = 100 MPa and alpha = 0.5, beta = 0.

## Set-up

`initial_conditions.py`:
- 3D, simple cubic lattice, dx = d/res, default res = 6.35: dx = 1 mm, 500000 target and 136 projectile particles, as
  in Schaefer et al. (2016).
- Target: box of 10 cm x 10 cm x 5 cm (lateral size about 4 crater diameters), surface at z = 0. With 6 cm x 6 cm x 4 cm
  (res 7) the crater came out much too narrow (D/d = 2.6), see below.
- Projectile: complete lattice shells around its centre whose volume N dx^3 is closest to the sphere volume (136 dx^3 =
  1.014 V at res 6.35), masses scaled to the sphere mass 0.362 g. The target lattice is shifted laterally (by 0 or dx/2) so
  that the columns of the projectile lie midway between those of the target. The projectile is shifted at random by up
  to 0.1 dx per coordinate (`--jitter`, `--seed`), so that its particles do not start exactly above the columns of
  the target. Its surface touches the target surface at t = 0.
- Centre-of-mass frame: projectile -6998.1 m/s, target +1.9 m/s, so that the target does not drift and z = 0 remains
  the original surface.
- Material (both bodies, materials 0 and 1): Tillotson eos of aluminium (Melosh 1989, as in
  `material-config/material_data/aluminum.till.cfg`), shear modulus 26.9 GPa, von Mises yield stress 100 MPa
  (`--yield-stress`), an effective value as in the text of Schaefer et al. (2016), not the static yield strength of
  276 MPa (see the reference values below). No damage, no thermal softening, no work hardening.
- sml = 2.3 dx (`--sml-factor`), constant, cubic spline kernel.
- Artificial viscosity alpha = 1, beta = 2 (`--av-alpha`, `--av-beta`).
- End time 100 us, 100 outputs (`--t-end`, `--nout`), as in the figure of the
  Prater test in Schaefer et al. (2016).

Settings in `parameter.h` (differences to `include/parameter.h`):
- `VON_MISES_PLASTICITY 1`, `COLLINS_PLASTICITY_SIMPLE 0`;
- `PALPHA_POROSITY 0`, `STRESS_PALPHA_POROSITY 0`;
- `FAST_INTEGRATION_SCHEME 0`;
- `VARIABLE_SML 0`, `INTEGRATE_SML 0`, `READ_INITIAL_SML_FROM_PARTICLE_FILE 0` (sml from `material.cfg`).

Particle file `impact.0000` (19 columns): x y z vx vy vz m rho e material Sxx Sxy Sxz Syx Syy Syz Szx Szy Szz.

## Running

```
CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_80 ./build.sh     # or: ./build.sh /path/to/miluphcuda
./run.sh                                                         # RES=6.35, INTEGRATOR=kdk, Q=1e-4, GPU=0
./run.sh --yield-stress 100e6 --av-alpha 0.5 --av-beta 0         # set-up of Schaefer et al. (2016)
```

`run.sh` writes `run/` (initial conditions, `material.cfg`, `setup.txt`, HDF5 output) and then runs `check.py`.
`movie.py` makes `prater_impact.mp4` from `run/`: a 3D cutaway and an x-z slice coloured by density (`--quantity`).

`check.py`:
- prints PASS or FAIL for each check;
- plots `prater_impact.png` (crater growth with the fits of Prater, and the final crater profile);
- exits with status 1 if a check fails.

Particle numbers for higher resolutions (target + projectile): res 8: 1000188 + 257, res 10: 1947271 + 515.

## Checks

Crater profile h(r): annuli of width 2 dx around the impact axis (with width dx the central annulus holds only
about four particle columns). In each annulus, `check.py` starts at the particle
closest to the middle of the target and goes upwards as long as the gap to the next particle is below 2 dx; h is the
last particle + dx/2. Ejecta and spall do not count. Projectile material that lines the crater counts as crater floor.
- p = -h of the central annulus (r < 2 dx);
- D at the original surface: in the slab -dx <= z < 0, the smallest distance of a particle from the axis in each of
  16 sectors, D = 2 x median. Material above z = 0 (rim, ejecta curtain, an inward-leaning lip) does not enter. The
  crossing of h(r) with z = 0 does not work: a thin, steep ejecta curtain still attached to the rim raises h at the
  crater edge;
- for information, `check.py` also prints the diameter of the rim crest, the rim height and D from h(r) = 0, and
  plots the cavity radius in slabs of thickness dx.

On a synthetic paraboloid crater (p = 1.31 cm, D = 2.63 cm, with rim and ejecta) at res 7 this gives D within 0.2 dx, also with
an inward-leaning curtain on the rim, and p 1.3 dx too small (the synthetic crater is lined with projectile material
of about this thickness).

| check    | criterion                                              |
|----------|--------------------------------------------------------|
| finished | the run reached t_end                                  |
| p/d      | penetration within +-20 % of 2.07 (p = 1.31 cm)        |
| D/d      | diameter within +-20 % of 4.14 (D = 2.63 cm)           |

The tolerance is that of the codes in Pierazzo et al. (2008), which differ from the experiments by 10 to 20 % and
mostly underestimate the crater radius.

Reference values of miluphcuda (`cms_devel`, December 2026), res 6.35, 10 x 10 x 5 cm, sml 2.3 dx, `-I kdk` (for
SOLID miluphcuda runs kdk_solid, see `src/kdk.cu`), default time step; the crater has its final size after about 15 us:

| run                                          | p/d            | D/d            | D/p  |
|----------------------------------------------|----------------|----------------|------|
| default: Y = 100 MPa, alpha = 1, beta = 2    | 2.15 (+4.1 %)  | 3.58 (-13.6 %) | 1.66 |
| Y = 276 MPa (static yield strength)          | 1.66 (-19.9 %) | 2.95 (-29 %)   | 1.78 |
| Y = 100 MPa, alpha = 0.5, beta = 0 (paper)   | 2.69 (+29.8 %) | 4.71 (+13.9 %) | 1.75 |
| Y = 276 MPa, earlier schemes, see below      | 1.59 to 2.15   | 2.90 to 3.14   |      |
| experiment                                   | 2.07           | 4.14           | 2.00 |

The runs with Y = 100 MPa ended at 50 us, the others at 100 us after about 1500 steps; with Y = 276 MPa the total
energy was conserved to 4e-12 (1 us) and 4e-15 (100 us).

With the static yield strength of 276 MPa the crater is about 25 % too small and D/d fails. The crater reacts about
as strongly to the artificial viscosity as to the yield stress: from 276 to 100 MPa D grows by a factor of 1.21 and p
by 1.30, from alpha = 1, beta = 2 to alpha = 0.5, beta = 0 by another 1.32 and 1.25. No run gets the shape right: D/p
is 1.66 to 1.78 instead of 2.0, the craters are too deep for their width. A constant yield stress without thermal
softening and work hardening cannot be expected to give both; 100 MPa with the standard viscosity is an effective
value that brings both within the tolerance, which the test needs as a regression check.

The fourth row covers the runs with the second rhs of kdk_solid at the predicted velocity v* instead of v^{n+1/2}
(before December 6, 2026): with the compatible energy update at the default time step (p/d 1.59, D/d 3.05, total
energy 4e-12), and without it at the default time step and in 3 runs with smaller steps at the contact (limit from
de/dt; total energy -2.2 to +5.2 % at 1 us, -5.8 to +1.6 % at 100 us).

The crater does not depend on the integrator: with dt <= 2e-8 s and 5e-9 s (`-M`, Y = 276 MPa) D/d was 3.19 and 3.08
at 20 us, and at 2 us the crater of kdk_solid with dt <= 5e-9 s agreed with rk2_adaptive (D/d 1.79 and 1.80, p/d
0.48 and 0.48). p/d scatters by 0.5 between runs that differ only slightly in the time steps (the narrow cusp on the
axis). The earlier reference of kdk (before kdk_solid, before the lateral shift of the target lattice, Y = 276 MPa),
D/d = 3.98 at 60 us, was probably widened by the excitation of the elastic waves by that scheme.
With res 7, a target of 6 x 6 x 4 cm and sml 2.1 dx (kdk, before kdk_solid, Y = 276 MPa) the crater came out with
D/d = 2.6 (D from h(r) = 0) and a steep, thin ejecta curtain on the rim.

With the compatible energy update (`KDK_COMPATIBLE_ENERGY` 1 in `include/kdk.h`, the default) kdk_solid conserves
the total energy to round-off, at about 10 % more run time. Without it the energy error is of first order in dt (with
v*: -0.43 % after 1 us with dt <= 5e-9 s, -2.0 % with dt <= 2e-8 s; rk2_adaptive: 1e-7). rk2_adaptive limits the
time step to about 5e-10 s at the contact and to a few 1e-9 s afterwards (`-Q 1e-4`, the default; with `-Q 1e-5` a
few 1e-11 s); a run to 100 us would take more than a day here (estimate).

## Set-up of Schaefer et al. (2016)

The defaults follow the input files of 2015 (`alloy6061_3D.py`, `material.cfg`), which had:
- projectile diameter 6.35 mm (the paper says radius by mistake), 136 particles on a cubic lattice with 1 mm spacing,
  4 mm above the target, lab frame, same material ID as the target;
- target 10 cm x 10 cm x 5 cm, cubic lattice with dx = 1 mm, i.e. 500000 particles;
- sml = 2.3 mm (2.3 dx), shear modulus 26 GPa, yield stress 276 MPa, alpha = 1, beta = 2 (the paper says Y0 = 100 MPa
  and alpha = 0.5, beta = 0), Tillotson as here.

This test differs in the start (projectile touching the target, centre-of-mass frame, own material ID), in the
shear modulus (26.9 GPa) and in the yield stress (100 MPa as in the text of the paper).

## Notes

- Measuring D at the original surface is an assumption about how Prater measured the diameter on the radiographs.
- With constant yield strength, without work hardening and thermal softening, the final crater depends directly on
  `--yield-stress`. The iSALE example of this case uses Johnson-Cook strength for 6061-T6 (A = 324 MPa, B = 114 MPa, n = 0.42,
  C = 0.002, m = 1.34); `JC_PLASTICITY` of miluphcuda is still experimental.
- Without the jitter, projectile particles start exactly above target columns. In the 3D SBI ensemble such alignments
  stopped some runs near 7 km/s with a time step collapse (SMALLEST_DT_ALLOWED).
