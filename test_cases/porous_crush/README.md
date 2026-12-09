# Porous crush: quasi-static compression of pumice (Jutzi et al. 2008, Sect. 5.2)

The crush curve of the pumice of Jutzi et al. (2009, Table 1) is a fit to a measurement of A.M. Nakamura and
K. Hiraoka (Kobe University): a sample in a steel cylinder is compressed by a piston, the applied pressure P_m is the
force per area, and the distention follows from the actual length l of the sample, alpha_m = alpha_0 l / l_0. Jutzi
et al. (2008, Sect. 5.2, Fig. 7) simulated this experiment with the fitted curve as input and recovered it ("very
good agreement"), with a uniform compaction (standard deviation of alpha about 1 %).

This test repeats that simulation in 1D for the treatments of the distention in miluphcuda (return mapping,
integration of dalpha/dt with and without the reloading check) and both integrators. A slow, monotonic compression
over many steps in a flow with the usual SPH pressure noise is the regime in which an integrated alpha can ratchet
below the crush curve (`doc/porosity.md`, Sect. 4): then the simulated alpha(P) lies below the input curve.

## Set-up

- Material: pumice from `../porous_shock/analytic.py` (`MATERIAL=dart` for the DART matrix), no strength, 1D, the
  `parameter.h` of `../porous_shock`.
- Sample [-l_0, l_0] with l_0 = 5 mm, 100 particles in l_0, sml = 3 dx, artificial viscosity alpha = 1, beta = 2.
- Pistons: material ID 1 on both sides, the non-porous matrix (Tillotson, rho_s0) with the particle mass of the
  sample, i.e. the spacing dx / alpha_0, in layers over sml plus two (16 for pumice). They keep their initial
  velocity v towards x = 0 (boundary condition in BoundaryConditionsAfterRHS, `src/boundary.cu`, added by
  `build.sh`: a = 0, dx/dt = v). By symmetry, x = 0 is the fixed bottom of a sample of length l_0.
- v = 1 m/s (default) and 0.2 m/s; the run ends at alpha_m = 1.2 (about 85 MPa). At the start of the compaction the
  plastic wave is slow (dalpha/dP is large just above p_e because of n1 = 12, about 4 m/s), so only the slower piston
  is close to quasi-static there; later the plastic wave speed is a few 100 m/s.

## Running

```
CUDA_DIR=/usr/local/cuda-12.8 GPU_ARCH=-arch=sm_61 ./build.sh     # miluphcuda_rm, _reload, _jutzi
./run.sh                                                          # run_pumice_v1_rm_kdk
V=0.2 VARIANT=jutzi INTEGRATOR=rk2_adaptive ./run.sh              # run_pumice_v0.2_jutzi_rk2_adaptive
./compare.py --plot crush.png run_*
```

`compare.py` computes for every output P_m (mean pressure of the sample, as Jutzi et al.), alpha_m from the length
(which assumes a constant matrix density, as in the experiment) and the mean distention of the sample particles, and
checks for the outputs with P_m > 2 p_e the largest deviation of alpha_m and of the mean alpha from the crush curve
alpha_cc(P_m) (in units of alpha_0 - 1, tolerance 3 %, preliminary), that no particle lies above the crush curve,
that no sample particle is beyond the face of a piston and that the run reached its end.
For information, it prints the largest distance of a particle below the crush curve at the end and the largest
relative standard deviation of alpha in the sample. The plot shows alpha_m(P_m), the mean alpha and the particles at
the end with the input curve, as Fig. 7 of Jutzi et al. (2008).

The work of the pistons heats the sample (the thermal pressure of the Tillotson EOS is not small, Jutzi et al. 2008
discuss it); this does not affect the comparison, since alpha_cc is a function of the total pressure.

## First runs (patch 0038, cpt-endor)

The first version had pistons of the porous sample material at the initial spacing. All variants followed the crush
curve up to alpha of about 3 (5 MPa); then the pressure stopped rising (at alpha_m = 2.5 for 1 m/s, 3.2 for
0.2 m/s) and even decreased: at the end, 70 of the 200 sample particles had passed through the pistons (the gradient
of the cubic spline vanishes at small distances, and the uncompressed piston particles with P = 0 were 4 times
farther apart than the compressed sample particles). Hence the dense pistons of the non-porous matrix.

## Results with the dense pistons (patch 0039, cpt-endor)

| variant          | alpha_m - alpha_cc, 1 / 0.2 m/s | above crush curve | below at end | remark               |
|------------------|---------------------------------|-------------------|--------------|----------------------|
| rm, kdk          | +0.71 % / +0.69 %               | 3e-13             | 1e-13        | all checks passed    |
| rm, rk2_adaptive | +0.71 % / +0.69 %               | 3e-13             | 2e-13        | all checks passed    |
| reload, kdk      | +0.84 % / +0.78 %               | 0.34 / 0.41       | 0            |                      |
| reload, rk2      | +2.2 % / +1.9 %                 | 0.60 / 0.46       | 0            |                      |
| jutzi, kdk       | -0.68 % / -0.75 %               | 0.39 / 0.41       | 0.08 / 0.11  | slight ratcheting    |
| jutzi, rk2       | -70 % / -66 %                   | 0.67 / 0.48       | 0.84 / 1.0   | no pressure build-up |

(Deviations in units of alpha_0 - 1.) The return mapping reproduces the input crush curve, as the rate form did in
Jutzi et al. (2008) with their integrator. The rate form without the reloading check (jutzi) ratchets with
rk2_adaptive: alpha decreases in steps while P_m drops again and again, and the sample ends at P_m = 3 MPa (1 m/s) and
47 MPa (0.2 m/s) instead of 90 MPa; with kdk it stays close to the curve. In test_cases/porous_impact it was the
other way round (kdk over-compacted, rk2_adaptive was close to the return mapping), so the sensitivity of the rate form
to the discretisation acts in either direction, depending on the problem. The relative standard deviation of alpha
reaches 18 % for all variants (Jutzi et al.: about 1 %), probably a compaction front running through the sample even
at 0.2 m/s.
