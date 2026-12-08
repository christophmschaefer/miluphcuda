# porous_epsalpha: test of the eps-alpha porosity model (EPSALPHA_POROSITY, EOS type 11)

**Status: written, compile-checked, NOT run.** The environment in which this was written had no GPU. The four
executables were only compiled (nvcc 12.0, `-arch=sm_61`), the Python scripts were only tested on synthetic output
built from the analytical solution. All tolerances in `compare.py` (dict `TOL`) are preliminary guesses and have to
be checked against the first real runs; the statement "new passes, old fails" below is a prediction, not a result.

The test checks the compaction history of the model (`EPSALPHA_ELASTIC_RELOADING 1`, include/epsalpha.h):
alpha = alpha_cc(min eps_v) is evaluated from the state, pores do not heal, reloading is elastic, and the sound speed
is consistent with P(alpha). `EPSALPHA_ELASTIC_RELOADING 0` is the old behaviour (alpha integrated, eps_v = sum of
the compression only) and serves as contrast.

## Material and model

Matrix: Tillotson parameters of the DART runs (as in `../porous_shock`), eps-alpha with alpha_0 = 1.818182,
kappa = 0.9, eps_e = 0, eps_x = -0.4; `porepsilon_epsilon_c` is **not** set in material.cfg, so the automatic value
(continuity of the slope at eps_x, eps_c = -0.870) and its code path in `src/config_parameter.cu` are exercised.
eps_e = 0 means: no elastic precursor, a single compaction shock.

## Parts

1. `MODE=shock`: two slabs collide with +-u_p; the contact plane is a rigid piston. Compared with the exact
   Hugoniot solution of `analytic.py` (P, rho, e, v, alpha, eps_v behind the front, front speed), plus the
   invariants alpha <= alpha_cc(min eps_v) and alpha non-increasing. Cases: `CASE=weak` (50 m/s), `mid` (300 m/s),
   `strong` (1000 m/s, alpha_2 in the power-law branch).
2. `MODE=cycle`: a sample between two pistons (material 1, velocity from `protocol.py`, patched into
   `BoundaryConditionsAfterRHS` by `build.sh`) is compressed to eps_s = -0.30, unloaded to -0.27, reloaded, and so on
   with three further cycles, finally to -0.40. Uniform strain, so the mean alpha must follow alpha_cc(min eps_s)
   exactly, with a flat alpha during unloading/reloading. The old variant is expected to ratchet alpha down on every
   reload (prediction).

## Usage

    ./build.sh                                  # 4 executables (needs the CUDA toolkit; CUDA_DIR, GPU_ARCH, JOBS)
    CASE=mid ./run.sh                           # MODE=shock, VARIANT=new, kdk
    CASE=mid VARIANT=old ./run.sh
    CASE=strong INTEGRATOR=rk2_adaptive ./run.sh
    MODE=cycle ./run.sh; MODE=cycle VARIANT=old ./run.sh
    ./compare.py --plot shock.png run_mid_new_kdk run_mid_old_kdk
    ./compare.py --plot cycle.png run_cycle_new_kdk run_cycle_old_kdk

`compare.py` prints PASS/FAIL per check, the exit code is the number of runs with failed checks. See `run.sh` for
all environment variables and `compare.py`/`analytic.py`/`protocol.py` for details of the analytical solutions.

## Known limits

- 1D, HYDRO only. The SOLID part (STRESS_EPSALPHA_POROSITY, deviatoric stress S/alpha) is compile-checked but not
  tested here.
- Cycle test: the sample is only approximately uniformly strained (finite sound-crossing time); this is the reason
  for the loose tolerances on `cycle alpha` and `cycle eps`.
- Shock test: the compaction front is smeared over a few smoothing lengths by the artificial viscosity, so the
  plateau window of compare.py is 0.2-0.6 of the front position.
