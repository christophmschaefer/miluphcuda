/**
 * @author      Christoph Schaefer cm.schaefer@gmail.com
 *
 * @section     LICENSE
 * Copyright (c) 2026 Christoph Schaefer
 *
 * This file is part of miluphcuda.
 *
 * miluphcuda is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * miluphcuda is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with miluphcuda.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

/*
 * Kick-drift-kick (leapfrog) integrator with one rhs per step, see kdk.h.
 *
 * The rates of SPH depend on the velocities (artificial viscosity, strain rates) and on the other integrated
 * quantities, so the rhs at the end of a step is evaluated with v^{n+1/2} = v^n + dt/2 a^n and the predicted
 * Q* = Q^n + dt dQ/dt^n. The second kick is then applied as
 *     v^{n+1} = v^{n+1/2} + dt/2 a^{n+1},  Q^{n+1} = Q* + dt/2 (dQ/dt^{n+1} - dQ/dt^n)
 * to the state left by the rhs. The velocity dependent forces use v^{n+1/2}, not a predicted v* = v^n + dt a^n
 * (Phantom, Price et al. 2018, PASA 35, e031): for a linear damping dv/dt = -lambda v the step with v* is unstable for
 * lambda dt > 1, with v^{n+1/2} (and Heun) for lambda dt > 2. For the largest eigenvalue of the linearised artificial
 * viscosity with alpha = 1 and the Courant step of miluphcuda, lambda dt = 1.4 - 1.8 in 1D and 0.9 - 1.1 in 3D (uniform
 * lattice, cubic spline, sml/dx = 2 - 20). In a 1D Sod test (test_cases/inviscid_sph, sml 0.01 cubic spline) kdk and
 * kdk_solid with v* broke down at t = 0.006 with the default time step criteria, with v^{n+1/2} they ran like Heun
 * (shock position 0.8525 for both, exact 0.8504); a 3D shock tube with sml = 2.3 dx was stable either way. The price is
 * the order: with v^{n+1/2} the velocity dependent forces carry an error of O(dt), and the global error of a damped
 * oscillator is of first order in dt (second order with v*); without velocity dependent forces the scheme remains of
 * second order. Written this way, all changes that the rhs makes to the state itself (stress limiting by the plasticity
 * models, damage limit, return mapping of alpha, boundary conditions, smoothing length corrections) are kept, as with
 * the other integrators, where the rhs at the start of a step modifies the state from which the step starts.
 *
 * The derivatives of the end of a step are those of the start of the next step (first same as last), so one
 * rhs per step remains. For the second kick, the derivatives of the start of the step are copied to kdk_old,
 * which holds only these arrays. Positions are changed only by the drift.
 *
 * Limitation of kdk: the prediction and the kicks above are exact for quantities whose rates depend on the positions
 * only. The deviatoric stress and an integrated density have rates that depend on the velocities and act back on
 * the accelerations: for an elastic or acoustic wave, dv/dt = -w S, dS/dt = w v, the scheme amplifies the amplitude
 * by |R| = 1.000026, 1.00043, 1.009, 1.52 per step for w dt = 0.1, 0.2, 0.4, 1.0 (eigenvalues of the step), and only
 * a sufficiently large artificial viscosity keeps the shortest waves damped. With INVISCID_SPH, a granular column
 * (test_cases/granular_collapse) kept creeping far below its angle of friction, and a deposit at rest started to
 * flow again. Hence kdk_solid for SOLID, INTEGRATE_DENSITY and INTEGRATE_ENERGY (miluph.cu selects it for -I kdk);
 * kdk remains for runs without integrated quantities whose rates depend on the velocities.
 *
 * kdk_solid: kick-drift-kick with two rhs per step, the integrated quantities Q (deviatoric stress, density, energy,
 * smoothing length, damage, distention, alpha of INVISCID_SPH, ...) are treated like positions:
 *     v^{n+1/2} = v^n + dt/2 a^n,  x^{n+1/2} = x^n + dt/2 v^{n+1/2},
 *     rhs at (x^{n+1/2}, v^{n+1/2}, Q^n) for the rates dQ/dt, centred in positions and velocities,
 *     Q^{n+1} = Q^n + dt dQ/dt,  x^{n+1} = x^{n+1/2} + dt/2 v^{n+1/2},
 *     rhs at (x^{n+1}, v^{n+1/2}, Q^{n+1}) for a^{n+1},
 *     v^{n+1} = v^{n+1/2} + dt/2 a^{n+1}.
 * For the wave above the step is neutral, |R| = 1 for w dt < 2, and dissipative with damping. The second rhs works
 * on the final state: the plasticity models, the damage limit and the return mapping of alpha act on Q^{n+1}
 * itself, no later kick changes it. The accelerations of the second rhs start the next step. Positions and
 * velocities are integrated as with kdk, so the conservation of the angular momentum is the same.
 * The total energy is conserved only to first order in dt: the rates are taken at Q^n, e.g. the work of the pressure
 * in de/dt at p^n, while the accelerations average the start and the end of the step. In test_cases/prater_impact
 * (7 km/s) the total energy changed by +5 % in the first us at the default time step and by a few % more until
 * 100 us; with dt <= 5e-9 s (-M) by -0.4 % after 1 us and -0.7 % after 20 us. For quantities that depend on the energy
 * balance (heating, melting, vaporisation) limit the time step with -M or use rk2_adaptive. Neither a time step limit
 * from de/dt nor rho and e predicted to the middle of the step for the first rhs made the error smaller there.
 *
 * With KDK_COMPATIBLE_ENERGY (kdk.h), kdk and kdk_solid replace e^{n+1} after the second kick by e^n plus the work of
 * the pair accelerations of a^n and a^{n+1} at vbar = (v^n + v^{n+1})/2 (Owen 2014). The kick is
 * v^{n+1} = v^n + dt/2 (a^n + a^{n+1}), so the kinetic energy changes by sum_i m_i vbar_i . (v^{n+1} - v^n), which
 * is minus the sum of the pair works for antisymmetric pair forces: kinetic plus internal energy is conserved up to
 * round-off. Not included are the forces that are not pair forces of internalForces() (gravity, point masses,
 * boundary conditions); particles whose velocity is held fixed by a boundary condition break the balance. The second
 * rhs still evaluates the pressure with e^n + dt de/dt; the replaced e enters from the next step on.
 */

#include "kdk.h"
#include "miluph.h"
#include "timeintegration.h"
#include "config_parameter.h"
#include "parameter.h"
#include "porosity.h"
#include "pressure.h"
#include "rhs.h"
#include "damage.h"
#include "fast_integration.h"
#include "viscosity.h"
#include <float.h>
#include <string.h>
#if KDK_COMPATIBLE
# include <thrust/device_ptr.h>
# include <thrust/scan.h>
# include <thrust/functional.h>
#endif

extern __device__ double endTimeD, currentTimeD;
extern __device__ double substep_currentTimeD;
extern __device__ double dt;

extern double L_ini;

/* values of the start of the step: the rates for the second kick of kdk, v^n and e^n for the compatible energy
   update. Only the arrays listed in kdk_old_arrays() are allocated, all other pointers are NULL. */
__constant__ struct Particle kdk_old;
struct Particle kdk_old_device;

#if KDK_COMPATIBLE
/* pair accelerations for the compatible energy update, see kdk.h: two buffers, for a^n and a^{n+1}. kdk_pairs_write
   is the buffer the next internalForces() writes, -1 for none (e.g. the first rhs of kdk_solid). */
__device__ struct KdkPairs kdkPairsW;
__device__ int kdkPairsWActive;
static struct KdkPairs kdk_pairs[2];
static int kdk_pairs_write = -1;

static void kdk_pairs_alloc(void)
{
    int b;

    for (b = 0; b < 2; b++) {
        memset(&kdk_pairs[b], 0, sizeof(struct KdkPairs));
        cudaVerify(cudaMalloc((void**)&kdk_pairs[b].off, numberOfParticles * sizeof(int64_t)));
        cudaVerify(cudaMalloc((void**)&kdk_pairs[b].n, numberOfParticles * sizeof(int)));
        cudaVerify(cudaMemset(kdk_pairs[b].n, 0, numberOfParticles * sizeof(int)));
    }
    kdk_pairs_write = -1;
}

static void kdk_pairs_free(void)
{
    int b;

    for (b = 0; b < 2; b++) {
        cudaVerify(cudaFree(kdk_pairs[b].off));
        cudaVerify(cudaFree(kdk_pairs[b].n));
        if (kdk_pairs[b].cap > 0) {
            cudaVerify(cudaFree(kdk_pairs[b].a));
            cudaVerify(cudaFree(kdk_pairs[b].j));
        }
        memset(&kdk_pairs[b], 0, sizeof(struct KdkPairs));
    }
    kdk_pairs_write = -1;
}

/* buffer b for the pair accelerations of the next rhs, -1 for none */
static void kdk_pairs_select(int b)
{
    int active = b >= 0;

    kdk_pairs_write = b;
    cudaVerify(cudaMemcpyToSymbol(kdkPairsWActive, &active, sizeof(int)));
}

void kdk_pairs_prepare(void)
{
    struct KdkPairs *q;
    int64_t last_off = 0, total;
    int last_n = 0;

    if (kdk_pairs_write < 0 || numberOfRealParticles < 1)
        return;
    q = &kdk_pairs[kdk_pairs_write];
    /* offsets of the real particles from the current interaction counts, summed in int64_t */
    thrust::exclusive_scan(thrust::device_ptr<int>(p_device.noi), thrust::device_ptr<int>(p_device.noi)
            + numberOfRealParticles, thrust::device_ptr<int64_t>(q->off), (int64_t) 0, thrust::plus<int64_t>());
    cudaVerify(cudaMemcpy(&last_off, q->off + numberOfRealParticles - 1, sizeof(int64_t), cudaMemcpyDeviceToHost));
    cudaVerify(cudaMemcpy(&last_n, p_device.noi + numberOfRealParticles - 1, sizeof(int), cudaMemcpyDeviceToHost));
    total = last_off + last_n;
    if (total > q->cap) {
        if (q->cap > 0) {
            cudaVerify(cudaFree(q->a));
            cudaVerify(cudaFree(q->j));
        }
        q->cap = total + total/4 + 1;
        cudaVerify(cudaMalloc((void**)&q->a, q->cap * DIM * sizeof(double)));
        cudaVerify(cudaMalloc((void**)&q->j, q->cap * sizeof(int)));
    }
    cudaVerify(cudaMemcpyToSymbol(kdkPairsW, q, sizeof(struct KdkPairs)));
}

/* share f_ij of the pair work dE for particle i, f_ij + f_ji = 1: hybrid (eqs. 28, 29) of the smooth (eq. 24) and
   the monotonic (eqs. 26, 27) form of Owen (2014). In eq. 24, u_ji is taken in units of the mean |u| of the pair,
   since Owen's u are in code units of order one (the formula is not dimensionless). */
__device__ static double kdkWorkShare(double ui, double uj, double mi, double mj, double dE)
{
    double uji = uj - ui;
    double x, fsm, fmono, chi, A, B;

    if (dE == 0.0 || uji == 0.0)
        return 0.5;
    x = uji / (0.5 * (fabs(ui) + fabs(uj)));
    fsm = 0.5 * (1.0 + (dE > 0.0 ? x : -x) / (fabs(x) + 1.0/(1.0 + fabs(x))));
    A = dE / uji;
    B = A > 0.0 ? A / mi : A / mj;
    if (fabs(B) <= 1.0)
        fmono = B > 0.0 ? 1.0 : 0.0;
    else
        fmono = mi / dE * ((dE + mi * ui + mj * uj) / (mi + mj) - ui);
    chi = fabs(uji) / (fabs(ui) + fabs(uj));
    return chi * fmono + (1.0 - chi) * fsm;
}
#endif

/* time step limits */
enum {
    KDK_LIMIT_COURANT,
    KDK_LIMIT_FORCES,
    KDK_LIMIT_DAMAGE,
    KDK_LIMIT_ALPHA,
    KDK_NUM_LIMITS
};
static const char *kdk_limit_names[KDK_NUM_LIMITS] = {"courant", "forces", "damage", "alpha"};



/* first kick, drift, and prediction of the state at the end of the step (at which the rhs is evaluated) */
__global__ void kdkKickDriftPredict(void)
{
    int i;
#if SOLID
    int k;
#endif
#if XSPH
    int matId;
#endif

#if GRAVITATING_POINT_MASSES
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numPointmasses; i += blockDim.x * gridDim.x) {
        pointmass.x[i] += dt * (pointmass.vx[i] + 0.5 * dt * pointmass.ax[i]);
        pointmass.vx[i] += 0.5 * dt * pointmass.ax[i];
# if DIM > 1
        pointmass.y[i] += dt * (pointmass.vy[i] + 0.5 * dt * pointmass.ay[i]);
        pointmass.vy[i] += 0.5 * dt * pointmass.ay[i];
# endif
# if DIM > 2
        pointmass.z[i] += dt * (pointmass.vz[i] + 0.5 * dt * pointmass.az[i]);
        pointmass.vz[i] += 0.5 * dt * pointmass.az[i];
# endif
    }
#endif

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        /* drift with v^{n+1/2} = v^n + dt/2 a^n */
        p.x[i] += dt * (p.vx[i] + 0.5 * dt * p.ax[i]);
#if DIM > 1
        p.y[i] += dt * (p.vy[i] + 0.5 * dt * p.ay[i]);
#endif
#if DIM > 2
        p.z[i] += dt * (p.vz[i] + 0.5 * dt * p.az[i]);
#endif
#if XSPH
        /* XSPH correction of the last rhs, as in setlocationchanges() in velocity.cu */
        matId = p_rhs.materialId[i];
        if (matId != EOS_TYPE_IGNORE && !(matId >= 0 && matEOS[matId] == EOS_TYPE_IGNORE)) {
            p.x[i] += dt * 0.5 * p.xsphvx[i];
# if DIM > 1
            p.y[i] += dt * 0.5 * p.xsphvy[i];
# endif
# if DIM > 2
            p.z[i] += dt * 0.5 * p.xsphvz[i];
# endif
        }
#endif

        /* velocity v^{n+1/2} = v^n + dt/2 a^n for the rhs (see the header), predicted Q* = Q^n + dt dQ/dt^n */
        p.vx[i] += 0.5 * dt * p.ax[i];
#if DIM > 1
        p.vy[i] += 0.5 * dt * p.ay[i];
#endif
#if DIM > 2
        p.vz[i] += 0.5 * dt * p.az[i];
#endif
#if INTEGRATE_DENSITY
        p.rho[i] += dt * p.drhodt[i];
#endif
#if INTEGRATE_ENERGY
        p.e[i] += dt * p.dedt[i];
#endif
#if INTEGRATE_SML
        p.h[i] += dt * p.dhdt[i];
#endif
#if PALPHA_POROSITY
        p.alpha_jutzi[i] += dt * p.dalphadt[i];
#endif
#if FRAGMENTATION
        p.d[i] += dt * p.dddt[i];
# if PALPHA_POROSITY
        p.damage_porjutzi[i] += dt * p.ddamage_porjutzidt[i];
# endif
#endif
#if JC_PLASTICITY
        p.T[i] += dt * p.dTdt[i];
#endif
#if INVISCID_SPH
        p.av_alpha[i] += dt * p.dav_alphadt[i];
#endif
#if EPSALPHA_POROSITY
        p.alpha_epspor[i] += dt * p.dalpha_epspordt[i];
        p.epsilon_v[i] += dt * p.depsilon_vdt[i];
#endif
#if SOLID
        for (k = 0; k < DIM*DIM; k++) {
            p.S[i*DIM*DIM + k] += dt * p.dSdt[i*DIM*DIM + k];
        }
        p.ep[i] += dt * p.edotp[i];
        p.eps_tot[i] += dt * p.deps_totdt[i];
#endif
    }
}



/* second kick: q^{n+1} = q* + dt/2 (dq/dt^{n+1} - dq/dt^n), with the derivatives of the start of the step in kdk_old */
__global__ void kdkKick(void)
{
    int i;
#if SOLID
    int k;
#endif

#if GRAVITATING_POINT_MASSES
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numPointmasses; i += blockDim.x * gridDim.x) {
        pointmass.vx[i] += 0.5 * dt * pointmass.ax[i];
# if DIM > 1
        pointmass.vy[i] += 0.5 * dt * pointmass.ay[i];
# endif
# if DIM > 2
        pointmass.vz[i] += 0.5 * dt * pointmass.az[i];
# endif
    }
#endif

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        p.vx[i] += 0.5 * dt * p.ax[i];
#if DIM > 1
        p.vy[i] += 0.5 * dt * p.ay[i];
#endif
#if DIM > 2
        p.vz[i] += 0.5 * dt * p.az[i];
#endif
#if INTEGRATE_DENSITY
        p.rho[i] += 0.5 * dt * (p.drhodt[i] - kdk_old.drhodt[i]);
#endif
#if INTEGRATE_ENERGY
        p.e[i] += 0.5 * dt * (p.dedt[i] - kdk_old.dedt[i]);
#endif
#if INTEGRATE_SML
        p.h[i] += 0.5 * dt * (p.dhdt[i] - kdk_old.dhdt[i]);
#endif
#if PALPHA_POROSITY
        p.alpha_jutzi[i] += 0.5 * dt * (p.dalphadt[i] - kdk_old.dalphadt[i]);
#endif
#if FRAGMENTATION
        p.d[i] += 0.5 * dt * (p.dddt[i] - kdk_old.dddt[i]);
# if PALPHA_POROSITY
        p.damage_porjutzi[i] += 0.5 * dt * (p.ddamage_porjutzidt[i] - kdk_old.ddamage_porjutzidt[i]);
# endif
#endif
#if JC_PLASTICITY
        p.T[i] += 0.5 * dt * (p.dTdt[i] - kdk_old.dTdt[i]);
#endif
#if INVISCID_SPH
        p.av_alpha[i] += 0.5 * dt * (p.dav_alphadt[i] - kdk_old.dav_alphadt[i]);
#endif
#if EPSALPHA_POROSITY
        p.alpha_epspor[i] += 0.5 * dt * (p.dalpha_epspordt[i] - kdk_old.dalpha_epspordt[i]);
        p.epsilon_v[i] += 0.5 * dt * (p.depsilon_vdt[i] - kdk_old.depsilon_vdt[i]);
#endif
#if SOLID
        for (k = 0; k < DIM*DIM; k++) {
            p.S[i*DIM*DIM + k] += 0.5 * dt * (p.dSdt[i*DIM*DIM + k] - kdk_old.dSdt[i*DIM*DIM + k]);
        }
        p.ep[i] += 0.5 * dt * (p.edotp[i] - kdk_old.edotp[i]);
        p.eps_tot[i] += 0.5 * dt * (p.deps_totdt[i] - kdk_old.deps_totdt[i]);
#endif
    }
}


/* kdk_solid, start of the step: kick v^{n+1/2} = v^n + dt/2 a^n and first half of the drift, x^{n+1/2} */
__global__ void kdkSolidKickDrift(void)
{
    int i;
#if XSPH
    int matId;
#endif

#if GRAVITATING_POINT_MASSES
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numPointmasses; i += blockDim.x * gridDim.x) {
        pointmass.vx[i] += 0.5 * dt * pointmass.ax[i];
        pointmass.x[i] += 0.5 * dt * pointmass.vx[i];
# if DIM > 1
        pointmass.vy[i] += 0.5 * dt * pointmass.ay[i];
        pointmass.y[i] += 0.5 * dt * pointmass.vy[i];
# endif
# if DIM > 2
        pointmass.vz[i] += 0.5 * dt * pointmass.az[i];
        pointmass.z[i] += 0.5 * dt * pointmass.vz[i];
# endif
    }
#endif

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        p.vx[i] += 0.5 * dt * p.ax[i];
        p.x[i] += 0.5 * dt * p.vx[i];
#if DIM > 1
        p.vy[i] += 0.5 * dt * p.ay[i];
        p.y[i] += 0.5 * dt * p.vy[i];
#endif
#if DIM > 2
        p.vz[i] += 0.5 * dt * p.az[i];
        p.z[i] += 0.5 * dt * p.vz[i];
#endif
#if XSPH
        /* XSPH correction of the last rhs, half of the dt/2 xsph of kdkKickDriftPredict() */
        matId = p_rhs.materialId[i];
        if (matId != EOS_TYPE_IGNORE && !(matId >= 0 && matEOS[matId] == EOS_TYPE_IGNORE)) {
            p.x[i] += 0.25 * dt * p.xsphvx[i];
# if DIM > 1
            p.y[i] += 0.25 * dt * p.xsphvy[i];
# endif
# if DIM > 2
            p.z[i] += 0.25 * dt * p.xsphvz[i];
# endif
        }
#endif
    }
}



/* kdk_solid, between the two rhs: with the rates of the rhs at (x^{n+1/2}, v^{n+1/2}, Q^n) the state update
   Q^{n+1} = Q^n + dt dQ/dt and the second half of the drift, x^{n+1}; the rhs at the end of the step is evaluated
   with v^{n+1/2} */
__global__ void kdkSolidUpdate(void)
{
    int i;
#if SOLID
    int k;
#endif
#if XSPH
    int matId;
#endif

#if GRAVITATING_POINT_MASSES
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numPointmasses; i += blockDim.x * gridDim.x) {
        pointmass.x[i] += 0.5 * dt * pointmass.vx[i];
# if DIM > 1
        pointmass.y[i] += 0.5 * dt * pointmass.vy[i];
# endif
# if DIM > 2
        pointmass.z[i] += 0.5 * dt * pointmass.vz[i];
# endif
    }
#endif

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        /* second half of the drift with v^{n+1/2} */
        p.x[i] += 0.5 * dt * p.vx[i];
#if DIM > 1
        p.y[i] += 0.5 * dt * p.vy[i];
#endif
#if DIM > 2
        p.z[i] += 0.5 * dt * p.vz[i];
#endif
#if XSPH
        matId = p_rhs.materialId[i];
        if (matId != EOS_TYPE_IGNORE && !(matId >= 0 && matEOS[matId] == EOS_TYPE_IGNORE)) {
            p.x[i] += 0.25 * dt * p.xsphvx[i];
# if DIM > 1
            p.y[i] += 0.25 * dt * p.xsphvy[i];
# endif
# if DIM > 2
            p.z[i] += 0.25 * dt * p.xsphvz[i];
# endif
        }
#endif

        /* Q^{n+1} = Q^n + dt dQ/dt, the same quantities as in kdkKickDriftPredict() */
#if INTEGRATE_DENSITY
        p.rho[i] += dt * p.drhodt[i];
#endif
#if INTEGRATE_ENERGY
        p.e[i] += dt * p.dedt[i];
#endif
#if INTEGRATE_SML
        p.h[i] += dt * p.dhdt[i];
#endif
#if PALPHA_POROSITY
        p.alpha_jutzi[i] += dt * p.dalphadt[i];
#endif
#if FRAGMENTATION
        p.d[i] += dt * p.dddt[i];
# if PALPHA_POROSITY
        p.damage_porjutzi[i] += dt * p.ddamage_porjutzidt[i];
# endif
#endif
#if JC_PLASTICITY
        p.T[i] += dt * p.dTdt[i];
#endif
#if INVISCID_SPH
        p.av_alpha[i] += dt * p.dav_alphadt[i];
#endif
#if EPSALPHA_POROSITY
        p.alpha_epspor[i] += dt * p.dalpha_epspordt[i];
        p.epsilon_v[i] += dt * p.depsilon_vdt[i];
#endif
#if SOLID
        for (k = 0; k < DIM*DIM; k++) {
            p.S[i*DIM*DIM + k] += dt * p.dSdt[i*DIM*DIM + k];
        }
        p.ep[i] += dt * p.edotp[i];
        p.eps_tot[i] += dt * p.deps_totdt[i];
#endif
    }
}



/* kdk_solid, end of the step: v^{n+1} = v^{n+1/2} + dt/2 a^{n+1} */
__global__ void kdkSolidKick(void)
{
    int i;

#if GRAVITATING_POINT_MASSES
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numPointmasses; i += blockDim.x * gridDim.x) {
        pointmass.vx[i] += 0.5 * dt * pointmass.ax[i];
# if DIM > 1
        pointmass.vy[i] += 0.5 * dt * pointmass.ay[i];
# endif
# if DIM > 2
        pointmass.vz[i] += 0.5 * dt * pointmass.az[i];
# endif
    }
#endif

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        p.vx[i] += 0.5 * dt * p.ax[i];
#if DIM > 1
        p.vy[i] += 0.5 * dt * p.ay[i];
#endif
#if DIM > 2
        p.vz[i] += 0.5 * dt * p.az[i];
#endif
    }
}



/* time step limits from the derivatives of the current state, one result per block and limit in limitsPerBlock */
__global__ void kdkLimitTimestep(double *limitsPerBlock)
{
    __shared__ double shared[KDK_NUM_LIMITS][NUM_THREADS_LIMITTIMESTEP];
    double lim[KDK_NUM_LIMITS];
    double tmp, signal;
    int i, j, l, matId;

    for (l = 0; l < KDK_NUM_LIMITS; l++) {
        lim[l] = DBL_MAX;
    }

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        matId = p_rhs.materialId[i];
        /* CFL condition for particles that interact, as limitTimestepCourant() in rk2adaptive.cu, with the
           signal speed of the artificial viscosity as in setTimestep() in predictor_corrector.cu */
        if (p.noi[i] > 0 && matId >= 0) {
#if SOLID
            signal = sqrt(p.cs[i]*p.cs[i] + 4./3*matShearmodulus[matId]/p.rho[i]);
#else
            signal = p.cs[i];
#endif
#if ARTIFICIAL_VISCOSITY
            signal += artviscSignalVelocity(i, matId);
#endif
            if (signal > 0.0) {
                lim[KDK_LIMIT_COURANT] = min(lim[KDK_LIMIT_COURANT], KDK_COURANT_FACT * p.h[i] / signal);
            }
        }
#if KDK_USE_FORCES_LIMIT
        tmp = p.ax[i]*p.ax[i];
# if DIM > 1
        tmp += p.ay[i]*p.ay[i];
# endif
# if DIM > 2
        tmp += p.az[i]*p.az[i];
# endif
        if (tmp > 0.0) {
            lim[KDK_LIMIT_FORCES] = min(lim[KDK_LIMIT_FORCES], FORCES_FACT * sqrt(p.h[i] / sqrt(tmp)));
        }
#endif
#if KDK_USE_DAMAGE_LIMIT && FRAGMENTATION
        /* as limitTimestepDamage() in rk2adaptive.cu */
        if (p.dddt[i] > 0.0) {
            tmp = 0.7 * (p.d[i] + KDK_MAX_DAMAGE_CHANGE) / p.dddt[i];
            tmp = min(tmp, KDK_MAX_DAMAGE_CHANGE / p.dddt[i]);
            lim[KDK_LIMIT_DAMAGE] = min(lim[KDK_LIMIT_DAMAGE], tmp);
        }
#endif
#if PALPHA_POROSITY && !PALPHA_RETURN_MAPPING
        if (p.dalphadt[i] != 0.0) {
            lim[KDK_LIMIT_ALPHA] = min(lim[KDK_LIMIT_ALPHA], KDK_MAX_ALPHA_CHANGE / fabs(p.dalphadt[i]));
        }
#endif
    }

    /* reduce to one result per block */
    i = threadIdx.x;
    for (l = 0; l < KDK_NUM_LIMITS; l++) {
        shared[l][i] = lim[l];
    }
    for (j = NUM_THREADS_LIMITTIMESTEP / 2; j > 0; j /= 2) {
        __syncthreads();
        if (i < j) {
            for (l = 0; l < KDK_NUM_LIMITS; l++) {
                shared[l][i] = lim[l] = min(lim[l], shared[l][i + j]);
            }
        }
    }
    if (i == 0) {
        for (l = 0; l < KDK_NUM_LIMITS; l++) {
            limitsPerBlock[blockIdx.x * KDK_NUM_LIMITS + l] = lim[l];
        }
    }
}



/* time step for the next step and the limit that sets it, from the per-block results of kdkLimitTimestep() */
static double kdk_timestep(double *limitsPerBlock_d, double *limitsPerBlock, double dt_upper, int *limit)
{
    int b, l;
    double dt_new = dt_upper;

    cudaVerifyKernel((kdkLimitTimestep<<<numberOfMultiprocessors, NUM_THREADS_LIMITTIMESTEP>>>(limitsPerBlock_d)));
    cudaVerify(cudaDeviceSynchronize());
    cudaVerify(cudaMemcpy(limitsPerBlock, limitsPerBlock_d, numberOfMultiprocessors * KDK_NUM_LIMITS * sizeof(double),
                cudaMemcpyDeviceToHost));
    *limit = -1;
    for (b = 0; b < numberOfMultiprocessors; b++) {
        for (l = 0; l < KDK_NUM_LIMITS; l++) {
            if (limitsPerBlock[b * KDK_NUM_LIMITS + l] < dt_new) {
                dt_new = limitsPerBlock[b * KDK_NUM_LIMITS + l];
                *limit = l;
            }
        }
    }
    return dt_new;
}



enum {
    KDK_OLD_ALLOCATE,
    KDK_OLD_COPY,
    KDK_OLD_FREE
};

#if KDK_COMPATIBLE
/* compatible energy update after the second kick, see kdk.h: e^{n+1} = e^n plus the work of the pair accelerations
   of a^n (buffer pn) and a^{n+1} (buffer pn1), each with dt/2, at the mean velocity of the step, vbar =
   (v^n + v^{n+1})/2. v^n and e^n are in kdk_old. */
__global__ void kdkCompatibleEnergy(struct KdkPairs pn, struct KdkPairs pn1)
{
    int i, j, b, s, d, nn;
    int64_t off;
    double vbi[DIM], vbj[DIM], dv, de, dE, work;
    struct KdkPairs *q;

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numRealParticles; i += blockDim.x * gridDim.x) {
        vbi[0] = 0.5 * (kdk_old.vx[i] + p.vx[i]);
#if DIM > 1
        vbi[1] = 0.5 * (kdk_old.vy[i] + p.vy[i]);
#endif
#if DIM > 2
        vbi[2] = 0.5 * (kdk_old.vz[i] + p.vz[i]);
#endif
        de = 0.0;
        for (b = 0; b < 2; b++) {
            q = b ? &pn1 : &pn;
            nn = q->n[i];
            off = q->off[i];
            for (s = 0; s < nn; s++) {
                j = q->j[off + s];
                if (j == KDK_PAIR_NONE)
                    continue;
                if (j == KDK_PAIR_EXTERNAL) {
                    /* ghost, boundary or wall particle, not part of the integrated system: the work changes e_i
                       alone, so that kinetic plus internal energy stay conserved */
                    work = 0.0;
                    for (d = 0; d < DIM; d++)
                        work -= vbi[d] * q->a[(off + s)*DIM + d];
                    de += 0.5 * dt * work;
                    continue;
                }
                vbj[0] = 0.5 * (kdk_old.vx[j] + p.vx[j]);
#if DIM > 1
                vbj[1] = 0.5 * (kdk_old.vy[j] + p.vy[j]);
#endif
#if DIM > 2
                vbj[2] = 0.5 * (kdk_old.vz[j] + p.vz[j]);
#endif
                /* pair work m_i (vbar_j - vbar_i) . a_ij dt/2 = m_j (vbar_i - vbar_j) . a_ji dt/2, Owen eq. 17 */
                dv = 0.0;
                for (d = 0; d < DIM; d++)
                    dv += (vbj[d] - vbi[d]) * q->a[(off + s)*DIM + d];
                dE = 0.5 * dt * p.m[i] * dv;
                de += kdkWorkShare(kdk_old.e[i], kdk_old.e[j], p.m[i], p.m[j], dE) * dE / p.m[i];
            }
        }
        p.e[i] = kdk_old.e[i] + de;
    }
}
#endif



/* allocates, fills (from p_device) or frees the arrays of kdk_old_device. With rates TRUE (kdk) exactly the rates
   used by kdkKick(), with rates FALSE (kdk_solid) none; with KDK_COMPATIBLE v^n and e^n in addition. The kicks of
   the velocities need no old values, v^{n+1} = v^{n+1/2} + dt/2 a^{n+1}. op has to use the same rates throughout. */
static void kdk_old_arrays(int op, int rates)
{
#define KDK_OLD_ARRAY(dst, src, field, size) \
    do { \
        if (op == KDK_OLD_ALLOCATE) \
            cudaVerify(cudaMalloc((void**)&(dst).field, size)); \
        else if (op == KDK_OLD_COPY) \
            cudaVerify(cudaMemcpy((dst).field, (src).field, size, cudaMemcpyDeviceToDevice)); \
        else \
            cudaVerify(cudaFree((dst).field)); \
    } while (0)
#define KDK_OLD(field, size) KDK_OLD_ARRAY(kdk_old_device, p_device, field, size)

    if (op == KDK_OLD_ALLOCATE) {
        memset(&kdk_old_device, 0, sizeof(struct Particle));
    }
    if (rates) {
#if INTEGRATE_DENSITY
        KDK_OLD(drhodt, memorySizeForParticles);
#endif
#if INTEGRATE_ENERGY
        KDK_OLD(dedt, memorySizeForParticles);
#endif
#if INTEGRATE_SML
        KDK_OLD(dhdt, memorySizeForParticles);
#endif
#if PALPHA_POROSITY
        KDK_OLD(dalphadt, memorySizeForParticles);
#endif
#if FRAGMENTATION
        KDK_OLD(dddt, memorySizeForParticles);
# if PALPHA_POROSITY
        KDK_OLD(ddamage_porjutzidt, memorySizeForParticles);
# endif
#endif
#if JC_PLASTICITY
        KDK_OLD(dTdt, memorySizeForParticles);
#endif
#if INVISCID_SPH
        KDK_OLD(dav_alphadt, memorySizeForParticles);
#endif
#if EPSALPHA_POROSITY
        KDK_OLD(dalpha_epspordt, memorySizeForParticles);
        KDK_OLD(depsilon_vdt, memorySizeForParticles);
#endif
#if SOLID
        KDK_OLD(dSdt, memorySizeForStress);
        KDK_OLD(edotp, memorySizeForParticles);
        KDK_OLD(deps_totdt, memorySizeForParticles);
#endif
    }
#if KDK_COMPATIBLE
    /* v^n and e^n for the compatible energy update */
    KDK_OLD(vx, memorySizeForParticles);
# if DIM > 1
    KDK_OLD(vy, memorySizeForParticles);
# endif
# if DIM > 2
    KDK_OLD(vz, memorySizeForParticles);
# endif
    KDK_OLD(e, memorySizeForParticles);
#endif

#undef KDK_OLD
#undef KDK_OLD_ARRAY

    if (op == KDK_OLD_ALLOCATE) {
        cudaVerify(cudaMemcpyToSymbol(kdk_old, &kdk_old_device, sizeof(struct Particle)));
    }
}



#if FAST_INTEGRATION_SCHEME
/* check_fast_scheme(), returns the number of materials that switched */
static int kdk_check_fast_scheme(void)
{
    int m, before = 0, after = 0;
    int *switched = (int *) malloc(numberOfMaterials * sizeof(int));

    assert(switched != NULL);
    cudaVerify(cudaMemcpy(switched, matFastSwitched_d, numberOfMaterials * sizeof(int), cudaMemcpyDeviceToHost));
    for (m = 0; m < numberOfMaterials; m++) {
        before += switched[m];
    }
    check_fast_scheme();
    cudaVerify(cudaMemcpy(switched, matFastSwitched_d, numberOfMaterials * sizeof(int), cudaMemcpyDeviceToHost));
    for (m = 0; m < numberOfMaterials; m++) {
        after += switched[m];
    }
    free(switched);
    return after - before;
}
#endif



void kdk(void)
{
    int lastTimestep = startTimestep + numberOfTimesteps;
    int timestep;
    int limit;
    int first_step = TRUE;
    unsigned int nsteps = 0, nsteps_total = 0;
    double endTime = startTime;
    double dt_upper;
    double substep_currentTime;
    double *limitsPerBlock_d, *limitsPerBlock;
#if KDK_COMPATIBLE
    int pairs_n = 0;        /* buffer with the pair accelerations of a^n */
#endif

    assert(param.maxtimestep > 0.0);

    cudaVerify(cudaMalloc((void**)&limitsPerBlock_d, numberOfMultiprocessors * KDK_NUM_LIMITS * sizeof(double)));
    limitsPerBlock = (double *) malloc(numberOfMultiprocessors * KDK_NUM_LIMITS * sizeof(double));
    assert(limitsPerBlock != NULL);

    /* memory for the derivatives at the start of a step */
    kdk_old_arrays(KDK_OLD_ALLOCATE, TRUE);
#if KDK_COMPATIBLE
    kdk_pairs_alloc();
#endif

    /* the rhs is always evaluated on p_device */
    cudaVerify(cudaMemcpyToSymbol(p, &p_device, sizeof(struct Particle)));
#if GRAVITATING_POINT_MASSES
    cudaVerify(cudaMemcpyToSymbol(pointmass, &pointmass_device, sizeof(struct Pointmass)));
#endif

    currentTime = startTime;
    cudaVerify(cudaMemcpyToSymbol(currentTimeD, &currentTime, sizeof(double)));
    substep_currentTime = currentTime;
    cudaVerify(cudaMemcpyToSymbol(substep_currentTimeD, &substep_currentTime, sizeof(double)));

    /* derivatives of the initial state, the rhs also commits its distention for PALPHA_RETURN_MAPPING */
#if FAST_INTEGRATION_SCHEME
    kdk_check_fast_scheme();
#endif
#if KDK_COMPATIBLE
    /* pair accelerations of a^n for the first step */
    kdk_pairs_select(pairs_n);
#endif
    rightHandSide();
    cudaVerify(cudaDeviceSynchronize());
#if KDK_COMPATIBLE
    kdk_pairs_select(-1);
#endif
#if PALPHA_POROSITY && PALPHA_RETURN_MAPPING
    /* from now on, the rhs is evaluated at predicted states, the history is committed at the end of each step */
    palpha_commit_pending = FALSE;
#endif

    for (timestep = startTimestep; timestep < lastTimestep; timestep++) {
        endTime += timePerStep;
        assert(endTime > currentTime);
        cudaVerify(cudaMemcpyToSymbol(endTimeD, &endTime, sizeof(double)));
        fprintf(stdout, "\n\nStart integrating output step %d / %d from time %g to %g...\n",
                timestep+1, lastTimestep, currentTime, endTime);
        nsteps = 0;

        // checking for changes in angular momentum
        if (param.angular_momentum_check > 0) {
            double L_current = calculate_angular_momentum();
            double L_change_relative;
            if (L_ini > 0) {
                L_change_relative = fabs((L_ini - L_current)/L_ini);
            }
            if (param.verbose) {
                fprintf(stdout, "Checking angular momentum conservation.\n");
                fprintf(stdout, "Initial angular momentum: %.17e\n", L_ini);
                fprintf(stdout, "Current angular momentum: %.17e\n", L_current);
                fprintf(stdout, "Relative change: %.17e\n", L_change_relative);
            }
            if (L_change_relative > param.angular_momentum_check) {
                fprintf(stderr, "Conservation of angular momentum violated. Exiting.\n");
                exit(111);
            }
        }

        while (currentTime < endTime) {
#if FAST_INTEGRATION_SCHEME
            /* a switch changes the material parameters, the derivatives of the current state have to follow */
            if (kdk_check_fast_scheme() > 0) {
                if (param.verbose)
                    fprintf(stdout, "fast integration scheme switched, recomputing the derivatives\n");
#if KDK_COMPATIBLE
                /* the new a^n replaces the pair accelerations of a^n */
                kdk_pairs_select(pairs_n);
#endif
                rightHandSide();
                cudaVerify(cudaDeviceSynchronize());
#if KDK_COMPATIBLE
                kdk_pairs_select(-1);
#endif
            }
#endif
            /* time step from the derivatives of the current state */
            dt_upper = fmin(param.maxtimestep, endTime - currentTime);
            if (first_step && param.firsttimestep > 0.0)
                dt_upper = fmin(dt_upper, param.firsttimestep);
            dt_host = kdk_timestep(limitsPerBlock_d, limitsPerBlock, dt_upper, &limit);
            if (dt_host < KDK_SMALLEST_DT && dt_host < endTime - currentTime) {
                fprintf(stderr, "Timestep %e is below KDK_SMALLEST_DT. Stopping here.\n", dt_host);
                exit(1);
            }
            cudaVerify(cudaMemcpyToSymbol(dt, &dt_host, sizeof(double)));

            /* first kick, drift, and prediction of the end of the step */
            kdk_old_arrays(KDK_OLD_COPY, TRUE);
            cudaVerifyKernel((kdkKickDriftPredict<<<numberOfMultiprocessors * 4, NUM_THREADS_KDK_INTEGRATOR>>>()));
            cudaVerify(cudaDeviceSynchronize());

            /* derivatives at the end of the step */
            substep_currentTime = currentTime + dt_host;
            cudaVerify(cudaMemcpyToSymbol(substep_currentTimeD, &substep_currentTime, sizeof(double)));
#if KDK_COMPATIBLE
            kdk_pairs_select(1 - pairs_n);
#endif
            rightHandSide();
            cudaVerify(cudaDeviceSynchronize());
#if KDK_COMPATIBLE
            kdk_pairs_select(-1);
#endif

            /* second kick */
            cudaVerifyKernel((kdkKick<<<numberOfMultiprocessors * 4, NUM_THREADS_KDK_INTEGRATOR>>>()));
            cudaVerify(cudaDeviceSynchronize());
#if KDK_COMPATIBLE
            /* e^{n+1} from the work of the pair accelerations, before the return mapping uses the pressure */
            cudaVerifyKernel((kdkCompatibleEnergy<<<numberOfMultiprocessors * 4, NUM_THREADS_KDK_INTEGRATOR>>>(
                            kdk_pairs[pairs_n], kdk_pairs[1 - pairs_n])));
            cudaVerify(cudaDeviceSynchronize());
            pairs_n = 1 - pairs_n;
#endif
#if PALPHA_POROSITY && PALPHA_RETURN_MAPPING
            /* distention of the final state of the step, committed as history */
            palpha_return_mapping(TRUE);
#endif

            /* land exactly on the output time */
            if (dt_host >= endTime - currentTime)
                currentTime = endTime;
            else
                currentTime += dt_host;
            cudaVerify(cudaMemcpyToSymbol(currentTimeD, &currentTime, sizeof(double)));
            first_step = FALSE;
            nsteps++;
            if (param.verbose) {
                fprintf(stdout, "kdk: t = %.15e  dt = %.15e  limited by %s  time to next output: %g\n",
                        currentTime, dt_host, limit >= 0 ? kdk_limit_names[limit] : "max or output time",
                        endTime - currentTime);
            }

            afterIntegrationStep();
#if PALPHA_POROSITY && PALPHA_RETURN_MAPPING
            /* the next rhs is evaluated at a predicted state, which is not committed */
            palpha_commit_pending = FALSE;
#endif
        }
        nsteps_total += nsteps;
        fprintf(stdout, "Finished integrating output step %d / %d with %u timesteps (%u in total).\n",
                timestep+1, lastTimestep, nsteps, nsteps_total);

        // write results
#if FRAGMENTATION
        cudaVerifyKernel((damageLimit<<<numberOfMultiprocessors*4, NUM_THREADS_KDK_INTEGRATOR>>>()));
        cudaVerify(cudaDeviceSynchronize());
#endif
        copyToHostAndWriteToFile(timestep, lastTimestep);
    }

    kdk_old_arrays(KDK_OLD_FREE, TRUE);
#if KDK_COMPATIBLE
    kdk_pairs_free();
#endif
    cudaVerify(cudaFree(limitsPerBlock_d));
    free(limitsPerBlock);
}



void kdk_solid(void)
{
    int lastTimestep = startTimestep + numberOfTimesteps;
    int timestep;
    int limit;
    int first_step = TRUE;
    unsigned int nsteps = 0, nsteps_total = 0;
    double endTime = startTime;
    double dt_upper;
    double substep_currentTime;
    double *limitsPerBlock_d, *limitsPerBlock;
#if KDK_COMPATIBLE
    int pairs_n = 0;        /* buffer with the pair accelerations of a^n */
#endif

    assert(param.maxtimestep > 0.0);

    cudaVerify(cudaMalloc((void**)&limitsPerBlock_d, numberOfMultiprocessors * KDK_NUM_LIMITS * sizeof(double)));
    limitsPerBlock = (double *) malloc(numberOfMultiprocessors * KDK_NUM_LIMITS * sizeof(double));
    assert(limitsPerBlock != NULL);

    /* memory for the accelerations at the start of a step */
    kdk_old_arrays(KDK_OLD_ALLOCATE, FALSE);
#if KDK_COMPATIBLE
    kdk_pairs_alloc();
#endif

    /* the rhs is always evaluated on p_device */
    cudaVerify(cudaMemcpyToSymbol(p, &p_device, sizeof(struct Particle)));
#if GRAVITATING_POINT_MASSES
    cudaVerify(cudaMemcpyToSymbol(pointmass, &pointmass_device, sizeof(struct Pointmass)));
#endif

    currentTime = startTime;
    cudaVerify(cudaMemcpyToSymbol(currentTimeD, &currentTime, sizeof(double)));
    substep_currentTime = currentTime;
    cudaVerify(cudaMemcpyToSymbol(substep_currentTimeD, &substep_currentTime, sizeof(double)));

    /* derivatives of the initial state, the rhs also commits its distention for PALPHA_RETURN_MAPPING */
#if FAST_INTEGRATION_SCHEME
    kdk_check_fast_scheme();
#endif
#if KDK_COMPATIBLE
    /* pair accelerations of a^n for the first step */
    kdk_pairs_select(pairs_n);
#endif
    rightHandSide();
    cudaVerify(cudaDeviceSynchronize());
#if KDK_COMPATIBLE
    kdk_pairs_select(-1);
#endif
#if PALPHA_POROSITY && PALPHA_RETURN_MAPPING
    /* from now on, the rhs is evaluated within the steps, the history is committed at the end of each step */
    palpha_commit_pending = FALSE;
#endif

    for (timestep = startTimestep; timestep < lastTimestep; timestep++) {
        endTime += timePerStep;
        assert(endTime > currentTime);
        cudaVerify(cudaMemcpyToSymbol(endTimeD, &endTime, sizeof(double)));
        fprintf(stdout, "\n\nStart integrating output step %d / %d from time %g to %g...\n",
                timestep+1, lastTimestep, currentTime, endTime);
        nsteps = 0;

        // checking for changes in angular momentum
        if (param.angular_momentum_check > 0) {
            double L_current = calculate_angular_momentum();
            double L_change_relative;
            if (L_ini > 0) {
                L_change_relative = fabs((L_ini - L_current)/L_ini);
            }
            if (param.verbose) {
                fprintf(stdout, "Checking angular momentum conservation.\n");
                fprintf(stdout, "Initial angular momentum: %.17e\n", L_ini);
                fprintf(stdout, "Current angular momentum: %.17e\n", L_current);
                fprintf(stdout, "Relative change: %.17e\n", L_change_relative);
            }
            if (L_change_relative > param.angular_momentum_check) {
                fprintf(stderr, "Conservation of angular momentum violated. Exiting.\n");
                exit(111);
            }
        }

        while (currentTime < endTime) {
#if FAST_INTEGRATION_SCHEME
            /* a switch changes the material parameters, the derivatives of the current state have to follow */
            if (kdk_check_fast_scheme() > 0) {
                if (param.verbose)
                    fprintf(stdout, "fast integration scheme switched, recomputing the derivatives\n");
#if KDK_COMPATIBLE
                /* the new a^n replaces the pair accelerations of a^n */
                kdk_pairs_select(pairs_n);
#endif
                rightHandSide();
                cudaVerify(cudaDeviceSynchronize());
#if KDK_COMPATIBLE
                kdk_pairs_select(-1);
#endif
            }
#endif
            /* time step from the derivatives of the current state */
            dt_upper = fmin(param.maxtimestep, endTime - currentTime);
            if (first_step && param.firsttimestep > 0.0)
                dt_upper = fmin(dt_upper, param.firsttimestep);
            dt_host = kdk_timestep(limitsPerBlock_d, limitsPerBlock, dt_upper, &limit);
            if (dt_host < KDK_SMALLEST_DT && dt_host < endTime - currentTime) {
                fprintf(stderr, "Timestep %e is below KDK_SMALLEST_DT. Stopping here.\n", dt_host);
                exit(1);
            }
            cudaVerify(cudaMemcpyToSymbol(dt, &dt_host, sizeof(double)));

            /* kick to v^{n+1/2}, drift to x^{n+1/2} */
            kdk_old_arrays(KDK_OLD_COPY, FALSE);
            cudaVerifyKernel((kdkSolidKickDrift<<<numberOfMultiprocessors * 4, NUM_THREADS_KDK_INTEGRATOR>>>()));
            cudaVerify(cudaDeviceSynchronize());

            /* rates at (x^{n+1/2}, v^{n+1/2}, Q^n) */
            substep_currentTime = currentTime + 0.5 * dt_host;
            cudaVerify(cudaMemcpyToSymbol(substep_currentTimeD, &substep_currentTime, sizeof(double)));
            rightHandSide();
            cudaVerify(cudaDeviceSynchronize());

            /* Q^{n+1}, drift to x^{n+1} */
            cudaVerifyKernel((kdkSolidUpdate<<<numberOfMultiprocessors * 4, NUM_THREADS_KDK_INTEGRATOR>>>()));
            cudaVerify(cudaDeviceSynchronize());

            /* accelerations at (x^{n+1}, v^{n+1/2}, Q^{n+1}) */
            substep_currentTime = currentTime + dt_host;
            cudaVerify(cudaMemcpyToSymbol(substep_currentTimeD, &substep_currentTime, sizeof(double)));
#if KDK_COMPATIBLE
            kdk_pairs_select(1 - pairs_n);
#endif
            rightHandSide();
            cudaVerify(cudaDeviceSynchronize());
#if KDK_COMPATIBLE
            kdk_pairs_select(-1);
#endif

            /* second kick */
            cudaVerifyKernel((kdkSolidKick<<<numberOfMultiprocessors * 4, NUM_THREADS_KDK_INTEGRATOR>>>()));
            cudaVerify(cudaDeviceSynchronize());
#if KDK_COMPATIBLE
            /* e^{n+1} from the work of the pair accelerations, before the return mapping uses the pressure */
            cudaVerifyKernel((kdkCompatibleEnergy<<<numberOfMultiprocessors * 4, NUM_THREADS_KDK_INTEGRATOR>>>(
                            kdk_pairs[pairs_n], kdk_pairs[1 - pairs_n])));
            cudaVerify(cudaDeviceSynchronize());
            pairs_n = 1 - pairs_n;
#endif
#if PALPHA_POROSITY && PALPHA_RETURN_MAPPING
            /* distention of the final state of the step, committed as history */
            palpha_return_mapping(TRUE);
#endif

            /* land exactly on the output time */
            if (dt_host >= endTime - currentTime)
                currentTime = endTime;
            else
                currentTime += dt_host;
            cudaVerify(cudaMemcpyToSymbol(currentTimeD, &currentTime, sizeof(double)));
            first_step = FALSE;
            nsteps++;
            if (param.verbose) {
                fprintf(stdout, "kdk_solid: t = %.15e  dt = %.15e  limited by %s  time to next output: %g\n",
                        currentTime, dt_host, limit >= 0 ? kdk_limit_names[limit] : "max or output time",
                        endTime - currentTime);
            }

            afterIntegrationStep();
#if PALPHA_POROSITY && PALPHA_RETURN_MAPPING
            /* the next rhs is evaluated in the middle of the next step, which is not committed */
            palpha_commit_pending = FALSE;
#endif
        }
        nsteps_total += nsteps;
        fprintf(stdout, "Finished integrating output step %d / %d with %u timesteps (%u in total).\n",
                timestep+1, lastTimestep, nsteps, nsteps_total);

        // write results
#if FRAGMENTATION
        cudaVerifyKernel((damageLimit<<<numberOfMultiprocessors*4, NUM_THREADS_KDK_INTEGRATOR>>>()));
        cudaVerify(cudaDeviceSynchronize());
#endif
        copyToHostAndWriteToFile(timestep, lastTimestep);
    }

    kdk_old_arrays(KDK_OLD_FREE, FALSE);
#if KDK_COMPATIBLE
    kdk_pairs_free();
#endif
    cudaVerify(cudaFree(limitsPerBlock_d));
    free(limitsPerBlock);
}



void print_kdk_settings(void)
{
    fprintf(stdout, "\n%s integrator settings:\n", param.integrator_type == KDK_SOLID ? "kdk_solid" : "kdk");
    fprintf(stdout, "    KDK_COURANT_FACT: %g (always used)\n", KDK_COURANT_FACT);
    fprintf(stdout, "    KDK_USE_FORCES_LIMIT: %d (FORCES_FACT: %g)\n", KDK_USE_FORCES_LIMIT, FORCES_FACT);
#if FRAGMENTATION
    fprintf(stdout, "    KDK_USE_DAMAGE_LIMIT: %d (KDK_MAX_DAMAGE_CHANGE: %g)\n", KDK_USE_DAMAGE_LIMIT,
            KDK_MAX_DAMAGE_CHANGE);
#endif
#if PALPHA_POROSITY && !PALPHA_RETURN_MAPPING
    fprintf(stdout, "    KDK_MAX_ALPHA_CHANGE: %g\n", KDK_MAX_ALPHA_CHANGE);
#endif
#if INTEGRATE_ENERGY
    fprintf(stdout, "    KDK_COMPATIBLE_ENERGY: %d (energy update from the work of the pair forces, Owen 2014)\n",
            KDK_COMPATIBLE_ENERGY);
#endif
    fprintf(stdout, "    KDK_SMALLEST_DT: %g\n", KDK_SMALLEST_DT);
#if PALPHA_POROSITY && !PALPHA_RETURN_MAPPING
    /* see Sect. 4 of doc/porosity.md and test_cases/porous_impact */
    fprintf(stderr, "Warning: kdk with PALPHA_POROSITY integrates alpha with the loading criterion from the sign of "
            "dalphadt, rk2_adaptive only if the pressure increased over the step. In test_cases/porous_impact with "
            "PALPHA_ELASTIC_RELOADING 0 the compacted and the ejected mass differ by factors of 1.7 and 2.3. "
            "Use PALPHA_RETURN_MAPPING 1 with kdk.\n");
#endif
}
