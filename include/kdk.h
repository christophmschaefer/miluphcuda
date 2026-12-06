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

#ifndef _KDK_H
#define _KDK_H

#include "miluph.h"
#include "timeintegration.h"
#include "parameter.h"


/* kdk integrator settings
 *
 * The time step is set before each step from the derivatives of the current state (there is no error estimate and
 * no rejected step). The CFL condition, with the shear wave speed for SOLID and the signal speed of the artificial
 * viscosity, is always used with KDK_COURANT_FACT. In addition:
 */
#define KDK_COURANT_FACT COURANT_FACT  // CFL number for kdk, the default of 0.4 refers to sml at the kernel zero
#define KDK_USE_FORCES_LIMIT 1      // local forces/acceleration, with dt ~ sqrt(sml/a), see FORCES_FACT
#define KDK_USE_DAMAGE_LIMIT 1      // rate of damage change (FRAGMENTATION only)
#define KDK_MAX_DAMAGE_CHANGE 0.15  // max allowed (absolute) change of the DIM-root of the tensile damage per step
#define KDK_MAX_ALPHA_CHANGE 1e-2   // max allowed (absolute) distention change per step (p-alpha model with the
                                    // time integration of alpha, i.e. PALPHA_RETURN_MAPPING 0)
#define KDK_SMALLEST_DT 1e-16       // simulation aborts if the time step falls below

/* Compatible energy update (Owen 2014, Int. J. Numer. Meth. Fluids 75, 749), for kdk and kdk_solid with
 * INTEGRATE_ENERGY: the specific internal energy changes by exactly the work of the pair forces used in the kicks,
 *     e_i^{n+1} = e_i^n + sum_j f_ij (vbar_j - vbar_i) . a_ij dt / 2   (for the pair accelerations of a^n and a^{n+1}),
 * vbar = (v^n + v^{n+1})/2, with f_ij + f_ji = 1 (hybrid of Owen's eqs. 24 and 27). The total energy (kinetic plus
 * internal, without gravity) is then conserved up to round-off for every time step. The pair accelerations are those
 * of internalForces() (pressure or stress, artificial viscosity, artificial stress, Navier-Stokes); pairs with ghost,
 * boundary and wall particles count fully for i. Needs memory for DIM doubles and one int per interaction, twice.
 * The pair forces have to be antisymmetric, m_i a_ij = -m_j a_ji, which they are except for pairs of materials with
 * different artificial viscosity parameters (alpha and beta of i).
 */
#define KDK_COMPATIBLE_ENERGY 1
#define KDK_COMPATIBLE (KDK_COMPATIBLE_ENERGY && INTEGRATE_ENERGY)

#define NUM_THREADS_KDK_INTEGRATOR 256

#if KDK_COMPATIBLE
# define KDK_PAIR_NONE -1           // no interaction (partner ignored)
# define KDK_PAIR_EXTERNAL -2       // ghost, boundary or wall particle: the work goes to i alone
/// pair accelerations of one rhs: interaction k of particle i at off[i] + k, k < n[i]
struct KdkPairs {
    double *a;                      ///< a_ij, DIM per interaction
    int *j;                         ///< partner, or KDK_PAIR_NONE, KDK_PAIR_EXTERNAL
    int64_t *off;                   ///< offset of particle i (exclusive scan of noi)
    int *n;                         ///< number of interactions stored for particle i (0 if skipped)
    int64_t cap;                    ///< allocated interactions
};
extern __device__ struct KdkPairs kdkPairsW;   ///< written by internalForces() if kdkPairsWActive
extern __device__ int kdkPairsWActive;
/// offsets and memory for the pair accelerations of the coming internalForces(), called by rightHandSide()
void kdk_pairs_prepare(void);
#endif


/**
 * @brief Kick-drift-kick (leapfrog) integrator, 2nd order, 1st order in the velocity dependent forces.
 *
 * @details One rhs per step:
 *     v^{n+1/2} = v^n + dt/2 a^n,  x^{n+1} = x^n + dt v^{n+1/2},
 *     a^{n+1} = a(x^{n+1}, v^n + dt/2 a^n, Q^n + dt dQ/dt^n),
 *     v^{n+1} = v^{n+1/2} + dt/2 a^{n+1},
 * and the same kicks for all other integrated quantities Q (density, energy, smoothing length, deviatoric stress,
 * damage, distention, ...). Since the drift uses exactly the velocity of the kicks, the scheme conserves the total
 * angular momentum up to round-off for every time step size if the forces are torque-free, e.g. with
 * TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM, and without XSPH, boundaries, tree gravity and decoupled gravity.
 *
 * The prediction of Q amplifies elastic and acoustic waves, where the rates of Q depend on the velocities and Q acts
 * back on the accelerations (deviatoric stress, integrated density, energy), see kdk.cu. miluph.cu uses kdk_solid
 * instead for SOLID, INTEGRATE_DENSITY or INTEGRATE_ENERGY.
 */
void kdk(void);

/**
 * @brief Kick-drift-kick integrator with two rhs per step for SOLID, INTEGRATE_DENSITY and INTEGRATE_ENERGY.
 *
 * @details The integrated quantities Q are treated like positions, with rates centred in the step:
 *     v^{n+1/2} = v^n + dt/2 a^n,  x^{n+1/2} = x^n + dt/2 v^{n+1/2},
 *     Q^{n+1} = Q^n + dt dQ/dt(x^{n+1/2}, v^{n+1/2}, Q^n),  x^{n+1} = x^{n+1/2} + dt/2 v^{n+1/2},
 *     a^{n+1} = a(x^{n+1}, v^{n+1/2}, Q^{n+1}),  v^{n+1} = v^{n+1/2} + dt/2 a^{n+1}.
 * Neutral for elastic and acoustic waves up to the stability limit, 2nd order except for the velocity dependent forces
 * (1st order, see kdk.cu). Same time step criteria and the same conservation of the angular momentum as kdk. Without
 * KDK_COMPATIBLE_ENERGY the total energy is conserved only to first order in dt, a few % at the default time step in a
 * hypervelocity impact; see kdk.cu.
 */
void kdk_solid(void);

/// prints the settings of the kdk integrator
void print_kdk_settings(void);

#endif
