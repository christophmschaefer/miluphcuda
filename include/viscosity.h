/**
 * @author      Christoph Schaefer cm.schaefer@gmail.com
 *
 * @section     LICENSE
 * Copyright (c) 2019 Christoph Schaefer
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


#ifndef _INVISCIDSPH_H
#define _INVISCIDSPH_H

#include "timeintegration.h"


#if INVISCID_SPH
/**
 * @brief Time-dependent artificial viscosity of Cullen & Dehnen (2010): shock indicator, local alpha and its decay
 * rate, at the end of every right-hand side (see viscosity.cu).
 */
__global__ void inviscidSPHSwitch(int *interactions);
/**
 * @brief After an accepted time step: alpha_i = max(alpha_i, alpha_loc).
 */
__global__ void inviscidSPHRaiseAlpha(void);
/**
 * @brief Start value of alpha_i, the alpha of the material.
 */
__global__ void initInviscidSPH(void);
#endif

#if ARTIFICIAL_VISCOSITY
/**
 * @brief Signal velocity of the artificial viscosity of particle i for the time step criteria of the integrators,
 * 1.2 alpha cs_i + beta muijmax_i; with INVISCID_SPH alpha_i and beta_i = alpha_i beta/alpha of the particle instead
 * of alpha and beta of the material.
 */
__device__ double artviscSignalVelocity(int i, int matId);
#endif

#if INVISCID_SPH
/* lower bound of av_alphamin (pc_values.dat) in the time step criterion of alpha_i of the predictor-corrector
   integrators, relative to the alpha of the material: alpha_i decays to alpha_min = 0 and the relative criterion
   (|alpha_i| + av_alphamin)/|dalpha_i/dt| would give a time step of zero with av_alphamin = 0 */
#define INVISCID_SPH_DT_ALPHAMIN 1e-2
#endif

__global__ void calculate_shear_stress_tensor(int *interactions);
__global__ void calculate_kinematic_viscosity(void);






#endif
