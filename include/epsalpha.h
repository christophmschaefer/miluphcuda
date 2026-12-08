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

#ifndef _EPSALPHA_H
#define _EPSALPHA_H

#include "parameter.h"

#if EPSALPHA_POROSITY

#include <math.h>
#include "config_parameter.h"

/*
 * Compaction curve of the eps-alpha model (Wuennemann et al. 2006, Icarus 180, 514): the distention alpha as a
 * function of the volumetric strain eps (negative for compression), with the material parameters kappa, alpha_0,
 * eps_e (elastic limit), eps_x (transition to the power law) and eps_c (full compaction):
 *
 *   eps >= eps_e:            alpha = alpha_0
 *   eps_x <= eps < eps_e:    alpha = alpha_0 exp(kappa (eps - eps_e))
 *   eps_c < eps < eps_x:     alpha = 1 + (alpha_x - 1) ((eps_c - eps) / (eps_c - eps_x))^2,
 *                            alpha_x = alpha_0 exp(kappa (eps_x - eps_e))
 *   eps <= eps_c:            alpha = 1
 *
 * The configuration (config_parameter.cu) checks eps_c < eps_x < eps_e, alpha_0 > 1, kappa > 0 and alpha_x > 1.
 */

/// distention alpha_cc(eps) of the compaction curve
static __device__ __forceinline__ double epsalpha_crushcurve(double eps, int matId)
{
    double alpha_0 = matporepsilon_alpha_0[matId];
    double kappa = matporepsilon_kappa[matId];
    double eps_e = matporepsilon_epsilon_e[matId];
    double eps_x = matporepsilon_epsilon_x[matId];
    double eps_c = matporepsilon_epsilon_c[matId];
    double alpha_x, d;

    if (eps >= eps_e)
        return alpha_0;
    alpha_x = alpha_0 * exp(kappa * (eps_x - eps_e));
    if (eps >= eps_x)
        return alpha_0 * exp(kappa * (eps - eps_e));
    if (eps > eps_c) {
        d = (eps_c - eps) / (eps_c - eps_x);
        return 1.0 + (alpha_x - 1.0) * d * d;
    }
    return 1.0;
}

/// slope d alpha_cc / d eps (>= 0) of the compaction curve
static __device__ __forceinline__ double epsalpha_dcrushcurve(double eps, int matId)
{
    double alpha_0 = matporepsilon_alpha_0[matId];
    double kappa = matporepsilon_kappa[matId];
    double eps_e = matporepsilon_epsilon_e[matId];
    double eps_x = matporepsilon_epsilon_x[matId];
    double eps_c = matporepsilon_epsilon_c[matId];
    double alpha_x;

    if (eps >= eps_e)
        return 0.0;
    alpha_x = alpha_0 * exp(kappa * (eps_x - eps_e));
    if (eps >= eps_x)
        return alpha_0 * kappa * exp(kappa * (eps - eps_e));
    if (eps > eps_c)
        return 2.0 * (1.0 - alpha_x) * (eps_c - eps) / ((eps_c - eps_x) * (eps_c - eps_x));
    return 0.0;
}

/**
 * @brief Largest strain with alpha_cc(eps) = alpha, the inverse of the compaction curve.
 *
 * @details Gives the history eps_min of a particle with the distention alpha in the input file. For alpha >= alpha_0
 * the particle is not compacted, eps_e is returned.
 */
static __device__ __forceinline__ double epsalpha_inverse(double alpha, int matId)
{
    double alpha_0 = matporepsilon_alpha_0[matId];
    double kappa = matporepsilon_kappa[matId];
    double eps_e = matporepsilon_epsilon_e[matId];
    double eps_x = matporepsilon_epsilon_x[matId];
    double eps_c = matporepsilon_epsilon_c[matId];
    double alpha_x;

    if (alpha >= alpha_0)
        return eps_e;
    alpha_x = alpha_0 * exp(kappa * (eps_x - eps_e));
    if (alpha >= alpha_x)
        return eps_e + log(alpha / alpha_0) / kappa;
    if (alpha > 1.0)
        return eps_c + (eps_x - eps_c) * sqrt((alpha - 1.0) / (alpha_x - 1.0));
    return eps_c;
}

/// the distention of a particle with the volumetric strain eps_v and the compaction history eps_hist
static __device__ __forceinline__ double epsalpha_distention(double eps_v, double eps_hist, int matId)
{
    return epsalpha_crushcurve(fmin(eps_v, eps_hist), matId);
}

/**
 * @brief Reduction factor of the sound speed of the porous material, f(alpha) = 1 + t (cs_porous / c_0 - 1) with
 * t = (alpha - 1) / (alpha_0 - 1) in [0, 1] and c_0 = sqrt(till_A / till_rho_0).
 *
 * @details With P = P_s(rho_s, e) / alpha and rho_s = alpha rho, the sound speed at constant alpha (elastic waves,
 * de = P / rho^2 drho) is the one of the matrix at the matrix state:
 *     c^2 = dP/drho = dP_s/drho_s + dP_s/de P_s / rho_s^2 = c_s^2(rho_s, e),
 * which is the upper bound of the signal speed (during compaction dalpha/drho < 0 lowers it). calculateSoundSpeed()
 * uses c = f(alpha) c_s(alpha rho, e). With the default cs_porous = c_0 f = 1; a smaller cs_porous reduces the sound
 * speed of the porous material linearly in alpha (as the interpolation of Collins et al. 2010), e.g. to lower the
 * artificial viscosity, at the price of an underestimated signal speed in the time step.
 */
static __device__ __forceinline__ double epsalpha_cs_factor(double alpha, int matId)
{
    double alpha_0 = matporepsilon_alpha_0[matId];
    double c_0 = sqrt(matTillA[matId] / matTillRho0[matId]);
    double t = (alpha - 1.0) / (alpha_0 - 1.0);

    t = fmin(fmax(t, 0.0), 1.0);
    return 1.0 + t * (matporepsilon_cs_porous[matId] / c_0 - 1.0);
}

# if EPSALPHA_ELASTIC_RELOADING
/// sets the history eps_min from alpha of the initial state (called once before the first rhs)
__global__ void epsalphaInitHistory(void);
/// eps_min = min(eps_min, eps_v) for the accepted state (called after each accepted step)
__global__ void epsalphaCommitHistory(void);
# endif

#endif // EPSALPHA_POROSITY

#endif
