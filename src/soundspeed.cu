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

#include "miluph.h"
#include "soundspeed.h"
#include "config_parameter.h"
#include "pressure.h"
#include "aneos.h"
#include "epsalpha.h"


/*
 * Squared sound speed for the Tillotson EOS, c_s^2 = dp/drho + p/rho^2 * dp/de, from the same EOS as the pressure
 * (tillotson_eos() in pressure.cu); negative pressures do not reduce c_s.
 * c_s^2 is bounded from below by (a + 1) p/rho, the value for the ideal gas the expanded form approaches for
 * e -> infinity. This lower bound matters where the expanded Tillotson form has dp/drho < 0 (e.g. ice, water,
 * polycarbonate at eta ~ 0.55-0.85), which is thermodynamically unstable and has no real sound speed; it is a
 * numerical safeguard for the time step and the artificial viscosity at high pressures, not physics. It is not
 * applied to completely vaporized material treated as ideal gas (tillotson_ideal_gas()), where c_s^2 is well defined.
 */
__device__ static double tillotson_cs_sq(double rho, double e, int matId)
{
    double p_eos, dpdrho, dpde, cs_sq, cs_sq_min;

    tillotson_eos(rho, e, matId, &p_eos, &dpdrho, &dpde);
    p_eos = fmax(p_eos, 0.0);
    cs_sq = dpdrho + p_eos / (rho * rho) * dpde;
    if (tillotson_ideal_gas(rho, e, matId))
        return cs_sq;
    cs_sq_min = (matTilla[matId] + 1.0) * p_eos / rho;
    return fmax(cs_sq, cs_sq_min);
}


__global__ void calculateSoundSpeed()
{
    register int i, inc, matId;
    int d;
    int j;
    double m_com;
    register double cs, rho, eta, cs_sq;
    int i_rho, i_e;

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += inc) {
        matId = p_rhs.materialId[i];
        if (EOS_TYPE_POLYTROPIC_GAS == matEOS[matId]) {
            p.cs[i] = sqrt(matPolytropicK[matId] * pow(p.rho[i], matPolytropicGamma[matId]-1.0));
        } else if (EOS_TYPE_LOCALLY_ISOTHERMAL_GAS == matEOS[matId]) {
            // p = vkep \times scale_height
            double distance = 0.0;
            distance = p.x[i] * p.x[i];
#if DIM > 1
            distance += p.y[i]*p.y[i];
#if DIM > 2
            distance += p.z[i]*p.z[i];
#endif
#endif
            distance = sqrt(distance);
            m_com = 0;
            for (j = 0; j < numPointmasses; j++) {
                m_com += pointmass.m[j];
            }

            double vkep = sqrt(gravConst * m_com/distance);
            p.cs[i] = vkep * scale_height;
        } else if (EOS_TYPE_IDEAL_GAS == matEOS[matId]) {
            p.cs[i] = sqrt(matPolytropicGamma[matId] * p.p[i] / p.rho[i]);
        } else if (EOS_TYPE_ISOTHERMAL_GAS == matEOS[matId]) {
            p.cs[i] = matIsothermalSoundSpeed[matId];
        } else if (EOS_TYPE_MURNAGHAN == matEOS[matId]) {
        /* p = K_0/n * (eta^n - 1)  =>  c_s^2 = dp/drho = K_0/rho_0 * eta^(n-1) */
            eta = p.rho[i] / matRho0[matId];
            cs_sq = matBulkmodulus[matId] / matRho0[matId] * pow(eta, matN[matId] - 1.0);
            if (cs_sq < matcsLimit[matId]*matcsLimit[matId]) {
                p.cs[i] = matcsLimit[matId];
            } else {
                p.cs[i] = sqrt(cs_sq);
            }
        } else if (EOS_TYPE_TILLOTSON == matEOS[matId]) {
            cs_sq = tillotson_cs_sq(p.rho[i], p.e[i], matId);
            // set to >= lower limit
            if (cs_sq < matcsLimit[matId]*matcsLimit[matId]) {
                p.cs[i] = matcsLimit[matId];
            } else {
                p.cs[i] = sqrt(cs_sq);
            }
        } else if (EOS_TYPE_ANEOS == matEOS[matId]) {
            if (p.rho[i] <= 0.0) {
                p.cs[i] = matcsLimit[matId];
                continue;
            }
            // find array-indices just below the actual values of rho and e
            i_rho = array_index(p.rho[i], aneos_rho_c+aneos_rho_id_c[matId], aneos_n_rho_c[matId]);
            // check for underflow
            if (i_rho < 0) {
                i_rho = (p.rho[i] < aneos_rho_c[aneos_rho_id_c[matId]]) ? 0 : aneos_n_rho_c[matId] - 2;
            }
            i_e = array_index(p.e[i], aneos_e_c+aneos_e_id_c[matId], aneos_n_e_c[matId]);
            if (i_e < 0 && p.e[i] >= aneos_e_c[aneos_e_id_c[matId] + aneos_n_e_c[matId] - 1]) {
                // e above table maximum: ideal gas sound speed
                p.cs[i] = sqrt(aneos_gamma_c[matId] * (aneos_gamma_c[matId] - 1.0) * p.e[i]);
            } else if (i_e < 0) {
                // e below table minimum: clamp to cold curve
                i_e = 0;
                p.cs[i] = bilinear_interpolation_from_linearized(p.rho[i], aneos_e_c[aneos_e_id_c[matId]], aneos_cs_c+aneos_matrix_id_c[matId], aneos_rho_c+aneos_rho_id_c[matId], aneos_e_c+aneos_e_id_c[matId], i_rho, i_e, aneos_n_rho_c[matId], aneos_n_e_c[matId], i);
            } else {
                // interpolate (bi)linearly to obtain the sound speed
                p.cs[i] = bilinear_interpolation_from_linearized(p.rho[i], p.e[i], aneos_cs_c+aneos_matrix_id_c[matId], aneos_rho_c+aneos_rho_id_c[matId], aneos_e_c+aneos_e_id_c[matId], i_rho, i_e, aneos_n_rho_c[matId], aneos_n_e_c[matId], i);
            }
            // set to >= lower limit
            if (p.cs[i] < matcsLimit[matId]) {
                p.cs[i] = matcsLimit[matId];
            }
#if PALPHA_POROSITY
        } else if (EOS_TYPE_JUTZI_MURNAGHAN == matEOS[matId]) {
            //p.cs[i] = sqrt(matBulkmodulus[matId]/matTillRho0[matId]);
//            if (p.alpha_jutzi[i] > 1.0 && abs(p.dalphadp[i]) > 0) {
//                if (abs(p.delpdelrho[i]) > 0.0 || abs(p.delpdele[i]) > 0.0) {
//                    p.cs[i] = sqrt((p.alpha_jutzi[i] * p.delpdelrho[i] + p.delpdele[i] * p.p[i] / (p.rho[i] * p.rho[i]))
//                                / (p.alpha_jutzi[i] + p.dalphadp[i] * (p.p[i] - p.rho[i] * p.delpdelrho[i])));
//                }
//            }
//            if (!isnan(p.cs[i])) {
//                p_rhs.cs_old[i] = p.cs[i];
//            } else {
//                p.cs[i] = p_rhs.cs_old[i];
//            }
            /* switched from jutzis implementation of the soundspeed to a linear soundspeed from cs_porous with alpha=alpha0 to cs_solid with alpha=1 (also done in iSale) */
            if (matporjutzi_alpha_0[matId] > 1.0) {
                p.cs[i] = matcs_solid[matId] + (matcs_porous[matId] - matcs_solid[matId]) * (p.alpha_jutzi[i] - 1.0) / (matporjutzi_alpha_0[matId] - 1.0);
            } else {
                p.cs[i] = matcs_solid[matId];
            }
#if DEBUG_MISC
            if (isnan(p.cs[i])) {
                printf("i %d alpha_jutzi %e delpdelrho %e delpdele %e dalphadp %e p %e rho %e\n", i, p.alpha_jutzi[i], p.delpdelrho[i], p.delpdele[i], p.dalphadp[i], p.p[i], p.rho[i]);
                assert(0);
            }
#endif
        } else if (EOS_TYPE_JUTZI_ANEOS == matEOS[matId]) {
            if (p.rho[i] <= 0.0) {
                p.cs[i] = matcsLimit[matId];
                continue;
            }
            /* the matrix EOS is evaluated at the matrix density, as in pressure.cu */
            rho = p.rho[i] * p.alpha_jutzi[i];
            // find array-indices just below the actual values of rho and e
            i_rho = array_index(rho, aneos_rho_c+aneos_rho_id_c[matId], aneos_n_rho_c[matId]);
            // check for underflow
            if (i_rho < 0) {
                i_rho = (rho < aneos_rho_c[aneos_rho_id_c[matId]]) ? 0 : aneos_n_rho_c[matId] - 2;
            }
            i_e = array_index(p.e[i], aneos_e_c+aneos_e_id_c[matId], aneos_n_e_c[matId]);
            if (i_e < 0 && p.e[i] >= aneos_e_c[aneos_e_id_c[matId] + aneos_n_e_c[matId] - 1]) {
                // e above table maximum: ideal gas sound speed
                cs = sqrt(aneos_gamma_c[matId] * (aneos_gamma_c[matId] - 1.0) * p.e[i]);
            } else if (i_e < 0) {
                // e below table minimum: clamp to cold curve
                i_e = 0;
                cs = bilinear_interpolation_from_linearized(rho, aneos_e_c[aneos_e_id_c[matId]], aneos_cs_c+aneos_matrix_id_c[matId], aneos_rho_c+aneos_rho_id_c[matId], aneos_e_c+aneos_e_id_c[matId], i_rho, i_e, aneos_n_rho_c[matId], aneos_n_e_c[matId], i);
            } else {
                cs = bilinear_interpolation_from_linearized(rho, p.e[i], aneos_cs_c+aneos_matrix_id_c[matId], aneos_rho_c+aneos_rho_id_c[matId], aneos_e_c+aneos_e_id_c[matId], i_rho, i_e, aneos_n_rho_c[matId], aneos_n_e_c[matId], i);
            }
            // do interpolation only if computed sound speed is above cs_porous, to capture
            // only compaction process, but not expanded states for example...
            if( cs > matcs_porous[matId] ) {
                // linear interpolation between the sound speed in the matrix (from above) and cs_porous (a constant)
                cs = cs + (matcs_porous[matId] - cs) * (p.alpha_jutzi[i] - 1.0) / (matporjutzi_alpha_0[matId] - 1.0);
            }
            // set to >= lower limit
            if (cs < matcsLimit[matId]) {
                p.cs[i] = matcsLimit[matId];
            } else {
                p.cs[i] = cs;
            }
#if DEBUG_MISC
            if (isnan(p.cs[i])) {
                printf("i %d alpha_jutzi %e delpdelrho %e delpdele %e dalphadp %e p %e rho %e\n", i, p.alpha_jutzi[i], p.delpdelrho[i], p.delpdele[i], p.dalphadp[i], p.p[i], p.rho[i]);
                assert(0);
            }
#endif
        } else if (EOS_TYPE_JUTZI == matEOS[matId]) {
            /* sound speed of the matrix material, with the matrix EOS evaluated at the matrix density
             * alpha * rho as in pressure.cu */
            cs_sq = tillotson_cs_sq(p.rho[i] * p.alpha_jutzi[i], p.e[i], matId);
            // do interpolation only if computed sound speed is above cs_porous, to capture
            // only compaction process, but not expanded states for example...
            if( cs_sq > matcs_porous[matId]*matcs_porous[matId] ) {
                cs = sqrt(cs_sq);
                // linear interpolation between the sound speed in the matrix (from above) and cs_porous (a constant)
                if (matporjutzi_alpha_0[matId] > 1.0) {
                    cs = cs + (matcs_porous[matId] - cs) * (p.alpha_jutzi[i] - 1.0) / (matporjutzi_alpha_0[matId] - 1.0);
                } else {
                    cs = matcs_solid[matId];
                }
                // set to >= lower limit
                if (cs < matcsLimit[matId]) {
                    p.cs[i] = matcsLimit[matId];
                } else {
                    p.cs[i] = cs;
                }
            } else {
                // set to >= lower limit
                if (cs_sq < matcsLimit[matId]*matcsLimit[matId]){
                    p.cs[i] = matcsLimit[matId];
                } else {
                    p.cs[i] = sqrt(cs_sq);
                }
            }
#if DEBUG_MISC
            if (isnan(p.cs[i])) {
                printf("i %d alpha_jutzi %e delpdelrho %e delpdele %e dalphadp %e p %e rho %e\n", i, p.alpha_jutzi[i], p.delpdelrho[i], p.delpdele[i], p.dalphadp[i], p.p[i], p.rho[i]);
                assert(0);
            }
#endif
#endif // PALPHA_POROSITY
#if SIRONO_POROSITY
        } else if (EOS_TYPE_SIRONO == matEOS[matId]) {
            if (p.flag_plastic[i] > 0)
                p.cs[i] = sqrt(p.compressive_strength[i] / p.rho[i]);
            else
                p.cs[i] = sqrt(p.K[i] / p.rho_0prime[i]);
#endif
#if EPSALPHA_POROSITY
        } else if (EOS_TYPE_EPSILON == matEOS[matId]) {
# if EPSALPHA_ELASTIC_RELOADING
            /* distention of the current state, this kernel precedes calculatePressure() in the rhs */
            p.alpha_epspor[i] = epsalpha_distention(p.epsilon_v[i], p_rhs.epsilon_v_hist[i], matId);
# endif
            /* matrix sound speed at the matrix state alpha rho (dP/drho at constant alpha), see epsalpha.h */
            cs_sq = tillotson_cs_sq(p.rho[i] * p.alpha_epspor[i], p.e[i], matId);
            p.cs[i] = epsalpha_cs_factor(p.alpha_epspor[i], matId) * sqrt(fmax(cs_sq, 0.0));
            if (p.cs[i] < matcsLimit[matId])
                p.cs[i] = matcsLimit[matId];
#endif
        }
        // other material types have a constant soundspeed which is set in initializeSoundspeed()
    }
}



__global__ void initializeSoundspeed()
{
    register int i, inc, matId;
    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += inc) {
        matId = p_rhs.materialId[i];
        if (EOS_TYPE_POLYTROPIC_GAS == matEOS[matId]) {
            p.cs[i] = 0.0; // for gas this will be calculated each step by kernel calculateSoundSpeed
        } else if (EOS_TYPE_ISOTHERMAL_GAS == matEOS[matId]) {
            /* this is pure molecular hydrogen at 10 K */
            p.cs[i] = 203.0;
        } else if (EOS_TYPE_TILLOTSON == matEOS[matId]) {
            p.cs[i] = sqrt(matBulkmodulus[matId]/matTillRho0[matId]);
        } else if (EOS_TYPE_ANEOS == matEOS[matId]) {
            p.cs[i] = aneos_bulk_cs_c[matId];
        } else if (EOS_TYPE_MURNAGHAN == matEOS[matId]) {
            p.cs[i] = sqrt(matBulkmodulus[matId]/matRho0[matId]);
        } else if (EOS_TYPE_JUTZI == matEOS[matId]) {
            p.cs[i] = matcs_porous[matId];
        } else if (EOS_TYPE_JUTZI_ANEOS == matEOS[matId]) {
            p.cs[i] = matcs_porous[matId];
        } else if (EOS_TYPE_JUTZI_MURNAGHAN == matEOS[matId]) {
            p.cs[i] = matcs_porous[matId];
        } else if (EOS_TYPE_REGOLITH == matEOS[matId]) {
            //sound speed in soil is typically between 450 and 600 m/s according to Ha H. Bui 2008
            p.cs[i] = 500.0;
#if EPSALPHA_POROSITY
        } else if (EOS_TYPE_EPSILON == matEOS[matId]) {
            p.cs[i] = matporepsilon_cs_porous[matId];
#endif
        }
    }
}
