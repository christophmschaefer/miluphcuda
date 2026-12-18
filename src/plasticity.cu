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


#include "plasticity.h"
#include "config_parameter.h"
#include "parameter.h"
#include "miluph.h"
#include "pressure.h"
#include "float.h"
#if MURDOCH_ENVELOPE
#include "murdoch_envelope.h"
#endif
#if YIELD_SMOOTHED_PRESSURE
#include "kernel.h"

extern __device__ SPH_kernel kernel;
#endif


#if SHEAR_DAMAGE
/* plastic strain at failure eps_f(P) of the shear damage, Collins et al. (2004), appendix: 0.01 at P = 0, linear to
   0.05 at the brittle-ductile transition P_bd, linear to 0.1 at the brittle-plastic transition P_bp, linear to 1 at
   2 P_bp; eps_f = 0.01 for P < 0 and eps_f = 1 for P > 2 P_bp */
__device__ static double shearDamageFailureStrain(double pressure, double p_bd, double p_bp)
{
    if (pressure <= 0.0)
        return 0.01;
    if (pressure < p_bd)
        return 0.01 + 0.04 * pressure / p_bd;
    if (pressure < p_bp)
        return 0.05 + 0.05 * (pressure - p_bd) / (p_bp - p_bd);
    if (pressure < 2.0 * p_bp)
        return 0.1 + 0.9 * (pressure - p_bp) / p_bp;
    return 1.0;
}
#endif

#if PURE_REGOLITH
__global__ void plasticity()
{
    register int i, inc, matId, d, e;
    register double alpha_phi, kc, I1, sqrt_J2, rn;
#if DIM == 2
    register double shear, bulk, poissons_ratio, sz;
#endif
    register double S_i[DIM][DIM];

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += inc) {
        matId = p_rhs.materialId[i];
        if (EOS_TYPE_REGOLITH == matEOS[matId]) {

            alpha_phi = matAlphaPhi[matId];
            kc = matCohesionCoefficient[matId];

#if DIM == 2
            shear = matShearmodulus[matId];
            bulk = matBulkmodulus[matId];
            poissons_ratio = (3*bulk - 2*shear) / (2*(3*bulk + shear));
            I1 = (1 + poissons_ratio) * (p.S[stressIndex(i, 0, 0)] + p.S[stressIndex(i, 1, 1)]);
#else
            I1 = p.S[stressIndex(i,0,0)] + p.S[stressIndex(i,1,1)] + p.S[stressIndex(i,2,2)];
#endif

            //Tension cracking treatment
            //Equation 29, Bui et al., 2008
            if (-I1*alpha_phi + kc < 0) {
                for (d = 0; d < DIM; d++) {
                    p.S[stressIndex(i, d, d)] -= (I1 - kc/alpha_phi)/3.0;
                }
            }

#if DIM == 2
            I1 = (1 + poissons_ratio) * (p.S[stressIndex(i, 0, 0)] + p.S[stressIndex(i, 1, 1)]);
#else
            I1 = p.S[stressIndex(i,0,0)] + p.S[stressIndex(i,1,1)] + p.S[stressIndex(i,2,2)];
#endif

            //get S
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    S_i[d][e] = p.S[stressIndex(i, d, e)];
                }
                S_i[d][d] -= I1/3.0;
            }
#if DIM == 2
            sz = poissons_ratio*(S_i[0][0] + S_i[1][1]);
#endif

            sqrt_J2 = 0.0;
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    sqrt_J2 += S_i[d][e]*S_i[d][e];
                }
            }
#if DIM == 2
            sqrt_J2 += sz*sz;
#endif
            sqrt_J2 *= 0.5;
            sqrt_J2 = sqrt(sqrt_J2);

            //stress-scaling
            //Equation 31, Bui et al., 2008
            if (sqrt_J2 > 0) {
                rn = (-I1*alpha_phi + kc) / sqrt_J2;
                rn = min(rn, 1.0);
                for (d = 0; d < DIM; d++) {
                    for (e = 0; e < DIM; e++) {
                        p.S[stressIndex(i, d, e)] = rn*S_i[d][e];
                    }
                    p.S[stressIndex(i, d, d)] += I1/3.0;
                }
            }
        } //end if (EOS_TYPE_REGOLITH)
    }
}
#endif



#if YIELD_SMOOTHED_PRESSURE
/* kernel average of the pressure over the neighbours of the same material, Shepard-normalised:
 *     p_yield_i = sum_j m_j/rho_j p_j W_ij / sum_j m_j/rho_j W_ij      (j = i included)
 * used for the yield strength in plasticityModel; a separate kernel, since plasticityModel changes p (cap) */
__global__ void smoothPressureForYield(int *interactions)
{
    int64_t interactions_index;
    int i, inc, j, m, matId;
    double dr[DIM], dWdr, W, dWdx[DIM], w, num, den;
#if AVERAGE_KERNELS
    double Wj;
#else
    double h;
#endif

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += inc) {
        matId = p_rhs.materialId[i];
        /* plasticityModel reads p_yield of every particle */
        if (matId == EOS_TYPE_IGNORE || matEOS[matId] == EOS_TYPE_IGNORE) {
            p_rhs.p_yield[i] = p.p[i];
            continue;
        }
        for (m = 0; m < DIM; m++)
            dr[m] = 0.0;
        W = 0.0;
        kernel(&W, dWdx, &dWdr, dr, p.h[i]);
        w = p.m[i] / p.rho[i] * W;
        num = w * p.p[i];
        den = w;
        for (m = 0; m < p.noi[i]; m++) {
            interactions_index = (int64_t)i * MAX_NUM_INTERACTIONS + m;
            j = interactions[interactions_index];
            if (p_rhs.materialId[j] != matId)
                continue;
            dr[0] = p.x[i] - p.x[j];
#if DIM > 1
            dr[1] = p.y[i] - p.y[j];
#if DIM > 2
            dr[2] = p.z[i] - p.z[j];
#endif
#endif
            W = 0.0;
#if AVERAGE_KERNELS
            kernel(&W, dWdx, &dWdr, dr, p.h[i]);
            Wj = 0.0;
            kernel(&Wj, dWdx, &dWdr, dr, p.h[j]);
            W = 0.5 * (W + Wj);
#else
            h = 0.5 * (p.h[i] + p.h[j]);
            kernel(&W, dWdx, &dWdr, dr, h);
#endif
            w = p.m[j] / p.rho[j] * W;
            num += w * p.p[j];
            den += w;
        }
        p_rhs.p_yield[i] = den > 0.0 ? num / den : p.p[i];
    }
}
#endif


#if PLASTICITY
__global__ void plasticityModel(void) {
    register int i, inc, d, e;
    register double mises_f, tmp;
    register double I1, J2;
    register double y, y_i, y_d, y_M, y_0, y_0_d, damage, e_melt;
    register double A, B;   // Drucker-Prager constants
    register double mu_i, mu_d;  // coefficients of internal friction
    register int matId;
#if COLLINS_PLASTICITY_SIMPLE
    double p_y;     // pressure for the yield strength: p, or its kernel average with YIELD_SMOOTHED_PRESSURE
#endif
#if LOW_DENSITY_WEAKENING
    register double rho0, eta, ldw_f, ldw_eta_limit, ldw_alpha, ldw_beta, ldw_gamma;
#endif

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += inc) {

        // VISCOUS_REGOLITH is treated in timeintegration.cu when \sigma is calculated
        if (matEOS[p_rhs.materialId[i]] == EOS_TYPE_VISCOUS_REGOLITH) {
            continue;
        }

        mises_f = 1.0;

        // compute second invariant of the deviator stress tensor
        J2 = 0.0;
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++) {
                tmp = p.S[stressIndex(i, d, e)];
                J2 += tmp*tmp;
            }
        }
        J2 *= 0.5;

        // compute first invariant of the stress tensor
        I1 = -3.0 * p.p[i];

#if LOW_DENSITY_WEAKENING   // reduce strength by reducing the cohesion for low densities
        matId = p_rhs.materialId[i];
        if( matEOS[matId] == EOS_TYPE_MURNAGHAN ) {
            rho0 = matRho0[matId];
            eta = p.rho[i] / rho0;
        } else if( matEOS[matId] == EOS_TYPE_JUTZI ) {
            // work only with matrix densities for porous media
            rho0 = matTillRho0[matId];
            eta = p.rho[i] * p.alpha_jutzi[i] / rho0;
        } else if( matEOS[matId] == EOS_TYPE_TILLOTSON ) {
            rho0 = matTillRho0[matId];
            eta = p.rho[i] / rho0;
        } else {
            printf("ERROR. EOS_TYPE %d is not yet implemented with LOW_DENSITY_WEAKENING.\n", matEOS[matId]);
        }
        // compute weakening factor
        if( eta >= 1.0 ) {
            ldw_f = 1.0;
        } else {
            ldw_eta_limit = matLdwEtaLimit[matId];
            ldw_gamma = matLdwGamma[matId];
            if( eta > ldw_eta_limit  ||  ldw_eta_limit <= 0.0 ) {
                ldw_alpha = matLdwAlpha[matId];
                ldw_f = pow( (eta-ldw_eta_limit)/(1.0-ldw_eta_limit), ldw_alpha ) * (1.0-ldw_gamma) + ldw_gamma;
            } else {
                ldw_beta = matLdwBeta[matId];
                ldw_f = pow( eta/ldw_eta_limit, ldw_beta ) * ldw_gamma;
            }
        }
        if( ldw_f > 1.0  ||  ldw_f < 0.0 ) {
            printf("ERROR. Found low-density weakening factor outside [0,1], with ldw_f = %e...\n", ldw_f);
        }
#endif

        // strain weakening of the cohesion (Raducan et al. 2024, Nat. Astron. 8, 445): the cohesion decreases linearly
        // with the total integrated strain eps_tot and is lost for eps_tot >= strain_weakening_eps (material.cfg,
        // default 0 = off); applied to the intact and the damaged cohesion, hence also to the negative-pressure cap
        double sw_f = 1.0;
        {
            const double eps_c = matStrainWeakeningEps[p_rhs.materialId[i]];
            if (eps_c > 0.0) {
                sw_f = 1.0 - p.eps_tot[i] / eps_c;
                if (sw_f < 0.0) sw_f = 0.0;
            }
        }

#if MOHR_COULOMB_PLASTICITY
        // Mohr-Coulomb yield criterion
        // matInternalFriction = \mu = tan(matFrictionAngle)
        y_0 = matCohesion[p_rhs.materialId[i]] * sw_f;
# if LOW_DENSITY_WEAKENING
        y_0 *= ldw_f;   // reduce cohesion (locally)
# endif

        // follow slope set by friction coefficient for p > 0, and slope = 1 for p < 0 (i.e., zero at -y_0)
        if( p.p[i] > 0.0 ) {
            y = y_0 + matInternalFriction[p_rhs.materialId[i]] * p.p[i];
        } else if( p.p[i] > -y_0 ) {
            y = y_0 + p.p[i];
        } else {
            y = 0.0;
        }

        // additional von Mises limit if set
# if VON_MISES_PLASTICITY
        y = min(y, matYieldStress[p_rhs.materialId[i]]);
# endif
        if (y < 0.0) y = 0.0;

        // negative-pressure cap: limit negative pressures to value at zero of yield strength curve (at -cohesion)
        if( p.p[i] < -y_0 )
            p.p[i] = -y_0;

        // Drucker-Prager-like -> compare to sqrt(J2)
        if (J2 > 0.0) {
            mises_f = y / sqrt(J2);
        }

#elif DRUCKER_PRAGER_PLASTICITY
        A = B = 0.0;
        y_0 = matCohesion[p_rhs.materialId[i]] * sw_f;
# if LOW_DENSITY_WEAKENING
        y_0 *= ldw_f;   // reduce cohesion (locally)
# endif
        // Drucker-Prager constants from Mohr-Coulomb constants (friction angle phi, cohesion c),
        // for the yield condition sqrt(J2) <= A + B*I_1 = A + 3*B*p, fitted according to DRUCKER_PRAGER_FIT:
        //   OUTER:     cone through the compressive meridian (triaxial compression) of the MC pyramid
        //   INNER:     cone through the tensile meridian (triaxial extension) of the MC pyramid
        //   INSCRIBED: largest cone inside the MC pyramid, identical to the plane-strain fit
        {
            const double phi = matFrictionAngle[p_rhs.materialId[i]];
            const double sphi = sin(phi);
            const double cphi = cos(phi);
#if DRUCKER_PRAGER_FIT == DRUCKER_PRAGER_FIT_OUTER
            A = 6. * y_0 * cphi / (sqrt(3.) * (3. - sphi));
            B = 2. * sphi / (sqrt(3.) * (3. - sphi));
#elif DRUCKER_PRAGER_FIT == DRUCKER_PRAGER_FIT_INNER
            A = 6. * y_0 * cphi / (sqrt(3.) * (3. + sphi));
            B = 2. * sphi / (sqrt(3.) * (3. + sphi));
#elif DRUCKER_PRAGER_FIT == DRUCKER_PRAGER_FIT_INSCRIBED
            const double tphi = sphi / cphi;
            A = 3. * y_0 / sqrt(9. + 12. * tphi * tphi);
            B = tphi / sqrt(9. + 12. * tphi * tphi);
#endif
        }

        // yield strength determined by Drucker-Prager condition
        y = A + 3.0*p.p[i]*B;

        // additional von Mises limit if set
# if VON_MISES_PLASTICITY
        y = min(y, matYieldStress[p_rhs.materialId[i]]);
# endif
        if (y < 0.0) y = 0.0;

        // Drucker-Prager-like -> compare to sqrt(J2)
        if (J2 > 0.0) {
            mises_f = y / sqrt(J2);
        }

#elif COLLINS_PLASTICITY
        y_0 = matCohesion[p_rhs.materialId[i]] * sw_f;
        y_M = matYieldStress[p_rhs.materialId[i]];
        mu_i = matInternalFriction[p_rhs.materialId[i]];

        // yield strength of intact material, with constant cohesion for p < 0
        y_i = y_0;
        if (p.p[i] > 0.0) {
            y_i += mu_i * p.p[i]
                / (1 + mu_i * p.p[i]  / (y_M - y_0) );
        }
# if COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY
        e_melt = matMeltEnergy[p_rhs.materialId[i]];

        if (p.e[i] >= e_melt) {
            y_i = 0.0;
        } else if (p.e[i] > 0.0) {
            y_i *= ( 1.0 - p.e[i] / e_melt );
        }
# endif
# if FRAGMENTATION
        y_0_d = matCohesionDamaged[p_rhs.materialId[i]] * sw_f;
#  if LOW_DENSITY_WEAKENING
        // reduce damaged cohesion (locally)
        // intact cohesion is not affected by low-density weakening
        y_0_d *= ldw_f;
#  endif
        mu_d = matInternalFrictionDamaged[p_rhs.materialId[i]];
        damage = p.damage_total[i];
        if (damage > 1.0) damage = 1.0;
        if (damage < 0.0) damage = 0.0;

        // yield strength of damaged material, going to zero with slope = 1 for p < 0 (i.e., the zero is at -y_0_d)
        if( p.p[i] > 0.0 ) {
            y_d = y_0_d + mu_d * p.p[i];
        } else if( p.p[i] > -y_0_d ) {
            y_d = y_0_d + p.p[i];
        } else {
            y_d = 0.0;
        }

        if (y_d < 0.0) y_d = 0.0;

        // the actual yield strength y is a weighted mean of y_i and y_d
        // note: therefore potential melt-energy effects are also included in y
        y = (1.0-damage) * y_i + damage * y_d;

        // always limit the yield strength to the intact value
        if (y > y_i)
            y = y_i;

        // here we apply a "cap on negative pressure release by damage"
        // negative pressure is foremost released by (1-damage), in line with the Grady-Kipp model, but only
        // up to the residual tensile strength the material retains even when fully damaged, assumed to be
        // p_t = max(y_0_d, tensile_pressure_limit). tensile_pressure_limit (material.cfg, default 0) lets damaged
        // material hold isotropic tension without shear strength (y_d stays 0 for p <= -y_0_d), e.g. to mimic
        // a minimum (negative) pressure of the porous matrix as in Bern SPH.
        // note: modification by (1-damage) must be done only once (here), otherwise it would be cumulative
        {
            double p_t = fmax(y_0_d, matTensilePressureLimit[p_rhs.materialId[i]]);
            if( p.p[i] < -p_t ) {
                if( (1.0-damage)*p.p[i] > -p_t ) {
                    p.p[i] = -p_t;
                } else {
                    p.p[i] = (1.0-damage)*p.p[i];
                }
            }
        }
# else
        y = y_i;
# endif   // FRAGMENTATION

        // Drucker-Prager-like -> compare to sqrt(J2)
        if (J2 > 0.0) {
            mises_f = y / sqrt(J2);
        }

#elif COLLINS_PLASTICITY_SIMPLE
# if YIELD_SMOOTHED_PRESSURE
        p_y = p_rhs.p_yield[i];
# else
        p_y = p.p[i];
# endif
        y_0 = matCohesion[p_rhs.materialId[i]] * sw_f;
        y_M = matYieldStress[p_rhs.materialId[i]];
        mu_i = matInternalFriction[p_rhs.materialId[i]];

# if LOW_DENSITY_WEAKENING
        y_0 *= ldw_f;   // reduce cohesion (locally)
# endif

# if MURDOCH_ENVELOPE
        /* nonlinear failure envelope (Murdoch et al. 2026) with true cohesion y_0, see include/murdoch_envelope.h:
           y = largest Mohr circle with centre p below the envelope (zero for p <= -y_0/tan(phi_0)), with the Lundborg
           saturation towards y_M applied to the pressure-dependent part above y(p = 0) */
        {
            double dtan = matMurdochDtan[p_rhs.materialId[i]];
            double sigma_h = matMurdochSigmaH[p_rhs.materialId[i]];
            double y_p0 = murdoch_yield_strength(0.0, y_0, mu_i, dtan, sigma_h);

            y = murdoch_yield_strength(p_y, y_0, mu_i, dtan, sigma_h);
            if (y > y_p0)
                y = y_p0 + (y - y_p0) / (1.0 + (y - y_p0) / (y_M - y_p0));

            // negative-pressure cap at the zero of the envelope (tension cut-off)
            if (p.p[i] < murdoch_p_zero(y_0, mu_i, dtan))
                p.p[i] = murdoch_p_zero(y_0, mu_i, dtan);
        }
# else
        // Lundborg yield strength curve for p > 0
        // linear decrease to zero with slope = 1 for p < 0 (i.e., zero at -y_0)
        if( p_y > 0.0 ) {
            y = y_0 + mu_i * p_y
                / (1.0 + mu_i * p_y  / (y_M - y_0) );
        } else if( p_y > -y_0 ) {
            y = y_0 + p_y;
        } else {
            y = 0.0;
        }

        // let the yield strength decrease to zero for p < 0 following the regular y_i curve,
        // where the zero is at p_0 = -y_0 (y_M-y_0) / (mu_i y_M)
//        if ( p.p[i] > y_0*(y_0-y_M)/(mu_i*y_M) ) {
//            y = y_0 + mu_i * p.p[i]
//                / (1.0 + mu_i * p.p[i]  / (y_M - y_0) );
//        } else {
//            y = 0.0;
//        }

        // negative-pressure cap: limit negative pressures to value at zero of yield strength curve (at -cohesion)
        if( p.p[i] < -y_0 )
            p.p[i] = -y_0;
# endif // MURDOCH_ENVELOPE

        // Drucker-Prager-like -> compare to sqrt(J2)
        if (J2 > 0.0) {
            mises_f = y / sqrt(J2);
        }

#elif VON_MISES_PLASTICITY
        y = matYieldStress[p_rhs.materialId[i]];
# if SIRONO_POROSITY
        // shear strength using the Sirono model
        if (matEOS[p_rhs.materialId[i]] == EOS_TYPE_SIRONO) {
            y = sqrt((-1.0) * p.tensile_strength[i] * p.compressive_strength[i]);
            p.shear_strength[i] = y;
        } else {
            p.shear_strength[i] = DBL_MAX;
            y = p.shear_strength[i];
        }
# endif
# if LOW_DENSITY_WEAKENING
        // reduce whole yield/shear strength (locally)
        y *= ldw_f;
# endif
        /* Radial return onto the von Mises yield surface sqrt(3 J2) = Y, following Wilkins (1964), as also used by
           Libersky & Petschek (1991): f = Y / sqrt(3 J2).
           Note: this explicitly differs from the form f = Y^2 / (3 J2) of Benz & Asphaug (1994, 1995), which was used
           here before (and in Schaefer et al. 2016, eq. 17). The squared factor maps a trial state sqrt(3 J2) = Y + d
           to Y^2 / (Y + d) ~ Y - d, i.e., inside the yield surface. In continuous plastic flow with an elastic stress
           increment D per step, the limited stress then settles at about Y - D/2 instead of Y, a softening that is of
           first order in the time step. */
        if (J2 > 0.0) {
            mises_f = y / sqrt(3.0 * J2);
        }
#endif  // plasticity models

        // finally limit the deviatoric stress tensor
        if (mises_f > 1.0)
            mises_f = 1.0;
        if (mises_f < 0) // actually, this should never happen
            mises_f = 0.0;

        /* Equivalent plastic strain increment from the radial return. The deviator removed by
           the limiter, (1 - f) S_trial, equals 2 G_eff times the plastic strain increment, hence
               d(ep) = sqrt(2/3) (1 - f) |S_trial| / (2 G_eff) = (1 - f) sqrt(3 J2_trial) / (3 G_eff).
           G_eff is the modulus with which p.S grows in dSdt (Hooke term). The update is
           idempotent: on an already limited state f = 1 and nothing is added. Increments made
           on intermediate integrator stages are discarded, since the integrators rebuild the
           stage values of ep from the start-of-step value (edotp = 0). */
        if (mises_f < 1.0) {
            int mid = p_rhs.materialId[i];
            double G_eff = matShearmodulus[mid];
# if SIRONO_POROSITY
            if (matEOS[mid] == EOS_TYPE_SIRONO)
                G_eff = 0.5 * p.K[i];
# endif
# if PALPHA_POROSITY && STRESS_PALPHA_POROSITY
            if (matEOS[mid] == EOS_TYPE_JUTZI || matEOS[mid] == EOS_TYPE_JUTZI_MURNAGHAN
                || matEOS[mid] == EOS_TYPE_JUTZI_ANEOS)
                G_eff /= p.alpha_jutzi[i];
# endif
# if EPSALPHA_POROSITY && STRESS_EPSALPHA_POROSITY
            if (matEOS[mid] == EOS_TYPE_EPSILON)
                G_eff /= p.alpha_epspor[i];
# endif
            if (G_eff > 0.0) {
                p.ep[i] += (1.0 - mises_f) * sqrt(3.0 * J2) / (3.0 * G_eff);
# if SHEAR_DAMAGE
                /* Shear damage, Collins et al. (2004, eqs. A5-A7): D_s grows with the plastic strain measured as in
                   Collins/iSALE by the second invariant, sqrt(J2) of the plastic strain increment,
                       d(eps_p) = (1 - f) sqrt(J2_trial) / (2 G_eff) = sqrt(3)/2 d(ep).
                   Accumulated incrementally, dD_s = d(eps_p) / eps_f(P), as in the algorithm of their appendix (the
                   plastic strain of the step divided by eps_f at the current pressure), so that D_s is irreversible;
                   for constant P this is D_s = eps_p / eps_f of eq. A5. Evaluating eq. A5 with the current P instead
                   would heal damage whenever P (and with it eps_f) increases, which is not intended. */
                const double p_bd = matBrittleDuctilePressure[mid];
                if (p_bd > 0.0) {
                    const double deps_p = (1.0 - mises_f) * sqrt(J2) / (2.0 * G_eff);
                    const double eps_f = shearDamageFailureStrain(p.p[i], p_bd, matBrittlePlasticPressure[mid]);
                    p.damage_shear[i] += deps_p / eps_f;
                    if (p.damage_shear[i] > 1.0)
                        p.damage_shear[i] = 1.0;
                }
# endif
            }
        }

        // remember the plastic lowering factor for later usage
        p_rhs.plastic_f[i] = mises_f;
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++) {
                p.S[stressIndex(i, d, e)] *= mises_f;
            }
        }
    }
}
#endif



#if JC_PLASTICITY
__global__ void JohnsonCookPlasticity(void) {
    // introduce plastic behaviour by limiting the deviatoric stress
    register int i, inc, d, e;
    register double J2, jc_f, y_0, tmp;
    register double y_jc = 0;
    register double T_star = 0;
    register double B, n, m, edot0, C, Tref, Tmelt;
    /*register double Cp, CV;*/

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += inc) {

        J2 = 0;
        jc_f = 0;
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++) {
                tmp = p.S[stressIndex(i, d, e)];
                J2 += tmp*tmp;
            }
        }

        y_0 = matjc_y0[p_rhs.materialId[i]];
        B = matjc_B[p_rhs.materialId[i]];
        n = matjc_n[p_rhs.materialId[i]];
        m = matjc_m[p_rhs.materialId[i]];
        edot0 = matjc_edot0[p_rhs.materialId[i]];
        C = matjc_C[p_rhs.materialId[i]];
        Tref = matjc_Tref[p_rhs.materialId[i]];
        Tmelt = matjc_Tmelt[p_rhs.materialId[i]];
        /*Cp = matCp[p_rhs.materialId[i]];*/
        /*CV = matCV[p_rhs.materialId[i]];*/

        register double edotp = p.edotp[i];
        register double ep = p.ep[i];
        register double T = p.T[i];

        // T_star has to be different for different cases, otherwise we have complex numbers and nans
        if (T < Tref) {
            T_star = 0;
        } else if (T > Tmelt) {
            T_star = 1;
        } else {
            T_star = (T - Tref) / (Tmelt - Tref);
        }

        // Calculating flow stress according to Johnson and Cook
        if (edotp > 0) {
            y_jc = (y_0 + B*(pow(ep,n))) * (1 + C*log(edotp / edot0)) * (1 - pow(T_star,m));
        } else {
            y_jc = y_0;
        }

        y_jc = y_jc * y_jc;
        J2 = J2 * 1.5;
        if (J2 > y_jc)
            jc_f = y_jc/J2;
        else
            jc_f = 1;
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++) {
                p.S[stressIndex(i, d, e)] *= jc_f;
            }
        }

        /* remember for calculation of edotp later on */
        p.jc_f[i] = jc_f;
        p.edotp[i] = 0.0;
    }
}
#endif
