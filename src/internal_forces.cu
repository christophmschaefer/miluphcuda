/**
 * @author      Christoph Schaefer, Oliver Wandel and Thomas I. Maindl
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
#include "timeintegration.h"
#include "config_parameter.h"
#include "parameter.h"
#include "internal_forces.h"
#include "boundary.h"
#include "pressure.h"
#include "linalg.h"
#include "viscosity.h"
#include "kdk.h"
#include "epsalpha.h"




extern __constant__ int isRelaxationRun;
extern __device__ SPH_kernel kernel;


#if INTEGRATE_SML && !SML_CORRECTION
/*
 * Rate of change of the smoothing length (Benz 1990), h ~ rho^(-1/DIM):
 *
 *     dh_i/dt = h_i/DIM (div v)_i = - h_i/DIM sum_j m_j/rho_j (v_i - v_j) . grad_i W_ij
 *
 * (with TENSORIAL_CORRECTION_FOR_DRHODT: corrected gradient B_i grad_i W_ij and m_j/TC_RHO(i, j)).
 *
 * This sum was accumulated in the neighbour loop of internalForces() before. It has its own kernel, called right
 * before internalForces(), because the rate of the kernel sum density in internalForces() needs dh/dt of the
 * interaction partners, too:
 *
 *     rho_i = m_i W(0, h_i) + sum_j m_j W(r_ij, h_ij),   h_ij = (h_i + h_j)/2   (density.cu)
 *
 *     drho_i/dt = sum_j m_j (v_i - v_j) . grad_i W_ij
 *               + sum_j m_j dW/dh(r_ij, h_ij) (dh_i/dt + dh_j/dt)/2 + m_i dW/dh(0, h_i) dh_i/dt
 *
 * Within internalForces(), dh_j/dt is computed by another thread at the same time and is not available. With the
 * former approximation dh_j/dt = dh_i/dt, the error of drho/dt was a few to ~10 percent where dh/dt varies between
 * neighbours (strongest at shock fronts). drho/dt of a kernel sum density enters only the distention evolution
 * of the p-alpha model (density_via_kernel_sum); the integration of h is not changed by this split.
 *
 * Kernel evaluation (symmetric h_ij or AVERAGE_KERNELS), Shepard correction, tensorial correction, the particles
 * that are skipped and the order of summation are the same as in internalForces() before, so dh/dt is the same
 * up to floating point contraction by the compiler.
 *
 * Particles without interactions and skipped particles keep dh/dt = 0 from zero_all_derivatives(). Only the real
 * particles are processed; for ghost particles (GHOST_BOUNDARIES), internalForces() uses the rate of the real
 * particle they mirror.
 */
__global__ void calculateSmlRate(int *interactions)
{
    int i, j, k, d, inc, matId;
    int64_t interactions_index;
    double dhdt;
    double dr[DIM], dv[DIM];
    double W, dWdr, dWdx[DIM];
#if AVERAGE_KERNELS
    double Wj, dWdrj, dWdxj[DIM];
#endif
#if TENSORIAL_CORRECTION && TENSORIAL_CORRECTION_FOR_DRHODT
    int dd;
    double dWdx_corr_i[DIM];
#endif
    double sml;
    double vvnablaW;

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numRealParticles; i += inc) {
        // same particles as in internalForces()
        matId = p_rhs.materialId[i];
        if (matId == BOUNDARY_PARTICLE_ID) continue;
        if (matId == EOS_TYPE_IGNORE || EOS_TYPE_IGNORE == matEOS[matId]) {
            continue;
        }
#if VIRTUAL_WALLS
        if (matWallType[matId]) {
            p.dhdt[i] = 0.0;
            continue;
        }
#endif

        dhdt = 0.0;
        for (k = 0; k < p.noi[i]; k++) {
            interactions_index = (int64_t)i * MAX_NUM_INTERACTIONS + k;
            j = interactions[interactions_index];
            if (p_rhs.materialId[j] == EOS_TYPE_IGNORE || EOS_TYPE_IGNORE == matEOS[p_rhs.materialId[j]]) {
                continue;
            }

            sml = 0.5*(p.h[i] + p.h[j]);
            dr[0] = p.x[i] - p.x[j];
            dv[0] = p.vx[i] - p.vx[j];
#if DIM > 1
            dr[1] = p.y[i] - p.y[j];
            dv[1] = p.vy[i] - p.vy[j];
# if DIM > 2
            dr[2] = p.z[i] - p.z[j];
            dv[2] = p.vz[i] - p.vz[j];
# endif
#endif
#if VIRTUAL_WALLS
            if (matWallType[p_rhs.materialId[j]]) {
                dv[0] = p.vx[i] - p_rhs.v_wall[j*DIM];
# if DIM > 1
                dv[1] = p.vy[i] - p_rhs.v_wall[j*DIM+1];
#  if DIM > 2
                dv[2] = p.vz[i] - p_rhs.v_wall[j*DIM+2];
#  endif
# endif
            }
#endif

#if AVERAGE_KERNELS
            kernel(&W, dWdx, &dWdr, dr, p.h[i]);
            kernel(&Wj, dWdxj, &dWdrj, dr, p.h[j]);
# if SHEPARD_CORRECTION
            for (d = 0; d < DIM; d++) {
                dWdx[d] /= p_rhs.shepard_correction[i];
                dWdxj[d] /= p_rhs.shepard_correction[j];
            }
# endif
            for (d = 0; d < DIM; d++) {
                dWdx[d] = 0.5 * (dWdx[d] + dWdxj[d]);
            }
#else
            kernel(&W, dWdx, &dWdr, dr, sml);
# if SHEPARD_CORRECTION
            for (d = 0; d < DIM; d++) {
                dWdx[d] /= p_rhs.shepard_correction[i];
            }
# endif
#endif // AVERAGE_KERNELS

#if TENSORIAL_CORRECTION && TENSORIAL_CORRECTION_FOR_DRHODT
            for (d = 0; d < DIM; d++) {
                dWdx_corr_i[d] = 0.0;
                for (dd = 0; dd < DIM; dd++) {
                    dWdx_corr_i[d] += p_rhs.tensorialCorrectionMatrix[i*DIM*DIM + d*DIM + dd] * dWdx[dd];
                }
            }
            vvnablaW = 0.0;
            for (d = 0; d < DIM; d++) {
                vvnablaW += dv[d] * dWdx_corr_i[d];
            }
            // minus since vvnablaW is (v_i - v_j) . grad W_ij
            dhdt -= 1./DIM * p.h[i] * p.m[j]/TC_RHO(i, j) * vvnablaW;
#else
            vvnablaW = dv[0] * dWdx[0];
# if DIM > 1
            vvnablaW += dv[1] * dWdx[1];
#  if DIM > 2
            vvnablaW += dv[2] * dWdx[2];
#  endif
# endif
            // minus since vvnablaW is (v_i - v_j) . grad W_ij
            dhdt -= 1./DIM * p.h[i] * p.m[j]/p.rho[j] * vvnablaW;
#endif
        }
        p.dhdt[i] = dhdt;
    }
}
#endif // INTEGRATE_SML && !SML_CORRECTION


//__launch_bounds__(64, 16)
__global__ void internalForces(int *interactions) {
    register int64_t interactions_index;
    int i, k, inc, j, numInteractions;
    int f, kk;

    double W;
    double tmp;
    double ax, ay;
    double sml;
#if DIM == 3
    double az;
#endif

    int matId;
    int matIdj;
    double sml1;

    double vxj, vyj, vzj, Sj[DIM*DIM];

#if FRAGMENTATION
    double di, di_tensile;  // both are directly the damage (not DIM-root of it)
#endif

#if ARTIFICIAL_VISCOSITY
    double vr; // vr = v_ij * r_ij
    double rr;
    double rhobar; // rhobar = 0.5*(rho_i + rho_j)
    double mu;
    double muijmax;
    double smooth;
    double csbar;
    double alpha, beta;

#if BALSARA_SWITCH
    double fi, fj;
    double curli, curlj;
    const double eps_balsara = 1e-4;
#endif
#endif

#if ARTIFICIAL_STRESS
    double artf = 0;
#endif

    int d;
    int dd;
    int e;
#if SOLID
    double sigma_i[DIM][DIM], sigma_j[DIM][DIM];
    double edot[DIM][DIM], rdot[DIM][DIM];
    double S_i[DIM][DIM];
    double sqrt_J2, I1, alpha_phi, kc;
    double lambda_dot, tr_edot;
#endif

    double dr[DIM];
    double dv[DIM];

    double x, vx;
#if DIM > 1
    double y, vy;
#endif
    int boundia = 0;
#if DIM == 3
    double z, vz;
#endif

    double drhodt;
    /* for densities determined via kernel sum (INTEGRATE_DENSITY 0, or density_via_kernel_sum in material.cfg):
       drhodt is computed as the exact time derivative of that sum, see below */
    int rho_via_kernel_sum;
    double vvnablaW_raw;
#if INTEGRATE_SML && !SML_CORRECTION
    // index of the particle that carries dh/dt for the interaction partner j (j itself, or for a ghost particle
    // the real particle it mirrors)
    int jh;
#endif
#if SHEPARD_CORRECTION && AVERAGE_KERNELS
    double dWdx_raw[DIM];
#endif

#if INTEGRATE_ENERGY
    double dedt;
#endif

    double dvx;
#if DIM > 1
    double dvy;
#endif
#if DIM > 2
    double dvz;
#endif

#if NAVIER_STOKES
    double eta;
    double zetaij;
#endif

    double vvnablaW;
    double dWdr;
    double dWdrj;
    double dWdx[DIM];
    double Wj;
    double dWdxj[DIM];
    double pij = 0;
    double r;
    double accels[DIM];
    double accelsj[DIM];
    double accelshearj[DIM];
#if KDK_COMPATIBLE
    /* pair accelerations for the compatible energy update of kdk, see kdk.h */
    double accels_before[DIM];
    int64_t pidx = 0;
#endif

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numRealParticles; i += inc) {

        matId = p_rhs.materialId[i];
#if KDK_COMPATIBLE
        /* no pair accelerations unless the neighbour loop below is reached */
        if (kdkPairsWActive)
            kdkPairsW.n[i] = 0;
#endif
#if SOLID
        /* set before any of the continue statements below, so that skipped particles
           do not integrate uninitialized rates */
        p.deps_totdt[i] = 0.0;
# if !JC_PLASTICITY
        /* the equivalent plastic strain p.ep is accumulated directly in plasticityModel()
           from the radial return; it is not integrated as an ODE, hence edotp = 0 */
        p.edotp[i] = 0.0;
# endif
#endif
        //do nothing for boundary particles
        if (matId == BOUNDARY_PARTICLE_ID) continue;
        if (matId == EOS_TYPE_IGNORE || EOS_TYPE_IGNORE == matEOS[p_rhs.materialId[i]]) {
                continue;
        }

        numInteractions = p.noi[i];


        ax = 0;
        ay = 0;
#if DIM > 2
        az = 0;
#endif

#if ARTIFICIAL_VISCOSITY
        alpha = matAlpha[matId];
        beta = matBeta[matId];
        muijmax = 0;
#endif
        sml1 = p.h[i];

        drhodt = 0;
#if INTEGRATE_DENSITY
        rho_via_kernel_sum = matdensity_via_kernel_sum[matId];
#else
        rho_via_kernel_sum = 1;
#endif
#if INTEGRATE_ENERGY
        dedt = 0;
#endif
#if INTEGRATE_SML && SML_CORRECTION
        // without SML_CORRECTION, dh/dt is computed before this kernel in calculateSmlRate() and must not be reset
        p.dhdt[i] = 0.0;
#endif

#if SOLID
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++) {
                // set rotation rate and strain rate tensor stuff to zero
                edot[d][e] = 0.0;
                rdot[d][e] = 0.0;
            }
        }
#endif
        for (d = 0; d < DIM; d++) {
            accels[d] = 0.0;
            accelsj[d] = 0.0;
            accelshearj[d] = 0.0;
        }
        sml = p.h[i];
#if FRAGMENTATION
        di = p.damage_total[i];
        if (di < 0.0) di = 0.0;
        if (di > 1.0) di = 1.0;
#endif

        x = p.x[i];
#if DIM > 1
        y = p.y[i];
# if DIM > 2
        z = p.z[i];
# endif
#endif
        vx = p.vx[i];
#if DIM > 1
        vy = p.vy[i];
# if DIM > 2
        vz = p.vz[i];
# endif
#endif
        p.dxdt[i] = 0;
        p.ax[i] = 0;
#if DIM > 1
        p.dydt[i] = 0;
        p.ay[i] = 0;
# if DIM > 2
        p.dzdt[i] = 0;
        p.az[i] = 0;
# endif
#endif

#if SOLID
        for (e = 0; e < DIM*DIM; e++) {
            p.dSdt[i*DIM*DIM+e] = 0.0;
        }
#endif
        p.drhodt[i] = 0.0;
#if INTEGRATE_ENERGY
        p.dedt[i] = 0.0;
#endif
#if INTEGRATE_SML && SML_CORRECTION
        p.dhdt[i] = 0.0;
#endif
#if FRAGMENTATION
        p.dddt[i] = 0.0;
# if PALPHA_POROSITY
        p.ddamage_porjutzidt[i] = 0.0;
# endif
#endif
#if PALPHA_POROSITY
        p.dalphadt[i] = 0.0;
#endif
#if VIRTUAL_WALLS
        // fixed wall: no rates of its own (see fixWallParticles() for the accelerations added after this kernel)
        if (matWallType[matId]) {
            continue;
        }
#endif
        // if particle has no interactions continue and set all derivs to zero
        // but not the accels (these are handled in the tree for gravity)
        if (numInteractions < 1) {
        // finally continue
            continue;
        }

#if BALSARA_SWITCH
        curli = 0;
        for (d = 0; d < DIM; d++) {
            curli += p_rhs.curlv[i*DIM+d]*p_rhs.curlv[i*DIM+d];
        }
        curli = sqrt(curli);
        fi = fabs(p_rhs.divv[i]) / (fabs(p_rhs.divv[i]) + curli + eps_balsara*p.cs[i]/p.h[i]);
#endif

#if KDK_COMPATIBLE
        if (kdkPairsWActive)
            kdkPairsW.n[i] = numInteractions;
#endif
        // THE MAIN SPH LOOP FOR ALL INTERNAL FORCES
        // loop over interaction partners for SPH sums
        for (k = 0; k < numInteractions; k++) {
            matIdj = EOS_TYPE_IGNORE;
            // the interaction parotner
            interactions_index = (int64_t)i * MAX_NUM_INTERACTIONS + k;
            j = interactions[interactions_index];
#if KDK_COMPATIBLE
            /* stays KDK_PAIR_NONE with a_ij = 0 if the partner is skipped (continue below) */
            if (kdkPairsWActive) {
                pidx = kdkPairsW.off[i] + k;
                kdkPairsW.j[pidx] = KDK_PAIR_NONE;
                for (d = 0; d < DIM; d++) {
                    kdkPairsW.a[pidx*DIM + d] = 0.0;
                    accels_before[d] = accels[d];
                }
            }
#endif

            for (d = 0; d < DIM; d++) {
                accelsj[d] = 0.0;
                dWdxj[d] = 0.0;
                dWdx[d] = 0.0;
            }

            matIdj = p_rhs.materialId[j];
            if (matIdj == EOS_TYPE_IGNORE || EOS_TYPE_IGNORE == matEOS[p_rhs.materialId[j]]) {
                continue;
            }


            boundia = 0;
            boundia = p_rhs.materialId[j] == BOUNDARY_PARTICLE_ID;
            /*
             * now, if the interaction partner is a BOUNDARY_PARTICLE
             * we need to determine the correct velocity, pressure and stress
             * for it
             */
            // symmetric in i and j, so that grad W_ij = -grad W_ji also for h_i != h_j (momentum conservation)
            sml = 0.5*(p.h[i] + p.h[j]);
#if INTEGRATE_SML && !SML_CORRECTION
# if GHOST_BOUNDARIES
            // calculateSmlRate() only runs over the real particles, a ghost particle has the rate of its partner
            jh = (j < numRealParticles) ? j : abs(p.real_partner[j]) - 1;
# else
            jh = j;
# endif
#endif
            if (boundia) {
                /* set quantities for boundary particle */
                setQuantitiesFixedVirtualParticles(i, j, &vxj, &vyj, &vzj, &p.rho[j], &p.p[j], Sj);
            } else { /* no boundary particle, just copy */
                vxj = p.vx[j];
#if DIM > 1
                vyj = p.vy[j];
#if DIM > 2
                vzj = p.vz[j];
#endif
#endif
#if SOLID
                for (e = 0; e < DIM*DIM; e++)
                    Sj[e] = p.S[j*DIM*DIM+e];
#endif
            }
#if VIRTUAL_WALLS
            // wall particle: velocity extrapolated in wallVelocity(), stress and pressure in wallState()
            if (matWallType[matIdj]) {
                vxj = p_rhs.v_wall[j*DIM];
# if DIM > 1
                vyj = p_rhs.v_wall[j*DIM+1];
#  if DIM > 2
                vzj = p_rhs.v_wall[j*DIM+2];
#  endif
# endif
            }
#endif

            // relative vector
            dr[0] = x - p.x[j];
#if DIM > 1
            dr[1] = y - p.y[j];
#if DIM > 2
            dr[2] = z - p.z[j];
#endif
#endif
            r = 0;
            for (e = 0; e < DIM; e++) {
                r += dr[e]*dr[e];
                dWdx[e] = 0.0;
#if AVERAGE_KERNELS
                dWdxj[e] = 0.0;
#endif
            }
            W = 0.0;
            dWdr = 0.0;
#if AVERAGE_KERNELS
            Wj = 0.0;
            dWdrj = 0.0;
#endif
            r = sqrt(r);

            // get kernel values for this interaction
#if AVERAGE_KERNELS
            kernel(&W, dWdx, &dWdr, dr, p.h[i]);
            kernel(&Wj, dWdxj, &dWdrj, dr, p.h[j]);
# if INTEGRATE_SML && !SML_CORRECTION
            if (rho_via_kernel_sum) {
                /* explicit time dependence of the smoothing lengths in the kernel sum (see the comment at the
                   self-contribution after the neighbour loop): W_ij = (W(r, h_i) + W(r, h_j))/2, hence
                   d/dt -> (dW/dh(r, h_i) dh_i/dt + dW/dh(r, h_j) dh_j/dt)/2, with the uncorrected kernel */
                drhodt -= 0.5 * p.m[j] * ((DIM*W + r*dWdr) / p.h[i] * p.dhdt[i]
                                        + (DIM*Wj + r*dWdrj) / p.h[j] * p.dhdt[jh]);
            }
# endif
# if SHEPARD_CORRECTION
            // the kernel sum density is not Shepard-corrected (density.cu), keep the uncorrected gradient for its rate
            for (e = 0; e < DIM; e++) {
                dWdx_raw[e] = 0.5 * (dWdx[e] + dWdxj[e]);
            }
            W /= p_rhs.shepard_correction[i];
            Wj /= p_rhs.shepard_correction[j];
            for (e = 0; e < DIM; e++) {
                dWdx[e] /= p_rhs.shepard_correction[i];
                dWdxj[e] /= p_rhs.shepard_correction[j];
            }
            dWdr /= p_rhs.shepard_correction[i];
            dWdrj /= p_rhs.shepard_correction[j];
# endif // SHEPARD_CORRECTION

            W = 0.5 * (W + Wj);
            dWdr = 0.5 * (dWdr + dWdrj);
            for (e = 0; e < DIM; e++) {
                dWdx[e] = 0.5 * (dWdx[e] + dWdxj[e]);
            }
#else
            kernel(&W, dWdx, &dWdr, dr, sml);
# if INTEGRATE_SML && !SML_CORRECTION
            if (rho_via_kernel_sum) {
                /* explicit time dependence of the smoothing length in the kernel sum (see the comment at the
                   self-contribution after the neighbour loop): W_ij = W(r, h_ij), h_ij = (h_i + h_j)/2, hence
                   d/dt -> dW/dh(r, h_ij) (dh_i/dt + dh_j/dt)/2, with the uncorrected kernel */
                drhodt -= p.m[j] * (DIM*W + r*dWdr) / sml * 0.5 * (p.dhdt[i] + p.dhdt[jh]);
            }
# endif
# if SHEPARD_CORRECTION
            W /= p_rhs.shepard_correction[i];
            for (e = 0; e < DIM; e++) {
                dWdx[e] /= p_rhs.shepard_correction[i];
            }
            dWdr /= p_rhs.shepard_correction[i];
# endif // SHEPARD_CORRECTION
#endif // AVERAGE_KERNELS

            dv[0] = dvx = vx - vxj;
#if DIM > 1
            dv[1] = dvy = vy - vyj;
#if DIM > 2
            dv[2] = dvz = vz - vzj;
#endif
#endif

            vvnablaW = dvx * dWdx[0];
#if DIM > 1
            vvnablaW += dvy * dWdx[1];
#if DIM > 2
            vvnablaW += dvz * dWdx[2];
#endif
#endif
            // the rate of the kernel sum density needs the uncorrected value (the kernel sum is not Shepard-corrected,
            // and vvnablaW may be overwritten by TENSORIAL_CORRECTION_FOR_DRHODT below)
#if SHEPARD_CORRECTION && AVERAGE_KERNELS
            vvnablaW_raw = 0.0;
            for (e = 0; e < DIM; e++) {
                vvnablaW_raw += dv[e] * dWdx_raw[e];
            }
#elif SHEPARD_CORRECTION
            vvnablaW_raw = vvnablaW * p_rhs.shepard_correction[i];
#else
            vvnablaW_raw = vvnablaW;
#endif

#if TENSORIAL_CORRECTION
            // Pre-compute corrected gradients for forces (B * grad W)
            double dWdx_corr_i[DIM];
            double dWdx_corr_j[DIM];
            for (d = 0; d < DIM; d++) {
                dWdx_corr_i[d] = 0.0;
                dWdx_corr_j[d] = 0.0;
                for (dd = 0; dd < DIM; dd++) {
                     dWdx_corr_i[d] += p_rhs.tensorialCorrectionMatrix[i*DIM*DIM + d*DIM + dd] * dWdx[dd];
                     dWdx_corr_j[d] += p_rhs.tensorialCorrectionMatrix[j*DIM*DIM + d*DIM + dd] * dWdx[dd];
                }
            }
# if TENSORIAL_CORRECTION_FOR_DRHODT
            vvnablaW = 0.0;
            for (d = 0; d < DIM; d++) {
                vvnablaW += dv[d] * dWdx_corr_i[d];
            }
# endif // TENSORIAL_CORRECTION_FOR_DRHODT
#endif // TENSORIAL_CORRECTION

#if ARTIFICIAL_VISCOSITY || KLEY_VISCOSITY
            rr = 0.0;
            vr = 0.0;
            for (e = 0; e < DIM; e++) {
                rr += dr[e]*dr[e];
                vr += dv[e]*dr[e];
            }
#endif

#if SOLID
            //get sigma_i
            if (matEOS[matId] != EOS_TYPE_REGOLITH) {
                for (d = 0; d < DIM; d++) {
                    for (e = 0; e < DIM; e++) {
                        sigma_i[d][e] = p_rhs.sigma[stressIndex(i, d, e)];
                    }
                }
            } else { // EOS type = regolith
                for (d = 0; d < DIM; d++) {
                    for (e = 0; e < DIM; e++) {
                        sigma_i[d][e] = p.S[stressIndex(i, d, e)];
                    }
                }
            } //material if

            //get sigma_j
            if (matEOS[p_rhs.materialId[j]] != EOS_TYPE_REGOLITH) {
                for (d = 0; d < DIM; d++) {
                    for (e = 0; e < DIM; e++) {
                        sigma_j[d][e] = p_rhs.sigma[stressIndex(j, d, e)];
                    }
                }
            } else { // EOS type = regolith
                for (d = 0; d < DIM; d++) {
                    for (e = 0; e < DIM; e++) {
                        sigma_j[d][e] = Sj[DIM*d+e];
                    }
                }
            } //material if

#endif //SOLID

#if SOLID
            // do calculation of edot and rdot only for real particle interaction partners and not
            // for boundary particle interaction partners

            // we do not need this for VISCOUS_REGOLITH particles since they have
            // a given deviatoric stress which is not integrated

            // calculate rotation rate and strain rate
            // tensor
            // see Benz (1995) or Libersky (1993)
            // without TENSORIAL_CORRECTION: Benz & Asphaug (1995), Eq. (18), weight m_j/rho_i
            // with TENSORIAL_CORRECTION: Randles & Libersky (1996), weight m_j/rho_j (see below)
            // Warning: Benz has typos in his paper....
            // edot_ab = 0.5 * (d_b v_a + d_a v_b)
            // rdot_ab = 0.5 * (d_b v_a - d_a v_b)
            if (EOS_TYPE_VISCOUS_REGOLITH != matEOS[matId]) {
                //printf("%d\n", boundia);
                tmp = p.m[j];
# if TENSORIAL_CORRECTION
                // non-averaged: use particle i's own correction matrix only.
                // The weight has to be the same as in the moment matrix in kernel.cu: m_j/rho_j (Randles &
                // Libersky 1996) or, with TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM, m_j/rho_i (Benz &
                // Asphaug 1995).
                // Then the velocity gradient at particle i is exact for linear velocity fields, also for
                // non-uniform density (unless the matrix was reset to identity).
                for (e = 0; e < DIM; e++) {
                    for (f = 0; f < DIM; f++) {
                        edot[e][f] += 0.5 * p.m[j]/TC_RHO(i, j) *
                            (dWdx_corr_i[f] * (-dv[e]) + dWdx_corr_i[e] * (-dv[f]));
                        rdot[e][f] += 0.5 * p.m[j]/TC_RHO(i, j) *
                            (dWdx_corr_i[f] * (-dv[e]) - dWdx_corr_i[e] * (-dv[f]));
                    }
                }

# else // NOT TENSORIAL_CORRECTION
                tmp = -0.5*tmp/p.rho[i];
                edot[0][0] += tmp*(dvx*dWdx[0] + dvx*dWdx[0]);
#  if DIM > 1
                edot[0][1] += tmp*(dvx*dWdx[1] + dvy*dWdx[0]);
                edot[1][0] += tmp*(dvy*dWdx[0] + dvx*dWdx[1]);
                edot[1][1] += tmp*(dvy*dWdx[1] + dvy*dWdx[1]);
#  endif
#  if DIM == 3
                edot[0][2] += tmp*(dvx*dWdx[2] + dvz*dWdx[0]);
                edot[1][2] += tmp*(dvy*dWdx[2] + dvz*dWdx[1]);
                edot[2][0] += tmp*(dvz*dWdx[0] + dvx*dWdx[2]);
                edot[2][1] += tmp*(dvz*dWdx[1] + dvy*dWdx[2]);
                edot[2][2] += tmp*(dvz*dWdx[2] + dvz*dWdx[2]);
#  endif
                rdot[0][0] += tmp*(dvx*dWdx[0] - dvx*dWdx[0]);
#  if DIM > 1
                rdot[0][1] += tmp*(dvx*dWdx[1] - dvy*dWdx[0]);
                rdot[1][0] += tmp*(dvy*dWdx[0] - dvx*dWdx[1]);
                rdot[1][1] += tmp*(dvy*dWdx[1] - dvy*dWdx[1]);
#  endif
#  if DIM == 3
                rdot[0][2] += tmp*(dvx*dWdx[2] - dvz*dWdx[0]);
                rdot[1][2] += tmp*(dvy*dWdx[2] - dvz*dWdx[1]);
                rdot[2][0] += tmp*(dvz*dWdx[0] - dvx*dWdx[2]);
                rdot[2][1] += tmp*(dvz*dWdx[1] - dvy*dWdx[2]);
                rdot[2][2] += tmp*(dvz*dWdx[2] - dvz*dWdx[2]);
#  endif // DIM == 3
# endif // TENSORIAL_CORRECTION
            } // not EOS_TYPE_VISCOUS_REGOLITH
#endif // SOLID

            pij = 0.0;
#if ARTIFICIAL_VISCOSITY
            // artificial viscosity force only if v_ij * r_ij < 0
            if (vr < 0) {
                csbar = 0.5*(p.cs[i] + p.cs[j]);
                smooth = 0.5*(sml1 + p.h[j]);

                const double eps_artvisc = 1e-2;
                mu = smooth*vr/(rr + smooth*smooth*eps_artvisc);

                if (mu > muijmax) {
                    muijmax = mu;
                }
                rhobar = 0.5*(p.rho[i] + p.rho[j]);
# if BALSARA_SWITCH
                curlj = 0;
                for (d = 0; d < DIM; d++) {
                    curlj += p_rhs.curlv[j*DIM+d]*p_rhs.curlv[j*DIM+d];
                }
                curlj = sqrt(curlj);
                fj = fabs(p_rhs.divv[j]) / (fabs(p_rhs.divv[j]) + curlj + eps_balsara*p.cs[j]/p.h[j]);
                mu *= (fi+fj)/2.;
# endif
# if INVISCID_SPH
                // time-dependent alpha_i of Cullen & Dehnen (2010, see viscosity.cu): alpha_ij = (alpha_i +
                // alpha_j)/2, beta_ij = alpha_ij beta/alpha, the material alpha is the maximum
                {
                    double alphaij = 0.5 * (p.av_alpha[i] + p.av_alpha[j]);
                    pij = ((alpha > 0.0 ? beta / alpha : 0.0) * mu - csbar) * alphaij * mu / rhobar;
                }
# else
                pij = (beta*mu - alpha*csbar) * mu/rhobar;
# endif
            }
#endif // ARTIFICIAL_VISCOSITY


#if NAVIER_STOKES
            eta = (p_rhs.eta[i] + p_rhs.eta[j]) * 0.5 ;
            for (d = 0; d < DIM; d++) {
                accelshearj[d] = 0;
                for (dd = 0; dd < DIM; dd++) {
# if (SPH_EQU_VERSION == 1)
#  if SML_CORRECTION
#   if TENSORIAL_CORRECTION
                    accelshearj[d] += eta * p.m[j] * (p.Tshear[stressIndex(j,d,dd)]/(p.sml_omega[j]*p.rho[j]*p.rho[j]) * dWdx_corr_j[dd] + p.Tshear[stressIndex(i,d,dd)]/(p.sml_omega[i]*p.rho[i]*p.rho[i]) * dWdx_corr_i[dd]);
#   else
                    accelshearj[d] += eta * p.m[j] * (p.Tshear[stressIndex(j,d,dd)]/(p.sml_omega[j]*p.rho[j]*p.rho[j])+ p.Tshear[stressIndex(i,d,dd)]/(p.sml_omega[i]*p.rho[i]*p.rho[i])) *dWdx[dd];
#   endif
#  else
#   if TENSORIAL_CORRECTION
                    accelshearj[d] += eta * p.m[j] * (p.Tshear[stressIndex(j,d,dd)]/(p.rho[j]*p.rho[j]) * dWdx_corr_j[dd] + p.Tshear[stressIndex(i,d,dd)]/(p.rho[i]*p.rho[i]) * dWdx_corr_i[dd]);
#   else
                    accelshearj[d] += eta * p.m[j] * (p.Tshear[stressIndex(j,d,dd)]/(p.rho[j]*p.rho[j]) + p.Tshear[stressIndex(i,d,dd)]/(p.rho[i]*p.rho[i])) *dWdx[dd];
#   endif
#  endif
# elif (SPH_EQU_VERSION == 2)
#  if SML_CORRECTION
#   if TENSORIAL_CORRECTION
                    accelshearj[d] += eta * p.m[j] * (p.Tshear[stressIndex(j,d,dd)]+p.Tshear[stressIndex(i,d,dd)])/(p.sml_omega[i]*p.rho[i]*p.sml_omega[j]*p.rho[j]) * 0.5 * (dWdx_corr_i[dd] + dWdx_corr_j[dd]);
#   else
                    accelshearj[d] += eta * p.m[j] * (p.Tshear[stressIndex(j,d,dd)]+p.Tshear[stressIndex(i,d,dd)])/(p.sml_omega[i]*p.rho[i]*p.sml_omega[j]*p.rho[j]) *dWdx[dd];
#   endif
#  else
#   if TENSORIAL_CORRECTION
                    accelshearj[d] += eta * p.m[j] * (p.Tshear[stressIndex(j,d,dd)]+p.Tshear[stressIndex(i,d,dd)])/(p.rho[i]*p.rho[j]) * 0.5 * (dWdx_corr_i[dd] + dWdx_corr_j[dd]);
#   else
                    accelshearj[d] += eta * p.m[j] * (p.Tshear[stressIndex(j,d,dd)]+p.Tshear[stressIndex(i,d,dd)])/(p.rho[i]*p.rho[j]) *dWdx[dd];
#   endif
#  endif
# endif // SPH_EQU_VERSION
                }
            }
#if KLEY_VISCOSITY //artificial bulk viscosity with f=0.5
            zetaij = 0.0;
            if (vr < 0) { // only for approaching particles
                zetaij = -0.5 * (0.25*(p.h[i] + p.h[j])*(p.h[i]+p.h[j])) * (p.rho[i]+p.rho[j])*0.5 * (p_rhs.divv[i] + p_rhs.divv[j])*0.5;
            }
            for (d = 0; d < DIM; d++) {
# if (SPH_EQU_VERSION == 1)
#  if TENSORIAL_CORRECTION
                accelshearj[d] += zetaij * p.m[j] * (p_rhs.divv[i] + p_rhs.divv[j]) /(p.rho[i]*p.rho[j]) * 0.5 * (dWdx_corr_i[d] + dWdx_corr_j[d]);
#  else
                accelshearj[d] += zetaij * p.m[j] * (p_rhs.divv[i] + p_rhs.divv[j]) /(p.rho[i]*p.rho[j]) * dWdx[d];
#  endif
# elif (SPH_EQU_VERSION == 2)
#  if TENSORIAL_CORRECTION
                accelshearj[d] += zetaij * p.m[j] * (p_rhs.divv[i]/(p.rho[i]*p.rho[i]) * dWdx_corr_i[d] + p_rhs.divv[j]/(p.rho[j]*p.rho[j])* dWdx_corr_j[d]);
#  else
                accelshearj[d] += zetaij * p.m[j] * (p_rhs.divv[i]/(p.rho[i]*p.rho[i]) + p_rhs.divv[j]/(p.rho[j]*p.rho[j])) * dWdx[d];
#  endif
# endif
            }
#endif // KLEY_VISCOSITY

#endif // NAVIER_STOKES


#if SOLID
# if ARTIFICIAL_STRESS
            artf = fixTensileInstability(i, j);
            artf =  pow(artf, matexponent_tensor[matId]);
# endif
            for (d = 0; d < DIM; d++) {
                accelsj[d] = 0;
                for (dd = 0; dd < DIM; dd++) {
                    // this is stable for rotating rod with two different densities, tested cms July 2018
                    //accelsj[d] = p.m[j] * (sigma_j[d][dd]+sigma_i[d][dd])/(p.rho[i]*p.rho[j]) *dWdx[dd];

                    // the same but with tensorial correction
# if (SPH_EQU_VERSION == 1)
                    // warning! look below, the accelsj for each inner loop are added to accels[d]
                    // this is very confusing
#  if SML_CORRECTION
#   if TENSORIAL_CORRECTION
                    accelsj[d] = p.m[j] * (sigma_j[d][dd]/(p.sml_omega[j]*p.rho[j]*p.rho[j]) * dWdx_corr_j[dd] + sigma_i[d][dd]/(p.sml_omega[i]*p.rho[i]*p.rho[i]) * dWdx_corr_i[dd]);
#   else
                    accelsj[d] = p.m[j] * (sigma_j[d][dd]/(p.sml_omega[j]*p.rho[j]*p.rho[j]) + sigma_i[d][dd]/(p.sml_omega[i]*p.rho[i]*p.rho[i])) *dWdx[dd];
#   endif
#  else
#   if TENSORIAL_CORRECTION
                    accelsj[d] = p.m[j] * (sigma_j[d][dd]/(p.rho[j]*p.rho[j]) * dWdx_corr_j[dd] + sigma_i[d][dd]/(p.rho[i]*p.rho[i]) * dWdx_corr_i[dd]);
#   else
                    accelsj[d] = p.m[j] * (sigma_j[d][dd]/(p.rho[j]*p.rho[j]) + sigma_i[d][dd]/(p.rho[i]*p.rho[i])) *dWdx[dd];
#   endif
#  endif
# elif (SPH_EQU_VERSION == 2)
#  if SML_CORRECTION
#   if TENSORIAL_CORRECTION
                    accelsj[d] = p.m[j] * (sigma_j[d][dd]+sigma_i[d][dd])/(p.sml_omega[i]*p.sml_omega[j]*p.rho[i]*p.rho[j]) * 0.5 * (dWdx_corr_i[dd] + dWdx_corr_j[dd]);
#   else
                    accelsj[d] = p.m[j] * (sigma_j[d][dd]+sigma_i[d][dd])/(p.sml_omega[i]*p.sml_omega[j]*p.rho[i]*p.rho[j]) *dWdx[dd];
#   endif
#  else
#   if TENSORIAL_CORRECTION
                    accelsj[d] = p.m[j] * (sigma_j[d][dd]+sigma_i[d][dd])/(p.rho[i]*p.rho[j]) * 0.5 * (dWdx_corr_i[dd] + dWdx_corr_j[dd]);
#   else
                    accelsj[d] = p.m[j] * (sigma_j[d][dd]+sigma_i[d][dd])/(p.rho[i]*p.rho[j]) *dWdx[dd];
#   endif
#  endif
# else
# error Invalid choice of SPH_EQU_VERSION in parameter.h.
# endif // SPH_EQU_VERSION

                    // the standard formula as also used by Martin Jutzi
                    //accelsj[d] = p.m[j] * (sigma_j[d][dd]/(p.rho[j]*p.rho[j]) + sigma_i[d][dd]/(p.rho[i]*p.rho[i])) *dWdx[dd];

                    // the version as suggested by Libersky, Randles, Carney, Dickinson 1997
                    // unstable for a rotating rod!
/*                    for (e = 0; e < DIM; e++) {
                        accelsj[d] +=  -p.m[j]/(p.rho[i]*p.rho[j]) * (sigma_j[d][dd] -
                                sigma_i[d][dd]) * dWdr/r * dr[e] *
                            p_rhs.tensorialCorrectionMatrix[i*DIM*DIM+dd*DIM+e];
                      } */

// Correction for tensile instability fix according to Monaghan, jcp 159 (2000)
# if ARTIFICIAL_STRESS
                    double arts_rij;
#  if (SPH_EQU_VERSION == 1)
#   if TENSORIAL_CORRECTION
                    double accels_art_term = p.m[j] * artf * (p_rhs.R[stressIndex(i,d,dd)]/(p.rho[i]*p.rho[i]) * dWdx_corr_i[dd]
                              + p_rhs.R[stressIndex(j,d,dd)]/(p.rho[j]*p.rho[j]) * dWdx_corr_j[dd]);
                    accels[d] += accels_art_term;
#if INTEGRATE_ENERGY
                    dedt += 0.5 * accels_art_term * -dv[d];
#endif
#   else
                    arts_rij = p_rhs.R[stressIndex(i,d,dd)]/(p.rho[i]*p.rho[i])
                              + p_rhs.R[stressIndex(j,d,dd)]/(p.rho[j]*p.rho[j]);
                    accels[d] += p.m[j] * arts_rij * artf * dWdx[dd];
#   endif
#  elif (SPH_EQU_VERSION == 2)
                    arts_rij = (p_rhs.R[stressIndex(i,d,dd)] + p_rhs.R[stressIndex(j,d,dd)])/(p.rho[i]*p.rho[j]);
#   if TENSORIAL_CORRECTION
                    accels[d] += p.m[j] * arts_rij * artf * 0.5 * (dWdx_corr_i[dd] + dWdx_corr_j[dd]);
#   else
                    accels[d] += p.m[j] * arts_rij * artf * dWdx[dd];
#   endif
#  endif
# endif // ARTIFICIAL_STRESS

                    // bs...
                   // accels[d] += p.m[j] * (sigma_j[d][dd]/pow(p.rho[j],2) + sigma_i[d][dd]/pow(p.rho[i],2)) * dWdr/r * (-dr[dd]) * (-dr[d]) * p_rhs.tensorialCorrectionMatrix[i*DIM*DIM+d*DIM+dd];

                    accels[d] += accelsj[d];
                }
            }
#else // NOT SOLID
# if (SPH_EQU_VERSION == 1)
#  if SML_CORRECTION
            for (d = 0; d < DIM; d++) {
#   if TENSORIAL_CORRECTION
                accelsj[d] =  -p.m[j] * (p.p[i]/(p.sml_omega[i]*p.rho[i]*p.rho[i]) * dWdx_corr_i[d] + p.p[j]/(p.sml_omega[j]*p.rho[j]*p.rho[j]) * dWdx_corr_j[d]);
#   else
                accelsj[d] =  -p.m[j] * (p.p[i]/(p.sml_omega[i]*p.rho[i]*p.rho[i]) + p.p[j]/(p.sml_omega[j]*p.rho[j]*p.rho[j])) * dWdx[d];
#   endif
                accels[d] += accelsj[d];
            }
#  else
            for (d = 0; d < DIM; d++) {
#   if TENSORIAL_CORRECTION
                accelsj[d] =  -p.m[j] * (p.p[i]/(p.rho[i]*p.rho[i]) * dWdx_corr_i[d] + p.p[j]/(p.rho[j]*p.rho[j]) * dWdx_corr_j[d]);
#   else
                accelsj[d] =  -p.m[j] * (p.p[i]/(p.rho[i]*p.rho[i]) + p.p[j]/(p.rho[j]*p.rho[j])) * dWdx[d];
#   endif
                accels[d] += accelsj[d];
            }
#  endif // SML_CORRECTION
# elif (SPH_EQU_VERSION == 2)
#  if SML_CORRECTION
            for (d = 0; d < DIM; d++) {
#   if TENSORIAL_CORRECTION
                accelsj[d] =  -p.m[j] * ((p.p[i]+p.p[j])/(p.sml_omega[i]*p.rho[i]*p.sml_omega[j]*p.rho[j])) * 0.5 * (dWdx_corr_i[d] + dWdx_corr_j[d]);
#   else
                accelsj[d] =  -p.m[j] * ((p.p[i]+p.p[j])/(p.sml_omega[i]*p.rho[i]*p.sml_omega[j]*p.rho[j])) * dWdx[d];
#   endif
                accels[d] += accelsj[d];
            }
#  else
            for (d = 0; d < DIM; d++) {
#   if TENSORIAL_CORRECTION
                accelsj[d] =  -p.m[j] * ((p.p[i]+p.p[j])/(p.rho[i]*p.rho[j])) * 0.5 * (dWdx_corr_i[d] + dWdx_corr_j[d]);
#   else
                accelsj[d] =  -p.m[j] * ((p.p[i]+p.p[j])/(p.rho[i]*p.rho[j])) * dWdx[d];
#   endif
                accels[d] += accelsj[d];
            }
#  endif
# endif // SPH_EQU_VERSION
#endif // SOLID

#if NAVIER_STOKES
// add viscous accel to total accel
            for (d = 0; d < DIM; d++) {
                accels[d] += accelshearj[d];
            }
#endif

# if ARTIFICIAL_VISCOSITY
            accels[0] += p.m[j]*(-pij)*dWdx[0];
#   if DIM > 1
            accels[1] += p.m[j]*(-pij)*dWdx[1];
#    if DIM > 2
            accels[2] += p.m[j]*(-pij)*dWdx[2];
#    endif
#   endif
# endif


            if (rho_via_kernel_sum) {
                /* density via kernel sum rho_i = sum_j m_j W_ij (density.cu): use the exact time derivative of
                   that sum with the uncorrected kernel gradient, so that the distention evolution (p-alpha) is
                   consistent with the density that enters the EOS. The explicit time dependence of the smoothing
                   lengths was added right after the kernel evaluation above. */
                drhodt += p.m[j]*vvnablaW_raw;
            } else {
#if SOLID
                // use old version, not Frank Ott's
                //drhodt += p.m[j]*vvnablaW;
                // density integration stuff
                // see Frank Ott's thesis for details
                //drhodt += p.m[i]*vvnablaW;
                // Randles and Libersky's version (1996)
# if TENSORIAL_CORRECTION && TENSORIAL_CORRECTION_FOR_DRHODT
                // corrected velocity divergence: same weight as the moment matrix
                drhodt += p.rho[i]/TC_RHO(i, j) * p.m[j] * vvnablaW;
# else
                drhodt += p.rho[i]/p.rho[j] * p.m[j] * vvnablaW;
# endif

#else // HYDRO now
# if SML_CORRECTION
                drhodt += p.m[j]*vvnablaW;
# elif TENSORIAL_CORRECTION && TENSORIAL_CORRECTION_FOR_DRHODT
                drhodt += p.rho[i]/TC_RHO(i, j) * p.m[j] * vvnablaW;
# else
                drhodt += p.rho[i]/p.rho[j] * p.m[j] * vvnablaW;
# endif // SML_CORRECTION
#endif // SOLID
#if DENSITY_DIFFUSION
                // delta-SPH density diffusion between particles of the same material, psi_ij with the renormalised
                // gradients of densityGradientForDiffusion; dr = x_i - x_j, so (x_j - x_i).grad_i W_ij = -dr.dWdx
                if (!boundia && matIdj == matId && r > 0.0) {
                    double psi = 2.0 * (p.rho[j] - p.rho[i]);
                    double rdW = 0.0;
                    for (d = 0; d < DIM; d++) {
                        psi += (p_rhs.drho_grad[i*DIM+d] + p_rhs.drho_grad[j*DIM+d]) * dr[d];
                        rdW -= dr[d] * dWdx[d];
                    }
                    drhodt += DENSITY_DIFFUSION_DELTA * sml * 0.5 * (p.cs[i] + p.cs[j]) * psi * rdW / (r*r)
                              * p.m[j] / p.rho[j];
                }
#endif
            }

            // dh/dt (INTEGRATE_SML without SML_CORRECTION) is computed before this kernel in calculateSmlRate()

#if INTEGRATE_ENERGY
# if ARTIFICIAL_VISCOSITY
            if (!isRelaxationRun) {
#  if SML_CORRECTION
                dedt += p.m[j] * vvnablaW;
#  else
                dedt += 0.5 * p.m[j] * pij * vvnablaW;
#  endif
            }
# endif

# if SOLID
# if 1 // activated pairwise for conservation (sign fixed 2026-10-08: du_i/dt = -1/2 sum_j a_ij . v_ij, dv = v_i - v_j)
// new implementation cms 2019-05-23
            for (d = 0; d < DIM; d++) {
                for (dd = 0; dd < DIM; dd++) {
#  if (SPH_EQU_VERSION == 1)
#   if TENSORIAL_CORRECTION
                    dedt -= 0.5 * p.m[j] * (p_rhs.sigma[stressIndex(i,d,dd)]/(p.rho[i]*p.rho[i]) * dWdx_corr_i[dd] + p_rhs.sigma[stressIndex(j,d,dd)]/(p.rho[j]*p.rho[j]) * dWdx_corr_j[dd]) * dv[d];
#   else
                    dedt -= 0.5 * p.m[j] * (p_rhs.sigma[stressIndex(i,d,dd)]/(p.rho[i]*p.rho[i]) + p_rhs.sigma[stressIndex(j,d,dd)]/(p.rho[j]*p.rho[j])) * dv[d] * dWdx[dd];
#   endif
#  elif (SPH_EQU_VERSION == 2)
#   if TENSORIAL_CORRECTION
                    dedt -= 0.5 * p.m[j] * (p_rhs.sigma[stressIndex(i,d,dd)] + p_rhs.sigma[stressIndex(j,d,dd)])/(p.rho[i]*p.rho[j]) * dv[d] * 0.5 * (dWdx_corr_i[dd] + dWdx_corr_j[dd]);
#   else
                    dedt -= 0.5 * p.m[j] * (p_rhs.sigma[stressIndex(i,d,dd)] + p_rhs.sigma[stressIndex(j,d,dd)])/(p.rho[i]*p.rho[j]) * dv[d] * dWdx[dd];
#   endif
#endif
#if DEBUG_MISC
                    if (isnan(dedt)) {
                        printf("no %d m=%e sigma_i[%d][%d]=%e sigma_j[%d][%d]= %e dv[%d] %e  dWdx[%d] %e  p_i %e  p_j %e rho_i %e rho_j %e pij %e cs_i %e cs_j %e\n", i, p.m[j], d, dd, p_rhs.sigma[stressIndex(i,d,dd)], d, dd,p_rhs.sigma[stressIndex(j,d,dd)], d, dv[d], dd, dWdx[dd], p.p[i], p.p[j], p.rho[i], p.rho[j], pij,p.cs[i], p.cs[j]);
                        assert(0);
                    }
#endif
                }
            }
#endif // 0 deactivation from cms 2019-07-02

# else // dedt for non-solid
            // remember, accelsj  are accelerations by particle j, and dv = v_i - v_j
            dedt += 0.5 * accelsj[0] * -dvx;
#  if DIM > 1
            dedt += 0.5 * accelsj[1] * -dvy;
#  endif
#  if DIM > 2
            dedt += 0.5 * accelsj[2] * -dvz;
#  endif
# endif // SOLID

#endif // INTEGRATE ENERGY

#if KDK_COMPATIBLE
            /* all contributions of j to the acceleration of i are in accels by now */
            if (kdkPairsWActive) {
                for (d = 0; d < DIM; d++) {
                    kdkPairsW.a[pidx*DIM + d] = accels[d] - accels_before[d];
                }
                kdkPairsW.j[pidx] = j;
                if (j >= numRealParticles || boundia)
                    kdkPairsW.j[pidx] = KDK_PAIR_EXTERNAL;
# if VIRTUAL_WALLS
                if (matIdj >= 0 && matWallType[matIdj])
                    kdkPairsW.j[pidx] = KDK_PAIR_EXTERNAL;
# endif
            }
#endif
        } // neighbors loop end

        ax = accels[0];
#if DIM > 1
        ay = accels[1];
#endif
#if DIM > 2
        az = accels[2];
#endif
        p.ax[i] = ax;
#if DIM > 1
        p.ay[i] = ay;
#endif
#if DIM > 2
        p.az[i] = az;
#endif

#if INTEGRATE_SML && !SML_CORRECTION
        if (rho_via_kernel_sum) {
            /* Explicit time dependence of the smoothing lengths in the kernel sum density. With
                   rho_i = m_i W(0, h_i) + sum_j m_j W(r_ij, h_ij),   h_ij = (h_i + h_j)/2   (density.cu)
               the exact time derivative is
                   drho_i/dt = sum_j m_j (v_i - v_j) . grad_i W_ij                    (pair loop, vvnablaW_raw)
                             + sum_j m_j dW/dh(r_ij, h_ij) (dh_i/dt + dh_j/dt)/2      (pair loop, after kernel())
                             + m_i dW/dh(0, h_i) dh_i/dt                             (here)
               with dW/dh = -(DIM W + r dW/dr)/h for W = h^-DIM f(r/h) at fixed r. For AVERAGE_KERNELS,
               W_ij = (W(r_ij, h_i) + W(r_ij, h_j))/2 and each half is differentiated with its own h.
               dh_j/dt of the interaction partners is needed, therefore dh/dt is computed in calculateSmlRate()
               before this kernel and is complete for all particles here. Shepard and tensorial correction are
               not applied, since the kernel sum is not corrected either. */
            double W0, dW0dr, dW0dx[DIM], dx0[DIM];
            for (d = 0; d < DIM; d++) {
                dx0[d] = 0.0;
            }
            kernel(&W0, dW0dx, &dW0dr, dx0, p.h[i]);
            drhodt -= p.m[i] * DIM * W0 / p.h[i] * p.dhdt[i];
        }
#endif

#if SML_CORRECTION
        p.drhodt[i] = 1 / p.sml_omega[i] * drhodt;
# if INTEGRATE_SML
        // h = h(rho) is iterated in density.cu; dh/dt only exists if h is also integrated (as predictor)
        p.dhdt[i] = - p.h[i] / (DIM * p.rho[i]) * p.drhodt[i];
# endif
#else
        p.drhodt[i] = drhodt;
#endif // SML_CORRECTION

#if PALPHA_POROSITY
        /* density change rate for the distention evolution below; it has to be taken before p.drhodt is
           set to zero for density_via_kernel_sum, otherwise there is no compaction from drho/dt at all */
        double drhodt_palpha = p.drhodt[i];
#endif

#if EPSALPHA_POROSITY
        /* volumetric strain rate of the eps-alpha model, nabla.v = -(1/rho) drho/dt with the continuity equation of
           this rhs; taken before p.drhodt is set to zero for density_via_kernel_sum. The integral of this rate is
           ln(rho_0/rho), independent of SOLID or HYDRO. */
        double divv_eps = -p.drhodt[i] / p.rho[i];
#endif

#if INTEGRATE_DENSITY
        // if the density is calculated via kernel sum, we set drhodt to 0 here again (no integration of rho)
        if (matdensity_via_kernel_sum[p_rhs.materialId[i]]) {
            p.drhodt[i] = 0.0;
        }
#endif


#if INTEGRATE_ENERGY
# if 0 // SOLID continuum disabled for pairwise conservation
        double ptmp = 0.0;
        double edottmp = 0.0;

#  if COLLINS_PLASTICITY
        // influence of damage on p < 0 already set in plasticity.cu
        ptmp = p.p[i];
#  elif FRAGMENTATION
        if (p.p[i] < 0.0) {
            // reduction of neg. pressure following Grady-Kipp model
            ptmp = (1.0 - di) * p.p[i];
        } else {
            ptmp = p.p[i];
        }
#  else
        ptmp = p.p[i];
#  endif

#  if TENSORIAL_CORRECTION
        dedt += ptmp * drhodt / (p.rho[i] * p.rho[i]);
#  else
        dedt -= ptmp / p.rho[i] * p_rhs.divv[i];
#  endif
        // symmetrize edot
        for (d = 0; d < DIM; d++) {
            for (dd = 0; dd < d; dd++) {
                edottmp = 0.5*(edot[d][dd] + edot[dd][d]);
                edot[d][dd] = edottmp;
                edot[dd][d] = edottmp;
            }
        }
        for (d = 0; d < DIM; d++) {
            for (dd = 0; dd < DIM; dd++) {
                double Stmp = p.S[stressIndex(i,d,dd)];
#  if FRAGMENTATION && DAMAGE_ACTS_ON_S
                // reduction of S following Grady-Kipp model
                Stmp *= (1.0-di);
#  endif
                dedt += Stmp / p.rho[i] * edot[d][dd];
            }
        }
# endif // SOLID
# if SML_CORRECTION
        p.dedt[i] = p.p[i]/(p.rho[i]*p.rho[i] * p.sml_omega[i]) * dedt;
# else
        p.dedt[i] = dedt;
# endif // SML_CORRECTION
#endif // INTEGRATE_ENERGY


#if PALPHA_POROSITY
        if (matEOS[matId] == EOS_TYPE_JUTZI || matEOS[matId] == EOS_TYPE_JUTZI_MURNAGHAN || matEOS[matId] == EOS_TYPE_JUTZI_ANEOS) {
            if (p.alpha_jutzi[i] <= 1.0) {
                p.dalphadt[i] = 0.0;
                p.alpha_jutzi[i] = 1.0;
            } else {
#if INTEGRATE_ENERGY
                p.dalphadt[i] = ((p.dedt[i] * p.delpdele[i] + p.alpha_jutzi[i] * drhodt_palpha * p.delpdelrho[i])
                              * p.dalphadp[i]) / (p.alpha_jutzi[i] + p.dalphadp[i] * (p.p[i] - p.rho[i] * p.delpdelrho[i]));
#else
                p.dalphadt[i] = ((p.alpha_jutzi[i] * drhodt_palpha * p.delpdelrho[i])
                              * p.dalphadp[i]) / (p.alpha_jutzi[i] + p.dalphadp[i] * (p.p[i] - p.rho[i] * p.delpdelrho[i]));

#endif
                if (p.dalphadt[i] > 0.0) {
                    /* Unloading. Since dalpha/dP <= 0 on all crush curves, dalphadt > 0 is
                       equivalent to dP < 0, so this is Jutzi et al. (2008), eq. (23), with
                       [dalpha/dP]_elastic = 0. No compaction also means f = 1 by eq. (44).
                       pressure.cu cannot know the loading direction, so f is corrected here. */
                    p.dalphadt[i] = 0.0;
                    p.f[i] = 1.0;
                }
#if PALPHA_RETURN_MAPPING
                /* alpha follows from palphaReturnMapping() in porosity.cu, which also applies the resulting changes
                   of S and damage_porjutzi; dalphadt is only needed for the decision on f above */
                p.dalphadt[i] = 0.0;
#endif
                // replaced by the lines above to include f=1.0, cms 2026-08-14
                // if (p.dalphadt[i] > 0.0) {
                    // p.dalphadt[i] = 0.0;
                // }
            }
        } else {
            p.dalphadt[i] = 0.0;
        }
#endif

#if EPSALPHA_POROSITY && EPSALPHA_ELASTIC_RELOADING
        /* The strain is the integral of the trace of the strain rate, for compression and expansion. The distention is
           not integrated but evaluated from the state, alpha = alpha_cc(min(eps_v, eps_hist)), see epsalpha.h and
           calculatePressure(). dalpha_epspordt is the rate at which the compaction proceeds (only for a particle at its
           compaction history), as a measure for the time step limits of the integrators. */
        if (matEOS[matId] == EOS_TYPE_EPSILON) {
            p.depsilon_vdt[i] = divv_eps;
            p.dalpha_epspordt[i] = 0.0;
            if (divv_eps < 0.0 && p.epsilon_v[i] <= p_rhs.epsilon_v_hist[i])
                p.dalpha_epspordt[i] = epsalpha_dcrushcurve(p.epsilon_v[i], matId) * divv_eps;
        } else {
            p.dalpha_epspordt[i] = 0.0;
            p.depsilon_vdt[i] = 0.0;
        }
#elif EPSALPHA_POROSITY
        /* calculate the change in epsilon and alpha per time */
        if (matEOS[matId] == EOS_TYPE_EPSILON) {
            double dalpha_epspordeps = 0.0;
            double kappa = matporepsilon_kappa[matId];
            double alpha_0 = matporepsilon_alpha_0[matId];
            double eps_e = matporepsilon_epsilon_e[matId];
            double eps_x = matporepsilon_epsilon_x[matId];
            double eps_c = matporepsilon_epsilon_c[matId];
            p.depsilon_vdt[i] = divv_eps;
            if (p.alpha_epspor[i] <= 1.0) {
                p.dalpha_epspordt[i] = 0.0;
                p.alpha_epspor[i] = 1.0;
                if (p.depsilon_vdt[i] > 0.0)
                    p.depsilon_vdt[i] = 0.0;
            } else {
                if (p.depsilon_vdt[i] < 0.0) {
                    if (p.epsilon_v[i] >= eps_e) {
                        dalpha_epspordeps = 0.0;
                    } else if (p.epsilon_v[i] < eps_e && p.epsilon_v[i] >= eps_x) {
                        dalpha_epspordeps = alpha_0 * kappa * exp(kappa * (p.epsilon_v[i] - eps_e));
                    } else if (p.epsilon_v[i] < eps_x && p.epsilon_v[i] > eps_c) {
                        dalpha_epspordeps = 2.0 * (1.0 - alpha_0 * exp(kappa * (eps_x - eps_e))) * (eps_c - p.epsilon_v[i]) / (pow((eps_c - eps_x), 2));
                    } else if (p.epsilon_v[i] <= eps_c) {
                        p.alpha_epspor[i] = 1.0;
                        dalpha_epspordeps = 0.0;
                    }
                } else {
                    p.depsilon_vdt[i] = 0.0;
                }
                p.dalpha_epspordt[i] = dalpha_epspordeps * p.depsilon_vdt[i];
            }
        } else {
            p.dalpha_epspordt[i] = 0.0;
            p.depsilon_vdt[i] = 0.0;
        }
#endif

#if SOLID
        /* total integrated strain: von Mises equivalent of the deviatoric strain rate,
           independent of the plasticity model and the material type */
        {
            double tr_edot = 0.0;
            double K2_tot = 0.0;

            for (d = 0; d < DIM; d++)
                tr_edot += edot[d][d];
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    double tmp = edot[d][e];

                    if (d == e)
                        tmp -= tr_edot / 3.0;
                    K2_tot += tmp * tmp;
                }
            }
            p.deps_totdt[i] = sqrt(2.0 / 3.0 * K2_tot);
        }

        // now we can find the change of the stress tensor components
        double shear = matShearmodulus[matId];
        double bulk = matBulkmodulus[matId];
        double young = matYoungModulus[matId];
        int f;
# if JC_PLASTICITY
	    double edotp[DIM][DIM]; // plastic strain rate
# endif
# if SIRONO_POROSITY
        if (matEOS[matId] == EOS_TYPE_SIRONO) {
            shear = 0.5 * p.K[i];
            bulk = p.K[i];
            young = (9.0 * bulk * shear / (3.0 * bulk + shear));
        }
# endif

        if (matEOS[matId] != EOS_TYPE_REGOLITH && matEOS[matId] != EOS_TYPE_VISCOUS_REGOLITH) {
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    double dSdt_rot = 0.0;
                    // Hooke's law
                    p.dSdt[stressIndex(i,d,e)] = 2.0 * shear * edot[d][e];
# if JC_PLASTICITY
		            edotp[d][e] = (1 - p.jc_f[i]) * edot[d][e];
# endif
                    // rotation terms
                    for (f = 0; f < DIM; f++) {
                        // trace
                        if (d == e) {
                            p.dSdt[stressIndex(i,d,e)] -= 2.0 * shear * edot[f][f] / 3.0;
# if JC_PLASTICITY
		            	    edotp[d][e] += (-1./3)*(1-p.jc_f[i])*edot[f][f];
# endif
                        }
                        // p.dSdt[stressIndex(i,d,e)] += p.S[stressIndex(i,d,f)] * rdot[e][f];
                        // p.dSdt[stressIndex(i,d,e)] += p.S[stressIndex(i,e,f)] * rdot[d][f];
                        dSdt_rot += p.S[stressIndex(i,d,f)] * rdot[e][f];
                        dSdt_rot += p.S[stressIndex(i,e,f)] * rdot[d][f];
                    }
                    // replaced by the lines below, cms 2026-08-14
// # if PALPHA_POROSITY && STRESS_PALPHA_POROSITY
//                     if (matEOS[matId] == EOS_TYPE_JUTZI || matEOS[matId] == EOS_TYPE_JUTZI_MURNAGHAN || matEOS[matId] == EOS_TYPE_JUTZI_ANEOS) {
//                         p.dSdt[stressIndex(i,d,e)] = p.f[i] / p.alpha_jutzi[i] * p.dSdt[stressIndex(i,d,e)]
//                                                             - 1.0 / (p.alpha_jutzi[i]*p.alpha_jutzi[i])

// #  if 0 // FRAGMENTATION && DAMAGE_ACTS_ON_S
//                                                             * (1-di)*p.S[stressIndex(i,d,e)]
// #  else
//                                                             * p.S[stressIndex(i,d,e)]
// #  endif
//                                                             * p.dalphadt[i];
//                     }
// # endif
# if PALPHA_POROSITY && STRESS_PALPHA_POROSITY
                    if (matEOS[matId] == EOS_TYPE_JUTZI || matEOS[matId] == EOS_TYPE_JUTZI_MURNAGHAN || matEOS[matId] == EOS_TYPE_JUTZI_ANEOS) {
                        /* Jutzi et al. (2008), eqs. (45) and (49). Note that p.S holds the porous
                           deviator S/alpha, while eq. (49) is written in terms of the matrix
                           deviator S = alpha * p.S. Substituting this cancels one factor alpha in
                           both the rotation and the relaxation term, but not in the Hooke term,
                           which contains no S. */
                           /* additional note (cms): no (1-damage) factor here like in a previous version from 2021. p.S holds the undamaged deviator;
                           damage is applied where S is consumed (stress.cu, dedt). The alpha-dot
                           term is the product rule for d/dt(S_matrix/alpha) and must use exactly
                           the integrated variable. */
#  if PALPHA_F_ACTS_ON_ROTATION
                        p.dSdt[stressIndex(i,d,e)] = p.f[i] / p.alpha_jutzi[i] * p.dSdt[stressIndex(i,d,e)]
                                                   + p.f[i] * dSdt_rot
                                                   - 1.0 / p.alpha_jutzi[i] * p.S[stressIndex(i,d,e)] * p.dalphadt[i];
#  else
                        /* f scales the volumetric part of the strain rate only. The Hooke term is
                           traceless, so f drops out of it, and the Jaumann terms are pure kinematics
                           which must not be scaled at all -- otherwise rigid rotation of a porous
                           particle is not reproduced. */
                        p.dSdt[stressIndex(i,d,e)] = 1.0 / p.alpha_jutzi[i] * p.dSdt[stressIndex(i,d,e)]
                                                   + dSdt_rot
                                                   - 1.0 / p.alpha_jutzi[i] * p.S[stressIndex(i,d,e)] * p.dalphadt[i];
#  endif
                    } else
# endif
# if EPSALPHA_POROSITY && STRESS_EPSALPHA_POROSITY
                    if (matEOS[matId] == EOS_TYPE_EPSILON) {
                        /* as for the p-alpha model (f = 1 branch above): p.S holds S/alpha with the matrix deviator S,
                           d(S/alpha)/dt = (1/alpha) dS/dt - (S/alpha) (1/alpha) dalpha/dt. dalpha_epspordt is the
                           rate of alpha_cc(min(eps_v, eps_hist)), zero during elastic unloading and reloading. */
                        p.dSdt[stressIndex(i,d,e)] = 1.0 / p.alpha_epspor[i] * p.dSdt[stressIndex(i,d,e)]
                                                   + dSdt_rot
                                                   - 1.0 / p.alpha_epspor[i] * p.S[stressIndex(i,d,e)]
                                                     * p.dalpha_epspordt[i];
                    } else
# endif
                    {
                        p.dSdt[stressIndex(i,d,e)] += dSdt_rot;
                    }
                }
            }

# if JC_PLASTICITY
            /* calculate plastic strain rate tensor from dSdt */
            double K2 = 0;
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    K2 += 0.5*edotp[d][e]*edotp[d][e];
                }
            }
            p.edotp[i] = 2./3. * sqrt(3*K2);

            /* change of temperature due to plastic deformation */
            double work = 0;
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    work += sigma_i[d][e] * edotp[d][e];
                }
            }
            /* these are the particles that fail the adiabatic assumption */
            if (work < 0) {
                /*  fprintf(stderr, "Warning: work related to plastic strain is negative for particle %d located at \t", i);
                for (d = 0; d < DIM; d++)
                    fprintf(stderr, "x[%d]: %g \t", d, p[i].x[d]);
                fprintf(stderr, "\n"); */
                work = 0;
            }
            /* daniel Thun daniel thun */
            p.dTdt[i] = work / (matCp[p_rhs.materialId[i]] * p.rho[i]);
            if (p.dTdt[i] < 0) {
                //fprintf(stderr, "%d work: %g, Cp: %g, rho: %g\n", i, work, matCp[p_rhs.materialId[i]], p.rho[i]);
            }
            if (p.noi[i] < 1)
                p.dTdt[i] = 0.0;
# endif

# if ARTIFICIAL_VISCOSITY
            p.muijmax[i] = muijmax;
# endif

            double tensileMax = 0.0;
            tensileMax = calculateMaxEigenvalue(sigma_i);
            p.local_strain[i] = tensileMax/young;

# if FRAGMENTATION
            // calculate damage evolution dd/dt...
            // 1st: get max eigenvalue (max principle stress) of sigma_i
            // 2nd: get local scalar strain out of max tensile stress
            di_tensile = pow(p.d[i], DIM);  // because p.d is DIM-root of damage
            if (di_tensile < 1.0) {
                p.local_strain[i] = tensileMax / ((1.0 - di_tensile) * young);

                // 3rd: calculate dd/dt
                // note: d(d**1/DIM)/dt is calculated
                // speed of a longitudinal elastic wave, see eg. Melosh, Impact Cratering
                // crack growth velocity = 0.4 times c_elast
                double c_g = 0.4 * sqrt((bulk + 4.0 * shear * (1.0 - di_tensile) / 3.0) * 1.0 / p.rho[i]);

                // find number of active flaws
                int n_active = 0;
                for (d = 0; d < p.numFlaws[i]; d++) {
                    if (p_rhs.flaws[i*maxNumFlaws+d] < p.local_strain[i]) {
                        n_active++;
                    }
                }
                p.numActiveFlaws[i] = max(n_active, p.numActiveFlaws[i]);
                p.dddt[i] = n_active * c_g / sml1;

                if (p.dddt[i] < 0.0) {
                    printf("ERROR. Found dd/dt < 0 for:\n");
                    printf("x: %e\t y: %e\t damage_total: %e\t numFlaws: %d\t numActiveFlaws: %d\t dddt: %e\t local_strain: %e\n",
                            p.x[i], p.y[i], p.damage_total[i], p.numFlaws[i], p.numActiveFlaws[i], p.dddt[i], p.local_strain[i]);
                }
            } else {
                // particle already dead
                p.local_strain[i] = 0.0;
                p.numActiveFlaws[i] = p.numFlaws[i];
                p.dddt[i] = 0.0;
                p.d[i] = 1.0;
            }
#  if PALPHA_POROSITY
            if (matEOS[matId] == EOS_TYPE_JUTZI || matEOS[matId] == EOS_TYPE_JUTZI_MURNAGHAN || matEOS[matId] == EOS_TYPE_JUTZI_ANEOS) {
                double deld = 0.01; 	/* variation in the damage to avoid infinity problem */
                double alpha_0 = matporjutzi_alpha_0[matId];
                if (alpha_0 > 1.0) {
                    p.ddamage_porjutzidt[i] = - 1.0/DIM * (pow(1.0 - (p.alpha_jutzi[i] - 1.0) / (alpha_0 - 1.0) + deld, 1.0/DIM - 1.0))
                                            / (pow(1.0 + deld, 1.0/DIM) - pow(deld, 1.0/DIM)) * 1.0/(alpha_0 - 1.0) * p.dalphadt[i];
                }
            }
#  endif
# endif // FRAGMENTATION

        } else if (matEOS[matId] != EOS_TYPE_VISCOUS_REGOLITH) { // if materialtype = regolith
            alpha_phi = matAlphaPhi[matId];
            kc = matCohesionCoefficient[matId];
            tr_edot = 0.0;
            for (d = 0; d < DIM; d++) {
                tr_edot += edot[d][d];
            }
# if DIM == 2
            double poissons_ratio = (3*bulk - 2*shear) / (2*(3*bulk + shear));
            I1 = (1 + poissons_ratio) * (p.S[stressIndex(i, 0, 0)] + p.S[stressIndex(i, 1, 1)]);
# else
            I1 = p.S[stressIndex(i,0,0)] + p.S[stressIndex(i,1,1)] + p.S[stressIndex(i,2,2)];
# endif
            //get S
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    S_i[d][e] = p.S[stressIndex(i, d, e)];
                }
                S_i[d][d] -= I1/3.0;
            }
# if DIM == 2
            double sz = poissons_ratio*(S_i[0][0] + S_i[1][1]);
# endif
            //calculate sqrt(J2)
            sqrt_J2 = 0.0;
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    sqrt_J2 += S_i[d][e]*S_i[d][e];
                }
            }
# if DIM == 2
            sqrt_J2 += sz*sz;
# endif
            sqrt_J2 *= 0.5;
            sqrt_J2 = sqrt(sqrt_J2);

            //calculate lambda_dot
            lambda_dot = 0.0;
            if (!(sqrt_J2 + alpha_phi * I1 - kc < 0)) {
                if (sqrt_J2 > 0.0) {
                    for (d = 0; d < DIM; d++) {
                        for (e = 0; e < DIM; e++) {
                            lambda_dot += S_i[d][e]*edot[d][e];
                        }
                    }
                    lambda_dot *= shear/sqrt_J2;
                }
                lambda_dot += 3*alpha_phi*bulk*tr_edot;
                /*lambda_dot /= 9*alpha_phi*alpha_phi*bulk + shear;*/
                lambda_dot /= shear;
            }

            // do not mess up with the elastic regime
            if (lambda_dot < 0)
                lambda_dot = 0.0;

            //calculate dsigmadt
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    p.dSdt[stressIndex(i,d,e)] = 2*shear*edot[d][e];
                    for (f = 0; f < DIM; f++) {
                        p.dSdt[stressIndex(i,d,e)] += p.S[stressIndex(i,d,f)]*rdot[e][f] + p.S[stressIndex(i,f,e)]*rdot[d][f];
                    }
                    if (sqrt_J2 > 0.0) {
                        p.dSdt[stressIndex(i,d,e)] -= S_i[d][e]*lambda_dot*shear/sqrt_J2;
                    }
                }
                /*p.dSdt[stressIndex(i,d,d)] += tr_edot*(bulk-2*shear/3.0) - 3*lambda_dot*alpha_phi*bulk;*/
                p.dSdt[stressIndex(i,d,d)] += tr_edot*(bulk-2*shear/3.0);
            }
# if FRAGMENTATION
            /* disable fragmentation for regolith, cause there's none */
            p.local_strain[i] = 0.0;
            p.numActiveFlaws[i] = 0;
            p.dddt[i] = 0.0;
# endif
        } else if (matEOS[matId] == EOS_TYPE_VISCOUS_REGOLITH) {
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    p.dSdt[stressIndex(i,d,e)] = 0.0;
                }
            }
        } //end material-if

#endif // SOLID

    } // particle loop end
}



#if VISCOUS_REGOLITH
__global__ void calculatedeviatoricStress(int *interactions)
{
    register int64_t interactions_index;
    register int i, j, inc, d, e, k;
    register int mt;
    int noi;
    int f, kk;
    double dx, dy, dvx, dvy;
    double dv[DIM];
    double dr[DIM];
    double W, dWdx[DIM];
    double Wj, dWdxj[DIM];
    double dWdr;
    double dWdrj;
    double x, y;
#if DIM == 3
    double dz, z, dvz;
#endif
    double edot[DIM][DIM], edottrace;
    double tmp;
    register double srp; // strain-rate parameter
    register double mustar;
    double mumax = 2e3; // FixMe! This is the upper limit of the Mohr-Coulomb yield stress criterion
    int matId;
    double sml;
    double r;

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += inc) {
        mt = p_rhs.materialId[i];
        sml = p.h[i];
        matId = mt;
        if (matEOS[mt] != EOS_TYPE_VISCOUS_REGOLITH) {
            continue;
        }
        noi = p.noi[i];

        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++) {
                edot[d][e] = 0.0;
            }
        }
        x = p.x[i];
        y = p.y[i];
#if DIM > 2
        z = p.z[i];
#endif
         /* interaction loop */
        for (k = 0; k < noi; k++) {
            // interacting particle id
            interactions_index = (int64_t)i * MAX_NUM_INTERACTIONS + k;
            j = interactions[interactions_index];
            if (EOS_TYPE_IGNORE == p_rhs.materialId[j] || EOS_TYPE_IGNORE == matEOS[p_rhs.materialId[j]]) {
                continue;
            }
            /* relative vector */
            dr[0] = dx = x - p.x[j];
            dr[1] = dy = y - p.y[j];
            dv[0] = dvx = p.vx[i] - p.vx[j];
            dv[1] = dvy = p.vy[i] - p.vy[j];
#if DIM > 2
            dr[2] = dz = z - p.z[j];
            dv[2] = dvz = p.vz[i] - p.vz[j];
#endif
            r = 0;
            for (e = 0; e < DIM; e++) {
                r += dr[e]*dr[e];
            }
            r = sqrt(r);

            // symmetric in i and j
            sml = 0.5*(p.h[i] + p.h[j]);

            // get kernel values for this interaction
#if AVERAGE_KERNELS
            kernel(&W, dWdx, &dWdr, dr, p.h[i]);
            kernel(&Wj, dWdxj, &dWdrj, dr, p.h[j]);
# if SHEPARD_CORRECTION
            W /= p_rhs.shepard_correction[i];
            Wj /= p_rhs.shepard_correction[j];
            for (e = 0; e < DIM; e++) {
                dWdx[e] /= p_rhs.shepard_correction[i];
                dWdxj[e] /= p_rhs.shepard_correction[j];
            }
            dWdr /= p_rhs.shepard_correction[i];
            dWdrj /= p_rhs.shepard_correction[j];
# endif // SHEPARD_CORRECTION

            W = 0.5 * (W + Wj);
            dWdr = 0.5 * (dWdr + dWdrj);
            for (e = 0; e < DIM; e++) {
                dWdx[e] = 0.5 * (dWdx[e] + dWdxj[e]);
            }
#else
            kernel(&W, dWdx, &dWdr, dr, sml);
# if SHEPARD_CORRECTION
            W /= p_rhs.shepard_correction[i];
            for (e = 0; e < DIM; e++) {
                dWdx[e] /= p_rhs.shepard_correction[i];
            }
            dWdr /= p_rhs.shepard_correction[i];
# endif
#endif




          //  printf("W %e dWdx %e dWdy %e dWdz %e i %d j %d dx %e dy %e dz %e\n", W, dWdx, dWdy, dWdz, i, j, dx, dy, dz);
            // do calculation of edot and rdot only for real particle interaction partners and not
            // for boundary particle interaction partners

            // calculate rotation rate and strain rate
            // tensor
            // see Benz (1995) or Libersky (1993)
            // Warning: Benz has typos in his paper....
            // edot_ab = 0.5 * (d_b v_a + d_a v_b)
            // rdot_ab = 0.5 * (d_b v_a - d_a v_b)
            tmp = p.m[j];
#if TENSORIAL_CORRECTION
            tmp = -0.5*tmp/p.rho[j]*dWdr/r;
            // new implementation (after july 2017)
            for (e = 0; e < DIM; e++) {
                for (f = 0; f < DIM; f++) {
                    for (kk = 0; kk < DIM; kk++) {
                        edot[e][f] += 0.5 * p.m[j]/TC_RHO(i, j) *
                            (p_rhs.tensorialCorrectionMatrix[i*DIM*DIM+f*DIM+kk] *
                              (-dv[e]) * dr[kk] * dWdr/r
                              + p_rhs.tensorialCorrectionMatrix[i*DIM*DIM+e*DIM+kk] *
                              (-dv[f]) * dr[kk] * dWdr/r);
                    }
                }
            }
#else
            tmp = -0.5*tmp/p.rho[i];
            edot[0][0] += tmp*(dvx*dWdx[0] + dvx*dWdx[0]);
            edot[0][1] += tmp*(dvx*dWdx[1] + dvy*dWdx[0]);
            edot[1][0] += tmp*(dvy*dWdx[0] + dvx*dWdx[1]);
            edot[1][1] += tmp*(dvy*dWdx[1] + dvy*dWdx[1]);
#if DIM > 2
            edot[0][2] += tmp*(dvx*dWdx[2] + dvz*dWdx[0]);
            edot[1][2] += tmp*(dvy*dWdx[2] + dvz*dWdx[1]);
            edot[2][0] += tmp*(dvz*dWdx[0] + dvx*dWdx[2]);
            edot[2][1] += tmp*(dvz*dWdx[1] + dvy*dWdx[2]);
            edot[2][2] += tmp*(dvz*dWdx[2] + dvz*dWdx[2]);
#endif
#endif // TENSORIAL_CORRECTION


#if 0
            if (isnan(dvx) || isnan(dvy) || isnan(dvz)) {
//                printf("ACCELS %e %e %e\n", ax, ay, az);
                printf("MATERIAL IDs %d %d\n", matId, p_rhs.materialId[j]);
                printf("ilocations --- jlocations %e %e %e  --- %e %e %e\n", p.x[i], p.y[i], p.z[i], p.x[j], p.y[j], p.z[j]);
                printf("dWdx  --- %e %e %e\n", dWdx, dWdy, dWdz);
                printf("DX %e %e %e\n", dx, dy, dz);
                printf("DENSITIES: i %e j %e\n", p.rho[i], p.rho[j]);
                printf("PRESSURES: i %e j %e\n", p.p[i], p.p[j]);
                printf(" EDOTI");
                for (e = 0; e < DIM; e++) {
                    for (d = 0; d < DIM; d++) {
                        printf("EDOTI[%d][%d] = %e", e, d, edot[e][d]);
                    }
               }
                printf("TMP: %e \n" , tmp);
                assert(1);
            }
#endif

        } /* interaction loop end */

        edottrace = 0.0;
        /* trace of the strain rate tensor */
        for (d = 0; d < DIM; d++) {
            edottrace += edot[d][d];
        }
        /* remove edottrace from edot to make traceless tensor */
        edot[0][0] -= 1./3 * edottrace;
        edot[1][1] -= 1./3 * edottrace;
#if DIM > 2
        edot[2][2] -= 1./3 * edottrace;
#endif
        // now let's calculate S from edot and cohesion and internal friction
        // formulae (26) and (29) from Ulrich et al. 2013
        srp = 0.0;
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++) {
                srp += edot[d][e]*edot[d][e];
            }
        }
        //printf("srp: %e\n", srp);
        srp = sqrt(4*srp);
        mustar = matCohesion[mt] + p.p[i]*tan(matFrictionAngle[mt]);
        if (srp > 0) {
            mustar /= srp;
            if (mustar > mumax) {
                mustar = mumax;
            }
        } else {
            mustar = mumax;
        }
        //printf("%d %e %e %e %e %e\n", mt, srp, mustar,  matCohesion[mt], p.p[i], matFrictionAngle[mt]);

        /* deviatoric stress */
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++) {
                p.S[stressIndex(i, d, e)] = 2*edot[d][e]*mustar;
            }
        }

    } // loop over particles
}
#endif // VISCOUS_REGOLITH

#if DENSITY_DIFFUSION
// det A_i below which the renormalised gradient is not used (A_i = 1 in the bulk, det A_i ~ 1/4 at a plane surface)
#define DENSITY_DIFFUSION_MIN_DET 0.1

/* renormalised density gradient for the delta-SPH density diffusion (Antuono et al. 2010), over the neighbours of the
 * same material:
 *     A_i = sum_j m_j/rho_j grad_i W_ij (x) (x_j - x_i),
 *     gradrho_i = A_i^-1 sum_j m_j/rho_j (rho_j - rho_i) grad_i W_ij,
 * exact for linear density fields; zero where det A_i < DENSITY_DIFFUSION_MIN_DET. Same kernel and smoothing length
 * as in internalForces. */
__global__ void densityGradientForDiffusion(int *interactions)
{
    int64_t interactions_index;
    int i, inc, j, m, d, e, matId;
    double dr[DIM], dWdr, W, dWdx[DIM], vj, drho, det;
    double A[DIM*DIM], g[DIM], grad[DIM];
#if AVERAGE_KERNELS
    double Wj, dWdrj, dWdxj[DIM];
#else
    double h;
#endif

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += inc) {
        for (d = 0; d < DIM; d++)
            p_rhs.drho_grad[i*DIM+d] = 0.0;
        matId = p_rhs.materialId[i];
        if (matId == BOUNDARY_PARTICLE_ID || matId == EOS_TYPE_IGNORE || matEOS[matId] == EOS_TYPE_IGNORE)
            continue;
        for (d = 0; d < DIM; d++) {
            g[d] = 0.0;
            for (e = 0; e < DIM; e++)
                A[d*DIM+e] = 0.0;
        }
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
            dWdr = 0.0;
#if AVERAGE_KERNELS
            kernel(&W, dWdx, &dWdr, dr, p.h[i]);
            Wj = 0.0;
            dWdrj = 0.0;
            kernel(&Wj, dWdxj, &dWdrj, dr, p.h[j]);
            for (d = 0; d < DIM; d++)
                dWdx[d] = 0.5 * (dWdx[d] + dWdxj[d]);
#else
            h = 0.5 * (p.h[i] + p.h[j]);
            kernel(&W, dWdx, &dWdr, dr, h);
#endif
            vj = p.m[j] / p.rho[j];
            drho = p.rho[j] - p.rho[i];
            for (d = 0; d < DIM; d++) {
                g[d] += vj * drho * dWdx[d];
                for (e = 0; e < DIM; e++)
                    A[d*DIM+e] -= vj * dWdx[d] * dr[e];
            }
        }
#if DIM == 1
        det = A[0];
        grad[0] = g[0] / det;
#elif DIM == 2
        det = A[0]*A[3] - A[1]*A[2];
        grad[0] = (A[3]*g[0] - A[1]*g[1]) / det;
        grad[1] = (A[0]*g[1] - A[2]*g[0]) / det;
#else
        det = A[0]*(A[4]*A[8] - A[5]*A[7]) - A[1]*(A[3]*A[8] - A[5]*A[6]) + A[2]*(A[3]*A[7] - A[4]*A[6]);
        grad[0] = ((A[4]*A[8] - A[5]*A[7])*g[0] + (A[2]*A[7] - A[1]*A[8])*g[1] + (A[1]*A[5] - A[2]*A[4])*g[2]) / det;
        grad[1] = ((A[5]*A[6] - A[3]*A[8])*g[0] + (A[0]*A[8] - A[2]*A[6])*g[1] + (A[2]*A[3] - A[0]*A[5])*g[2]) / det;
        grad[2] = ((A[3]*A[7] - A[4]*A[6])*g[0] + (A[1]*A[6] - A[0]*A[7])*g[1] + (A[0]*A[4] - A[1]*A[3])*g[2]) / det;
#endif
        if (!(det > DENSITY_DIFFUSION_MIN_DET))
            continue;
        for (d = 0; d < DIM; d++)
            p_rhs.drho_grad[i*DIM+d] = grad[d];
    }
}
#endif


#if VIRTUAL_WALLS
/*
 * Fixed walls of dummy particles (VIRTUAL_WALLS in parameter.h), generalised wall boundary condition of Adami, Hu &
 * Adams (2012, J. Comput. Phys. 231, 7057): the particles of a material with a wall type (matWallType > 0) do not
 * move, and in the SPH sums of the other particles they carry the state extrapolated from their non-wall neighbours f
 * with the Shepard weights W_wf = W(|x_w - x_f|, (h_w + h_f)/2).
 *
 * wallVelocity(), before the first loop over neighbours that uses their velocities (CalcDivvandCurlv):
 *     no-slip:   v_w = -sum_f v_f W_wf / sum_f W_wf (the wall is at rest)
 *     free-slip: v_w = v~ - 2 (v~.n) n with v~ = sum_f v_f W_wf / sum_f W_wf, only the normal component reflected
 * into p_rhs.v_wall; the velocity of the wall particle itself stays zero.
 *
 * wallState(), after set_stress_tensor() and before internalForces():
 *     p_w     = sum_f [p_f + rho_f g.(x_w - x_f)] W_wf / sum_f W_wf
 *     sigma_w = sum_f [sigma_f - rho_f g.(x_w - x_f) I] W_wf / sum_f W_wf
 * with the gravity g of the wall material (hydrostatic part of the wall pressure, Adami et al. eq. 27), and rho, c_s
 * (and alpha of INVISCID_SPH, div v and curl v) as Shepard averages. For free-slip, sigma_w is reflected at the wall,
 * R sigma_w R with R = I - 2 n n, so that the shear stress on the wall vanishes. The deviatoric stress S of a wall
 * particle is not changed (it enters the sums of the others only for EOS_TYPE_REGOLITH, which a wall cannot have).
 * The correction matrices (Shepard, tensorial) of the wall particles are set to one: their own neighbourhood is cut
 * off by the end of the wall. A wall particle without non-wall neighbours keeps its state.
 *
 * fixWallParticles(), at the end of the rhs: velocity and all rates of the wall particles zero, also the accelerations
 * added after internalForces() (self-gravity, point masses, BoundaryConditionsAfterRHS).
 */

/* non-wall interaction partner whose state is extrapolated to the wall */
__device__ static int wallSource(int matIdj)
{
    return matIdj >= 0 && matEOS[matIdj] != EOS_TYPE_IGNORE && !matWallType[matIdj];
}


__global__ void wallVelocity(int *interactions)
{
    int i, j, k, d, matId;
    int64_t interactions_index;
    double W, dWdr, dWdx[DIM], dr[DIM], sumW, v[DIM], vn;

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        matId = p_rhs.materialId[i];
        if (matId < 0 || !matWallType[matId])
            continue;
#if SHEPARD_CORRECTION
        p_rhs.shepard_correction[i] = 1.0;
#endif
        sumW = 0.0;
        for (d = 0; d < DIM; d++)
            v[d] = 0.0;
        for (k = 0; k < p.noi[i]; k++) {
            interactions_index = (int64_t)i * MAX_NUM_INTERACTIONS + k;
            j = interactions[interactions_index];
            if (!wallSource(p_rhs.materialId[j]))
                continue;
            dr[0] = p.x[i] - p.x[j];
#if DIM > 1
            dr[1] = p.y[i] - p.y[j];
# if DIM > 2
            dr[2] = p.z[i] - p.z[j];
# endif
#endif
            W = 0.0;
            kernel(&W, dWdx, &dWdr, dr, 0.5 * (p.h[i] + p.h[j]));
            sumW += W;
            v[0] += p.vx[j] * W;
#if DIM > 1
            v[1] += p.vy[j] * W;
# if DIM > 2
            v[2] += p.vz[j] * W;
# endif
#endif
        }
        if (sumW > 0.0) {
            for (d = 0; d < DIM; d++)
                v[d] /= sumW;
        }
        if (matWallType[matId] == 2) {
            vn = 0.0;
            for (d = 0; d < DIM; d++)
                vn += v[d] * matWallNormal[matId*DIM+d];
            for (d = 0; d < DIM; d++)
                v[d] -= 2.0 * vn * matWallNormal[matId*DIM+d];
        } else {
            for (d = 0; d < DIM; d++)
                v[d] = -v[d];
        }
        for (d = 0; d < DIM; d++)
            p_rhs.v_wall[i*DIM+d] = v[d];
    }
}


__global__ void wallState(int *interactions)
{
    int i, j, k, d, e, matId, matIdj;
    int64_t interactions_index;
    double W, dWdr, dWdx[DIM], dr[DIM], sumW, gr, prs, rho, cs;
#if SOLID
    double sig[DIM][DIM], sigj, refl[DIM][DIM], tmp[DIM][DIM];
    int f;
#endif
#if INVISCID_SPH
    double alpha;
#endif
#if (NAVIER_STOKES || BALSARA_SWITCH || INVISCID_SPH || INTEGRATE_ENERGY)
    double divv, curlv[DIM];
#endif

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        matId = p_rhs.materialId[i];
        if (matId < 0 || !matWallType[matId])
            continue;
#if TENSORIAL_CORRECTION
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++)
                p_rhs.tensorialCorrectionMatrix[i*DIM*DIM + d*DIM + e] = (d == e ? 1.0 : 0.0);
        }
#endif
        sumW = 0.0;
        prs = 0.0;
        rho = 0.0;
        cs = 0.0;
#if SOLID
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++)
                sig[d][e] = 0.0;
        }
#endif
#if INVISCID_SPH
        alpha = 0.0;
#endif
#if (NAVIER_STOKES || BALSARA_SWITCH || INVISCID_SPH || INTEGRATE_ENERGY)
        divv = 0.0;
        for (d = 0; d < DIM; d++)
            curlv[d] = 0.0;
#endif
        for (k = 0; k < p.noi[i]; k++) {
            interactions_index = (int64_t)i * MAX_NUM_INTERACTIONS + k;
            j = interactions[interactions_index];
            matIdj = p_rhs.materialId[j];
            if (!wallSource(matIdj))
                continue;
            dr[0] = p.x[i] - p.x[j];
#if DIM > 1
            dr[1] = p.y[i] - p.y[j];
# if DIM > 2
            dr[2] = p.z[i] - p.z[j];
# endif
#endif
            W = 0.0;
            kernel(&W, dWdx, &dWdr, dr, 0.5 * (p.h[i] + p.h[j]));
            /* g.(x_w - x_f) */
            gr = 0.0;
            for (d = 0; d < DIM; d++)
                gr += matWallGravity[matId*DIM+d] * dr[d];
            sumW += W;
            prs += (p.p[j] + p.rho[j] * gr) * W;
            rho += p.rho[j] * W;
            cs += p.cs[j] * W;
#if SOLID
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    /* the stress tensor of j as internalForces uses it */
                    if (matEOS[matIdj] == EOS_TYPE_REGOLITH)
                        sigj = p.S[stressIndex(j, d, e)];
                    else
                        sigj = p_rhs.sigma[stressIndex(j, d, e)];
                    if (d == e)
                        sigj -= p.rho[j] * gr;
                    sig[d][e] += sigj * W;
                }
            }
#endif
#if INVISCID_SPH
            alpha += p.av_alpha[j] * W;
#endif
#if (NAVIER_STOKES || BALSARA_SWITCH || INVISCID_SPH || INTEGRATE_ENERGY)
            divv += p_rhs.divv[j] * W;
            for (d = 0; d < DIM; d++)
                curlv[d] += p_rhs.curlv[j*DIM+d] * W;
#endif
        }
        if (!(sumW > 0.0))
            continue;

        p.p[i] = prs / sumW;
        p.rho[i] = rho / sumW;
        p.cs[i] = cs / sumW;
#if SOLID
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++)
                sig[d][e] /= sumW;
        }
        if (matWallType[matId] == 2) {
            /* free-slip: R sig R with the reflection R = I - 2 n n */
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++)
                    refl[d][e] = (d == e ? 1.0 : 0.0) - 2.0 * matWallNormal[matId*DIM+d] * matWallNormal[matId*DIM+e];
            }
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    tmp[d][e] = 0.0;
                    for (f = 0; f < DIM; f++)
                        tmp[d][e] += sig[d][f] * refl[f][e];
                }
            }
            for (d = 0; d < DIM; d++) {
                for (e = 0; e < DIM; e++) {
                    sig[d][e] = 0.0;
                    for (f = 0; f < DIM; f++)
                        sig[d][e] += refl[d][f] * tmp[f][e];
                }
            }
        }
        for (d = 0; d < DIM; d++) {
            for (e = 0; e < DIM; e++)
                p_rhs.sigma[stressIndex(i, d, e)] = sig[d][e];
        }
#endif
#if INVISCID_SPH
        p.av_alpha[i] = alpha / sumW;
#endif
#if (NAVIER_STOKES || BALSARA_SWITCH || INVISCID_SPH || INTEGRATE_ENERGY)
        p_rhs.divv[i] = divv / sumW;
        for (d = 0; d < DIM; d++)
            p_rhs.curlv[i*DIM+d] = curlv[d] / sumW;
#endif
    }
}


__global__ void fixWallParticles(void)
{
    int i, matId;
#if SOLID
    int d;
#endif

    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        matId = p_rhs.materialId[i];
        if (matId < 0 || !matWallType[matId])
            continue;
        p.vx[i] = 0.0;
        p.ax[i] = 0.0;
        p.dxdt[i] = 0.0;
#if DIM > 1
        p.vy[i] = 0.0;
        p.ay[i] = 0.0;
        p.dydt[i] = 0.0;
# if DIM > 2
        p.vz[i] = 0.0;
        p.az[i] = 0.0;
        p.dzdt[i] = 0.0;
# endif
#endif
#if XSPH
        p.xsphvx[i] = 0.0;
# if DIM > 1
        p.xsphvy[i] = 0.0;
#  if DIM > 2
        p.xsphvz[i] = 0.0;
#  endif
# endif
#endif
        p.drhodt[i] = 0.0;
#if INTEGRATE_ENERGY
        p.dedt[i] = 0.0;
#endif
#if INTEGRATE_SML
        p.dhdt[i] = 0.0;
#endif
#if SOLID
        for (d = 0; d < DIM*DIM; d++)
            p.dSdt[i*DIM*DIM + d] = 0.0;
        p.deps_totdt[i] = 0.0;
        p.edotp[i] = 0.0;
#endif
#if FRAGMENTATION
        p.dddt[i] = 0.0;
# if PALPHA_POROSITY
        p.ddamage_porjutzidt[i] = 0.0;
# endif
#endif
#if PALPHA_POROSITY
        p.dalphadt[i] = 0.0;
#endif
#if INVISCID_SPH
        p.dav_alphadt[i] = 0.0;
#endif
#if JC_PLASTICITY
        p.dTdt[i] = 0.0;
#endif
#if EPSALPHA_POROSITY
        p.dalpha_epspordt[i] = 0.0;
        p.depsilon_vdt[i] = 0.0;
#endif
#if ARTIFICIAL_VISCOSITY
        /* not set by internalForces() for wall particles, but read by the time step of some integrators */
        p.muijmax[i] = 0.0;
#endif
    }
}
#endif // VIRTUAL_WALLS
