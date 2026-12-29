/**
 * @author      Christoph Schaefer cm.schaefer@gmail.com and Thomas I. Maindl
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
#ifndef _PARAMETER_H
#define _PARAMETER_H

// Dimension of the problem
#define DIM 3

// Basic physical model, choose one of the following:
// SOLID solves continuum mechanics with material strength, and stress tensor \sigma^{\alpha \beta} = -p \delta^{\alpha \beta} + S^{\alpha \beta}
// HYDRO solves only the Euler equation, and there is only (scalar) pressure
#define SOLID 1
#define HYDRO 0
// set additionally p to 0 if p < 0
#define REAL_HYDRO 0

// add additional point masses to the simulation, read from file <filename>.mass
// format is location velocities mass r_min r_max, where location and velocities are vectors with size DIM and
// r_min/r_max are min/max distances of sph particles to the bodies before they are taken out of the simulation
#define GRAVITATING_POINT_MASSES 0

// sink particles (set point masses to be sink particles)
#define REMOVAL_LOG 0 // log every SPH particle that gets closer than rmin to a gravitating point mass (reason 1) or farther than rmax (reason 2) to removed_particles.txt: time, particle index, material, mass, position and velocity relative to the point mass; needs GRAVITATING_POINT_MASSES
#define REMOVAL_LOG_MAX 1000000 // max. number of log entries between two output files
#define PARTICLE_ACCRETION 0 // check if particle is bound to one of the sink particles (crossed the accretion radius, rmin); if also UPDATE_SINK_VALUES 1: particle is accreted and ignored afterwards, else: continues orbiting without being accreted
#define UPDATE_SINK_VALUES 0 // add to sink the quantities of the accreted particle: mass, velocity and COM
#define SINK_SURFACE_FRACTION 0.0 // with PARTICLE_ACCRETION: a particle closer than SINK_SURFACE_FRACTION*rmin to a point mass is accreted without the bound test (0.0: bound test only)

// Barnes-Hut tree self-gravity (-s, see gravity.cu and test_cases/gravity_quadrupole)
// GRAVITY_QUADRUPOLE: in addition to the mass and centre of mass, the inner nodes carry the traceless quadrupole
// moment Q_ab = sum_j m_j (3 d_a d_b - d^2 delta_ab), d = x_j - x_node, and the tree walk adds its acceleration
//     a = G/r^5 (5/2 (r.Q.r)/r^2 r - Q.r),  r = x_node - x_i
// for accepted nodes outside the softening length (r > sml). The error of the node expansion drops from order
// theta^2 (monopole w.r.t. the centre of mass) to order theta^3, i.e. a larger theta (fewer interactions) gives the
// same accuracy. Costs 6 more doubles per inner node in memory (3 for DIM 2), and more work per accepted node.
#define GRAVITY_QUADRUPOLE 0
// GRAVITY_OPEN_SOFTENED_NODES: open a node that fulfils the theta criterion if it may still reach into the softening
// sphere of the particle, i.e. if r < sml + sqrt(DIM)/2 l (l: edge length of the node, r: distance to its centre of
// mass, so this is a heuristic, not a strict bound). The force of such a node is
// not the one of a softened point mass (the multipole expansion is only valid for the unsoftened potential); such
// nodes occur for larger theta if sml is a few particle spacings. Mainly useful with GRAVITY_QUADRUPOLE.
#define GRAVITY_OPEN_SOFTENED_NODES 0

// integrate the energy equation
// when setting up a SOLID simulation with Tillotson or ANEOS, it must be set to 1
#define INTEGRATE_ENERGY 1

// integrate the continuity equation
// if set to 0, the density will be calculated using the standard SPH sum \sum_i m_j W_ij
#define INTEGRATE_DENSITY 1
// delta-SPH density diffusion in the continuity equation (Molteni & Colagrossi 2009, with the renormalised density
// gradient of Antuono et al. 2010):
//     drho_i/dt += delta h_ij c_ij sum_j psi_ij (x_j - x_i).grad_i W_ij / |x_j - x_i|^2 m_j/rho_j,
//     psi_ij = 2 (rho_j - rho_i) - (gradrho_i + gradrho_j).(x_j - x_i),
// only between particles of the same material (no diffusion across material interfaces or into boundary particles).
// Damps the density and pressure noise at the particle scale of weakly compressible SPH. With the renormalised
// gradient, linear density fields (e.g. hydrostatic or lithostatic) are left unchanged; where the renormalisation
// matrix is ill-conditioned (isolated particles, corners) the gradient is set to zero (plain Molteni & Colagrossi).
// The term is antisymmetric, so sum_i m_i/rho_i drho_i/dt is not changed by it. Requires INTEGRATE_DENSITY.
// DENSITY_DIFFUSION_DELTA: the coefficient delta, 0.1 is the usual value. Costs one more loop over the neighbours.
#define DENSITY_DIFFUSION 0
#define DENSITY_DIFFUSION_DELTA 0.1

// adds viscosity to the Euler equation
#define NAVIER_STOKES 0
// choose between two different viscosity models
#define SHAKURA_SUNYAEV_ALPHA 0
#define CONSTANT_KINEMATIC_VISCOSITY 0
// artificial bulk viscosity according to Schaefer et al. (2004)
#define KLEY_VISCOSITY 0

// Grady-Kipp fragmentation/damage model, following Benz & Asphaug (1995). Set FRAGMENTATION to activate it.
// Damage acts always on (negative) pressure, but only on deviatoric stresses if DAMAGE_ACTS_ON_S is set.
// It depends on the use case and the plasticity model (set below) whether this is desired/reasonable.
// Note: The damage model needs distribution of activation thresholds in the input file.
#define FRAGMENTATION 0
#define DAMAGE_ACTS_ON_S 0


// If ANEOS_VAPOR_NO_STRENGTH is set, deviatoric stress and tension (negative pressure) are set to zero
// for particles in a vapor-bearing phase state (KPA = ANEOS_PHASE_TWO_PHASE_LV or
// ANEOS_PHASE_ONE_PHASE at high energies). Only meaningful for SOLID=1 with EOS_TYPE_ANEOS
// or EOS_TYPE_JUTZI_ANEOS.
#define ANEOS_VAPOR_NO_STRENGTH 0

// Fast integration scheme following Raducan & Jutzi (2022), Jutzi et al. (2022):
// after a per-material transition time, the EOS is switched to a low-sound-speed
// linear medium so that the CFL condition allows much larger timesteps.
// Only meaningful for the late stage of low-velocity granular flow.
#define FAST_INTEGRATION_SCHEME 1


// Choose the SPH representation to solve the momentum and energy equation:
// SPH_EQU_VERSION 1: original version with HYDRO dv_a/dt ~ - (p_a/rho_a**2 + p_b/rho_b**2)  \nabla_a W_ab
//                                     SOLID dv_a/dt ~ (sigma_a/rho_a**2 + sigma_b/rho_b**2) \nabla_a W_ab
// SPH_EQU_VERSION 2: slighty different version with
//                                     HYDRO dv_a/dt ~ - (p_a+p_b)/(rho_a*rho_b)  \nabla_a W_ab
//                                     SOLID dv_a/dt ~ (sigma_a+sigma_b)/(rho_a*rho_b)  \nabla_a W_ab
// If you do not know what to do, choose SPH_EQU_VERSION 1.
#define SPH_EQU_VERSION 1

// for the tensile instability fix
// you do not need this
#define ARTIFICIAL_STRESS 0

// standard SPH alpha/beta viscosity
#define ARTIFICIAL_VISCOSITY 1
// Balsara switch: lowers the artificial viscosity in regions without shocks
#define BALSARA_SWITCH 0

// INVISCID SPH: time-dependent artificial viscosity of Cullen & Dehnen (2010, MNRAS 408, 669). Every particle has
// its own alpha_i (output: av_alpha), which rises to the alpha of the material (artificial_viscosity.alpha, the
// maximum) where the shock indicator detects a converging flow ahead of a shock, and decays to
// INVISCID_SPH_ALPHA_MIN behind it on the time scale h/(2 INVISCID_SPH_DECAY_L vsig); beta_i = alpha_i beta/alpha
// of the material. Shear flows do not switch it on. Needs ARTIFICIAL_VISCOSITY; not with BALSARA_SWITCH (the
// limiter is part of the scheme). INVISCID_SPH_START_ALPHA_MIN: alpha_i starts at INVISCID_SPH_ALPHA_MIN instead
// of the material alpha (for initial states without shocks). See viscosity.cu and test_cases/inviscid_sph{,_2d}.
#define INVISCID_SPH 0
#define INVISCID_SPH_ALPHA_MIN 0.0
#define INVISCID_SPH_DECAY_L 0.05
#define INVISCID_SPH_START_ALPHA_MIN 0

// consistency switches
// for zeroth order consistency
#define SHEPARD_CORRECTION 0
// for linear consistency
// add tensorial correction tensor to dSdt calculation -> better conservation of angular momentum
// please check the first lines of kernel.cu to choose the approach for linear consistency if your simulation outcomes look strange (USE_OLDSCHOOL_KERNEL_GRADIENT_CORRECTION_SCHEME is the default and should provide the best results, though)
#define TENSORIAL_CORRECTION 1

// Apply the tensorial correction also to the velocity gradient in the continuity equation.
// Set to 0 to use the raw kernel gradient for drhodt while keeping the correction in the
// momentum equation and in dSdt.
// Has no effect unless TENSORIAL_CORRECTION is 1.
#define TENSORIAL_CORRECTION_FOR_DRHODT 0

// Build the tensorial correction matrix, and every velocity gradient that uses it, with the weight m_j/rho_i
// (Benz & Asphaug 1995) instead of m_j/rho_j (Randles & Libersky 1996). With SPH_EQU_VERSION 1 the
// momentum equation then conserves angular momentum exactly (up to round-off, and in time with -I kdk),
// also with deviatoric stress, variable density and variable sml. An ill-conditioned correction matrix (e.g. at
// free surfaces) is then scaled instead of reset to the identity, which keeps the conservation; only a rank-deficient
// matrix is still reset (see kernel.cu). The velocity gradient stays exact for linear velocity fields, except at
// particles with a scaled or reset matrix.
// Requires TENSORIAL_CORRECTION, SPH_EQU_VERSION 1 and the old school correction scheme in kernel.cu.
#define TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM 1



// Available plastic flow conditions:
// (if you do not know what this is, choose (1) or nothing)
//
// IMPORTANT - stress convention: with J_2 = 1/2 S:S the second invariant of the deviatoric stress tensor,
//   - VON_MISES_PLASTICITY alone compares yield_stress with the von Mises equivalent stress sqrt(3 J_2),
//   - all pressure-dependent models (2)-(5) compare the yield strength Y with sqrt(J_2), i.e., sqrt(J_2) <= Y(p).
//     This is the same convention as in iSALE (Collins et al. 2004), so mu_i, mu_d, Y_0, Y_M from iSALE/Collins can be
//     used directly. If combined with (1), yield_stress acts as an upper limit on sqrt(J_2) as well.
//     Codes using sqrt(3 J_2) instead (e.g., Spheral) need mu and Y multiplied by sqrt(3) for the same material.
//   - friction can be given in the material config either as friction_angle (rad) or as friction_coefficient
//     (mu = tan(friction_angle)), see material-config/CREATE-MATERIAL-CONFIG.md.
//   - (3)-(5) use the friction coefficient mu = tan(phi) directly as slope dsqrt(J_2)/dp. Relative to a true Mohr-Coulomb
//     material with friction angle phi this lies (for phi > ~18 deg) between the fits to triaxial compression
//     (slope 6 sin(phi)/(sqrt(3)(3-sin(phi)))) and extension (slope 6 sin(phi)/(sqrt(3)(3+sin(phi)))), and close to the
//     inscribed/plane-strain fit for small phi. For a defined fit use (2) with DRUCKER_PRAGER_FIT.
//   - all models return the deviatoric stress radially at constant pressure (non-associated flow, no dilatancy).

//   (1) Simple von Mises plasticity with a constant yield strength
//       -> yield condition: sqrt(3 J_2) <= yield_stress
#define VON_MISES_PLASTICITY 0

//   (2) Drucker-Prager yield criterion
//       -> yield strength is given by the condition \sqrt(J_2) = A + B * I_1, i.e., sqrt(J_2) <= A + 3 B p
//          I_1: first invariant of stress tensor (I_1 = 3 p)
//          J_2: second invariant of the deviatoric stress tensor
//          A, B: Drucker-Prager constants, which are calculated from angle of internal friction and cohesion,
//                where the cone is fitted to the Mohr-Coulomb pyramid according to DRUCKER_PRAGER_FIT:
//                DRUCKER_PRAGER_FIT_OUTER:     outer cone, matches MC in triaxial compression (default, as in earlier versions)
//                                              B = 2 sin(phi) / (sqrt(3) (3 - sin(phi))),  A = 6 c cos(phi) / (sqrt(3) (3 - sin(phi)))
//                DRUCKER_PRAGER_FIT_INNER:     inner cone, matches MC in triaxial extension
//                                              B = 2 sin(phi) / (sqrt(3) (3 + sin(phi))),  A = 6 c cos(phi) / (sqrt(3) (3 + sin(phi)))
//                DRUCKER_PRAGER_FIT_INSCRIBED: largest cone inside the MC pyramid (conservative), identical to plane-strain fit
//                                              B = tan(phi) / sqrt(9 + 12 tan^2(phi)),     A = 3 c / sqrt(9 + 12 tan^2(phi))
//                example phi = 32.7 deg: slope 3B = 0.76 (outer), 0.53 (inner), 0.52 (inscribed); compare tan(phi) = 0.64
//       -> intended for granular-like materials, therefore the yield strength decreases to zero for p < 0
//       -> you can additionally use (1) to set an upper limit for the yield stress (compared to sqrt(J_2), see above)
//       -> negative pressures can get arbitrarily large (i.e., no negative-pressure cap)
#define DRUCKER_PRAGER_PLASTICITY 0
#define DRUCKER_PRAGER_FIT DRUCKER_PRAGER_FIT_OUTER

//   (3) Mohr-Coulomb-like yield criterion (a Drucker-Prager-type cone with slope tan(phi), compared to sqrt(J_2), see above)
//       -> for p > 0: yield strength = tan(friction_angle) \times pressure + cohesion
//       -> intended for granular-like materials, therefore the yield strength decreases to zero for p < 0:
//          yield strength = pressure + cohesion (i.e., slope = 1)
//       -> you can additionally use (1) to set an upper limit for the yield stress
//       -> negative-pressure cap: negative pressures are limited to zero of yield strength curve (at -cohesion)
#define MOHR_COULOMB_PLASTICITY 0

//   (4) Pressure dependent yield strength following Collins et al. (2004) and the implementation in Jutzi (2015)
//       -> yield strength is different for damaged (Y_d) and intact material (Y_i), and averaged mean (Y) in between:
//              P > 0: Y_i = cohesion + \mu P / (1 + \mu P / (yield_stress - cohesion) )
//              P < 0: Y_i = cohesion
//                  *cohesion* is the yield strength for P = 0 and *yield_stress* the asymptotic limit for P = \infty
//                  \mu is the coefficient of internal friction (= tan(friction_angle), or set friction_coefficient)
//              P > 0: Y_d = cohesion_damaged + \mu_d \times P
//              P < 0: Y_d = cohesion_damaged + P (i.e., slope = 1)
//                  where \mu_d is the coefficient of friction of the *damaged* material (= tan(friction_angle_damaged),
//                  or set friction_coefficient_damaged)
//              Y_i and Y_d are compared to sqrt(J_2), as in iSALE (fricint = \mu, fricdam = \mu_d, yint0, ydam0, ylimint)
//              combined/final yield strength:  Y = (1-damage)*Y_i + damage*Y_d
//                                              Y is limited to <= Y_i
//              negative-pressure release by damage:
//                  foremost via (1-damage), in line with the Grady-Kipp model (FRAGMENTATION), but only up to the
//                  residual tensile strength the material retains even when fully damaged, assumed to be -y_0_d
//       Note: - If FRAGMENTATION (damage model) is not activated only Y_i is used.
//             - DAMAGE_ACTS_ON_S is not reasonable for this model, since the limiting of S already depends on damage.
//       If you want to additionally model the influence of some (single) melt energy on the yield strength, then activate
//       COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY, which adds a factor (1-e/e_melt) to the yield strength.
#define COLLINS_PLASTICITY 0
#define COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY 0
//       SHEAR_DAMAGE: additional shear damage D_s following Collins et al. (2004, MAPS 39, 217, eqs. A5-A7), which
//       accumulates with the plastic strain eps_p from the radial return
//       (requires COLLINS_PLASTICITY and FRAGMENTATION):
//              dD_s = d(eps_p) / eps_f(P),    eps_p measured as sqrt(J2) of the plastic strain (as in Collins/iSALE),
//                                             i.e., sqrt(3)/2 times the von Mises equivalent plastic strain p.ep
//              eps_f(P): 0.01 for P <= 0, linear to 0.05 at P_bd, to 0.1 at P_bp, to 1 at 2 P_bp, and 1 above
//              damage = tensile (Grady-Kipp) [+ porous] + D_s, limited to 1
//       P_bd and P_bp are set per material in material.cfg (eos group): brittle_ductile_pressure,
//       brittle_plastic_pressure (in Pa); default 0 = no shear damage for this material. In Collins et al. (2004),
//       P_bd is the pressure where Y_d = Y_i (end of the brittle regime) and P_bp the one where P = 2 Y_i.
#define SHEAR_DAMAGE 0

//   (5) Simplified version of COLLINS_PLASTICITY, which uses only the Lundborg strength representation (Y_i above).
//       For more detailed modeling including crack growth (FRAGMENTATION) use the regular COLLINS_PLASTICITY above.
//       Unlike in (4), Y decreases to zero for p < 0 (with slope = 1, i.e., zero at -cohesion).
//       In addition, a negative-pressure cap limits negative pressures to the zero of the yield strength curve (at -cohesion).
#define COLLINS_PLASTICITY_SIMPLE 1
//       MURDOCH_ENVELOPE: with COLLINS_PLASTICITY_SIMPLE, replace the yield strength curve by the nonlinear
//       (hyperbolic) Mohr-Coulomb envelope of Maksimovic (1989, 1991) with true cohesion, as used by
//       Murdoch et al. (2026, PSJ 7, 240):
//              tau(sigma_n) = c + sigma_n tan(phi_inf) + sigma_n (tan(phi_0) - tan(phi_inf)) / (1 + sigma_n/sigma_h)
//       The yield strength is the largest Mohr circle below this envelope, applied to mean pressure p and sqrt(J2)
//       (Drucker-Prager type, matched to Mohr-Coulomb at Lode angle 0), see include/murdoch_envelope.h.
//       Material parameters: cohesion = c, friction_angle = phi_inf, friction_angle_low_pressure = phi_0 (default
//       phi_inf), sigma_h (in Pa, required if phi_0 > phi_inf); yield_stress still adds the Lundborg saturation.
//       Note: friction_angle and cohesion are the Mohr-Coulomb parameters here (linear limit sqrt(J2) = c cos(phi)
//       + p sin(phi)), whereas without MURDOCH_ENVELOPE the yield strength is cohesion + tan(friction_angle) p.
//       The switch applies to all materials. Negative pressures are limited to the zero of the envelope,
//       -c/tan(phi_0). yield_stress must be larger than Y(p = 0) = c cos(phi_0), e.g. 1e20 for no saturation.
#define MURDOCH_ENVELOPE 0
//       YIELD_SMOOTHED_PRESSURE: with COLLINS_PLASTICITY_SIMPLE, evaluate the yield strength with the kernel average
//       of the pressure over the neighbours of the same material (Shepard-normalised, weights m_j/rho_j W_ij, the
//       particle itself included) instead of the particle pressure. The particle pressure itself, its use in the
//       momentum equation and the negative-pressure cap are unchanged. The SPH pressure of a granular flow carries
//       noise at the particle scale; with a nonlinear (concave) yield strength curve the noise changes the mean
//       strength. The average is only zeroth-order consistent: at free surfaces and material interfaces it is
//       one-sided, i.e. biased towards the interior pressure over about one smoothing length. Costs one more loop
//       over the neighbours.
#define YIELD_SMOOTHED_PRESSURE 0

// Additional strength reduction for low-density states (below the reference density). For most plasticity models this
// is done by reducing the cohesion, and by that the whole yield envelope. For COLLINS_PLASTICITY only the damaged
// cohesion is reduced, vor VON_MISES_PLASTICITY all the (constant) yield strength is reduced.
// Strength reduction increases with decreasing density, where the functional form is set by several parameters in
// the material config file (see there). Works for all plasticity models above (not the experimental ones below).
#define LOW_DENSITY_WEAKENING 0

// model regolith as viscous fluid (warning: experimental)
#define VISCOUS_REGOLITH 0
// use Bui model for regolith (warning: experimental)
#define PURE_REGOLITH 0
// use Johnson-Cook plasticity model (warning: experimental)
#define JC_PLASTICITY 0

// Porosity models:
// p-alpha model implemented following Jutzi (200x); if in doubt activate both of the following options
#define PALPHA_POROSITY 1         // pressure depends on distention
#define STRESS_PALPHA_POROSITY 1  // deviatoric stress is also affected by distention
// The factor f (Jutzi et al. 2008, eq. 44) relates the velocity divergence of the matrix to that
// of the porous material. Jutzi applies it to the whole of Hooke's law, including the Jaumann
// rotation terms (his eqs. 45/48). Set to 0 to apply f only to the volumetric part, which leaves
// the rotation terms unscaled and reproduces rigid-body rotation exactly. Keep at 1 for
// consistency with the implementation according to Jutzi's paper from 2008 (and probably the Bern SPH code)
// imho setting to 0 is more physically correct since the jaumann rate terms are coefficients and no gradients
#define PALPHA_F_ACTS_ON_ROTATION 0
// Reloading in the p-alpha model. Jutzi et al. (2008, Icarus 198, eqs. 22-23) treat only unloading as elastic:
// every pressure increase above p_elastic compacts, also when a particle reloads below the maximum pressure it has
// already experienced. The compaction then depends on the sum of all pressure increases, including numerical
// pressure noise, and not on the maximum pressure (ratcheting under oscillating pressure).
// With 1, the distention keeps the memory of the maximum pressure, alpha = alpha_cc(P_max): a particle that has
// been unloaded lies below the crush curve, alpha < alpha_cc(P), and reloads elastically until its pressure
// reaches the crush curve again.
// Set to 0 for the formulation of Jutzi et al. (2008), e.g. for comparisons with the Bern SPH code.
#define PALPHA_ELASTIC_RELOADING 1
// A particle counts as below the crush curve only if alpha < alpha_cc(P) - PALPHA_ELASTIC_RELOADING_TOL.
// This only guards the tie alpha == alpha_cc(P) of a particle on the crush curve against round-off.
#define PALPHA_ELASTIC_RELOADING_TOL 1e-6
// Determination of the distention alpha. With 0, alpha is integrated in time with dalpha/dt from the crush curve
// (Jutzi et al. 2008, eq. 25), and so are the resulting changes of S and of the porous damage.
// With 1, alpha is determined from the current density and specific internal energy instead (return mapping):
// alpha = alpha_cc(P) with P = P_s(alpha*rho, e)/alpha if the particle is compressed beyond the crush curve, and
// otherwise the distention after the last accepted time step (elastic, see PALPHA_ELASTIC_RELOADING). alpha then
// follows the crush curve exactly, independent of the time step and the integrator, and the changes of S and of the
// porous damage are applied exactly. dalphadt is 0 in the output, so the time step limits from the change of alpha
// (dalphadt, RK2_LIMIT_ALPHA_CHANGE) have no effect; the pressure change checks remain.
// Requires PALPHA_ELASTIC_RELOADING 1.
#define PALPHA_RETURN_MAPPING 0

// Sirono model modified by Geretshauser (2009/10)
#define SIRONO_POROSITY 0
// eps-alpha model implemented following Wuennemann et al. (2006), Icarus 180, 514, with a Tillotson matrix (EOS type 11)
#define EPSALPHA_POROSITY 0
// Compaction history in the eps-alpha model. The distention is a function of the maximum compaction the material has
// experienced, alpha = alpha_cc(eps_min), with eps_min the minimum of the volumetric strain eps_v over the whole
// history (compaction is irreversible, the pores do not heal).
// With 1, eps_v is the total volumetric strain (integral of the trace of the strain rate, also during expansion), the
// minimum eps_min of the accepted states is kept as history, and alpha = alpha_cc(min(eps_v, eps_min)) is evaluated
// from the current state at the start of each rhs. A particle that was unloaded and is compressed again reacts
// elastically (alpha constant) until eps_v reaches eps_min again, and alpha does not depend on the time step. The
// history of a restart follows from alpha in the input file (alpha_cc^-1), alpha is not integrated in time.
// With 0, alpha is integrated with dalpha/dt = dalpha_cc/deps * deps_v/dt, and eps_v only sums up the compression
// (the rate is set to 0 for expansion): after unloading, any further compression compacts again, also if eps_v has
// not reached the earlier minimum, and a divergence that oscillates around zero ratchets alpha down.
#define EPSALPHA_ELASTIC_RELOADING 1
// SOLID: the deviatoric stress of the eps-alpha model is affected by the distention, as STRESS_PALPHA_POROSITY:
// p.S holds S/alpha with the matrix deviator S, the shear modulus of the porous material is G/alpha
#define STRESS_EPSALPHA_POROSITY 1

// max number of activation thresholds per particle, only required for FRAGMENTATION, otherwise set to 1
#define MAX_NUM_FLAWS 1
// maximum number of interactions per particle -> fixed array size
#define MAX_NUM_INTERACTIONS 256

// if VARIABLE_SML is set, the smoothing length (sml) is not fixed in time - choose either:
//   FIXED_NOI for a fixed number of interaction partners, following the ansatz by Hernquist & Katz (1989)
//   or
//   INTEGRATE_SML if you want to additionally integrate an ODE for the sml, following the ansatz by Benz:
//                 d sml / dt  = sml/DIM * 1/rho  \nabla velocity
#define VARIABLE_SML 1
#define FIXED_NOI 0
#define INTEGRATE_SML 1
// read sml for each particle from input file (instead of using a single, material-specific one from material.cfg)
// (if VARIABLE_SML is not set the individual smls remain constant)
#define READ_INITIAL_SML_FROM_PARTICLE_FILE 1

// correction terms for sml calculation (warning: experimental)
// adds gradient of the smoothing length to continuity equation, equation of motion, energy equation
#define SML_CORRECTION 0

// if set to 0, W_ij = W(h_ij) with h_ij = (h_i + h_j)/2
// if set to 1, W_ij = ( W(h_i) + W(h_j) ) / 2
// both are symmetric in i and j, grad W_ij = -grad W_ji. The neighbour search finds all pairs within the support
// of W_ij, |r_ij| < (h_i + h_j)/2 or < max(h_i, h_j), respectively (SML_PAIR_SUPPORT in tree.h)
// 0 needs one kernel evaluation per pair and finds fewer partners, and works with DEAL_WITH_TOO_MANY_INTERACTIONS.
// 1 lets each particle act with its own sml, which may be preferable where the sml of neighbouring particles
// differ strongly (e.g. VARIABLE_SML with expanding material); for equal sml both are identical
#define AVERAGE_KERNELS 0

// important switch: if the simulations yields at some point too many interactions for
// one particle (given by MAX_NUM_INTERACTIONS), then its smoothing length will be set to 0
// and the simulation continues. It will be announced on *stdout* when this happens
// if set to 0, the simulation stops in such a case unless DEAL_WITH_TOO_MANY_INTERACTIONS is used
#define TOO_MANY_INTERACTIONS_KILL_PARTICLE 1
// important switch: if the simulations yields at some point too many interactions for
// one particle (given by MAX_NUM_INTERACTIONS), then its smoothing length will be lowered until
// the interactions are lower than MAX_NUM_INTERACTIONS
#define DEAL_WITH_TOO_MANY_INTERACTIONS 0

// additional smoothing of the velocity field
// hinders particle penetration (see Morris & Monaghan, 1984)
#define XSPH 0

// boundary conditions (warning: experimental)
// note: see additionally boundaries.cu with functions beforeRHS and afterRHS for boundary conditions
#define BOUNDARY_PARTICLE_ID -1
#define GHOST_BOUNDARIES 0
// fixed walls of dummy particles, generalised wall boundary condition of Adami, Hu & Adams (2012, J. Comput. Phys.
// 231, 7057): the particles of a material with a block 'wall' in material.cfg do not move and take part in the SPH
// sums of the other particles with the state extrapolated from their non-wall neighbours (Shepard weights W):
//     v_w = -sum_f v_f W_wf / sum_f W_wf                                (no-slip, wall at rest)
//     sigma_w = sum_f [sigma_f - rho_f g.(x_w - x_f) I] W_wf / sum_f W_wf   (p_w likewise, with + rho_f g.(x_w - x_f))
// and rho, c_s, S (and alpha of INVISCID_SPH) as Shepard averages. With type 2 (free-slip), the normal velocity is
// reflected instead and the shear stress at the wall vanishes. Use at least sml/dx rows of wall particles.
#define VIRTUAL_WALLS 0

// IO options
#define HDF5IO 1    // use HDF5 (needs libhdf5-dev and libhdf5)
#define MORE_OUTPUT 1   //produce additional output to HDF5 files: p_max, p_min, rho_max, rho_min
#define MORE_ANEOS_OUTPUT 0 // produce additional output to HDF5 files: T, cs, entropy, phase-flag; set only if you use the ANEOS EoS; currently not supported for porosity + ANEOS
#define OUTPUT_GRAV_ENERGY 0    // compute and output gravitational energy (at times when output files are written); of all SPH particles (and also w.r.t. gravitating point masses and between them); direct particle-particle summation, not tree; option exists to control costly computation for high particle numbers
#define BINARY_INFO 0   // generates additional output file (binary_system.log) with info regarding binary system: semi-major axis, eccentricity if GRAVITATING_POINT_MASSES == 1

#endif
