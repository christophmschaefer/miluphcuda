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

#ifndef _CHECKS_H
#define _CHECKS_H


#if VON_MISES_PLASTICITY || MOHR_COULOMB_PLASTICITY || DRUCKER_PRAGER_PLASTICITY || COLLINS_PLASTICITY || COLLINS_PLASTICITY_SIMPLE
# define PLASTICITY 1
#endif

// how the Drucker-Prager cone is fitted to the Mohr-Coulomb pyramid (see parameter.h);
// default (if not set in parameter.h) is the outer cone, which was the only option in earlier versions
#define DRUCKER_PRAGER_FIT_OUTER 0
#define DRUCKER_PRAGER_FIT_INNER 1
#define DRUCKER_PRAGER_FIT_INSCRIBED 2
#ifndef DRUCKER_PRAGER_FIT
# define DRUCKER_PRAGER_FIT DRUCKER_PRAGER_FIT_OUTER
#endif
#if DRUCKER_PRAGER_FIT != DRUCKER_PRAGER_FIT_OUTER && DRUCKER_PRAGER_FIT != DRUCKER_PRAGER_FIT_INNER && DRUCKER_PRAGER_FIT != DRUCKER_PRAGER_FIT_INSCRIBED
# error DRUCKER_PRAGER_FIT in parameter.h must be DRUCKER_PRAGER_FIT_OUTER, DRUCKER_PRAGER_FIT_INNER, or DRUCKER_PRAGER_FIT_INSCRIBED.
#endif


// density in the weight m_j/rho of the moment matrix of the tensorial correction and of all velocity
// gradients at particle i that use the corrected kernel gradient (see parameter.h)
#if TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM
# define TC_RHO(i, j) (p.rho[i])
#else
# define TC_RHO(i, j) (p.rho[j])
#endif


// basic checks
#if (!SOLID && !HYDRO) || (SOLID && HYDRO)
# error Choose either SOLID or HYDRO in parameter.h.
#endif


// checks for plasticity models
#if VON_MISES_PLASTICITY && COLLINS_PLASTICITY
# error You cannot choose VON_MISES_PLASTICITY and COLLINS_PLASTICITY at the same time.
#endif

#if VON_MISES_PLASTICITY && COLLINS_PLASTICITY_SIMPLE
# error You cannot choose VON_MISES_PLASTICITY and COLLINS_PLASTICITY_SIMPLE at the same time.
#endif

#if MOHR_COULOMB_PLASTICITY && DRUCKER_PRAGER_PLASTICITY
# error You cannot choose MOHR_COULOMB_PLASTICITY and DRUCKER_PRAGER_PLASTICITY at the same time.
#endif

#if MOHR_COULOMB_PLASTICITY && COLLINS_PLASTICITY
# error You cannot choose MOHR_COULOMB_PLASTICITY and COLLINS_PLASTICITY at the same time.
#endif

#if DRUCKER_PRAGER_PLASTICITY && COLLINS_PLASTICITY
# error You cannot choose DRUCKER_PRAGER_PLASTICITY and COLLINS_PLASTICITY at the same time.
#endif

#if COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY && !COLLINS_PLASTICITY
# error You have chosen COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY but not also COLLINS_PLASTICITY in parameter.h. That is not what you want.
#endif

#if COLLINS_PLASTICITY && COLLINS_PLASTICITY_SIMPLE
# error You have chosen COLLINS_PLASTICITY and also COLLINS_PLASTICITY_SIMPLE in parameter.h. Choose either one, not both.
#endif

#if MURDOCH_ENVELOPE && !COLLINS_PLASTICITY_SIMPLE
# error MURDOCH_ENVELOPE is implemented only for COLLINS_PLASTICITY_SIMPLE.
#endif

#if VIRTUAL_WALLS && (GHOST_BOUNDARIES || SML_CORRECTION)
# error VIRTUAL_WALLS does not work with GHOST_BOUNDARIES or SML_CORRECTION.
#endif

#if VIRTUAL_WALLS && (NAVIER_STOKES || VISCOUS_REGOLITH || ARTIFICIAL_STRESS)
# error VIRTUAL_WALLS does not work with NAVIER_STOKES, VISCOUS_REGOLITH or ARTIFICIAL_STRESS.
#endif

#if DENSITY_DIFFUSION && !INTEGRATE_DENSITY
# error DENSITY_DIFFUSION acts on the continuity equation and requires INTEGRATE_DENSITY.
#endif

#if YIELD_SMOOTHED_PRESSURE && !COLLINS_PLASTICITY_SIMPLE
# error YIELD_SMOOTHED_PRESSURE is implemented only for COLLINS_PLASTICITY_SIMPLE.
#endif

#if COLLINS_PLASTICITY_SIMPLE && COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY
# error You have chosen COLLINS_PLASTICITY_SIMPLE and also COLLINS_PLASTICITY_INCLUDE_MELT_ENERGY in parameter.h. This combination is not implemented yet...
#endif

#if SHEAR_DAMAGE && !(COLLINS_PLASTICITY && FRAGMENTATION)
# error SHEAR_DAMAGE requires COLLINS_PLASTICITY and FRAGMENTATION.
#endif

#if COLLINS_PLASTICITY && DAMAGE_ACTS_ON_S
# error You chose COLLINS_PLASTICITY and also DAMAGE_ACTS_ON_S in parameter.h. Not a good idea.
#endif

#if TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM && !TENSORIAL_CORRECTION
# error TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM requires TENSORIAL_CORRECTION.
#endif

#if TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM && SPH_EQU_VERSION != 1
# error TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM works only with SPH_EQU_VERSION 1.
#endif

#if TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM && SHEPARD_CORRECTION
# error TENSORIAL_CORRECTION_CONSERVE_ANGULAR_MOMENTUM does not work with SHEPARD_CORRECTION.
#endif

#if VISCOUS_REGOLITH && !SOLID
# error turn SOLID on when using VISCOUS_REGOLITH
#endif

#if KLEY_VISCOSITY && !NAVIER_STOKES
# error turn on NAVIER_STOKES when using KLEY_VISCOSITY
#endif

#if PURE_REGOLITH && !SOLID
# error turn SOLID on when using PURE_REGOLITH
#endif

#if PLASTICITY && !SOLID
# error Using a PLASTICITY model is only possible in combination with SOLID...
#endif

#if JC_PLASTICITY && !SOLID
# error turn SOLID on when using JC_PLASTICITY
#endif

#if PLASTICITY && JC_PLASTICITY
# error Cannot use another PLASTICITY model along with JC_PLASTICITY at the same time. Decide for one and recompile.
#endif

#if LOW_DENSITY_WEAKENING && !(VON_MISES_PLASTICITY || MOHR_COULOMB_PLASTICITY || DRUCKER_PRAGER_PLASTICITY || COLLINS_PLASTICITY || COLLINS_PLASTICITY_SIMPLE)
# error LOW_DENSITY_WEAKENING only works in combination with either VON_MISES_PLASTICITY, MOHR_COULOMB_PLASTICITY, DRUCKER_PRAGER_PLASTICITY, COLLINS_PLASTICITY, or COLLINS_PLASTICITY_SIMPLE.
#endif

#if COLLINS_PLASTICITY && LOW_DENSITY_WEAKENING && !FRAGMENTATION
# error You want to use COLLINS_PLASTICITY together with LOW_DENSITY_WEAKENING, but without FRAGMENTATION. Makes no sense since LOW_DENSITY_WEAKENING only affects the damaged yield curve (its cohesion).
#endif


// checks for fragmentation model
#if FRAGMENTATION && !SOLID
# error turn SOLID on when using FRAGMENTATION
#endif

#if DAMAGE_ACTS_ON_S && !FRAGMENTATION
# error You set DAMAGE_ACTS_ON_S but not FRAGMENTATION in parameter.h. Not working...
#endif

#if MOHR_COULOMB_PLASTICITY && FRAGMENTATION
# error MOHR_COULOMB_PLASTICITY is intended for granular-like materials and does not make sense together with FRAGMENTATION, does it? (Its negative-pressure cap may inhibit flaw activation for example, and additional stress reduction by damage would be ambiguous as well...)
#endif

#if COLLINS_PLASTICITY_SIMPLE && FRAGMENTATION
# error COLLINS_PLASTICITY_SIMPLE does not make sense together with FRAGMENTATION, does it? (Its negative-pressure cap may inhibit flaw activation for example, and additional stress reduction by damage would be ambiguous as well...) Use the regular COLLINS_PLASTICITY instead?!
#endif


// With AVERAGE_KERNELS the pair support is max(h_i, h_j) (SML_PAIR_SUPPORT in tree.h): reducing h_i does not
// remove partners with a larger sml, so nearNeighbourSearch_modify_sml cannot bring the number of interactions
// below MAX_NUM_INTERACTIONS by reducing h_i.
#if AVERAGE_KERNELS && DEAL_WITH_TOO_MANY_INTERACTIONS
# error DEAL_WITH_TOO_MANY_INTERACTIONS does not work with AVERAGE_KERNELS. Set AVERAGE_KERNELS to 0.
#endif

// checks for variable sml
#if VARIABLE_SML
# if FIXED_NOI && INTEGRATE_SML
#  error use VARIABLE_SML only with FIXED_NOI or INTEGRATE_SML, not both
# endif
# if !(FIXED_NOI || INTEGRATE_SML)
#  error choose either one of FIXED_NOI or INTEGRATE_SML in combination with VARIABLE_SML
# endif
#endif


// misc checks
#if SYMMETRIC_STRESSTENSOR && !SOLID
# error turn SOLID on when using SYMMETRIC_STRESSTENSOR
#endif

#if SHAKURA_SUNYAEV_ALPHA && CONSTANT_KINEMATIC_VISCOSITY
# error choose only one viscosity model
#endif

#if NAVIER_STOKES
# if !SHAKURA_SUNYAEV_ALPHA && !CONSTANT_KINEMATIC_VISCOSITY
#  error set either SHAKURA_SUNYAEV_ALPHA or CONSTANT_KINEMATIC_VISCOSITY
# endif
#endif

#if REMOVAL_LOG && !GRAVITATING_POINT_MASSES
# error REMOVAL_LOG needs GRAVITATING_POINT_MASSES.
#endif

#if REMOVAL_LOG && PARTICLE_ACCRETION
# error REMOVAL_LOG cannot be combined with PARTICLE_ACCRETION.
#endif

#if DIM == 1 && PARTICLE_ACCRETION
# error Particle accretion only if DIM > 1.
#endif

#if USE_BSPLINE_KERNEL && USE_WENDLAND_KERNEL
# error specifiy only one kernel
#endif

#if ARTIFICIAL_STRESS && !SOLID
# error turn off ARTIFICIAL_STRESS when running hydro sims
#endif

#if STRESS_PALPHA_POROSITY && !PALPHA_POROSITY
# error You set STRESS_PALPHA_POROSITY but not PALPHA_POROSITY in parameter.h.
#endif

#if PALPHA_RETURN_MAPPING && !PALPHA_POROSITY
# error You set PALPHA_RETURN_MAPPING but not PALPHA_POROSITY in parameter.h.
#endif

#if EPSALPHA_POROSITY && !defined(EPSALPHA_ELASTIC_RELOADING)
# warning EPSALPHA_ELASTIC_RELOADING is not defined in parameter.h, the old eps-alpha model (alpha integrated, no compaction history) is used. Add 'define EPSALPHA_ELASTIC_RELOADING 1' (see include/parameter.h).
#endif

#if EPSALPHA_POROSITY && SOLID && !STRESS_EPSALPHA_POROSITY
# warning EPSALPHA_POROSITY with SOLID but STRESS_EPSALPHA_POROSITY 0 (or not defined): the deviatoric stress and the plasticity do not see the distention.
#endif

#if PALPHA_RETURN_MAPPING && !PALPHA_ELASTIC_RELOADING
# error PALPHA_RETURN_MAPPING requires PALPHA_ELASTIC_RELOADING 1 in parameter.h.
#endif

#if INVISCID_SPH && !ARTIFICIAL_VISCOSITY
# error INVISCID_SPH controls the alpha of the artificial viscosity and requires ARTIFICIAL_VISCOSITY.
#endif

#if INVISCID_SPH && BALSARA_SWITCH
# error INVISCID_SPH has its own limiter for shear flows, do not combine it with BALSARA_SWITCH.
#endif

// defaults for parameter.h files from before the parameters of INVISCID_SPH
#if INVISCID_SPH
# ifndef INVISCID_SPH_ALPHA_MIN
#  define INVISCID_SPH_ALPHA_MIN 0.0
# endif
# ifndef INVISCID_SPH_DECAY_L
#  define INVISCID_SPH_DECAY_L 0.05
# endif
# ifndef INVISCID_SPH_START_ALPHA_MIN
#  define INVISCID_SPH_START_ALPHA_MIN 0
# endif
#endif

// defaults for parameter.h files from before GRAVITY_QUADRUPOLE and GRAVITY_OPEN_SOFTENED_NODES, both are also
// used outside of #if (miluph.cu)
#ifndef GRAVITY_QUADRUPOLE
# define GRAVITY_QUADRUPOLE 0
#endif
#ifndef GRAVITY_OPEN_SOFTENED_NODES
# define GRAVITY_OPEN_SOFTENED_NODES 0
#endif

#if (MORE_OUTPUT || MORE_ANEOS_OUTPUT) && !HDF5IO
# error You need to set HDF5IO if you want MORE_OUTPUT or MORE_ANEOS_OUTPUT in parameter.h.
#endif


#endif
