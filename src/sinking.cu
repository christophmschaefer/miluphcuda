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
 * You should have received a copy of the GNU General Public License;
 * along with miluphcuda.  If not, see <http://www.gnu.org/licenses/>.
 *
 */

#include "timeintegration.h"
#include "parameter.h"
#include "miluph.h"
#include "pressure.h"
#include "config_parameter.h"

// T.M 2026-10-14: start 
#if PARTICLE_ACCRETION && UPDATE_SINK_VALUES
/* // T.M 2026-10: "accretion sheet" -- fixes a race condition in UpdateSinkValues.
* Before: every GPU thread that accreted a particle wrote into the point mass directly; thousands
* of threads did this at once and overwrote each other, so most accreted mass/momentum was lost.
* Now: ParticleSinking only writes the particle onto a numbered line of this sheet (atomicAdd gives
* every thread its own line), and ProcessAccretionSheet replays UpdateSinkValues line by line.*/
__device__ int accretionCount;       // number of filled lines this step
__device__ int *accretionParticle;   // line k -> index of the accreted particle
__device__ int *accretionSink;       // line k -> index of the point mass it was accreted onto
#endif // T.M 2026-10-14: end


#if PARTICLE_ACCRETION
#if UPDATE_SINK_VALUES
//function adds to sink: mass and velocity (angular momentum, linear momentum) of the accreted particle and calculate the new position of sink (COM)
__device__ void UpdateSinkValues(int sink_num, int particle_id) 
{
    // T.M 2026-10-15: start
    // T.M 2026-10: the COM merge below conserves mass and linear momentum but drops the particle's
    // angular momentum relative to the sink. Keep it in the sink's spin:
    //   dS = mu * (x_p - X) x (v_p - V),   mu = M m / (M + m)
    // Must be evaluated BEFORE X, V and M are updated. Exact for this merge, for any coordinate origin.
    {
        double M  = pointmass.m[sink_num];
        double mp = p.m[particle_id];
        double mu = M * mp / (M + mp);
        double rx = p.x[particle_id]  - pointmass.x[sink_num];
        double ry = p.y[particle_id]  - pointmass.y[sink_num];
        double ux = p.vx[particle_id] - pointmass.vx[sink_num];
        double uy = p.vy[particle_id] - pointmass.vy[sink_num];
    #if DIM == 3
            double rz = p.z[particle_id]  - pointmass.z[sink_num];
            double uz = p.vz[particle_id] - pointmass.vz[sink_num];
            pointmass.spinx[sink_num] += mu * (ry*uz - rz*uy);
            pointmass.spiny[sink_num] += mu * (rz*ux - rx*uz);
    #endif
            pointmass.spinz[sink_num] += mu * (rx*uy - ry*ux);
        }
        // T.M 2026-10: complete the designers' "v_accreted" output (it writes vx0/vy0/vz0): store the
        // particle's velocity at the moment of accretion (boundary.cu zeroes it at the next step)
        p.vx0[particle_id] = p.vx[particle_id];
        p.vy0[particle_id] = p.vy[particle_id];
    #if DIM == 3
        p.vz0[particle_id] = p.vz[particle_id];
    #endif
    // T.M 2026-10-15: end
    //COM - position - velocity
    pointmass.x[sink_num] = (pointmass.m[sink_num]*pointmass.x[sink_num] + p.m[particle_id]*p.x[particle_id]) / (pointmass.m[sink_num] + p.m[particle_id]);
    pointmass.y[sink_num] = (pointmass.m[sink_num]*pointmass.y[sink_num] + p.m[particle_id]*p.y[particle_id]) / (pointmass.m[sink_num] + p.m[particle_id]);

    pointmass.vx[sink_num] = (p.m[particle_id]*p.vx[particle_id] + pointmass.m[sink_num]*pointmass.vx[sink_num]) / (p.m[particle_id] + pointmass.m[sink_num]);
    pointmass.vy[sink_num] = (p.m[particle_id]*p.vy[particle_id] + pointmass.m[sink_num]*pointmass.vy[sink_num]) / (p.m[particle_id] + pointmass.m[sink_num]);

#if DIM == 3
    pointmass.z[sink_num] = (pointmass.m[sink_num]*pointmass.z[sink_num] + p.m[particle_id]*p.z[particle_id]) / (pointmass.m[sink_num] + p.m[particle_id]);
    
    pointmass.vz[sink_num] = (p.m[particle_id]*p.vz[particle_id] + pointmass.m[sink_num]*pointmass.vz[sink_num]) / (p.m[particle_id] + pointmass.m[sink_num]);

#endif //DIM == 3

    pointmass.m[sink_num] += p.m[particle_id];
}
#endif //UPDATE_SINK_VALUES



//function checks if particle is to be accreted on sink particle
__global__ void ParticleSinking()
{
	register int i, inc, n;
	double vel_esc, vel, dist_0, dist_1, distance, h, h_circ, r_x, r_y, r_z, v_x, v_y, v_z, h_x, h_y, h_z;
	inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += inc) {

        //look for a particle with material type = -2 and reset it to material type = -1 if it is bound to sink particle
        if (p_rhs.materialId[i] == EOS_TYPE_ACCRETED) {

            //distance between particle and each sink and particle velocity
#if DIM == 2
            dist_0 = sqrt( (pointmass.x[0] - p.x[i])*(pointmass.x[0] - p.x[i]) + (pointmass.y[0] - p.y[i])*(pointmass.y[0] - p.y[i]) );
	        dist_1 = sqrt( (pointmass.x[1] - p.x[i])*(pointmass.x[1] - p.x[i]) + (pointmass.y[1] - p.y[i])*(pointmass.y[1] - p.y[i]) );

            vel = sqrt(p.vx[i]*p.vx[i] + p.vy[i]*p.vy[i]);
#endif //end DIM == 2

#if DIM == 3
            dist_0 = sqrt( (pointmass.x[0] - p.x[i])*(pointmass.x[0] - p.x[i]) + (pointmass.y[0] - p.y[i])*(pointmass.y[0] - p.y[i]) + (pointmass.z[0] - p.z[i])*(pointmass.z[0] - p.z[i]) );
	        //dist_1 = sqrt( (pointmass.x[1] - p.x[i])*(pointmass.x[1] - p.x[i]) + (pointmass.y[1] - p.y[i])*(pointmass.y[1] - p.y[i]) + (pointmass.z[1] - p.z[i])*(pointmass.z[1] - p.z[i]) );
            // T.M 2026-10-14: start
            dist_1 = 1e300;   // T.M 2026-10: no second point mass -> never chosen (avoids reading pointmass.x[1] out of bounds)
            if (numPointmasses > 1) {
	            dist_1 = sqrt( (pointmass.x[1] - p.x[i])*(pointmass.x[1] - p.x[i]) + (pointmass.y[1] - p.y[i])*(pointmass.y[1] - p.y[i]) + (pointmass.z[1] - p.z[i])*(pointmass.z[1] - p.z[i]) );
            }// T.M 2026-10-14: end


            vel = sqrt(p.vx[i]*p.vx[i] + p.vy[i]*p.vy[i] + p.vz[i]*p.vz[i]);
#endif //end DIM == 3

	    	if (dist_0 < dist_1) {
		        n = 0;
                distance = dist_0;
			}
		    else {
			    n = 1;
                distance = dist_1;
		    }

    	    //escape velocity at r_acc(rmin)
	        vel_esc = sqrt(2. * gravConst * pointmass.m[n] / distance);
                  
            //specific angular momentum of each particle about the sink particle
	    	r_x = pointmass.x[n] - p.x[i];
            r_y = pointmass.y[n] - p.y[i];

            v_x = pointmass.vx[n] - p.vx[i];
            v_y = pointmass.vy[n] - p.vy[i];

            h_z = r_x*v_y - r_y*v_x;

#if DIM == 2
            h = sqrt(h_z*h_z);
#endif //DIM ==2

#if DIM == 3
            r_z = pointmass.z[n] - p.z[i];

            v_z = pointmass.vz[n] - p.vz[i];

            h_x = r_y*v_z - r_z*v_y;
            h_y = r_z*v_x - r_x*v_z;
            h = sqrt(h_x*h_x + h_y*h_y + h_z*h_z);
#endif //DIM == 3

            //specific angular momentum to form circular orbit at semi-major axis
            h_circ = sqrt(gravConst * pointmass.m[n] * distance);

		    //check if particle is to be accreted (bound) to sink: particle velocity < escape velocity && specific angular momentum of particle < angular momentum to form circular orbit
		    if (vel < vel_esc && h < h_circ) {
// T.M 2026-10-14: start
/*#if UPDATE_SINK_VALUES
			    UpdateSinkValues(n, i);
#endif //UPDATE_SINK_VALUES*/
#if UPDATE_SINK_VALUES
                // T.M: do NOT touch the point mass here (race) -- write the particle onto the sheet instead
                int line = atomicAdd(&accretionCount, 1);   // reserve my own line number
                accretionParticle[line] = i;                // which particle
                accretionSink[line] = n;                    // onto which point mass
#endif //UPDATE_SINK_VALUES // T.M 2026-10-14: end

			    p_rhs.materialId[i] = EOS_TYPE_IGNORE;
			} 
            else {
            //particle is not accreted, particle material set to inital one
                p_rhs.materialId[i] = p_rhs.materialId0[i];                       
            }
		}
	}
}
#endif //PARTICLE_ACCRETION

// T.M 2026-10-14: start
#if PARTICLE_ACCRETION && UPDATE_SINK_VALUES
// T.M: launched with ONE thread -> the point mass is updated strictly one particle after the other,
// exactly the way UpdateSinkValues was written to be used.
__global__ void ProcessAccretionSheet(void)
{
    for (int k = 0; k < accretionCount; k++) {
        UpdateSinkValues(accretionSink[k], accretionParticle[k]);
    }
    accretionCount = 0;   // clean sheet for the next step
}

// T.M: host (CPU) side -- allocate the sheet once with room for every particle, free it at the end
static int *sheetParticle_d = NULL, *sheetSink_d = NULL;   // CPU copies of the GPU pointers, for freeing

void initAccretionSheet(int maxParticles)
{
    int zero = 0;
    cudaVerify(cudaMalloc((void**)&sheetParticle_d, maxParticles*sizeof(int)));
    cudaVerify(cudaMalloc((void**)&sheetSink_d, maxParticles*sizeof(int)));
    cudaVerify(cudaMemcpyToSymbol(accretionParticle, &sheetParticle_d, sizeof(int*)));
    cudaVerify(cudaMemcpyToSymbol(accretionSink, &sheetSink_d, sizeof(int*)));
    cudaVerify(cudaMemcpyToSymbol(accretionCount, &zero, sizeof(int)));
}

void freeAccretionSheet(void)
{
    cudaVerify(cudaFree(sheetParticle_d));
    cudaVerify(cudaFree(sheetSink_d));
}
#endif// T.M 2026-10-14: end
