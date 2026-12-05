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

#include "gravity.h"
#include "tree.h"
#include "config_parameter.h"
#include "timeintegration.h"
#include "parameter.h"
#include "miluph.h"
#include "pressure.h"

extern __device__ volatile double radius;

#if GRAVITATING_POINT_MASSES && REMOVAL_LOG
/* log of SPH particles removed by a gravitating point mass (r < rmin: reason 1, r > rmax: reason 2) */
struct RemovalRecord {
    double t;               /* time at the end of the step after which the particle was inside rmin/outside rmax */
    double m;
    double dx[3];           /* position relative to the point mass */
    double dv[3];           /* velocity relative to the point mass */
    int id;                 /* particle index = line in the input file */
    int material;           /* material ID before removal */
    int pointmass;
    int reason;
};
__device__ struct RemovalRecord *removalLogD;
__device__ unsigned int removalLogCountD;
static struct RemovalRecord *removalLog_device = NULL;
static struct RemovalRecord *removalLog_host = NULL;

/* on the accepted state of a step, p_rhs and pointmass_rhs, see remove_particles_at_point_masses() */
__device__ void log_removal(int i, int j, int reason, double t)
{
    unsigned int k = atomicAdd(&removalLogCountD, 1u);
    if (k >= REMOVAL_LOG_MAX)
        return;         /* counted, but not stored; flush_removal_log() reports the loss */
    struct RemovalRecord *rec = &removalLogD[k];
    rec->t = t;
    rec->m = p_rhs.m[i];
    rec->dx[0] = p_rhs.x[i] - pointmass_rhs.x[j];
    rec->dv[0] = p_rhs.vx[i] - pointmass_rhs.vx[j];
    rec->dx[1] = rec->dx[2] = rec->dv[1] = rec->dv[2] = 0.0;
#if DIM > 1
    rec->dx[1] = p_rhs.y[i] - pointmass_rhs.y[j];
    rec->dv[1] = p_rhs.vy[i] - pointmass_rhs.vy[j];
#if DIM > 2
    rec->dx[2] = p_rhs.z[i] - pointmass_rhs.z[j];
    rec->dv[2] = p_rhs.vz[i] - pointmass_rhs.vz[j];
#endif
#endif
    rec->id = i;
    rec->material = p_rhs.materialId[i];
    rec->pointmass = j;
    rec->reason = reason;
}
#endif
extern __device__ int blockCount;

// add acceleration due to gravity to particle acceleration
__global__ void addoldselfgravity()
{
	int i;

	for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
        p.ax[i] += p.g_ax[i];
#if DIM > 1
        p.ay[i] += p.g_ay[i];
#if DIM > 2
        p.az[i] += p.g_az[i];
#endif
#endif
    }
}



#if GRAVITATING_POINT_MASSES
// launches the kernel to calculate the gravitational force from the particles on the pointmasses if required
void backreaction_from_disk_to_point_masses(int calculate_nbody)
{
    int n = 0;
    // value for the time being
    const int h_blocksize = 256;
    double *g_x, *g_y, *g_z;

    // check flag if we use the coupled heun_rk4 integrator
    // if so, return
    if (!calculate_nbody) {
        return;
    }

    cudaMalloc((void **) &g_x, h_blocksize*sizeof(double));
    cudaMalloc((void **) &g_y, h_blocksize*sizeof(double));
    cudaMalloc((void **) &g_z, h_blocksize*sizeof(double));


    for (n = 0; n < numberOfPointmasses; n++) {

        if (!pointmass_host.feels_particles[n]) {
            continue;
        }
#if DEBUG_GRAVITY
        fprintf(stdout, "Calculating force from particles on star/planet no. %d\n", n);
#endif
        cudaVerifyKernel((particles_gravitational_feedback<<<h_blocksize, NUM_THREADS_REDUCTION>>>(n, g_x, g_y, g_z)));
        cudaVerify(cudaDeviceSynchronize());

    }


    cudaFree(g_x);
    cudaFree(g_y);
    cudaFree(g_z);
}


__device__ void get_acceleration_by_particle(int n, double *ax, double *ay, double *az, int i)
{
    // do some more magic here
    int d;
    double r = 0.0;
    double rrr;
    double smlcubed;
    double dr[DIM];

    dr[0] = pointmass.x[n] - p.x[i];
#if DIM > 1
    dr[1] = pointmass.y[n] - p.y[i];
#if DIM > 2
    dr[2] = pointmass.z[n] - p.z[i];
#endif
#endif
    for (d = 0; d < DIM; d++) {
        r += dr[d]*dr[d];
    }
    r = sqrt(r);
    rrr = r*r*r;
    smlcubed = p.h[i]*p.h[i]*p.h[i];
    if (rrr < smlcubed) {
        rrr = smlcubed;
    }
    if (r < pointmass.rmax[n]) {
        *ax = -gravConst * p.m[i] * dr[0]/(rrr);
#if DIM > 1
        *ay = -gravConst * p.m[i] * dr[1]/(rrr);
#if DIM > 2
        *az = -gravConst * p.m[i] * dr[2]/(rrr);
#endif
#endif
    } else {
        *ax = 0.0;
        *ay = 0.0;
        *az = 0.0;
    }
}



__global__ void particles_gravitational_feedback(int n, double *g_ax, double *g_ay, double *g_az)
{
    int idx, inc;
    int i;
    int tid;
    int j, k, m;
    volatile double local_ax, local_ay, local_az;
    double ax, ay, az;
    __shared__ double sh_ax[NUM_THREADS_REDUCTION];
    __shared__ double sh_ay[NUM_THREADS_REDUCTION];
    __shared__ double sh_az[NUM_THREADS_REDUCTION];

    tid = threadIdx.x;
    idx = threadIdx.x + blockIdx.x * blockDim.x;
    inc = blockDim.x * gridDim.x;
    local_ax = local_ay = local_az = 0.0;
    for (i = idx; i < numParticles; i += inc) {
        if (p_rhs.materialId[i] == EOS_TYPE_IGNORE) {
            continue;
        }
        ax = ay = az = 0.0;
        get_acceleration_by_particle(n, &ax, &ay, &az, i);
        local_ax += ax;
#if DIM > 1
        local_ay += ay;
#if DIM > 2
        local_az += az;
#endif
#endif
    }
    sh_ax[tid] = local_ax;
#if DIM > 1
    sh_ay[tid] = local_ay;
#if DIM > 2
    sh_az[tid] = local_az;
#endif
#endif
    for (j = NUM_THREADS_REDUCTION/2; j > 0; j>>=1) {
        __syncthreads();
        if (tid < j) {
            sh_ax[tid] = local_ax = sh_ax[tid+j] + local_ax;
#if DIM > 1
            sh_ay[tid] = local_ay = sh_ay[tid+j] + local_ay;
#if DIM > 2
            sh_az[tid] = local_az = sh_az[tid+j] + local_az;
#endif
#endif
        }
    }
    // write block result to global memory
    ax = 0;
    ay = 0;
    az = 0;
    // only first thread in each block
    if (tid == 0) {
        k = blockIdx.x;
        g_ax[k] = local_ax;
#if DIM > 1
        g_ay[k] = local_ay;
#if DIM > 2
        g_az[k] = local_az;
#endif
#endif
        m = gridDim.x-1;
        if (m == atomicInc((unsigned int *) &blockCount, m)) {
            // last block, combine all results
            for (j = 0; j <= m; j++) {
                ax += g_ax[j];
#if DIM > 1
                ay += g_ay[j];
#if DIM > 2
                az += g_az[j];
#endif
#endif
            }
            // set the accels and remember the feedback values in extra variables
            pointmass.ax[n] += ax;
            pointmass.feedback_ax[n] = ax;
#if DIM > 1
            pointmass.ay[n] += ay;
            pointmass.feedback_ay[n] = ay;
#if DIM > 2
            pointmass.az[n] += az;
            pointmass.feedback_az[n] = az;
#endif
#endif    
#if DEBUG_GRAVITY
            printf("id:%d ax=%e ay=%e az=%e\n", n, ax, ay, az);
#endif
            blockCount = 0;
        }
    }

}


// adds the acceleration due to the point masses
__global__ void gravitation_from_point_masses(int calculate_nbody)
{
    int i, inc;
    int j;
    int d;
    double r;
    double rrr;
    double dr[DIM];
    inc = blockDim.x * gridDim.x;
    // loop for point masses
    if (calculate_nbody) {
        for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numPointmasses; i += inc) {
            for (j = 0; j < numPointmasses; j++) {
                if (i == j) continue;
                r = 0.0;
                dr[0] = pointmass.x[j] - pointmass.x[i];
    #if DIM > 1
                dr[1] = pointmass.y[j] - pointmass.y[i];
    #if DIM > 2
                dr[2] = pointmass.z[j] - pointmass.z[i];
    #endif
    #endif
                for (d = 0; d < DIM; d++) {
                    r += dr[d]*dr[d];
                }
                r = sqrt(r);
                rrr = r*r*r;
                pointmass.ax[i] += gravConst * pointmass.m[j] * dr[0]/(rrr);
    #if DIM > 1
                pointmass.ay[i] += gravConst * pointmass.m[j] * dr[1]/(rrr);
    #if DIM > 2
                pointmass.az[i] += gravConst * pointmass.m[j] * dr[2]/(rrr);
    #endif
    #endif
            }
        }
    } // if calculate_nbody


    // loop over all particles
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numRealParticles; i += inc) {
        if (p_rhs.materialId[i] == EOS_TYPE_IGNORE || matEOS[p_rhs.materialId[i]] == EOS_TYPE_IGNORE) {
            continue;
        }

        double smlcubed;
        for (j = 0; j < numPointmasses; j++) {
            r = 0.0;

            dr[0] = pointmass.x[j] - p.x[i];
#if DIM > 1
            dr[1] = pointmass.y[j] - p.y[i];
#if DIM > 2
            dr[2] = pointmass.z[j] - p.z[i];
#endif
#endif
            for (d = 0; d < DIM; d++) {
                r += dr[d]*dr[d];
            }
            r = sqrt(r);
            rrr = r*r*r;
	        smlcubed = p.h[i]*p.h[i]*p.h[i];
	        if (rrr < smlcubed) {
	    	    rrr = smlcubed;
	        }
            /* outside rmax no force; the particle is removed after the step, see
               remove_particles_at_point_masses() */
            if (r < pointmass.rmax[j]) {
                p.ax[i] += gravConst * pointmass.m[j] * dr[0]/(rrr);
#if DIM > 1
                p.ay[i] += gravConst * pointmass.m[j] * dr[1]/(rrr);
#if DIM > 2
                p.az[i] += gravConst * pointmass.m[j] * dr[2]/(rrr);
#endif
#endif
            }
        }
    }
}



/* Removal of SPH particles by the point masses: outside rmax (EOS_TYPE_IGNORE) and inside rmin (EOS_TYPE_IGNORE, or
   EOS_TYPE_ACCRETED with PARTICLE_ACCRETION). Called by afterIntegrationStep() on the accepted state of each step
   (p_rhs, pointmass_rhs; t is the time at the end of the step), so that all rhs of a step see the same particles. */
__global__ void remove_particles_at_point_masses(double t)
{
    int i, inc;
    int j;
    int d;
    double r;
    double dr[DIM];

    inc = blockDim.x * gridDim.x;
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numRealParticles; i += inc) {
        if (p_rhs.materialId[i] < 0 || matEOS[p_rhs.materialId[i]] == EOS_TYPE_IGNORE) {
            continue;
        }
        for (j = 0; j < numPointmasses; j++) {
            dr[0] = pointmass_rhs.x[j] - p_rhs.x[i];
#if DIM > 1
            dr[1] = pointmass_rhs.y[j] - p_rhs.y[i];
#if DIM > 2
            dr[2] = pointmass_rhs.z[j] - p_rhs.z[i];
#endif
#endif
            r = 0.0;
            for (d = 0; d < DIM; d++) {
                r += dr[d]*dr[d];
            }
            r = sqrt(r);
            if (r >= pointmass_rhs.rmax[j]) {
#if REMOVAL_LOG
                if (p_rhs.materialId[i] != EOS_TYPE_IGNORE)
                    log_removal(i, j, 2, t);
#endif
                p_rhs.materialId[i] = EOS_TYPE_IGNORE;
            }
            if (r < pointmass_rhs.rmin[j]) {
#if PARTICLE_ACCRETION
                p_rhs.materialId[i] = EOS_TYPE_ACCRETED;
#else
#if REMOVAL_LOG
                if (p_rhs.materialId[i] != EOS_TYPE_IGNORE)
                    log_removal(i, j, 1, t);
#endif
                p_rhs.materialId[i] = EOS_TYPE_IGNORE;
#endif  // PARTICLE_ACCRETION
            }
        }
    }
}
#endif //GRAVITATING_POINT_MASSES

// compute self gravity using N**2 algorithm
__global__ void direct_selfgravity()
{
    int i, inc;
    int j;
    int d;
    double a_grav[DIM];
    double dist;
    double f;
    double dx[DIM];
    double sml;

    inc = blockDim.x * gridDim.x;
    // loop over all particles
    for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numRealParticles; i += inc) {
        for (d = 0; d < DIM; d++) {
            a_grav[d] = 0.0;
        }
        sml = p.h[i];
        if (p_rhs.materialId[i] == EOS_TYPE_IGNORE || matEOS[p_rhs.materialId[i]] == EOS_TYPE_IGNORE) {
            continue;
        }

        // loop over all other particles
        for (j = 0; j < numRealParticles; j++) {
            if (i == j)
                continue;

            dist = 0.0;
            dx[0] = p.x[i] - p.x[j];
#if DIM > 1
            dx[1] = p.y[i] - p.y[j];
#if DIM > 2
            dx[2] = p.z[i] - p.z[j];
#endif
#endif
            for (d = 0; d < DIM; d++) {
                dist += dx[d]*dx[d];
            }
            dist = sqrt(dist);
		    f = gravConst * p.m[j]; // / (distance*distance*distance);
		    f /= dist > sml ? (dist*dist*dist) : (sml*sml*sml);
            for (d = 0; d < DIM; d++) {
                a_grav[d] -= f*dx[d];
            }
        }

		p.ax[i] += a_grav[0];
		p.g_ax[i] = a_grav[0];
#if DIM > 1
		p.ay[i] += a_grav[1];
		p.g_ay[i] = a_grav[1];
#if DIM == 3
		p.az[i] += a_grav[2];
		p.g_az[i] = a_grav[2];
#endif
#endif

    }
}

// compute self gravity using the tree
__global__ void selfgravity()
{
	int i, child, nodeIndex, childNumber, depth;
	double px, ax, dx, f, distance;
#if DIM > 1
    double py, ay, dy;
#endif
	int currentNodeIndex[MAXDEPTH];
	int currentChildNumber[MAXDEPTH];
#if DIM == 3
	double pz, az, dz;
#endif
	double sml;
    double thetasq = theta*theta;
#if GRAVITY_QUADRUPOLE
    int c;
    double q[NUM_QUADRUPOLE_COMPONENTS];
    double qdx, rqr, rinv2, rinv5;
#if DIM > 1
    double qdy;
#if DIM == 3
    double qdz;
#endif
#endif
#endif

	// squared edge length of the nodes at each depth
	__shared__ volatile double cellsize[MAXDEPTH];
#if GRAVITY_OPEN_SOFTENED_NODES
	// half of the space diagonal of the nodes at each depth
	__shared__ volatile double cellhalfdiag[MAXDEPTH];
#endif
	if (0 == threadIdx.x) {
		cellsize[0] = 4.0 * radius * radius;
		for (i = 1; i < MAXDEPTH; i++) {
			cellsize[i] = cellsize[i - 1] * 0.25;
		}
#if GRAVITY_OPEN_SOFTENED_NODES
		for (i = 0; i < MAXDEPTH; i++) {
			cellhalfdiag[i] = 0.5 * sqrt(DIM * cellsize[i]);
		}
#endif
	}

	__syncthreads();

	for (i = threadIdx.x + blockIdx.x * blockDim.x; i < numParticles; i += blockDim.x * gridDim.x) {
		px = p.x[i];
#if DIM > 1
		py = p.y[i];
#if DIM == 3
		pz = p.z[i];
#endif
#endif
        p.g_ax[i] = 0.0;
#if DIM > 1
        p.g_ay[i] = 0.0;
#endif
        sml = p.h[i];
		ax = 0.0;
#if DIM > 1
		ay = 0.0;
#if DIM == 3
		az = 0.0;
        p.g_az[i] = 0.0;
#endif
#endif

		// start at root
		depth = 1;
		currentNodeIndex[depth] = numNodes - 1;
		currentChildNumber[depth] = 0;

		do {
			childNumber = currentChildNumber[depth];
			nodeIndex = currentNodeIndex[depth];

			while(childNumber < numChildren) {
				do {
					child = childList[childListIndex(nodeIndex, childNumber)];
					childNumber++;
				} while(child == EMPTY && childNumber < numChildren);
				if (child != EMPTY && child != i) { // dont do selfgravity with yourself!
					dx = p.x[child] - px;
					distance = dx*dx;
#if DIM > 1
					dy = p.y[child] - py;
					distance += dy*dy;
#endif
#if DIM == 3
					dz = p.z[child] - pz;
					distance += dz*dz;
#endif
					// if child is leaf or far away
					//if (child < numParticles || distance * theta > cellsize[depth]) {
					if (child < numParticles || (distance * thetasq > cellsize[depth]
#if GRAVITY_OPEN_SOFTENED_NODES
                            && distance > (sml + cellhalfdiag[depth]) * (sml + cellhalfdiag[depth])
#endif
                            )) {
						distance = sqrt(distance);
                        //distance += 1e10;
						f = gravConst * p.m[child]; // / (distance*distance*distance);
						f /= distance > sml ? (distance*distance*distance) : (sml*sml*sml);
           //             f = 0.0;
						ax += f*dx;
#if DIM > 1
						ay += f*dy;
#if DIM == 3
						az += f*dz;
#endif
#endif
#if GRAVITY_QUADRUPOLE
                        // quadrupole term of an inner node, a = G/r^5 (5/2 (r.Q.r)/r^2 r - Q.r) with r = (dx, dy, dz)
                        if (child >= numParticles && distance > sml) {
                            for (c = 0; c < NUM_QUADRUPOLE_COMPONENTS; c++)
                                q[c] = nodeQuadrupole[QUADRUPOLE_INDEX(child, c)];
#if DIM == 1
                            qdx = q[0]*dx;
                            rqr = dx*qdx;
#elif DIM == 2
                            qdx = q[0]*dx + q[1]*dy;
                            qdy = q[1]*dx + q[2]*dy;
                            rqr = dx*qdx + dy*qdy;
#else
                            qdx = q[0]*dx + q[1]*dy + q[2]*dz;
                            qdy = q[1]*dx + q[3]*dy + q[4]*dz;
                            qdz = q[2]*dx + q[4]*dy + q[5]*dz;
                            rqr = dx*qdx + dy*qdy + dz*qdz;
#endif
                            rinv2 = 1.0 / (distance*distance);
                            rinv5 = gravConst * rinv2*rinv2 / distance;
                            f = 2.5 * rqr * rinv2;
                            ax += rinv5 * (f*dx - qdx);
#if DIM > 1
                            ay += rinv5 * (f*dy - qdy);
#if DIM == 3
                            az += rinv5 * (f*dz - qdz);
#endif
#endif
                        }
#endif
					} else {
						// put child on stack
						currentChildNumber[depth] = childNumber;
						currentNodeIndex[depth] = nodeIndex;
						depth++;
                        if (depth == MAXDEPTH) {
                            printf("\n\nMAXDEPTH reached in selfgravity... this is not good.\n\n");
                            assert(depth < MAXDEPTH);
                        }
						childNumber = 0;
						nodeIndex = child;
					}
				}
			}
			depth--;
		} while(depth > 0);



		p.ax[i] += ax;
		p.g_ax[i] = ax;
#if DIM > 1
		p.ay[i] += ay;
		p.g_ay[i] = ay;
#if DIM == 3
		p.az[i] += az;
		p.g_az[i] = az;
#endif
#endif
		/* reference position and leaf size at the time gravity was computed,
		 * used by measureTreeChange() to decide when gravity has to be recomputed */
		p_rhs.g_x[i] = px;
#if DIM > 1
		p_rhs.g_y[i] = py;
#if DIM == 3
		p_rhs.g_z[i] = pz;
#endif
#endif
		f = pow(0.5, p.depth[i]) * radius;
		p_rhs.g_local_cellsize[i] = f*f;
	}
}


#if GRAVITATING_POINT_MASSES && REMOVAL_LOG
#define REMOVAL_LOG_FILE "removed_particles.txt"

/* allocate the log on the device; called once before the time integration */
void init_removal_log(void)
{
    unsigned int zero = 0;
    FILE *f;

    cudaVerify(cudaMalloc((void **) &removalLog_device, REMOVAL_LOG_MAX * sizeof(struct RemovalRecord)));
    cudaVerify(cudaMemcpyToSymbol(removalLogD, &removalLog_device, sizeof(struct RemovalRecord *)));
    cudaVerify(cudaMemcpyToSymbol(removalLogCountD, &zero, sizeof(unsigned int)));
    removalLog_host = (struct RemovalRecord *) malloc(REMOVAL_LOG_MAX * sizeof(struct RemovalRecord));
    assert(removalLog_host != NULL);
    /* append across restarts, header only for a new file */
    f = fopen(REMOVAL_LOG_FILE, "r");
    if (f == NULL) {
        f = fopen(REMOVAL_LOG_FILE, "w");
        if (f == NULL) {
            fprintf(stderr, "Error: cannot create %s\n", REMOVAL_LOG_FILE);
            exit(1);
        }
        fprintf(f, "# SPH particles removed by gravitating point masses (REMOVAL_LOG)\n"
                   "# reason 1: r < rmin (e.g. accreted), reason 2: r > rmax (escaped)\n"
                   "# id = particle index (line in the input file, starting at 0); material = material ID before removal\n"
                   "# position and velocity relative to the point mass, SI units of the simulation\n"
                   "# time id material pointmass reason mass dx dy dz dvx dvy dvz\n");
    }
    fclose(f);
    fprintf(stdout, "REMOVAL_LOG: removed particles are written to %s (max. %d entries between two outputs)\n",
            REMOVAL_LOG_FILE, REMOVAL_LOG_MAX);
}

/* append the entries since the last call to the log file; called at every output and at the end */
void flush_removal_log(void)
{
    unsigned int count, zero = 0, n, k;
    FILE *f;

    if (removalLog_device == NULL)
        return;
    cudaVerify(cudaDeviceSynchronize());
    cudaVerify(cudaMemcpyFromSymbol(&count, removalLogCountD, sizeof(unsigned int)));
    if (count == 0)
        return;
    n = count < REMOVAL_LOG_MAX ? count : REMOVAL_LOG_MAX;
    cudaVerify(cudaMemcpy(removalLog_host, removalLog_device, n * sizeof(struct RemovalRecord), cudaMemcpyDeviceToHost));
    cudaVerify(cudaMemcpyToSymbol(removalLogCountD, &zero, sizeof(unsigned int)));
    f = fopen(REMOVAL_LOG_FILE, "a");
    if (f == NULL) {
        fprintf(stderr, "Error: cannot open %s, %u removal log entries lost\n", REMOVAL_LOG_FILE, n);
        return;
    }
    for (k = 0; k < n; k++) {
        struct RemovalRecord *r = &removalLog_host[k];
        fprintf(f, "%.10e %d %d %d %d %.8e %.10e %.10e %.10e %.10e %.10e %.10e\n", r->t, r->id, r->material,
                r->pointmass, r->reason, r->m, r->dx[0], r->dx[1], r->dx[2], r->dv[0], r->dv[1], r->dv[2]);
    }
    fclose(f);
    if (count > n)
        fprintf(stderr, "WARNING: REMOVAL_LOG_MAX = %d too small, %u removal log entries lost; "
                        "increase REMOVAL_LOG_MAX or write outputs more often\n", REMOVAL_LOG_MAX, count - n);
}

void free_removal_log(void)
{
    flush_removal_log();
    if (removalLog_device != NULL)
        cudaVerify(cudaFree(removalLog_device));
    free(removalLog_host);
    removalLog_device = NULL;
    removalLog_host = NULL;
}
#endif
