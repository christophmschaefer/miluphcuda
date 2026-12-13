#!/usr/bin/env python

import numpy as np
import matplotlib.pyplot as plt

"""
generate initial input sph particle distribution for colliding rings testcase
see Monaghan SPH without a tensile instability, journal of computational physics 2000
and James Gray's PhD thesis


Christoph, 2019-10-02
"""

speed = 0.059
rmin = 3.0
rmax = 4.0
offset = 5.0

dx = 0.075
density = 1.0


mass = dx**2 * density
outputf = open("rings.0000", 'w')

x = []
y = []
# lattice symmetric about the centre of the left ring (-offset, 0); the right ring is its mirror image (x -> -x),
# so that the setup is mirror symmetric; particles are written in pairs (left, mirrored right)
n = int(np.ceil(rmax/dx)) + 1
for k in range(-n, n+1):
    for l in range(-n, n+1):
        i = k*dx
        j = l*dx
        r = np.sqrt(i**2 + j**2)
        if r >= rmin and r <= rmax:
            xl = i - offset
            x.append(xl)
            y.append(j)
            x.append(-xl)
            y.append(j)
            print("%.17e %.17e %e 0.0 %e %e 0 0.0 0.0 0.0 0.0" % (xl, j, speed, mass, density), file=outputf)
            print("%.17e %.17e %e 0.0 %e %e 0 0.0 0.0 0.0 0.0" % (-xl, j, -speed, mass, density), file=outputf)


outputf.close()

fig, ax = plt.subplots()

ax.scatter(x, y, s=1, c='r')
ax.set_xlim(-10,10)
ax.set_ylim(-10,10)
ax.set_xlabel("x-coordinate")
ax.set_ylabel("y-coordinate")
plt.grid()
ax.set_aspect('equal')
fig.savefig("rings_initial.png")
