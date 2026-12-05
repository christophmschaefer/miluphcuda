# Dam break simulation simu

This is just a quick test to setup a dam break like simulation.
It uses simple boundary particles to model the wall and the floor. Additionally, the material parameters
for water have to be changed accordingly in <tt>material.cfg</tt>.

Handle with care, this requires still some tweaking if you want to compare the results to other dambreak models.

The test uses its own <tt>boundary.cu</tt>, a copy of <tt>src/boundary.cu</tt> of the code with the setup of the
dam break in <tt>BoundaryConditionsAfterRHS</tt>: the water (material 1) is accelerated by gravity (-9.81 in y), the
boundary particles (material 0) do not move. The two walls x = -0.095 and y = -0.095 at the top of the file
(between the boundary particles and the water) are only used with <tt>GHOST_BOUNDARIES</tt>, which is off in
<tt>parameter.h</tt>.

How to run it:
1. run <tt>initial_particles.py</tt> to create <tt>dam.0000</tt>
2. copy <tt>parameter.h</tt> to <tt>include/</tt> and <tt>boundary.cu</tt> to <tt>src/</tt> of miluphcuda, and recompile
3. copy the binary to this directory and start <tt>run.sh</tt>

To see the output, use the plot.py script.
