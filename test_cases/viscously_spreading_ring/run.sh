#!/bin/bash

# set path to CUDA libs [change if necessary]
export LD_LIBRARY_PATH=/usr/local/cuda/lib64/:$LD_LIBRARY_PATH

nice -19 ./miluphcuda -v -n 600 -H -t 1000 -f viscous_ring.0000 -m material_viscously_spreading_ring.cfg  > output.txt 
