#!/usr/bin/env python3
"""Piston protocol of the cycle test (mode cycle of initial_conditions.py, boundary condition patched in by build.sh).

The two pistons move with the speed V towards the sample or away from it, such that the strain of a uniformly
compressed sample, eps_s = ln(l/l_0) with the half length l of the sample, runs through the target strains TARGETS
one after the other. One segment (eps_a -> eps_b) takes (l_0 (exp(eps_a) - exp(eps_b)))/V in time, positive for
compression. Shared by initial_conditions.py (duration), compare.py (analytical eps_s(t)) and build.sh (C code).

    ./protocol.py --c        prints the C definitions that build.sh inserts into src/boundary.cu
    ./protocol.py            prints the segments
"""
import argparse
import math

# eps_s = 0 -> -0.30 (compaction from alpha_0 to alpha_cc(-0.30)), three times unloading to -0.27 (P = 0 at
# eps = ln(alpha_cc(-0.30)/alpha_0) = -0.27) and reloading to -0.30, then compaction to -0.40
TARGETS = [0.0, -0.30, -0.27, -0.30, -0.27, -0.30, -0.27, -0.30, -0.40]
V = 1.0         # piston speed [m/s]
L0 = 5e-3       # initial half length of the sample [m]


def segments(v=V, l0=L0):
    """list of (t_start, t_end, sign) with sign = +1 for a piston moving towards the sample"""
    t, out = 0.0, []
    for a, b in zip(TARGETS[:-1], TARGETS[1:]):
        dt = l0 * abs(math.exp(a) - math.exp(b)) / v
        out.append((t, t + dt, 1.0 if b < a else -1.0))
        t += dt
    return out


def t_end(v=V, l0=L0):
    return segments(v, l0)[-1][1]


def strain(t, v=V, l0=L0):
    """eps_s(t) = ln(l/l_0) of the uniformly compressed sample"""
    d = 0.0           # displacement of a piston towards the sample
    for t0, t1, s in segments(v, l0):
        d += s * v * (min(t, t1) - t0) if t > t0 else 0.0
    return math.log(1.0 - d / l0)


def c_code(v=V, l0=L0):
    seg = segments(v, l0)
    lines = ["#define PISTON_NSEG %d" % len(seg), "#define PISTON_V %.17g" % v,
             "__device__ static const double piston_tend[PISTON_NSEG] = {%s};" % ", ".join("%.17g" % s[1] for s in seg),
             "__device__ static const double piston_sign[PISTON_NSEG] = {%s};" % ", ".join("%g" % s[2] for s in seg)]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--c", action="store_true", help="print the C definitions")
    a = ap.parse_args()
    if a.c:
        print(c_code(), end="")
    else:
        for (t0, t1, s), (ea, eb) in zip(segments(), zip(TARGETS[:-1], TARGETS[1:])):
            print("t = %.6f ... %.6f ms: eps_s %+.2f -> %+.2f (%s)" % (1e3 * t0, 1e3 * t1, ea, eb,
                                                                       "compression" if s > 0 else "unloading"))
        print("t_end = %.6f ms" % (1e3 * t_end()))
