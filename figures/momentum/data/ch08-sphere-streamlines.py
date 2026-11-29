#!/usr/bin/env python3
"""
Chapter 8 (stream function & vorticity) -- data generator.  Pure Python (stdlib only).

Creeping (Stokes) flow past a fixed sphere of radius R, fluid approaching in +z with
speed v_inf (BSL Example 4.2-1, BSL sign convention of Table 4.2-1):

    psi / (v_inf R^2) = -1/2 sin^2(theta) [ rho^2 - (3/2) rho + (1/2)/rho ],   rho = r/R.

A streamline psi = -c v_inf R^2 (c > 0) therefore satisfies

    g(rho) = rho^2 - 1.5 rho + 0.5/rho = 2c / sin^2(theta).

g(1) = g'(1) = 0 and g'' > 0, so g increases monotonically for rho >= 1 and the root
is found by bisection for every theta.  Far upstream the streamline lies at the
distance x_inf = sqrt(2c) R from the axis (uniform flow: psi -> -1/2 v_inf x^2).

Output (same folder as this script):
  ch08-sphere-streamlines.dat   columns:  x  z   (in units of R)
      each streamline is written from upstream (theta = pi, bottom) to downstream
      (theta = 0, top), first the half x > 0, then its mirror image x < 0;
      curves are separated by a row 'nan nan' (pgfplots: unbounded coords=jump).
"""
import math
import os

XMAX, ZMAX = 3.6, 4.4          # plotting window (|x| <= XMAX, |z| <= ZMAX), units of R
X_INF = [0.3, 0.6, 0.95, 1.35, 1.8, 2.3, 2.85, 3.4]   # upstream distances from the axis


def g(rho):
    return rho * rho - 1.5 * rho + 0.5 / rho


def solve_rho(target, rho_max=20.0):
    """root of g(rho) = target on [1, rho_max]; None if outside."""
    if g(rho_max) < target:
        return None
    lo, hi = 1.0, rho_max
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if g(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def streamline(c, n=700):
    pts = []
    for k in range(1, n):
        theta = math.pi * (1.0 - k / n)          # from pi (upstream) to 0 (downstream)
        s2 = math.sin(theta) ** 2
        rho = solve_rho(2.0 * c / s2)
        if rho is None:
            continue
        x, z = rho * math.sin(theta), rho * math.cos(theta)
        if x <= XMAX + 0.05 and abs(z) <= ZMAX + 0.05:
            pts.append((x, z))
    return pts


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "ch08-sphere-streamlines.dat")
    with open(out, "w") as f:
        f.write("x z\n")
        for xi in X_INF:
            c = 0.5 * xi * xi
            pts = streamline(c)
            for sign in (1.0, -1.0):
                for x, z in pts:
                    f.write("%.5f %.5f\n" % (sign * x, z))
                f.write("nan nan\n")
    # a few numbers quoted in the chapter
    print("equatorial gap rho-1 of the streamline x_inf=0.3: %.3f"
          % (solve_rho(2 * 0.5 * 0.3 ** 2) - 1.0))
    for rho in (2.0, 5.0, 10.0):
        print("rho=%4.1f  v_z/v_inf at equator: Stokes %.4f   potential %.4f"
              % (rho, 1 - 0.75 / rho - 0.25 / rho ** 3, 1 + 0.5 / rho ** 3))
    print("written", out)


if __name__ == "__main__":
    main()
