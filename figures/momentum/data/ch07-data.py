#!/usr/bin/env python3
"""
Data for the figures of chapter 7 (unsteady viscous flows).  Pure standard library.

Writes, next to this script:
  ch07-couette.dat  start-up of plane Couette flow (BSL Eq. 4.1-40)
                    phi(eta,tau) = (1-eta) - sum_n (2/(n pi)) exp(-n^2 pi^2 tau) sin(n pi eta)
                    + the short-time (semi-infinite) approximation erfc(eta / (2 sqrt(tau)))
  ch07-tube.dat     start-up of pressure-driven flow in a tube (BSL Problem 4D.2)
                    phi(xi,tau) = (1-xi^2) - 8 sum_n J0(a_n xi) / (a_n^3 J1(a_n)) exp(-a_n^2 tau)
                    phi = v_z / (dP R^2 / 4 mu L),  tau = nu t / R^2,  a_n = zeros of J0
  ch07-bessel.dat   J0(x), J1(x) on 0 <= x <= 14

Bessel functions: J_n(x) = (1/pi) int_0^pi cos(n th - x sin th) dth, evaluated with the
trapezoidal rule (spectrally accurate for this periodic integrand), cross-checked against
the power series for small x.  Zeros of J0 by bisection around McMahon's estimate (n-1/4)pi.

Run:  python3 ch07-data.py
"""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------- Bessel functions
def besselj(n, x):
    """J_n(x) for integer n >= 0 from the integral representation (trapezoidal rule)."""
    N = int(abs(x)) + 80
    h = math.pi / N
    s = 0.5 * (1.0 + math.cos(n * math.pi))          # endpoints th = 0 and th = pi
    for k in range(1, N):
        th = k * h
        s += math.cos(n * th - x * math.sin(th))
    return s * h / math.pi


def besselj_series(n, x, kmax=80):
    """Power series, used only as a check for moderate x."""
    s, term = 0.0, (x / 2) ** n / math.factorial(n)
    for k in range(kmax):
        s += term
        term *= -(x / 2) ** 2 / ((k + 1) * (k + 1 + n))
    return s


def j0_zero(m):
    """m-th positive zero of J0 (bisection, 60 halvings)."""
    guess = (m - 0.25) * math.pi
    a, b = guess - 0.45, guess + 0.45
    fa = besselj(0, a)
    for _ in range(60):
        c = 0.5 * (a + b)
        fc = besselj(0, c)
        if fa * fc <= 0:
            b = c
        else:
            a, fa = c, fc
    return 0.5 * (a + b)


# ----------------------------------------------------------------- plane Couette start-up
def couette(eta, tau, nmax=2000):
    if tau == math.inf:
        return 1.0 - eta
    s = 0.0
    for n in range(1, nmax + 1):
        e = math.exp(-(n * math.pi) ** 2 * tau)
        if e < 1e-17:
            break
        s += 2.0 / (n * math.pi) * e * math.sin(n * math.pi * eta)
    return (1.0 - eta) - s


# ----------------------------------------------------------------- main
def main():
    # self-checks of the Bessel routine
    for x in (0.5, 2.0, 5.0, 10.0):
        for n in (0, 1, 2):
            assert abs(besselj(n, x) - besselj_series(n, x)) < 1e-12, (n, x)
    zeros = [j0_zero(m) for m in range(1, 81)]
    for z, ref in zip(zeros, (2.404825557695773, 5.520078110286311, 8.653727912911013,
                              11.79153443901428, 14.93091770848779)):
        assert abs(z - ref) < 1e-10, (z, ref)

    # ---- Couette: eta from 0 to 1
    taus = [("t005", 0.005), ("t02", 0.02), ("t05", 0.05), ("t1", 0.1),
            ("t2", 0.2), ("t4", 0.4), ("tinf", math.inf)]
    etas = [i / 200 for i in range(201)]
    with open(os.path.join(HERE, "ch07-couette.dat"), "w") as f:
        f.write("# start-up of plane Couette flow, phi = v_x/V0 vs eta = y/b; columns tXX: tau = 0.XX\n")
        f.write("# e05, e2: short-time approximation erfc(eta/(2 sqrt tau)) at tau = 0.05 and 0.2\n")
        f.write("eta " + " ".join(name for name, _ in taus) + " e05 e2\n")
        for eta in etas:
            row = [eta] + [couette(eta, tau) for _, tau in taus]
            row += [math.erfc(eta / (2 * math.sqrt(0.05))), math.erfc(eta / (2 * math.sqrt(0.2)))]
            f.write(" ".join(f"{v:.6f}" for v in row) + "\n")

    # check: tau -> 0 gives 0 inside, and the series agrees with erfc at tiny tau
    assert abs(couette(0.5, 1e-4)) < 1e-6
    assert abs(couette(0.05, 0.001) - math.erfc(0.05 / (2 * math.sqrt(0.001)))) < 1e-6

    # ---- tube: xi from -1 to 1
    nterms = 80
    coef = [8.0 / (a ** 3 * besselj(1, a)) for a in zeros[:nterms]]
    ttaus = [("t02", 0.02), ("t05", 0.05), ("t1", 0.1), ("t2", 0.2),
             ("t4", 0.4), ("t8", 0.8), ("tinf", math.inf)]
    xis = [i / 100 for i in range(-100, 101)]
    j0tab = {xi: [besselj(0, a * abs(xi)) for a in zeros[:nterms]] for xi in xis}

    def tube(xi, tau):
        if tau == math.inf:
            return 1.0 - xi * xi
        s = sum(c * j * math.exp(-a * a * tau)
                for c, j, a in zip(coef, j0tab[xi], zeros[:nterms]))
        return (1.0 - xi * xi) - s

    assert max(abs(tube(xi, 0.0)) for xi in xis[1:-1]) < 2e-3      # IC recovered by the series
    with open(os.path.join(HERE, "ch07-tube.dat"), "w") as f:
        f.write("# start-up of tube flow, phi = v_z/(dP R^2/4 mu L) vs xi = r/R; columns tXX: tau = nu t/R^2 = 0.XX\n")
        f.write("xi " + " ".join(name for name, _ in ttaus) + "\n")
        for xi in xis:
            row = [xi] + [tube(xi, tau) for _, tau in ttaus]
            f.write(" ".join(f"{v:.6f}" for v in row) + "\n")

    # ---- Bessel functions for the refresher figure
    with open(os.path.join(HERE, "ch07-bessel.dat"), "w") as f:
        f.write("x J0 J1\n")
        for i in range(0, 281):
            x = i * 0.05
            f.write(f"{x:.3f} {besselj(0, x):.6f} {besselj(1, x):.6f}\n")

    # ---- numbers quoted in the text
    print("zeros of J0, J1(a_n), 8/(a^3 J1):")
    for a in zeros[:5]:
        print(f"  {a:.4f}  {besselj(1, a):+.4f}  {8 / (a ** 3 * besselj(1, a)):+.4f}")
    print("centre-line 99% time (first term):", math.log(100 * coef[0]) / zeros[0] ** 2)
    print("Couette 1% (max deviation, first term):", math.log(200 / math.pi) / math.pi ** 2)
    print("Couette 1% (flow rate, first term):", math.log(800 / math.pi ** 2) / math.pi ** 2)
    for tau in (0.3, 0.42, 0.4208):
        dev = max(abs(couette(e, tau) - (1 - e)) for e in etas)
        print(f"  tau={tau}: max |phi - phi_inf| = {dev:.5f}")
    for tau in (0.7, 0.814, 0.82):
        print(f"  tube tau={tau}: phi(0) = {tube(0.0, tau):.5f}")


if __name__ == "__main__":
    main()
