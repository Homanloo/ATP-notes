#!/usr/bin/env python3
"""
Chapter 10 (boundary-layer theory) -- data generator.  Pure Python (stdlib only).

Solves, by RK4 + shooting on f''(0):

  (1) Blasius equation in BSL form (BSL Ex. 4.4-2, Deen Eq. 8.4-12)
          f''' + f f'' = 0,   f(0) = f'(0) = 0,   f'(inf) = 1,
          eta = y * sqrt(v_inf / (2 nu x)),   v_x / v_inf = f'(eta)
      The "engineering" variable xi = y * sqrt(v_inf / (nu x)) = sqrt(2) * eta
      is written as well (the form f''' + (1/2) f f'' = 0 with f''(0) = 0.332).

  (2) Falkner-Skan equation (wedge flow, BSL Ex. 4.4-3, Deen Eq. 8.4-30)
          f''' + f f'' + beta (1 - f'^2) = 0,  same boundary conditions,
          eta = y * sqrt((m+1) v_e(x) / (2 nu x)),  v_e = c x^m,  beta = 2m/(m+1).

Outputs (in the same folder as this script):
  ch10-blasius.dat       columns: eta  xi  f  fp  fpp      (fp = v_x/v_inf)
  ch10-falkner-skan.dat  columns: eta  fp(beta=1)  fp(0.5)  fp(0)  fp(-0.14)  fp(-0.1988)
and prints the characteristic numbers quoted in the chapter.
"""
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def rhs(state, beta):
    f, fp, fpp = state
    return (fp, fpp, -f * fpp - beta * (1.0 - fp * fp))


def integrate(s, beta, eta_max, h, keep=False):
    """RK4 from eta=0 with f''(0)=s. Returns final state (or the whole path)."""
    y = (0.0, 0.0, s)
    path = [(0.0,) + y] if keep else None
    n = int(round(eta_max / h))
    for i in range(n):
        k1 = rhs(y, beta)
        y2 = tuple(y[j] + 0.5 * h * k1[j] for j in range(3))
        k2 = rhs(y2, beta)
        y3 = tuple(y[j] + 0.5 * h * k2[j] for j in range(3))
        k3 = rhs(y3, beta)
        y4 = tuple(y[j] + h * k3[j] for j in range(3))
        k4 = rhs(y4, beta)
        y = tuple(y[j] + h / 6.0 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(3))
        if keep:
            path.append(((i + 1) * h,) + y)
        if abs(y[1]) > 10.0:          # solution has blown up: stop early, sign is all we need
            break
    return path if keep else y


def classify(s, beta, eta_max, h):
    """+1 if f''(0)=s is too large (f' overshoots 1), -1 if too small
    (f' turns back, i.e. f''<0, before reaching 1); else sign of f'(eta_max)-1."""
    y = (0.0, 0.0, s)
    n = int(round(eta_max / h))
    for i in range(n):
        k1 = rhs(y, beta)
        y2 = tuple(y[j] + 0.5 * h * k1[j] for j in range(3))
        k2 = rhs(y2, beta)
        y3 = tuple(y[j] + 0.5 * h * k2[j] for j in range(3))
        k3 = rhs(y3, beta)
        y4 = tuple(y[j] + h * k3[j] for j in range(3))
        k4 = rhs(y4, beta)
        y = tuple(y[j] + h / 6.0 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j]) for j in range(3))
        if y[1] > 1.0:
            return +1
        if y[2] < 0.0:
            return -1
    return +1 if y[1] > 1.0 else -1


def shoot(beta, lo, hi, eta_max=10.0, h=0.01, tol=1e-11):
    """Bisection on s=f''(0) (upper-branch solution: 0 < f' < 1, f'' > 0)."""
    if not (classify(lo, beta, eta_max, h) < 0 < classify(hi, beta, eta_max, h)):
        raise ValueError("bad bracket for beta=%g" % beta)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if classify(mid, beta, eta_max, h) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def trapz(xs, ys):
    return sum(0.5 * (xs[i + 1] - xs[i]) * (ys[i + 1] + ys[i]) for i in range(len(xs) - 1))


# ---------------------------------------------------------------- Blasius
H = 0.005
ETA_MAX = 8.0
s_bl = shoot(0.0, 0.1, 1.0, eta_max=ETA_MAX, h=H)
path = integrate(s_bl, 0.0, ETA_MAX, H, keep=True)
eta = [p[0] for p in path]
fp = [p[2] for p in path]

# eta where f' = 0.99 (linear interpolation)
eta99 = None
for i in range(len(fp) - 1):
    if fp[i] < 0.99 <= fp[i + 1]:
        eta99 = eta[i] + (0.99 - fp[i]) * (eta[i + 1] - eta[i]) / (fp[i + 1] - fp[i])
        break
dstar = trapz(eta, [1 - u for u in fp])            # in units of sqrt(2 nu x / v_inf)
theta = trapz(eta, [u * (1 - u) for u in fp])
eta_minus_f = path[-1][0] - path[-1][1]           # -> v_y(inf) = sqrt(nu v_inf/(2x)) * (eta - f)

r2 = math.sqrt(2.0)
print("Blasius (BSL form):  f''(0) = %.5f" % s_bl)
print("  same in xi-form    F''(0) = f''(0)/sqrt(2) = %.5f" % (s_bl / r2))
print("  delta_99 :  eta = %.3f   ->  xi = y sqrt(v/(nu x)) = %.3f" % (eta99, eta99 * r2))
print("  delta*   :  %.4f x/sqrt(Re_x)" % (dstar * r2))
print("  theta    :  %.4f x/sqrt(Re_x)" % (theta * r2))
print("  H = delta*/theta = %.3f" % (dstar / theta))
print("  v_y(inf)/v_inf = %.4f / sqrt(Re_x)" % (eta_minus_f / r2))
print("  local C_f  = %.4f / sqrt(Re_x),  mean C_f = %.4f / sqrt(Re_L)" % (r2 * s_bl, 2 * r2 * s_bl))

with open(os.path.join(HERE, "ch10-blasius.dat"), "w") as fh:
    fh.write("# Blasius solution  f'''+f f''=0  (BSL form), RK4 h=%g, f''(0)=%.6f\n" % (H, s_bl))
    fh.write("# eta = y sqrt(v_inf/(2 nu x)),  xi = sqrt(2) eta = y sqrt(v_inf/(nu x)),  fp = v_x/v_inf\n")
    fh.write("eta xi f fp fpp\n")
    for k, p in enumerate(path):
        if k % 10 == 0 and p[0] <= 6.0 + 1e-9:
            fh.write("%.3f %.4f %.6f %.6f %.6f\n" % (p[0], p[0] * r2, p[1], p[2], p[3]))

# ------------------------------------------- approximate (integral-method) profiles
print("\nIntegral method, flat plate:  delta, C_f, delta*, theta  (coefficients of x/sqrt(Re_x) or 1/sqrt(Re_x))")
profiles = {
    "linear  z": (lambda z: z, 1.0),
    "quadr 2z-z^2": (lambda z: 2 * z - z * z, 2.0),
    "cubic 3z/2-z^3/2": (lambda z: 1.5 * z - 0.5 * z ** 3, 1.5),
    "sine sin(pi z/2)": (lambda z: math.sin(0.5 * math.pi * z), 0.5 * math.pi),
}
zs = [i / 2000.0 for i in range(2001)]
for name, (phi, a) in profiles.items():
    alpha = trapz(zs, [phi(z) * (1 - phi(z)) for z in zs])
    bstar = trapz(zs, [1 - phi(z) for z in zs])
    d = math.sqrt(2 * a / alpha)
    print("  %-18s delta=%.3f  C_f=%.3f  delta*=%.3f  theta=%.3f" % (name, d, math.sqrt(2 * a * alpha), bstar * d, alpha * d))

# ---------------------------------------------------------------- Falkner-Skan
betas = [1.0, 0.5, 0.0, -0.14, -0.1988]
FS_ETA = 7.0
FS_H = 0.005
cols = []
print("\nFalkner-Skan:")
for b in betas:
    s = shoot(b, -0.05, 2.0, eta_max=FS_ETA, h=FS_H)
    print("  beta = %7.4f   m = %7.4f   f''(0) = %.4f" % (b, b / (2 - b), s))
    p = integrate(s, b, FS_ETA, FS_H, keep=True)
    cols.append([q[2] for q in p])
with open(os.path.join(HERE, "ch10-falkner-skan.dat"), "w") as fh:
    fh.write("# Falkner-Skan  f'''+f f''+beta(1-f'^2)=0, eta = y sqrt((m+1) v_e/(2 nu x)), columns = f' = v_x/v_e\n")
    fh.write("eta b1 b05 b0 bm014 bm01988\n")
    n = min(len(c) for c in cols)
    for k in range(0, n, 10):
        eta_k = k * FS_H
        if eta_k > 5.0 + 1e-9:
            break
        fh.write("%.3f " % eta_k + " ".join("%.5f" % c[k] for c in cols) + "\n")
