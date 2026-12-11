#!/usr/bin/env python3
"""Logdos of the two-dimensional Ising model (square lattice, J = 1).

Finite size: the exact number g_k of configurations of the L x L torus with
the energy E = -2N + 4k, N = L^2, from Kaufman's partition function
[Phys. Rev. 76, 1232 (1949)], as in Beale [Phys. Rev. Lett. 76, 78 (1996)].
P(w) = sum_k g_k w^k = w^{N/2} Z, w = exp(-4K), is a polynomial of degree N.
It is evaluated on the unit circle in fixed-point integer arithmetic and
inverted by a discrete Fourier transform; the result is rounded to integers
and verified (distance to the integers, sum rule, lowest levels, symmetry).

Infinite size: Onsager's solution gives u(T), f(T) and c(T); the logdos is
the parametric curve (u, (u - f)/T), and its curvature is -1/(T^2 c).

Only the standard library is used.
Output, in results/: fig_ising2d.tex (TikZ pictures read by thermo_dos.tex) and
fig_ising2d_L<L>.txt (the exact g_k, one per line).

usage: fig_ising2d.py [L ...]      (default: 16 32 64; L even)
"""
import os
import sys
import math
from multiprocessing import Pool

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")  # data and generated figures

# ------------------------------------------------- fixed-point complex numbers
P = 0   # number of fractional bits, set by exact_g


class C:
    __slots__ = ("re", "im")

    def __init__(self, re, im=0):
        self.re, self.im = re, im

    def __add__(self, o):
        return C(self.re + o.re, self.im + o.im)

    def __sub__(self, o):
        return C(self.re - o.re, self.im - o.im)

    def __mul__(self, o):
        if isinstance(o, int):
            return C(self.re * o, self.im * o)
        a, b, c, d = self.re, self.im, o.re, o.im
        ac, bd = a * c, b * d
        return C((ac - bd) >> P, ((a + b) * (c + d) - ac - bd) >> P)

    def conj(self):
        return C(self.re, -self.im)


def one():
    return C(1 << P, 0)


def fp_pi():
    """pi * 2^P by Machin's formula."""
    def atan_inv(q):
        x = (1 << (P + 32)) // q
        tot, k, q2 = x, 1, q * q
        while x:
            x //= q2
            k += 2
            tot += -(x // k) if (k // 2) % 2 else x // k
        return tot
    return (16 * atan_inv(5) - 4 * atan_inv(239)) >> 32


def fp_expi(num, den, PI):
    """exp(i pi num/den) as C, by the Taylor series after halving the angle."""
    halv = 0
    theta = PI * num // den
    while abs(theta) >> (P - 4):          # reduce to |theta| < 1/16
        theta >>= 1
        halv += 1
    z = one()
    term = one()
    k = 0
    it = C(0, theta)
    while abs(term.re) > 1 or abs(term.im) > 1:
        k += 1
        term = term * it
        term = C(int(term.re / k) if abs(term.re) < 2 else (abs(term.re) // k) * (1 if term.re > 0 else -1),
                 int(term.im / k) if abs(term.im) < 2 else (abs(term.im) // k) * (1 if term.im > 0 else -1))
        z = z + term
    for _ in range(halv):
        z = z * z
    return z


# ---------------------------------------------------------------- finite size
def poly_value(args):
    """P(w) 2^{N/2-n+1} at w = x^2, for the L x L torus."""
    xr, xi, L, cosr, p = args
    global P
    P = p
    n = m = L
    h = m // 2
    x = C(xr, xi)
    x2 = x * x
    o = one()
    a0 = (o + x2) * (o + x2)              # (1 + x^2)^2
    b0 = x * (o - x2) * 2                 # 2x(1 - x^2) = D'
    D2 = b0 * b0

    def tu(A):
        """t_h = D'^h T_h(A/D'), u_{h-1} = D'^{h-1} U_{h-1}(A/D')."""
        A2 = A * 2
        t0, t1 = o, A
        u0, u1 = o, A2
        for _ in range(h - 1):
            t0, t1 = t1, A2 * t1 - D2 * t0
            u0, u1 = u1, A2 * u1 - D2 * u0
        return t1, u0

    P1 = P2 = P3 = P4 = o
    for l in range(1, n):
        A = a0 - b0 * C(cosr[l], 0)       # A' = (1+x^2)^2 - 2 cos(theta_l) x(1-x^2)
        t, u = tu(A)
        if l % 2:
            P1 = P1 * t * t
            P2 = P2 * (A * A - D2) * u * u
        else:
            P3 = P3 * t * t
            P4 = P4 * (A * A - D2) * u * u
    xm, xp = o - x, o + x
    for A, S in ((a0 - b0, xm * xm - x2 * xp * xp),      # l = 0
                 (a0 + b0, xp * xp - x2 * xm * xm)):     # l = n
        t, u = tu(A)
        P3 = P3 * t
        P4 = P4 * S * u
    tot = P1 + P2 + P3 + P4
    return tot.re, tot.im


def fft(a, W, stride):
    n = len(a)
    if n == 1:
        return a
    even = fft(a[0::2], W, 2 * stride)
    odd = fft(a[1::2], W, 2 * stride)
    out = [None] * n
    for k in range(n // 2):
        tw = W[k * stride] * odd[k]
        out[k] = even[k] + tw
        out[k + n // 2] = even[k] - tw
    return out


def exact_g(L, here=None):
    global P
    N = L * L
    fn = os.path.join(here or RESULTS, f"fig_ising2d_L{L}.txt")
    if os.path.exists(fn):
        return [int(v) for v in open(fn).read().split()]
    P = int(2.6 * N) + 256
    PI = fp_pi()
    M = 1 << (N + 1).bit_length()
    en = fp_expi(1, L, PI)
    cosr, z = [1 << P], one()
    for _ in range(L):
        z = z * en
        cosr.append(z.re)                 # cos(pi l/n)
    om = fp_expi(1, M, PI)                # x_j = om^j, w_j = exp(2 pi i j/M)
    xs, z = [], one()
    for j in range(M // 2 + 1):
        xs.append((z.re, z.im, L, cosr, P))
        z = z * om
    with Pool() as pool:
        half = pool.map(poly_value, xs, chunksize=8)
    vals = [None] * M
    for j, (re, im) in enumerate(half):
        vals[j] = C(re, im)
        if 0 < j < M // 2:
            vals[M - j] = C(re, -im)      # real coefficients
    wtab, z = [], one()
    w1 = (om * om).conj()                 # exp(-2 pi i/M)
    for _ in range(M // 2):
        wtab.append(z)
        z = z * w1
    coef = fft(vals, wtab, 1)
    sh = P + (N // 2 - L + 1) + (M.bit_length() - 1)
    g = []
    tol = 1 << (sh - 40)
    for k in range(M):
        r = (coef[k].re + (1 << (sh - 1))) >> sh
        assert abs(coef[k].re - (r << sh)) < tol and abs(coef[k].im) < tol, (L, k)
        g.append(r)
    assert all(v == 0 for v in g[N + 1:])
    g = g[:N + 1]
    assert sum(g) == 2 ** N and g[0] == 2 and g[1] == 0 and g[2] == 2 * N
    assert g == g[::-1]
    open(fn, "w").write("\n".join(str(v) for v in g) + "\n")
    return g


# -------------------------------------------------------------- infinite size
def ellip_KE(kp):
    """Complete elliptic integrals K, E from the complementary modulus k'."""
    a, b = 1.0, kp
    c = math.sqrt(max(1 - kp * kp, 0.0))
    s, pw = 0.5 * c * c, 0.5
    for _ in range(40):
        if abs(a - b) <= 4e-16 * a:
            break
        a, b, c = 0.5 * (a + b), math.sqrt(a * b), 0.5 * (a - b)
        pw *= 2
        s += pw * c * c
    K = math.pi / (2 * a)
    return K, K * (1 - s)


def gauss_legendre(n):
    xs, ws = [], []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        xs.append(x)
        ws.append(2 / ((1 - x * x) * dp * dp))
    return xs, ws


GLX, GLW = gauss_legendre(24)


def onsager(K):
    """u, s, c (per site, J = 1) at the coupling K = 1/T."""
    sh, ch = math.sinh(2 * K), math.cosh(2 * K)
    kap = 2 * sh / ch ** 2
    kp = abs(1 - sh * sh) / ch ** 2       # sqrt(1 - kap^2)
    kpp = 2 * math.tanh(2 * K) ** 2 - 1
    K1, E1 = ellip_KE(kp)
    u = -(1 + 2 / math.pi * kpp * K1) / math.tanh(2 * K)
    # (1/pi) int_0^{pi/2} ln[(1 + sqrt(1 - kap^2 sin^2 phi))/2] dphi, phi = pi/2 - psi,
    # on intervals graded towards psi = 0, where the integrand varies on the scale k'
    integ, hi = 0.0, math.pi / 2
    for j in range(60):
        lo = hi / 2 if j < 59 else 0.0
        for x, w in zip(GLX, GLW):
            psi = 0.5 * (hi + lo) + 0.5 * (hi - lo) * x
            r = math.sqrt(kp * kp + (kap * math.sin(psi)) ** 2)
            integ += 0.5 * (hi - lo) * w * math.log(0.5 * (1 + r))
        hi = lo
    s = K * u + math.log(2 * ch) + integ / math.pi
    c = 2 / math.pi * (K / math.tanh(2 * K)) ** 2 * (
        2 * K1 - 2 * E1 - (1 - kpp) * (math.pi / 2 + kpp * K1))
    return u, s, c


KC = 0.5 * math.log(1 + math.sqrt(2))
EC = -math.sqrt(2)


def onsager_curve(npts=260, xmax=13.0):
    """(u, s, -s'') on both sides of K_c, dense near it: |K/K_c - 1| = 0.97 exp(-x)."""
    out = []
    for sgn in (+1, -1):                  # +1: K > K_c (low T, eps < eps_c)
        for i in range(npts):
            x = 0.02 + (xmax - 0.02) * i / (npts - 1)
            K = KC * (1 + sgn * 0.97 * math.exp(-x))
            u, s, c = onsager(K)
            out.append((u, s, K * K / c))
    # high and low temperatures beyond the range above
    for K in [KC * 0.03 * 0.75 ** i for i in range(30)] + [KC * (1.97 + 0.15 * i) for i in range(1, 40)]:
        u, s, c = onsager(K)
        out.append((u, s, K * K / c if c > 0 else float("inf")))
    out.sort()
    return out


# --------------------------------------------------------------------- figure
def coords(pts, fx, fy):
    return " ".join(f"({fx(x):.4f},{fy(y):.4f})" for x, y in pts)


def main():
    sizes = sorted(int(a) for a in sys.argv[1:]) or [16, 32, 64]
    data = {}
    for L in sizes:
        g = exact_g(L)
        N = L * L
        lg = [math.log(v) if v else None for v in g]
        acc, sL = 0, []
        for v in g:
            acc += v
            sL.append(math.log(acc) / N)   # logarithm of the level count per site
        eps = [-2 + 4 * k / N for k in range(N + 1)]
        curv = {k: -N * (lg[k + 1] - 2 * lg[k] + lg[k - 1]) / 16.0 for k in range(3, N - 2)}
        data[L] = (eps, sL, curv)

    ons = onsager_curve()
    sc = onsager(KC * (1 + 1e-10))[1]
    Tc = 1 / KC
    B = math.pi / 16
    for sgn in (-1, 1):
        cand = [(abs(u - EC), q) for u, s, q in ons if (u - EC) * sgn > 0]
        d, q = min(cand)
        print(f"side {sgn:+d}: |d eps| = {d:.2e}: -s'' ln(1/|d eps|) = {q*math.log(1/d):.4f}   (2B = {2*B:.4f})")
    print(f"eps_c = {EC:.6f}, s_c = {sc:.6f}, T_c = {Tc:.6f}, s(0) - ln 2 = {max(s for u, s, q in ons) - math.log(2):.2e}")

    Lsmall, Lmid, Lbig = sizes[0], sizes[-2] if len(sizes) > 1 else sizes[0], sizes[-1]
    o = []
    w = o.append
    w("% generated by fig_ising2d.py; do not edit")
    # ---- panel (a): logdos, eps in [-2, 0]
    ax, ay = 2.2, 4.6
    fx = lambda e: (e + 2) * ax
    fy = lambda v: v * ay
    w(r"\begin{tikzpicture}[>=Stealth,font=\small]")
    w(r"  \node[font=\normalsize] at (-0.85,3.75) {(a)};")
    w(r"  \draw[->] (-0.1,0) -- (4.8,0);")
    w(r"  \node[lbl] at (2.2,-0.8) {$\varepsilon/J$};")
    w(r"  \draw[->] (0,-0.1) -- (0,3.5) node[above]{$\sdos$};")
    for e in (-2, -1, 0):
        w(rf"  \draw ({fx(e):.3f},0.05) -- ({fx(e):.3f},-0.05) node[lbl,below]{{${e}$}};")
    for v in (0.2, 0.4, 0.6):
        w(rf"  \draw (0.05,{fy(v):.3f}) -- (-0.05,{fy(v):.3f}) node[lbl,left]{{${v}$}};")
    e1, e2 = -1.95, -0.72
    w(rf"  \draw[edge] ({fx(e1):.4f},{fy(sc+(e1-EC)/Tc):.4f}) -- ({fx(e2):.4f},{fy(sc+(e2-EC)/Tc):.4f});")
    pts = [(-2.0, 0.0)] + [(u, s) for u, s, q in ons if -2 < u < 0] + [(0.0, math.log(2))]
    w(r"  \draw[lds] plot coordinates {" + coords(pts, fx, fy) + "};")
    eps, sL, _ = data[Lbig]
    step = max(1, (len(eps) // 2) // 20)
    for k in range(2, len(eps) // 2 + 1, step):
        w(rf"  \draw[black,thin,fill=white] ({fx(eps[k]):.4f},{fy(sL[k]):.4f}) circle (0.9pt);")
    w(rf"  \draw[guide] ({fx(EC):.4f},0) -- ({fx(EC):.4f},{fy(sc):.4f});")
    w(rf"  \fill ({fx(EC):.4f},{fy(sc):.4f}) circle (1.6pt);")
    w(rf"  \node[lbl,below] at ({fx(EC):.4f},-0.32) {{$\varepsilon_c$}};")
    w(rf"  \node[lbl,anchor=south east] at ({fx(-1.1):.3f},{fy(sc+(-1.1-EC)/Tc)+0.12:.3f}) {{slope $1/T_c$}};")
    w(r"  \draw[lds] (2.6,0.95) -- (3.1,0.95) node[right,lbl]{$L=\infty$};")
    w(r"  \draw[black,thin,fill=white] (2.85,0.55) circle (0.9pt);")
    w(rf"  \node[right,lbl] at (3.1,0.55) {{$L={Lbig}$}};")
    w(r"\end{tikzpicture}\hfill")
    # ---- panel (b): curvature near eps_c
    bx, by = 5.9, 10.5
    e_lo, e_hi, qmax = -1.72, -0.98, 0.315
    fx = lambda e: (e - e_lo) * bx
    fy = lambda v: v * by
    w(r"\begin{tikzpicture}[>=Stealth,font=\small]")
    w(r"  \node[font=\normalsize] at (-0.85,3.75) {(b)};")
    w(r"  \draw[->] (-0.1,0) -- (4.8,0);")
    w(r"  \node[lbl] at (2.2,-0.8) {$\varepsilon/J$};")
    w(r"  \draw[->] (0,-0.1) -- (0,3.5) node[above,xshift=5mm]{$-J^{2}\sdos_{\varepsilon\varepsilon}$};")
    for e in (-1.6, -1.2):
        w(rf"  \draw ({fx(e):.3f},0.05) -- ({fx(e):.3f},-0.05) node[lbl,below]{{${e}$}};")
    for v in (0.1, 0.2, 0.3):
        w(rf"  \draw (0.05,{fy(v):.3f}) -- (-0.05,{fy(v):.3f}) node[lbl,left]{{${v}$}};")
    for L, sty in ((Lbig, "third"), (Lmid, "alt")):
        eps, _, curv = data[L]
        pts = [(eps[k], q) for k, q in sorted(curv.items()) if e_lo <= eps[k] <= e_hi and 0 <= q < qmax]
        w(rf"  \draw[{sty}] plot coordinates {{" + coords(pts, fx, fy) + "};")
    lo = [(u, q) for u, s, q in ons if e_lo <= u < EC and q < qmax]
    hi = [(u, q) for u, s, q in ons if EC < u <= e_hi and q < qmax]
    w(r"  \draw[lds] plot coordinates {" + coords(lo + [(EC, 0.0)] + hi, fx, fy) + "};")
    w(rf"  \node[lbl,below] at ({fx(EC):.4f},-0.32) {{$\varepsilon_c$}};")
    w(r"  \draw[lds] (2.9,3.25) -- (3.4,3.25) node[right,lbl]{$L=\infty$};")
    w(rf"  \draw[third] (2.9,2.9) -- (3.4,2.9) node[right,lbl]{{$L={Lbig}$}};")
    w(rf"  \draw[alt] (2.9,2.55) -- (3.4,2.55) node[right,lbl]{{$L={Lmid}$}};")
    w(r"\end{tikzpicture}\hfill")
    # ---- panel (c): inverse curvature against ln(1/|d eps|)
    xmax, ymax = 8.4, 22.0
    cx, cy = 4.5 / xmax, 3.4 / ymax
    fx = lambda x: x * cx
    fy = lambda v: v * cy
    w(r"\begin{tikzpicture}[>=Stealth,font=\small]")
    w(r"  \node[font=\normalsize] at (-0.85,3.75) {(c)};")
    w(r"  \draw[->] (-0.1,0) -- (4.8,0);")
    w(r"  \node[lbl] at (2.2,-0.8) {$\ln(J/|\delta\varepsilon|)$};")
    w(r"  \draw[->] (0,-0.1) -- (0,3.5) node[above,xshift=6mm]{$-1/J^{2}\sdos_{\varepsilon\varepsilon}$};")
    for x in (2, 4, 6, 8):
        w(rf"  \draw ({fx(x):.3f},0.05) -- ({fx(x):.3f},-0.05) node[lbl,below]{{${x}$}};")
    for v in (5, 10, 15, 20):
        w(rf"  \draw (0.05,{fy(v):.3f}) -- (-0.05,{fy(v):.3f}) node[lbl,left]{{${v}$}};")
    ends = {}
    for sgn, sty in ((+1, "lds"), (-1, "alt")):
        pts = sorted((math.log(1 / abs(u - EC)), 1 / q) for u, s, q in ons
                     if (u - EC) * sgn > 0 and q > 0)
        pts = [(x, y) for x, y in pts if 0 < x < xmax and y < ymax]
        w(rf"  \draw[{sty}] plot coordinates {{" + coords(pts, fx, fy) + "};")
        ends[sgn] = pts[-1]
    x0, y0 = ends[+1]
    xa, xb = 4.2, xmax
    off = -1.8
    w(rf"  \draw[guide,thick] ({fx(xa):.4f},{fy(y0+(xa-x0)/(2*B)+off):.4f}) -- ({fx(xb):.4f},{fy(y0+(xb-x0)/(2*B)+off):.4f});")
    w(rf"  \node[lbl,anchor=north west] at ({fx(6.0):.3f},{fy(y0+(6.0-x0)/(2*B)+off)-0.05:.3f}) {{slope $8/\pi$}};")
    w(r"  \draw[lds] (0.3,3.25) -- (0.8,3.25) node[right,lbl]{$\delta\varepsilon>0$};")
    w(r"  \draw[alt] (0.3,2.9) -- (0.8,2.9) node[right,lbl]{$\delta\varepsilon<0$};")
    w(r"\end{tikzpicture}")
    open(os.path.join(RESULTS, "fig_ising2d.tex"), "w").write("\n".join(o) + "\n")


if __name__ == "__main__":
    main()
