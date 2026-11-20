#!/usr/bin/env python3
"""Lowest levels and logdos of single configurations of the Falicov-Kimball
model on the triangular lattice (hopping t_h = 1, L x L torus, V = L^2).

For a fixed configuration f of the localised particles the itinerant
fermions are independent, with the single-particle matrix K = K_0 + U F
(K_0 the hopping matrix, F = diag(f)). At the densities
(n_f, n_c) = (1/3, 2/3), with N_c = 2V/3 itinerant fermions:

- E_0[f](U)/V, the sum of the N_c lowest eigenvalues of K per site, for the
  configurations 'sqrt3' (one of the three sublattices occupied), 'stripe'
  (every third row), 'PS' (a strip of L/3 rows; phase separation) and
  NRAND random configurations; printed as a table (results/fig_fkm_e0_L<L>.txt);
- the logdos s_f(eps) of the family f at fixed N_c, parametric in T:
  eps = sum_k E_k n_k / V and s = sum_k h(n_k) / V, with the Fermi function
  n_k at the chemical potential that fixes sum_k n_k = N_c, and
  h(n) = -n ln n - (1-n) ln(1-n) (the Legendre transform of the free energy
  of independent fermions); written as TikZ coordinates to results/fig_fkm.tex.

usage: fig_fkm.py [L ...]   (default: 12 18 24; L a multiple of 3)
Requires numpy.
"""
import os
import sys
import numpy as np

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")  # data and generated figures
NRAND = 10
SEED = 1


def hopping(L):
    """Hopping matrix K_0 (t_h = 1) of the L x L triangular torus.
    Neighbours of (a, b): (a+-1, b), (a, b+-1), (a-+1, b+-1)."""
    V = L * L
    K = np.zeros((V, V))
    for a in range(L):
        for b in range(L):
            i = a + L * b
            for da, db in ((1, 0), (0, 1), (-1, 1)):
                j = (a + da) % L + L * ((b + db) % L)
                K[i, j] -= 1.0
                K[j, i] -= 1.0
    return K


def configurations(L, rng):
    V = L * L
    a = np.arange(V) % L
    b = np.arange(V) // L
    conf = {
        "sqrt3": ((a - b) % 3 == 0).astype(float),
        "stripe": (b % 3 == 0).astype(float),
        "PS": (b < L // 3).astype(float),
    }
    for r in range(NRAND):
        f = np.zeros(V)
        f[rng.choice(V, V // 3, replace=False)] = 1.0
        conf["rand%d" % r] = f
    for f in conf.values():
        assert int(f.sum()) == V // 3
    return conf


def logdos(E, Nc, V, temps):
    """Parametric logdos (eps(T), s(T)) of independent fermions at fixed Nc."""
    pts = []
    for T in temps:
        lo, hi = E[0] - 40.0, E[-1] + 40.0
        for _ in range(200):
            mu = 0.5 * (lo + hi)
            n = 0.5 * (1.0 - np.tanh(0.5 * (E - mu) / T))
            if n.sum() > Nc:
                hi = mu
            else:
                lo = mu
        n = 0.5 * (1.0 - np.tanh(0.5 * (E - mu) / T))
        n = np.clip(n, 1e-300, 1.0 - 1e-16)
        h = -(n * np.log(n) + (1.0 - n) * np.log1p(-n))
        pts.append(((E * n).sum() / V, h.sum() / V))
    return np.array(pts)


def table(L):
    V = L * L
    Nc = 2 * V // 3
    K = hopping(L)
    conf = configurations(L, np.random.default_rng(SEED))
    Us = np.linspace(0.0, 10.0, 41)
    rows = []
    for U in Us:
        e0 = {k: np.linalg.eigvalsh(K + U * np.diag(f))[:Nc].sum() / V
              for k, f in conf.items()}
        rnd = [v for k, v in e0.items() if k.startswith("rand")]
        rows.append((U, e0["sqrt3"], e0["stripe"], e0["PS"],
                     min(rnd), float(np.mean(rnd))))
    with open(os.path.join(RESULTS, "fig_fkm_e0_L%d.txt" % L), "w") as fh:
        fh.write("# L = %d, N_c = %d; E_0[f]/V in units of t_h\n" % (L, Nc))
        fh.write("# U  sqrt3  stripe  PS  min(random)  mean(random)\n")
        for r in rows:
            fh.write("%.2f %.6f %.6f %.6f %.6f %.6f\n" % r)
    return rows


# --------------------------------------------------------------- TikZ output
X0, XW, YH = 0.0, 4.4, 3.0


def panel(tag, U, curves, xr, yr, step):
    """curves: list of (style, points). xr, yr: plotted ranges."""
    sx = XW / (xr[1] - xr[0])
    sy = YH / (yr[1] - yr[0])
    tx = lambda e: (e - xr[0]) * sx
    ty = lambda s: (s - yr[0]) * sy
    out = ["\\begin{tikzpicture}[>=Stealth,font=\\small]"]
    out.append("  \\node[font=\\normalsize] at (-0.85,%.2f) {(%s)};" % (YH + 0.35, tag))
    out.append("  \\draw[->] (-0.1,0) -- (%.2f,0);" % (XW + 0.3))
    out.append("  \\node[lbl] at (%.2f,-0.75) {$\\varepsilon/t_{\\rm h}$};" % (XW / 2))
    out.append("  \\draw[->] (0,-0.1) -- (0,%.2f) node[above]{$\\sdos_{\\mathbf f}$};" % (YH + 0.2))
    e = np.ceil(xr[0] / step - 1e-9) * step
    while e <= xr[1] + 1e-9:
        out.append("  \\draw (%.3f,0.05) -- (%.3f,-0.05) node[lbl,below]{$%.2f$};"
                   % (tx(e), tx(e), e))
        e += step
    for s in (0.05, 0.10, 0.15):
        if yr[0] < s < yr[1]:
            out.append("  \\draw (0.05,%.3f) -- (-0.05,%.3f) node[lbl,left]{$%.2f$};"
                       % (ty(s), ty(s), s))
    for style, pts in curves:
        sel = []
        for e, s in pts:
            if xr[0] <= e <= xr[1] and yr[0] <= s <= yr[1]:
                q = (round(tx(e), 3), round(ty(s), 3))
                if not sel or abs(q[0] - sel[-1][0]) + abs(q[1] - sel[-1][1]) > 0.01:
                    sel.append(q)
        out.append("  \\draw[%s] plot coordinates {%s};"
                   % (style, " ".join("(%.3f,%.3f)" % p for p in sel)))
    out.append("  \\node[lbl,anchor=south east] at (%.2f,0.25) {$U=%g\\,t_{\\rm h}$};"
               % (XW, U))
    out.append("\\end{tikzpicture}")
    return "\n".join(out)


def figure(L=24):
    V = L * L
    Nc = 2 * V // 3
    K = hopping(L)
    conf = configurations(L, np.random.default_rng(SEED))
    temps = np.geomspace(1e-3, 2.0, 400)
    pics = []
    spec = [("a", 2.0, (-0.44, -0.38), (0.0, 0.12), 0.02),
            ("b", 6.0, (-0.24, -0.04), (0.0, 0.2), 0.05)]
    for tag, U, xr, yr, step in spec:
        curves = []
        for key, style in (("sqrt3", "lds"), ("rand0", "alt")):
            E = np.linalg.eigvalsh(K + U * np.diag(conf[key]))
            curves.append((style, logdos(E, Nc, V, temps)))
        pics.append(panel(tag, U, curves, xr, yr, step))
    with open(os.path.join(RESULTS, "fig_fkm.tex"), "w") as fh:
        fh.write("% generated by fig_fkm.py; do not edit\n")
        fh.write(pics[0] + "\\hfill\n" + pics[1] + "\n")


if __name__ == "__main__":
    sizes = [int(x) for x in sys.argv[1:]] or [12, 18, 24]
    for L in sizes:
        assert L % 3 == 0
        rows = table(L)
        print("L = %d" % L)
        print("   U    sqrt3    stripe   PS       min(rand) mean(rand)")
        for r in rows[::4]:
            print("%5.2f %8.4f %8.4f %8.4f %8.4f %8.4f" % r)
    figure(24)
