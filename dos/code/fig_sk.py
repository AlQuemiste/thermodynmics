"""Figure of the Sherrington-Kirkpatrick example of thermo_dos.tex.

Reads the output of fig_sk.f90 (parallel tempering, files results/fig_sk_N<N>.txt)
and writes results/fig_sk.tex with three panels:

  (a) the logdos s(eps), i.e. the curve (u(T), S(T)/N), with
      S/N = ln 2 + beta u - int_0^beta u dbeta', against the logarithm of the
      average level count, ln 2 - eps^2/J^2;
  (b) the inverse curvature -1/s'' = T^2 c against eps;
  (c) the distribution P(q) of the overlap above and below T_f;
  (d) the distribution of the local fields in the configurations that are
      stable against the reversal of every single spin;
  (e) c/T^2 against T, with the value for independent two-level systems
      that have the measured distribution of the splittings;
  (f) s against (eps - eps_0)^(2/3).

Usage:  python3 fig_sk.py 32 64 128      (standard library only)
"""

import math
import os
import sys

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")  # data and generated figures

LN2 = math.log(2.0)
E_PARISI = -0.7632          # lower edge for N -> infinity, in units of J
E_C = -0.5                  # thermal energy at T_f = J


EMIN, HFIELD = {}, {}


def read(n):
    rows, hist = [], {}
    HFIELD[n] = []
    for line in open(os.path.join(RESULTS, f"fig_sk_N{n}.txt")):
        if line.startswith("# e_min"):
            EMIN[n] = (float(line.split()[-2]), float(line.split()[-1]))
        if line.startswith("#"):
            continue
        f = line.split()
        if f[0] == "P":
            hist[round(float(f[1]), 2)] = [float(x) for x in f[2:]]
        elif f[0] == "H":
            HFIELD[n].append((float(f[1]), float(f[2])))
        else:
            rows.append([float(x) for x in f])
    return rows, hist


def linfit(pts):
    """least-squares line y = a x + b"""
    m = len(pts)
    sx = sum(x for x, _ in pts); sy = sum(y for _, y in pts)
    sxx = sum(x * x for x, _ in pts); sxy = sum(x * y for x, y in pts)
    a = (m * sxy - sx * sy) / (m * sxx - sx * sx)
    return a, (sy - a * sx) / m


ETA3 = 0.9015426773696957      # Dirichlet eta function at 3


def entropy(rows):
    """S/N at each beta from the cumulative Simpson integral of u(beta)."""
    h = rows[0][0]
    u = [0.0] + [r[1] for r in rows]
    integral = [0.0] * len(u)
    for k in range(1, len(u)):
        if k == 1:
            integral[k] = h / 12 * (5 * u[0] + 8 * u[1] - u[2])
        elif k % 2 == 0:
            integral[k] = integral[k - 2] + h / 3 * (u[k - 2] + 4 * u[k - 1] + u[k])
        else:
            integral[k] = integral[k - 1] + h / 12 * (5 * u[k] + 8 * u[k - 1] - u[k - 2])
    return [LN2 + (k * h) * u[k] - integral[k] for k in range(1, len(u))]


def path(points):
    return " -- ".join(f"({x:.4f},{y:.4f})" for x, y in points)


def main():
    sizes = [int(a) for a in sys.argv[1:]] or [32, 64, 128]
    data = {n: read(n) for n in sizes}
    n_small, n_big = sizes[0], sizes[-1]
    styles = {sizes[0]: "third", sizes[-1]: "lds"}
    if len(sizes) > 2:
        styles[sizes[1]] = "alt"

    out = []
    w = out.append

    # ---- (a) logdos -------------------------------------------------------
    x0, x1 = -0.9, 0.0
    ax, ay = 4.4 / (x1 - x0), 3.4 / 0.72
    fx = lambda e: (e - x0) * ax
    fy = lambda s: s * ay
    w(r"\begin{tikzpicture}[baseline=(current bounding box.south)]")
    w(r"  \node[font=\normalsize] at (-0.85,3.75) {(a)};")
    w(r"  \draw[->] (-0.1,0) -- (4.8,0);")
    w(r"  \node[lbl] at (2.2,-0.8) {$\varepsilon/J$};")
    w(r"  \draw[->] (0,-0.1) -- (0,3.6) node[above]{$\sdos$};")
    for e in (-0.8, -0.6, -0.4, -0.2, 0.0):
        w(rf"  \draw ({fx(e):.3f},0) -- ({fx(e):.3f},-0.07);")
    for e in (-0.8, -0.4, 0.0):
        w(rf"  \node[lbl,below] at ({fx(e):.3f},-0.07) {{${e:g}$}};")
    for s in (0.2, 0.4, 0.6):
        w(rf"  \draw (0,{fy(s):.3f}) -- (-0.07,{fy(s):.3f}) node[left,lbl]{{${s:g}$}};")
    # logarithm of the average count
    e_zero = -math.sqrt(LN2)
    pts = [(fx(e_zero + (0 - e_zero) * i / 80), fy(LN2 - (e_zero + (0 - e_zero) * i / 80) ** 2))
           for i in range(81)]
    w(rf"  \draw[alt] {path(pts)};")
    for n in (n_small, n_big):
        rows, _ = data[n]
        s = entropy(rows)
        pts = [(fx(0.0), fy(LN2))] + [(fx(r[1]), fy(v)) for r, v in zip(rows, s)]
        w(rf"  \draw[{styles[n]}] {path(pts)};")
    w(rf"  \draw[guide] ({fx(E_C):.3f},0) -- ({fx(E_C):.3f},{fy(LN2 - E_C ** 2):.3f});")
    w(rf"  \node[lbl,below] at ({fx(E_C):.3f},-0.32) {{$\varepsilon_c$}};")
    w(rf"  \fill ({fx(E_PARISI):.3f},0) circle (1.3pt);")
    w(rf"  \node[lbl,below] at ({fx(E_PARISI):.3f},-0.32) {{$\varepsilon_0$}};")
    w(r"  \draw[alt] (2.5,1.25) -- (3.0,1.25) node[right,lbl]{$\ln2-\varepsilon^{2}/J^{2}$};")
    w(rf"  \draw[lds] (2.5,0.9) -- (3.0,0.9) node[right,lbl]{{$V={n_big}$}};")
    w(rf"  \draw[third] (2.5,0.55) -- (3.0,0.55) node[right,lbl]{{$V={n_small}$}};")
    w(r"\end{tikzpicture}\hfill")

    # ---- (b) inverse curvature -------------------------------------------
    by = 3.4 / 0.6
    gy = lambda v: v * by
    w(r"\begin{tikzpicture}[baseline=(current bounding box.south)]")
    w(r"  \node[font=\normalsize] at (-0.85,3.75) {(b)};")
    w(r"  \draw[->] (-0.1,0) -- (4.8,0);")
    w(r"  \node[lbl] at (2.2,-0.8) {$\varepsilon/J$};")
    w(r"  \draw[->] (0,-0.1) -- (0,3.6) node[above,xshift=6mm]{$-1/J^{2}\sdos_{\varepsilon\varepsilon}$};")
    for e in (-0.8, -0.6, -0.4, -0.2, 0.0):
        w(rf"  \draw ({fx(e):.3f},0) -- ({fx(e):.3f},-0.07);")
    for e in (-0.8, -0.4, 0.0):
        w(rf"  \node[lbl,below] at ({fx(e):.3f},-0.07) {{${e:g}$}};")
    for v in (0.1, 0.3, 0.5):
        w(rf"  \draw (0,{gy(v):.3f}) -- (-0.07,{gy(v):.3f}) node[left,lbl]{{${v:g}$}};")
    w(rf"  \draw[guide] ({fx(E_C):.3f},0) -- ({fx(E_C):.3f},{gy(0.56):.3f});")
    w(rf"  \node[lbl,below] at ({fx(E_C):.3f},-0.32) {{$\varepsilon_c$}};")
    w(rf"  \draw[guide] (0,{gy(0.5):.3f}) -- ({fx(0):.3f},{gy(0.5):.3f});")
    for n in sizes:
        rows, _ = data[n]
        pts = [(fx(r[1]), gy(r[3] / r[0] ** 2)) for r in rows if r[1] > x0]
        w(rf"  \draw[{styles[n]}] {path(pts)};")
    yl = 1.3
    for n in reversed(sizes):
        w(rf"  \draw[{styles[n]}] (2.6,{yl:.2f}) -- (3.1,{yl:.2f}) node[right,lbl]{{$V={n}$}};")
        yl -= 0.35
    w(r"\end{tikzpicture}\hfill")

    # ---- (c) overlap distribution ----------------------------------------
    rows, hist = data[n_big]
    pmax = 4.4
    qx, qy = 2.2, 3.4 / pmax
    w(r"\begin{tikzpicture}[baseline=(current bounding box.south)]")
    w(r"  \node[font=\normalsize] at (-0.85,3.75) {(c)};")
    w(r"  \draw[->] (-0.1,0) -- (4.8,0);")
    w(r"  \node[lbl] at (2.2,-0.8) {$q$};")
    w(r"  \draw[->] (0,-0.1) -- (0,3.6) node[above]{$P(q)$};")
    for q in (-1, 0, 1):
        w(rf"  \draw ({(q + 1) * qx:.3f},0) -- ({(q + 1) * qx:.3f},-0.07) node[below,lbl]{{${q}$}};")
    for v in (1, 2, 3, 4):
        w(rf"  \draw (0,{v * qy:.3f}) -- (-0.07,{v * qy:.3f}) node[left,lbl]{{${v}$}};")
    for beta, sty in ((0.5, "alt"), (2.5, "lds")):
        p = hist[beta]
        n = len(p) - 1
        # the overlap changes in steps of 2/N: density = weight / (2/N)
        pts = [((2 * j / n) * qx, min(p[j] * n / 2, pmax) * qy) for j in range(n + 1)]
        w(rf"  \draw[{sty}] {path(pts)};")
    w(r"  \draw[alt] (2.85,3.25) -- (3.35,3.25) node[right,lbl]{$T=2J$};")
    w(r"  \draw[lds] (2.85,2.9) -- (3.35,2.9) node[right,lbl]{$T=0.4J$};")
    w(r"\end{tikzpicture}")
    w("")
    w(r"\vspace{2mm}")
    w("")

    # ---- (d) local fields of the stable configurations --------------------
    hx, hy = 4.4 / 2.0, 3.4 / 0.8
    a_fit, b_fit = linfit([(h, v) for h, v in HFIELD[n_big] if 0.1 < h < 0.7])
    w(r"\begin{tikzpicture}[baseline=(current bounding box.south)]")
    w(r"  \node[font=\normalsize] at (-0.85,3.75) {(d)};")
    w(r"  \draw[->] (-0.1,0) -- (4.8,0);")
    w(r"  \node[lbl] at (2.2,-0.8) {$h/J$};")
    w(r"  \draw[->] (0,-0.1) -- (0,3.6) node[above]{$P(h)$};")
    for v in (0, 0.5, 1, 1.5, 2):
        w(rf"  \draw ({v * hx:.3f},0) -- ({v * hx:.3f},-0.07) node[below,lbl]{{${v:g}$}};")
    for v in (0.2, 0.4, 0.6):
        w(rf"  \draw (0,{v * hy:.3f}) -- (-0.07,{v * hy:.3f}) node[left,lbl]{{${v:g}$}};")
    w(rf"  \draw[guide] (0,{b_fit * hy:.3f}) -- ({1.1 * hx:.3f},{(a_fit * 1.1 + b_fit) * hy:.3f});")
    for n in (n_small, n_big):
        pts = [(h * hx, v * hy) for h, v in HFIELD[n] if h < 2.0]
        w(rf"  \draw[{styles[n]}] {path(pts)};")
    w(rf"  \draw[lds] (2.9,3.25) -- (3.4,3.25) node[right,lbl]{{$V={n_big}$}};")
    w(rf"  \draw[third] (2.9,2.9) -- (3.4,2.9) node[right,lbl]{{$V={n_small}$}};")
    w(r"\end{tikzpicture}\hfill")

    # ---- (e) c / T^2 -------------------------------------------------------
    tx, ty = 4.4 / 1.0, 3.4 / 2.0
    c_tls = 6 * ETA3 * a_fit / 4
    w(r"\begin{tikzpicture}[baseline=(current bounding box.south)]")
    w(r"  \node[font=\normalsize] at (-0.85,3.75) {(e)};")
    w(r"  \draw[->] (-0.1,0) -- (4.8,0);")
    w(r"  \node[lbl] at (2.2,-0.8) {$T/J$};")
    w(r"  \draw[->] (0,-0.1) -- (0,3.6) node[above,xshift=4mm]{$J^{2}c_\mu/T^{2}$};")
    for v in (0, 0.25, 0.5, 0.75, 1):
        w(rf"  \draw ({v * tx:.3f},0) -- ({v * tx:.3f},-0.07) node[below,lbl]{{${v:g}$}};")
    for v in (0.5, 1, 1.5):
        w(rf"  \draw (0,{v * ty:.3f}) -- (-0.07,{v * ty:.3f}) node[left,lbl]{{${v:g}$}};")
    w(rf"  \draw[guide] (0,{c_tls * ty:.3f}) -- ({tx:.3f},{c_tls * ty:.3f});")
    for n in sizes:
        rows, _ = data[n]
        pts = [(tx / r[0], min(r[3] * r[0] ** 2, 2.0) * ty) for r in rows if r[0] >= 1.0]
        w(rf"  \draw[{styles[n]}] {path(pts)};")
    yl = 3.25
    for n in reversed(sizes):
        w(rf"  \draw[{styles[n]}] (2.9,{yl:.2f}) -- (3.4,{yl:.2f}) node[right,lbl]{{$V={n}$}};")
        yl -= 0.35
    w(r"\end{tikzpicture}\hfill")

    # ---- (f) s against (eps - eps_0)^(2/3) --------------------------------
    zx, zy = 4.4 / 0.4, 3.4 / 0.4
    w(r"\begin{tikzpicture}[baseline=(current bounding box.south)]")
    w(r"  \node[font=\normalsize] at (-0.85,3.75) {(f)};")
    w(r"  \draw[->] (-0.1,0) -- (4.8,0);")
    w(r"  \node[lbl] at (2.2,-0.8) {$(\delta\varepsilon/J)^{2/3}$};")
    w(r"  \draw[->] (0,-0.1) -- (0,3.6) node[above]{$\sdos$};")
    for v in (0, 0.1, 0.2, 0.3, 0.4):
        w(rf"  \draw ({v * zx:.3f},0) -- ({v * zx:.3f},-0.07) node[below,lbl]{{${v:g}$}};")
    for v in (0.1, 0.2, 0.3):
        w(rf"  \draw (0,{v * zy:.3f}) -- (-0.07,{v * zy:.3f}) node[left,lbl]{{${v:g}$}};")
    ratios = {}
    for n in (n_small, n_big):
        rows, _ = data[n]
        ent = entropy(rows)
        z = [((r[1] - EMIN[n][0]) ** (2.0 / 3.0), v) for r, v in zip(rows, ent)]
        pts = [(x * zx, y * zy) for x, y in z if x < 0.4 and y < 0.4]
        w(rf"  \draw[{styles[n]}] {path(pts)};")
        ratios[n] = z
    slope = ratios[n_big][-1][1] / ratios[n_big][-1][0]
    w(rf"  \draw[guide] (0,0) -- ({0.3 * zx:.3f},{0.3 * slope * zy:.3f});")
    w(rf"  \draw[lds] (0.4,3.25) -- (0.9,3.25) node[right,lbl]{{$V={n_big}$}};")
    w(rf"  \draw[third] (0.4,2.9) -- (0.9,2.9) node[right,lbl]{{$V={n_small}$}};")
    w(r"\end{tikzpicture}")

    print(f"P(h), V={n_big}: slope {a_fit:.4f}, intercept {b_fit:.4f}; "
          f"independent two-level systems: c/T^2 = {c_tls:.4f}")
    for n in sizes:
        rows, _ = data[n]
        ent = entropy(rows)
        print(f"V={n}: e_min = {EMIN[n][0]:.4f} +- {EMIN[n][1]:.4f}; P(h->0) = {HFIELD[n][0][1]:.4f}")
        for k in (19, 24, 29, 34, 39):
            r = rows[k]
            de = r[1] - EMIN[n][0]
            k2 = k - 5
            de2 = rows[k2][1] - EMIN[n][0]
            loc = math.log(ent[k] / ent[k2]) / math.log(de / de2)
            print(f"  T={1 / r[0]:.3f} c/T^2={r[3] * r[0] ** 2:.3f} de={de:.4f} s={ent[k]:.4f} "
                  f"s/de^(2/3)={ent[k] / de ** (2 / 3):.3f} dln s/dln de={loc:.3f}")

    with open(os.path.join(RESULTS, "fig_sk.tex"), "w") as f:
        f.write("% generated by fig_sk.py; do not edit\n" + "\n".join(out) + "\n")

    # numbers quoted in the text
    for n in sizes:
        rows, _ = data[n]
        s = entropy(rows)
        dev = max(abs(r[1] - r[6]) / max(r[2], 1e-12) for r in rows)
        print(f"N={n}: max |u + (beta/2)(1-q2)| / err_u = {dev:.2f}")
        for k in (4, 9, 14, 19, 24, 31, 39):
            r = rows[k]
            print(f"  beta={r[0]:.1f} u={r[1]:.4f}+-{r[2]:.4f} s={s[k]:.4f} "
                  f"T2c={r[3] / r[0] ** 2:.4f} q2={r[5]:.4f} "
                  f"ln2-u^2={LN2 - r[1] ** 2:.4f}")


if __name__ == "__main__":
    main()
