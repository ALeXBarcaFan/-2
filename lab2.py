import math, os
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import mpmath
os.makedirs("tables", exist_ok=True), os.makedirs("figures", exist_ok=True)

TAU = (math.sqrt(5) - 1) / 2
EPS, BUDGET, LIMIT, ROUND = "точность", "бюджет", "превышен лимит", "округление"

class Oracle:
    def __init__(self, f, budget=None):
        self.f, self.budget, self.cache, self.nf = f, budget, {}, 0

    def can(self, points):
        new = len({p for p in points if p not in self.cache})
        return self.budget is None or self.nf + new + 1 <= self.budget

    def __call__(self, x):
        if x not in self.cache:
            self.cache[x], self.nf = self.f(x), self.nf + 1
        return self.cache[x]

def result(name, orc, a, b, iters, reason, hist, x=None, **extra):
    x = (a + b) / 2 if x is None else x
    if x in orc.cache or orc.budget is None or orc.nf < orc.budget:
        fx = orc(x)
    else:
        fx, x = min((v, p) for p, v in orc.cache.items() if a <= p <= b)
    return dict(method=name, x=x, fx=fx, a=a, b=b, L=b - a, iters=iters,
                nf=orc.nf, reason=reason, hist=hist, **extra)

def grid(f, a, b, eps=None, budget=None, limit=10**5):
    n = budget - 1 if budget else math.ceil((b - a) / eps - 1e-9) + 1
    if n > limit:
        return dict(method="сетка", x=np.nan, fx=np.nan, L=np.nan, nf=n, reason=LIMIT, hist=[])
    orc, h = Oracle(f, budget), (b - a) / (n - 1)
    xs = [a + i * h for i in range(n - 1)] + [b]
    i = min(range(n), key=lambda j: orc(xs[j]))
    lo, hi = xs[max(i - 1, 0)], xs[min(i + 1, n - 1)]
    ok = eps is not None and hi - lo <= 2 * eps * (1 + 1e-9)
    xm = xs[i] if 0 < i < n - 1 else None
    return result("сетка", orc, lo, hi, 1, EPS if ok else BUDGET, [], x=xm)

def shrink(f, a, b, eps, budget, next_points, max_steps=10**9):
    orc, eps = Oracle(f, budget), eps or 0.0
    orc(a), orc(b)
    hist, steps, c, d, k, reason = [(0, a, b)], [], None, None, 0, "план"
    while k < max_steps:
        if b - a <= 2 * eps:
            reason = EPS; break
        c, d = next_points(a, b, c, d)
        if not a < c < d < b:
            reason = ROUND; break
        if not orc.can([c, d]):
            reason = BUDGET; break
        fc, fd = orc(c), orc(d)
        k += 1
        steps.append(dict(k=k, a=a, b=b, c=c, d=d, fc=fc, fd=fd,
                          keep="[a,d]" if fc <= fd else "[c,b]"))
        if fc <= fd:
            b, c, d = d, None, c
        else:
            a, c, d = c, d, None
        hist.append((k, a, b))
    return orc, a, b, k, reason, hist, steps, c, d

def dichotomy(f, a, b, eps=None, delta=None, budget=None):
    delta = delta or eps or 1e-6
    s = shrink(f, a, b, eps, budget, lambda a, b, c, d: ((a + b - delta) / 2, (a + b + delta) / 2))
    return result("дихотомия", *s[:6], steps=s[6])

def golden(f, a, b, eps=None, budget=None):
    pts = lambda a, b, c, d: (b - TAU * (b - a) if c is None else c,
                              a + TAU * (b - a) if d is None else d)
    s = shrink(f, a, b, eps, budget, pts)
    return result("золотое сечение", *s[:6], steps=s[6])

FIB = [0, 1]
while len(FIB) < 100:
    FIB.append(FIB[-1] + FIB[-2])

def fibonacci(f, a, b, eps=None, budget=None, delta=None):
    L0 = b - a
    if budget:
        n = budget - 2
        delta = delta or 1e-3 * L0 / FIB[n]
    else:
        delta, n = delta or eps / 10, 4
        while L0 / FIB[n] + delta > 2 * eps:
            n += 1
    F, m = FIB, [n + 1]
    def pts(a, b, c, d):
        m[0] -= 1
        return (a + F[m[0] - 2] / F[m[0]] * (b - a) if c is None else c,
                a + F[m[0] - 1] / F[m[0]] * (b - a) if d is None else d)
    orc, a, b, k, _, hist, steps, c, d = shrink(f, a, b, None, budget, pts, max_steps=n - 3)
    p = c if c is not None else d
    fp, fq = orc(p), orc(p + delta)
    a, b = (a, p + delta) if fp <= fq else (p, b)
    hist.append((k + 1, a, b))
    return result("Фибоначчи", orc, a, b, k + 1, EPS if eps and b - a <= 2 * eps else BUDGET,
                  hist, n=n, delta=delta, steps=steps)

def parabola_vertex(x1, f1, x2, f2, x3, f3):
    if len({x1, x2, x3}) < 3:
        return None
    s1, s3 = (f1 - f2) / (x1 - x2), (f3 - f2) / (x3 - x2)
    B = (s3 - s1) / (x3 - x1)
    if not B > 0:
        return None
    return x2 - (s1 - B * (x1 - x2)) / (2 * B)

def brent(f, a, b, eps):
    orc = Oracle(f)
    orc(a), orc(b)
    x = w = v = a + (1 - TAU) * (b - a)
    fx = fw = fv = orc(x)
    e = step = 0.0
    hist, k = [dict(k=0, type="start", x=x, a=a, b=b, L=b - a)], 0
    while max(x - a, b - x) > eps:
        m, tol = (a + b) / 2, eps / 2 + 1e-15 * abs(x)
        kind = "golden"
        if abs(e) > tol:
            u = parabola_vertex(v, fv, w, fw, x, fx)
            if u is not None and a < u < b and abs(u - x) < abs(e) / 2:
                e, step, kind = step, u - x, "parabolic"
                if u - a < 2 * tol or b - u < 2 * tol:
                    step = tol if m > x else -tol
        if kind == "golden":
            e = a - x if x >= m else b - x
            step = (1 - TAU) * e
        if abs(step) < tol:
            step = tol if step > 0 else -tol
        u = x + step
        fu = orc(u)
        k += 1
        if fu <= fx:
            a, b = (x, b) if u >= x else (a, x)
            v, fv, w, fw, x, fx = w, fw, x, fx, u, fu
        else:
            a, b = (u, b) if u < x else (a, u)
            if fu <= fw or w == x:
                v, fv, w, fw = w, fw, u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        hist.append(dict(k=k, type=kind, x=x, a=a, b=b, L=b - a))
    return result("Брент", orc, a, b, k, "критерий Брента", hist, x=x)

C, R, A0, B0 = 0.37, 0.4, -2.0, 2.0
g = lambda x: min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)
FUN = {
    "f1": (lambda x: x, -2, lambda x: abs(x + 2)),
    "f2": (lambda x: -x, -2, lambda x: abs(x - 2)),
    "f3": (lambda x: (x - C) ** 2, 0, lambda x: abs(x - C)),
    "f4": (lambda x: abs(x - C), 0, lambda x: abs(x - C)),
    "f5": (lambda x: (x - C) ** 4, 0, lambda x: abs(x - C)),
    "f6": (lambda x: max(abs(x - C) - R, 0) ** 2, 0, lambda x: max(abs(x - C) - R, 0)),
    "f0": (lambda x: 1.0, 1, lambda x: 0.0),
    "(x-2)^2": (lambda x: (x - 2) ** 2, 0, lambda x: abs(x - 2)),
    "g": (g, 0, lambda x: abs(x - 1.2))}
METHODS = {"сетка": grid, "дихотомия": dichotomy, "золотое сечение": golden, "Фибоначчи": fibonacci}
plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "axes.grid": True, "figure.dpi": 150})

def save(rows, name):
    pd.DataFrame(rows).to_csv(f"tables/{name}.csv", index=False)

def savefig(fig, ax, name):
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    for a in np.ravel(ax):
        a.legend(fontsize=7)
        for axis in (a.xaxis, a.yaxis):
            if axis.get_scale() == "linear":
                axis.set_major_formatter(comma)
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)

def row(fname, r, param):
    _, fs, dist = FUN[fname]
    ok = r["reason"] != LIMIT
    return dict(функция=fname, метод=r["method"], параметр=param, Nf=r["nf"], L=r["L"], x=r["x"],
                Ex=dist(r["x"]) if ok else np.nan, Ef=r["fx"] - fs if ok else np.nan,
                остановка=r["reason"])

def task3():
    f = FUN["f3"][0]
    runs = {r"дихотомия, $\delta=10^{-6}$": dichotomy(f, A0, B0, eps=1e-6),
            "золотое сечение": golden(f, A0, B0, eps=1e-6),
            "Фибоначчи": fibonacci(f, A0, B0, eps=1e-6)}
    for d, lab in ((1e-2, "0{,}01"), (1e-3, "0{,}001")):
        runs[rf"дихотомия, $\delta={lab}$"] = dichotomy(f, A0, B0, delta=d, budget=63)
    (fig, ax), rows = plt.subplots(1, 2, figsize=(12, 4)), []
    for lab, r in runs.items():
        L = np.array([b - a for _, a, b in r["hist"]])
        ax[0].semilogy(L, ".-", label=lab)
        ax[1].plot(L[1:] / L[:-1], ".-", label=lab)
        rows.append(dict(метод=lab, шагов=len(L) - 1, r0=L[1] / L[0], r1=L[2] / L[1],
                         rK2=L[-2] / L[-3], rK1=L[-1] / L[-2]))
    ax[1].axhline(TAU, ls=":", c="gray", label=r"$\tau$")
    ax[0].set(title=r"$L_k$, $f=(x-0{,}37)^2$", xlabel="$k$")
    ax[1].set(title=r"$r_k=L_{k+1}/L_k$", xlabel="$k$", ylim=(0.4, 1.02))
    savefig(fig, ax, "task3")
    save(rows, "task3_ratios")

def task4():
    rows = [row(fn, meth(FUN[fn][0], A0, B0, eps=eps), eps) for fn in ("f1", "f2", "f3", "f4", "f5",
            "f6") for eps in (1e-2, 1e-4, 1e-6) for meth in METHODS.values()]
    save(rows, "task4_eps")
    theory = {"сетка": lambda e: math.ceil(4 / e) + 1,
              "дихотомия": lambda e: 3 + 2 * math.ceil(math.log2((4 - e) / e)),
              "золотое сечение": lambda e: 4 + math.ceil(math.log(2 * e / 4) / math.log(TAU)),
              "Фибоначчи": lambda e: fibonacci(abs, -2, 2, eps=e)["n"] + 2}
    save([dict(метод=r["метод"], eps=r["параметр"], Nf_теория=theory[r["метод"]](r["параметр"]),
               Nf=r["Nf"], L=r["L"]) for r in rows if r["функция"] == "f3"], "task4_summary")
    save([row(fn, meth(FUN[fn][0], A0, B0, eps=1e-4), 1e-4)
          for fn in ("f0", "(x-2)^2") for meth in METHODS.values()], "task4_special")
    save([row(fn, meth(FUN[fn][0], A0, B0, budget=N), N) for fn in ("f3", "f6")
          for N in (10, 20, 40) for meth in METHODS.values()], "task4_budget")
    fig, ax = plt.subplots(2, 2, figsize=(12, 6))
    ax, epss = ax.ravel(), np.logspace(-1, -7, 25)
    for m, meth in METHODS.items():
        ax[0].loglog(epss, [meth(FUN["f3"][0], A0, B0, eps=e)["nf"] for e in epss], ".-", label=m)
        for fn, a in (("f3", ax[1]), ("f6", ax[2])):
            rs = [meth(FUN[fn][0], A0, B0, budget=N) for N in range(6, 61, 2)]
            ex = [max(FUN[fn][2](r["x"]), 1e-17) for r in rs]
            a.semilogy([r["nf"] for r in rs], ex, ".-", label=m)
            if fn == "f3":
                ax[3].semilogy([r["nf"] for r in rs], [r["L"] for r in rs], ".-", label=m)
    ax[0].invert_xaxis()
    ax[0].set(title=r"$N_f$ от $\varepsilon$ ($f_3$)", xlabel=r"$\varepsilon$")
    ax[1].set(title=r"$E_x$ от $N_f$ ($f_3$)", xlabel="$N_f$")
    ax[2].set(title=r"$E_x$ от $N_f$ ($f_6$; ноль показан как $10^{-17}$)", xlabel="$N_f$")
    ax[3].set(title=r"Длина $L$ от $N_f$ ($f_3$)", xlabel="$N_f$")
    savefig(fig, ax, "task4")

def task5():
    rows, lost = [], []
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    xs = np.linspace(-2, 2, 801)
    ax[0].plot(xs, [g(x) for x in xs], label="$g(x)$")
    ax[0].axvline(0.1625, ls="--", c="gray", label="$x=0{,}1625$")
    for lo, hi in ((-2.0, 2.0), (0.5, 2.0)):
        for i, (m, meth) in enumerate(METHODS.items()):
            r = meth(g, lo, hi, eps=1e-4)
            rows.append(row("g", r, f"[{lo:g}, {hi:g}]"))
            for (_, a0, b0), (k, a1, b1), s in zip(r["hist"], r["hist"][1:], r.get("steps", [])):
                if a0 <= 1.2 <= b0 and not a1 <= 1.2 <= b1:
                    lost.append(dict(метод=m, k=k, c=s["c"], d=s["d"], gc=s["fc"], gd=s["fd"],
                                     стало=f"[{a1:.4g}, {b1:.4g}]"))
                    break
            if m != "сетка":
                h, a = np.array(r["hist"][:15]), ax[1 if lo < 0 else 2]
                a.plot(h[:, 0], h[:, 1], ".--" if i == 3 else ".-", c=f"C{i}", label=m)
                a.plot(h[:, 0], h[:, 2], ".--" if i == 3 else ".-", c=f"C{i}")
                seg = r"$[-2;\,2]$" if lo < 0 else r"$[0{,}5;\,2]$"
                a.set(title=f"$a_k$ и $b_k$ на {seg}", xlabel="$k$")
    ax[1].axhline(1.2, ls="--", c="k", label="$x_*=1{,}2$"), ax[2].axhline(1.2, ls="--", c="k")
    ax[0].set(title=r"$g(x)$ на $[-2;\,2]$")
    savefig(fig, ax, "task5")
    save(rows, "task5_results")
    save(lost, "task5_lost")

def task6():
    mpmath.mp.dps = 80
    rows = []
    for fn, p in (("f3", 2), ("f5", 4)):
        f = FUN[fn][0]
        base = [s["keep"] for s in golden(f, A0, B0, eps=1e-6)["steps"]]
        for A in (1e-12, 1.0, 1e12):
            for B in (0.0, 1e16):
                r = golden(lambda x: A * f(x) + B, A0, B0, eps=1e-6)
                diff = [s["k"] for s, k0 in zip(r["steps"], base) if s["keep"] != k0]
                ex = lambda t: mpmath.mpf(A) * (mpmath.mpf(t) - mpmath.mpf(C)) ** p + mpmath.mpf(B)
                bad = [s for s in r["steps"] if (ex(s["c"]) <= ex(s["d"])) != (s["fc"] <= s["fd"])]
                rows.append(dict(функция=fn, A=A, B=B, x=r["x"], L=r["L"], Nf=r["nf"],
                                 Ex=abs(r["x"] - C), Ef_f=f(r["x"]), Ef_ft=r["fx"] - B,
                                 равенств=sum(s["fc"] == s["fd"] for s in r["steps"]),
                                 расхождение=diff[0] if diff else "нет",
                                 ошибка_double=bad[0]["k"] if bad else "нет",
                                 точно=float(ex(bad[0]["c"]) - ex(bad[0]["d"])) if bad else np.nan))
    save(rows, "task6")

def task7():
    rows = []
    for fn in ("f3", "f4", "f5"):
        f = FUN[fn][0]
        for eps in (1e-4, 1e-6):
            for r in (golden(f, A0, B0, eps=eps), brent(f, A0, B0, eps)):
                t = [h["type"] for h in r["hist"][1:]] if r["method"] == "Брент" else []
                rows.append(row(fn, r, eps) | {"шаги": f"{t.count('parabolic')}/{t.count('golden')}"
                                               if t else "-"})
    save(rows, "task7")
    save(brent(FUN["f5"][0], A0, B0, 1e-6)["hist"][:7], "task7_steps")

if __name__ == "__main__":
    for task in (task3, task4, task5, task6, task7):
        task()
