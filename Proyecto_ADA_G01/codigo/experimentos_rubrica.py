"""
Validacion con los PARAMETROS DEL ENUNCIADO: |C| = 3840, n = 150 (notacion: N = |C|, M = n).
Ejecutar:  python3 experimentos_rubrica.py   (~2 min)  -> resultados_rubrica.json y graficas/e6_parametros_enunciado.png

Nota: con 5 categorias y k_max = 4 el maximo es 4^5 = 1024 configuraciones, asi que |C| = 3840 exige
categorias con mas de 4 opciones. Usamos k = (8,6,5,4,4) (8*6*5*4*4 = 3840). Para Coordinate Search
(que fija k_max = 4) usamos |C| = 144 = (4,3,3,2,2) y, con temperatura, |C| = 432 = (4,3,3,2,2,3).
"""
import json, math, random, statistics, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prompt_opt import (Instancia, instancia_peor_caso, backtracking, successive_halving,
                        costo_sh_formula, coordinate_search, reparto_uniforme, ucb1)

AZUL, NARANJA, AQUA, GRIS = "#257de0", "#f47230", "#00b894", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6"})
RES = {}
N_ENUNCIADO, n_ENUNCIADO = 3840, 150
K3840 = [8, 6, 5, 4, 4]
ESCALERA = {240: [4, 3, 5, 2, 2], 480: [4, 3, 5, 4, 2], 960: [4, 3, 5, 4, 4], 1920: [8, 3, 5, 4, 4], 3840: K3840}


def pendiente_loglog(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = statistics.mean(lx), statistics.mean(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def mediana_tiempo(crear, correr, rep=7):
    ts = []
    for _ in range(rep):
        inst = crear(); t0 = time.perf_counter(); correr(inst); ts.append(time.perf_counter() - t0)
    return statistics.median(ts), inst.consultas


# --- A. Backtracking, peor caso: T(|C|, n) = |C|*n  (tiempo vs |C| con n=150, y vs n con |C|=3840) ---
print("A. backtracking peor caso ...")
A = {"C": [], "q": [], "t": [], "n": [], "q_n": [], "t_n": []}
for C, k in ESCALERA.items():
    t, q = mediana_tiempo(lambda: instancia_peor_caso(k, n_ENUNCIADO), lambda i: backtracking(i, podar=True))
    assert q == C * n_ENUNCIADO
    A["C"].append(C); A["q"].append(q); A["t"].append(t)
for n in (30, 60, 90, 120, 150):
    t, q = mediana_tiempo(lambda: instancia_peor_caso(K3840, n), lambda i: backtracking(i, podar=True))
    assert q == 3840 * n
    A["n"].append(n); A["q_n"].append(q); A["t_n"].append(t)
A["pend_C"] = pendiente_loglog(A["C"], A["t"]); A["pend_n"] = pendiente_loglog(A["n"], A["t_n"])
c = sum(x * t for x, t in zip([C * n_ENUNCIADO for C in A["C"]], A["t"])) / sum((C * n_ENUNCIADO) ** 2 for C in A["C"])
A["c_seg_por_consulta"] = c
# Modelo de dos terminos: t = a*|C| (nodos y cobertura de cada hoja) + b*|C|*n (las consultas). Minimos cuadrados relativos.
pts = [(C, n_ENUNCIADO, t) for C, t in zip(A["C"], A["t"])] + [(3840, n, t) for n, t in zip(A["n"], A["t_n"])]
Am = np.array([[C, C * n] for C, n, _ in pts], dtype=float); tt = np.array([t for *_, t in pts])
(a_, b_), *_ = np.linalg.lstsq(Am / tt[:, None], np.ones(len(pts)), rcond=None)
A["ajuste_a_b"] = [float(a_), float(b_)]
A["error_rel_max_ajuste"] = float(max(abs(Am[i] @ [a_, b_] - tt[i]) / tt[i] for i in range(len(pts))))
A["pts_ajuste"] = [[C, n, t] for C, n, t in pts]
RES["A_backtracking_peor_caso"] = A
print(f"  |C|=3840,n=150: {A['q'][-1]} consultas, {A['t'][-1]:.2f}s; pendiente vs |C| {A['pend_C']:.2f}, vs n {A['pend_n']:.2f}")

# --- B. Backtracking con poda en instancias aleatorias |C|=3840, n=150 ---
print("B. poda en instancias aleatorias ...")
qs, nodos = [], []
for seed in range(8):
    inst = Instancia(k=K3840, M=n_ENUNCIADO, seed=seed)
    _, _, st = backtracking(inst, podar=True)
    qs.append(inst.consultas); nodos.append(st["nodos"])
RES["B_poda"] = {"consultas_media": statistics.mean(qs), "consultas_min": min(qs), "consultas_max": max(qs),
                 "peor_caso": 3840 * 150, "ahorro_medio": 1 - statistics.mean(qs) / (3840 * 150), "nodos_media": statistics.mean(nodos)}
print(f"  media {statistics.mean(qs):.0f} consultas de {3840*150}  ahorro {RES['B_poda']['ahorro_medio']:.2%}")

# --- C. Successive Halving: costo exacto vs formula del enunciado ---
print("C. successive halving ...")
Cc = {}
for C, k in ((144, [4, 3, 3, 2, 2]), (432, [4, 3, 3, 2, 2, 3]), (3840, K3840)):
    n0, R = 2, math.ceil(math.log2(C))
    inst = Instancia(k=k, M=n_ENUNCIADO, seed=0)
    successive_halving(inst, n0, random.Random(0))
    n_rond = 0; s = C
    while s > 1: s = math.ceil(s / 2); n_rond += 1
    tope, s, r = 0, C, n0
    while s > 1:
        tope += s * min(r, n_ENUNCIADO); s = math.ceil(s / 2); r *= 2
    Cc[C] = {"n0": n0, "R": R, "rondas": n_rond, "medido": inst.consultas, "formula_C_n0_R": C * n0 * R,
             "cota_sup": C * n0 * R + n0 * (2 ** R - 1), "con_tope_r_le_n": tope}
    assert Cc[C]["medido"] == costo_sh_formula(C, n0) and Cc[C]["formula_C_n0_R"] <= Cc[C]["medido"] <= Cc[C]["cota_sup"]
    print(f"  |C|={C}: medido {inst.consultas}  C*n0*R={C*n0*R}  cota {Cc[C]['cota_sup']}  con tope r<=n {tope}")
RES["C_successive_halving"] = Cc

# --- D. Coordinate search con k_max = 4 (|C| = 144) y variante temperatura (|C| = 432) ---
print("D. coordinate search ...")
D = {"consultas_por_pasada": None, "formula_por_pasada": None, "p_conf": [0.0, 0.1, 0.2, 0.3], "frac_optimo": [], "razon_media": []}
inst = Instancia(k=[4, 3, 3, 2, 2], M=n_ENUNCIADO, seed=0)
_, st = coordinate_search(inst, s=10, I=5, rng=random.Random(1))
D["consultas_por_pasada"] = inst.consultas / st["pasadas"]; D["formula_por_pasada"] = (4 + 3 + 3 + 2 + 2) * 10
D["cota_I_kmax_n0"] = 5 * 5 * 4 * 10
for pc in D["p_conf"]:
    hits, raz = 0, []
    for seed in range(30):
        inst = Instancia(k=[4, 3, 3, 2, 2], M=n_ENUNCIADO, seed=seed, p_conf=pc)
        _, p_opt, _ = backtracking(inst)
        rng = random.Random(seed)
        for _ in range(20):
            th, _ = coordinate_search(inst, 0, 50, rng, exacta=True)
            p = inst.precision_real(th); hits += (p == p_opt); raz.append(p / p_opt if p_opt > 0 else 1.0)
    D["frac_optimo"].append(hits / 600); D["razon_media"].append(statistics.mean(raz))
    print(f"  p_conf={pc}: optimo global {hits/600:.1%}, precision relativa {statistics.mean(raz):.3f}")
RES["D_coordinate_search"] = D

# --- E. Variante con temperatura: |C| = 144 -> 432 ---
inst144 = instancia_peor_caso([4, 3, 3, 2, 2], n_ENUNCIADO); backtracking(inst144, podar=True)
inst432 = instancia_peor_caso([4, 3, 3, 2, 2, 3], n_ENUNCIADO); backtracking(inst432, podar=True)
RES["E_temperatura"] = {"q_144": inst144.consultas, "q_432": inst432.consultas, "razon": inst432.consultas / inst144.consultas}
print(f"E. temperatura: {inst144.consultas} -> {inst432.consultas} (x{inst432.consultas/inst144.consultas:.0f})")

# --- F. Reparto uniforme vs adaptativo con |C| = 3840, n = 150 (mismo B) ---
print("F. reparto de presupuesto |C|=3840 ...")
Bs = [93696, 187392]          # B = costo de SH con r0 = 2 y r0 = 4
RUNS = 20
F = {"B": Bs, "uniforme": [], "sh": [], "ucb1": [], "uniforme_reg": [], "sh_reg": [], "ucb1_reg": [], "frac_ceros_uniforme": [], "b_por_config": []}
for B in Bs:
    r0 = 1
    while costo_sh_formula(3840, r0 + 1) <= B: r0 += 1
    ok = {"uniforme": 0, "sh": 0, "ucb1": 0}; reg = {"uniforme": [], "sh": [], "ucb1": []}; ceros = []
    for seed in range(RUNS):
        inst = Instancia(k=K3840, M=n_ENUNCIADO, seed=seed)
        _, p_opt, _ = backtracking(inst)
        rng = random.Random(500 + seed)
        th_u, st = reparto_uniforme(inst, B, rng); ceros.append(st["frac_ceros"])
        th_s, _ = successive_halving(inst, r0, rng)
        th_b, _ = ucb1(inst, B, rng)
        for nombre, th in (("uniforme", th_u), ("sh", th_s), ("ucb1", th_b)):
            p = inst.precision_real(th); ok[nombre] += (p == p_opt); reg[nombre].append(p_opt - p)
    for nombre in ok:
        F[nombre].append(ok[nombre] / RUNS); F[nombre + "_reg"].append(statistics.mean(reg[nombre]))
    F["frac_ceros_uniforme"].append(statistics.mean(ceros)); F["b_por_config"].append(B // 3840)
    print(f"  B={B} (r0_SH={r0}, uniforme b={B//3840}): P(opt) unif {ok['uniforme']/RUNS:.2f} SH {ok['sh']/RUNS:.2f} UCB1 {ok['ucb1']/RUNS:.2f}"
          f" | perdida pts: unif {100*statistics.mean(reg['uniforme']):.1f} SH {100*statistics.mean(reg['sh']):.1f} UCB1 {100*statistics.mean(reg['ucb1']):.1f}")
RES["F_reparto_3840"] = F

with open("resultados_rubrica.json", "w") as f:
    json.dump(RES, f, indent=1)

# --- Figura ---
fig, ax = plt.subplots(2, 2, figsize=(12, 8.4))
xs = [C * n_ENUNCIADO for C in A["C"]]
ax[0, 0].loglog(xs, A["t"], "o", color=AZUL, ms=9, label="tiempo medido")
ax[0, 0].loglog(xs, [A["ajuste_a_b"][0] * C + A["ajuste_a_b"][1] * C * n_ENUNCIADO for C in A["C"]], "--", color=GRIS, label="teórico a·|C| + b·|C|·n")
ax[0, 0].set(xlabel="|C|·n (n = 150)", ylabel="tiempo (s)", title=f"Backtracking, peor caso: pendiente {A['pend_C']:.2f} (teoría 1)"); ax[0, 0].legend()
ax[0, 1].plot(A["n"], A["t_n"], "o", color=AZUL, ms=9, label="tiempo medido")
ax[0, 1].plot(A["n"], [A["ajuste_a_b"][0] * 3840 + A["ajuste_a_b"][1] * 3840 * n for n in A["n"]], "--", color=GRIS, label="teórico a·|C| + b·|C|·n")
ax[0, 1].set(xlabel="n (instancias de prueba), |C| = 3840", ylabel="tiempo (s)", title=f"Lineal en n (+ término fijo por hoja)"); ax[0, 1].legend()
nombres = ["Backtracking\npeor caso", "Backtracking\ncon poda (media)", "Successive\nHalving (n₀=2)"]
vals = [3840 * 150, RES["B_poda"]["consultas_media"], Cc[3840]["medido"]]
bars = ax[1, 0].bar(nombres, vals, color=[GRIS, AZUL, NARANJA], width=0.6)
ax[1, 0].set_yscale("log"); ax[1, 0].set(ylabel="consultas al modelo (escala log)", title="|C| = 3840, n = 150")
for b, v in zip(bars, vals): ax[1, 0].text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,.0f}".replace(",", " "), ha="center")
w = 0.26; xi = np.arange(len(Bs))
for j, (nom, col, et) in enumerate((("uniforme", GRIS, "Uniforme"), ("sh", NARANJA, "Successive Halving"), ("ucb1", AZUL, "UCB1"))):
    vv = [100 * v for v in F[nom + "_reg"]]
    ax[1, 1].bar(xi + (j - 1) * w, vv, w, color=col, label=et)
    for xx, v in zip(xi + (j - 1) * w, vv): ax[1, 1].text(xx, v + 0.03, f"{v:.1f}", ha="center", fontsize=9)
ax[1, 1].set_xticks(xi); ax[1, 1].set_xticklabels([f"B = {B:,}".replace(",", " ") for B in Bs])
ax[1, 1].set(ylabel="pérdida de precisión (puntos %)", title="Mismo presupuesto B, |C| = 3840"); ax[1, 1].legend()
plt.tight_layout(); plt.savefig("graficas/e6_parametros_enunciado.png", dpi=150); plt.close()
print("Listo: resultados_rubrica.json y graficas/e6_parametros_enunciado.png")
