"""
Validacion experimental. Ejecutar:  python3 experimentos.py
Genera graficas en ./graficas y resultados numericos en ./resultados.json
"""
import json
import math
import os
import random
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prompt_opt import (Instancia, instancia_peor_caso, backtracking, successive_halving,
                        costo_sh_formula, coordinate_search, reparto_uniforme, ucb1)

os.makedirs("graficas", exist_ok=True)
AZUL, NARANJA, AQUA, AMARILLO, GRIS = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.edgecolor": "#999999"})
RES = {}
KS = [2, 3, 4, 5, 6, 7]            # 6 tamanos: N = k^5 = 32 ... 16807


def cronometrar(crear, correr, rep=3):
    """Mediana de rep ejecuciones. La instancia se crea FUERA del cronometro (crear()),
    solo se mide el algoritmo (correr(inst)). Devuelve (tiempo, consultas, salida)."""
    tiempos = []
    for _ in range(rep):
        inst = crear()
        t0 = time.perf_counter()
        salida = correr(inst)
        tiempos.append(time.perf_counter() - t0)
    return statistics.median(tiempos), inst.consultas, salida


def ajuste_c(xs, ts):
    """Constante c que mejor ajusta t = c*x (minimos cuadrados por el origen)."""
    return sum(x * t for x, t in zip(xs, ts)) / sum(x * x for x in xs)


def pendiente_loglog(xs, ys):
    lx, ly = [math.log(x) for x in xs], [math.log(y) for y in ys]
    mx, my = statistics.mean(lx), statistics.mean(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


# ---------------------------------------------------------------------------
# E1. Backtracking: tiempo vs N (M fijo) y vs M (N fijo); poda vs peor caso
# ---------------------------------------------------------------------------
print("E1 backtracking ...")
M = 100
e1 = {"N": [], "t_peor": [], "q_peor": [], "t_poda": [], "q_poda": [], "nodos_poda": []}
for k in KS:
    t, q, _ = cronometrar(lambda: instancia_peor_caso(k, M), lambda inst: backtracking(inst, podar=True))
    qs, ts = [], []
    for seed in range(5):                     # instancias aleatorias: promedio de 5
        inst = Instancia(k=k, M=M, seed=seed)
        t0 = time.perf_counter()
        _, _, st = backtracking(inst, podar=True)
        ts.append(time.perf_counter() - t0)
        qs.append(inst.consultas)
    e1["N"].append(k ** 5); e1["t_peor"].append(t); e1["q_peor"].append(q)
    e1["t_poda"].append(statistics.mean(ts)); e1["q_poda"].append(statistics.mean(qs))
    print(f"  k={k} N={k**5:6d}  peor: {q:9d} consultas {t:7.3f}s   poda: {statistics.mean(qs):9.0f} consultas")

NM = [n * M for n in e1["N"]]
c1 = ajuste_c(NM, e1["t_peor"])
e1["c"] = c1
e1["pendiente_loglog"] = pendiente_loglog(e1["N"], e1["t_peor"])

# variando M con N fijo (k=4, N=1024)
e1b = {"M": [50, 100, 200, 400, 800, 1600], "t": [], "q": []}
for Mi in e1b["M"]:
    t, q, _ = cronometrar(lambda: instancia_peor_caso(4, Mi), lambda inst: backtracking(inst, podar=True))
    e1b["t"].append(t); e1b["q"].append(q)
e1b["pendiente_loglog"] = pendiente_loglog(e1b["M"], e1b["t"])
RES["E1"], RES["E1b"] = e1, e1b

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].loglog(e1["N"], e1["t_peor"], "o", color=AZUL, ms=8, label="medido (peor caso)")
ax[0].loglog(e1["N"], [c1 * x for x in NM], "--", color=GRIS, label=f"teórico  c·N·M,  c={c1:.2e} s")
ax[0].set(xlabel="N = k⁵ (configuraciones)", ylabel="tiempo (s)",
          title=f"Backtracking peor caso, M={M}\npendiente log-log = {e1['pendiente_loglog']:.2f} (teoría: 1)")
ax[0].legend()
c1b = ajuste_c([1024 * m for m in e1b["M"]], e1b["t"])
ax[1].loglog(e1b["M"], e1b["t"], "o", color=AZUL, ms=8, label="medido (peor caso)")
ax[1].loglog(e1b["M"], [c1b * 1024 * m for m in e1b["M"]], "--", color=GRIS, label="teórico  c·N·M")
ax[1].set(xlabel="M (instancias de prueba)", ylabel="tiempo (s)",
          title=f"Backtracking peor caso, N=1024\npendiente log-log = {e1b['pendiente_loglog']:.2f} (teoría: 1)")
ax[1].legend()
ax[2].loglog(e1["N"], e1["q_peor"], "o-", color=GRIS, ms=7, label="peor caso = N·M")
ax[2].loglog(e1["N"], e1["q_poda"], "o-", color=AZUL, ms=7, label="con poda (instancias aleatorias)")
ax[2].set(xlabel="N = k⁵", ylabel="consultas al LLM", title="Efecto de la poda por cota superior")
ax[2].legend()
plt.tight_layout(); plt.savefig("graficas/e1_backtracking.png", dpi=150); plt.close()

# ---------------------------------------------------------------------------
# E2. Successive Halving: consultas exactas = r0*N*log2 N, independiente de M
# ---------------------------------------------------------------------------
print("E2 successive halving ...")
e2 = {"N": [], "q": [], "q_formula": [], "t": []}
for k in KS:
    t, q, _ = cronometrar(lambda: Instancia(k=k, M=500, seed=0),
                          lambda inst: successive_halving(inst, 1, random.Random(0)))
    e2["N"].append(k ** 5); e2["q"].append(q); e2["q_formula"].append(costo_sh_formula(k ** 5, 1)); e2["t"].append(t)
e2_M = {"M": [100, 200, 400, 800, 1600], "q": []}
for Mi in e2_M["M"]:
    inst = Instancia(k=4, M=Mi, seed=0)
    successive_halving(inst, 1, random.Random(0))
    e2_M["q"].append(inst.consultas)
NlogN = [n * math.log2(n) for n in e2["N"]]
# Tiempo de CPU: a*N (crear y ordenar candidatos, coberturas) + b*N*log2 N (consultas). Minimos cuadrados 2x2.
import numpy as np
A = np.array([[n, n * math.log2(n)] for n in e2["N"]])
w = 1 / np.array(e2["t"])                      # error relativo (todos los tamanos pesan igual)
(a2, b2), *_ = np.linalg.lstsq(A * w[:, None], np.ones(len(KS)), rcond=None)
e2["ajuste_a_b"] = [float(a2), float(b2)]
e2["error_rel_max_ajuste"] = float(max(abs(A[i] @ [a2, b2] - e2["t"][i]) / e2["t"][i] for i in range(len(KS))))
e2["pendiente_loglog_t_vs_NlogN"] = pendiente_loglog(NlogN, e2["t"])
RES["E2"], RES["E2_M"] = e2, e2_M

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ax[0].loglog(e2["N"], e2["q"], "o", color=NARANJA, ms=9, label="consultas medidas")
ax[0].loglog(e2["N"], [n * math.log2(n) for n in e2["N"]], "--", color=GRIS, label="r₀·N·log₂N (r₀=1)")
ax[0].set(xlabel="N", ylabel="consultas", title="Successive Halving: consultas vs teoría"); ax[0].legend()
ax[1].loglog(e2["N"], e2["t"], "o", color=NARANJA, ms=8, label="medido")
ax[1].loglog(e2["N"], [a2 * n + b2 * x for n, x in zip(e2["N"], NlogN)], "--", color=GRIS, label="teórico a·N + b·N·log₂N")
ax[1].set(xlabel="N", ylabel="tiempo (s)", title="Successive Halving: tiempo"); ax[1].legend()
ax[2].plot(e2_M["M"], e2_M["q"], "o-", color=NARANJA, ms=8)
ax[2].set(xlabel="M (instancias disponibles)", ylabel="consultas", ylim=(0, max(e2_M["q"]) * 1.3),
          title="Consultas independientes de M (N=1024)")
plt.tight_layout(); plt.savefig("graficas/e2_successive_halving.png", dpi=150); plt.close()

# ---------------------------------------------------------------------------
# E3. Coordinate search: consultas = pasadas*5*k*s ; riesgo de optimos locales
# ---------------------------------------------------------------------------
print("E3 coordinate search ...")
s, I = 20, 3
e3 = {"k": KS, "q": [], "pasadas": [], "q_por_pasada": [], "formula_por_pasada": [], "t": []}
for k in KS:
    t, q, (_, st) = cronometrar(lambda: Instancia(k=k, M=200, seed=0),
                                lambda inst: coordinate_search(inst, s, I, random.Random(1)))
    e3["q"].append(q); e3["pasadas"].append(st["pasadas"]); e3["t"].append(t)
    e3["q_por_pasada"].append(q / st["pasadas"]); e3["formula_por_pasada"].append(5 * k * s)

# optimos locales: evaluacion exacta (sin ruido), 30 instancias x 20 arranques
e3_loc = {"p_conf": [0.0, 0.05, 0.1, 0.2, 0.3], "frac_optimo": [], "razon_media": []}
for pc in e3_loc["p_conf"]:
    hits, razones = 0, []
    for seed in range(30):
        inst = Instancia(k=4, M=200, seed=seed, p_conf=pc)
        _, p_opt, _ = backtracking(inst)
        rng = random.Random(seed)
        for _ in range(20):
            th, _ = coordinate_search(inst, 0, 50, rng, exacta=True)
            p = inst.precision_real(th)
            hits += (p == p_opt)
            razones.append(p / p_opt if p_opt > 0 else 1.0)
    e3_loc["frac_optimo"].append(hits / 600); e3_loc["razon_media"].append(statistics.mean(razones))
    print(f"  p_conf={pc}: llega al optimo global {hits/600:.1%}, precision relativa media {statistics.mean(razones):.3f}")
RES["E3"], RES["E3_loc"] = e3, e3_loc

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(KS, e3["q_por_pasada"], "o", color=AQUA, ms=9, label="consultas medidas / pasada")
ax[0].plot(KS, e3["formula_por_pasada"], "--", color=GRIS, label=f"teórico 5·k·s  (s={s})")
ax[0].set(xlabel="k (opciones por categoría)", ylabel="consultas por pasada",
          title=f"Coordinate search: lineal en k (máx. I={I} pasadas)")
ax[0].legend()
ax[1].bar([str(p) for p in e3_loc["p_conf"]], [100 * f for f in e3_loc["frac_optimo"]], color=AQUA, width=0.6)
for i, f in enumerate(e3_loc["frac_optimo"]):
    ax[1].text(i, 100 * f + 1.5, f"{100*f:.0f}%", ha="center")
ax[1].set(xlabel="probabilidad de conflicto entre instrucciones", ylabel="% de arranques que llegan al óptimo",
          ylim=(0, 105), title="Más dependencia → más óptimos locales")
plt.tight_layout(); plt.savefig("graficas/e3_coordinate_search.png", dpi=150); plt.close()

# ---------------------------------------------------------------------------
# E4. Reparto de presupuesto: uniforme vs adaptativo (Successive Halving y UCB1)
# ---------------------------------------------------------------------------
print("E4 reparto de presupuesto ...")
k4, N4 = 3, 243
presupuestos = [2048, 4096, 8192, 16384, 32768]   # B >= costo de SH con r0=1 (2003 para N=243)
e4 = {"B": presupuestos, "consultas_usadas": [], "uniforme": [], "sh": [], "ucb1": [],
      "uniforme_reg": [], "sh_reg": [], "ucb1_reg": [], "frac_ceros_uniforme": []}
RUNS = 40
for B in e4["B"]:
    r0 = 1
    while costo_sh_formula(N4, r0 + 1) <= B:
        r0 += 1
    assert costo_sh_formula(N4, r0) <= B
    ok = {"uniforme": 0, "sh": 0, "ucb1": 0}
    usadas = {"uniforme": [], "sh": [], "ucb1": []}
    reg = {"uniforme": [], "sh": [], "ucb1": []}
    ceros = []
    for seed in range(RUNS):
        inst = Instancia(k=k4, M=200, seed=seed)
        _, p_opt, _ = backtracking(inst)
        rng = random.Random(1000 + seed)
        q0 = inst.consultas
        th_u, st = reparto_uniforme(inst, B, rng); ceros.append(st["frac_ceros"])
        q1 = inst.consultas
        th_s, _ = successive_halving(inst, r0, rng)
        q2 = inst.consultas
        th_b, _ = ucb1(inst, B, rng)
        q3 = inst.consultas
        usadas["uniforme"].append(q1 - q0); usadas["sh"].append(q2 - q1); usadas["ucb1"].append(q3 - q2)
        assert max(q1 - q0, q2 - q1, q3 - q2) <= B
        for nombre, th in (("uniforme", th_u), ("sh", th_s), ("ucb1", th_b)):
            p = inst.precision_real(th)
            ok[nombre] += (p == p_opt)
            reg[nombre].append(p_opt - p)
    for nombre in ok:
        e4[nombre].append(ok[nombre] / RUNS)
        e4[nombre + "_reg"].append(statistics.mean(reg[nombre]))
    e4["frac_ceros_uniforme"].append(statistics.mean(ceros))
    e4["consultas_usadas"].append({n: statistics.mean(v) for n, v in usadas.items()})
    print(f"  B={B:6d} (r0_SH={r0})  P(opt): unif {ok['uniforme']/RUNS:.2f}  SH {ok['sh']/RUNS:.2f}  "
          f"UCB1 {ok['ucb1']/RUNS:.2f}   ceros uniforme {statistics.mean(ceros):.0%}")
RES["E4"] = e4

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for nombre, col, et in (("uniforme", GRIS, "Uniforme"), ("sh", NARANJA, "Successive Halving"), ("ucb1", AZUL, "UCB1")):
    ax[0].plot(presupuestos, [100 * v for v in e4[nombre]], "o-", color=col, ms=7, label=et)
    ax[1].plot(presupuestos, [100 * v for v in e4[nombre + "_reg"]], "o-", color=col, ms=7, label=et)
for a in ax:
    a.set_xscale("log", base=2); a.set_xticks(presupuestos); a.set_xticklabels([str(b) for b in presupuestos])
    a.set_xlabel(f"presupuesto B en consultas (N = {N4}, 40 instancias por punto)"); a.legend()
ax[0].set(ylabel="% de corridas que eligen el óptimo", ylim=(0, 105), title="Mismo presupuesto, distinta eficacia")
ax[1].set(ylabel="pérdida de precisión (puntos %)", ylim=(0, None), title="Arrepentimiento: óptimo − elegida")
plt.tight_layout(); plt.savefig("graficas/e4_reparto_presupuesto.png", dpi=150); plt.close()

# ---------------------------------------------------------------------------
# E5. Variante temperatura: 6a decision con 3 niveles -> N' = 3N, peor caso 3*N*M
# ---------------------------------------------------------------------------
e5 = {"k": [2, 3, 4], "q_sin_temp": [], "q_con_temp": []}
for k in e5["k"]:
    a = Instancia(k=k, M=50, seed=0); backtracking(a, podar=False)
    b = Instancia(k=[k] * 5 + [3], M=50, seed=0, L=6); backtracking(b, podar=False)
    e5["q_sin_temp"].append(a.consultas); e5["q_con_temp"].append(b.consultas)
RES["E5_temperatura"] = e5

with open("resultados.json", "w") as f:
    json.dump(RES, f, indent=1)
print("Listo: graficas/*.png y resultados.json")
