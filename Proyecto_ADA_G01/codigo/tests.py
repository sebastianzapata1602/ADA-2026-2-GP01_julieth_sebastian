"""Pruebas de correccion: python3 tests.py"""
import random
from prompt_opt import (Instancia, instancia_peor_caso, backtracking, fuerza_bruta,
                        successive_halving, costo_sh_formula, coordinate_search)

# 1) El backtracking con poda encuentra la MISMA precision optima que la fuerza bruta
for seed in range(40):
    for k in (2, 3):
        inst = Instancia(k=k, M=60, seed=seed)
        _, p_bt, _ = backtracking(inst, podar=True)
        _, p_fb = fuerza_bruta(inst)
        assert p_bt == p_fb, (seed, k, p_bt, p_fb)
print("OK  backtracking == fuerza bruta en 80 instancias")

# 2) Sin poda: exactamente N*M consultas y sum_{d=0}^{5} k^d nodos
for k in (2, 3, 4):
    inst = Instancia(k=k, M=37, seed=1)
    _, _, st = backtracking(inst, podar=False)
    assert inst.consultas == k**5 * 37
    assert st["nodos"] == sum(k**d for d in range(6))
print("OK  peor caso: consultas = N*M, nodos = (k^6-1)/(k-1)")

# 3) Instancia adversaria: la poda no descarta nada -> N*M consultas
inst = instancia_peor_caso(k=3, M=40)
_, _, st = backtracking(inst, podar=True)
assert inst.consultas == 3**5 * 40 and st["podas"] == 0
print("OK  instancia adversaria: la poda no corta ninguna rama")

# 4) Successive Halving: con N = 2^R consume exactamente r0 * N * log2(N)
for k, r0 in ((2, 1), (4, 1), (4, 3)):
    inst = Instancia(k=k, M=50, seed=2)
    _, st = successive_halving(inst, r0, random.Random(0))
    N = k**5
    R = N.bit_length() - 1
    assert inst.consultas == r0 * N * R == costo_sh_formula(N, r0)
print("OK  Successive Halving: consultas = r0 * N * log2 N")

# 5) Coordinate search: cada pasada usa exactamente 5*k*s consultas
inst = Instancia(k=4, M=50, seed=3)
_, st = coordinate_search(inst, s=10, I=3, rng=random.Random(0))
assert inst.consultas == st["pasadas"] * 5 * 4 * 10
print("OK  Coordinate search: consultas = pasadas * 5 * k * s")

# 6) Parametros del enunciado: |C| = 3840 (k = 8,6,5,4,4), n = 150
K3840 = [8, 6, 5, 4, 4]
inst = instancia_peor_caso(K3840, 150)
assert inst.N == 3840 and inst.L == 5
_, _, st = backtracking(inst, podar=True)
assert inst.consultas == 3840 * 150 == 576000 and st["podas"] == 0
assert st["nodos"] == 1 + 8 + 8*6 + 8*6*5 + 8*6*5*4 + 3840      # 5097 nodos
print("OK  |C|=3840, n=150: peor caso = 576 000 consultas, 5 097 nodos, 0 podas")

# 7) Successive Halving con |C| no potencia de 2: cota N*n0*ceil(log2 N) <= T <= N*n0*R + n0*(2^R - 1)
import math
for N, k in ((3840, K3840), (144, [4, 3, 3, 2, 2]), (432, [4, 3, 3, 2, 2, 3])):
    inst = Instancia(k=k, M=150, seed=4)
    successive_halving(inst, 2, random.Random(0))
    R = math.ceil(math.log2(N))
    assert inst.consultas == costo_sh_formula(N, 2)
    assert N * 2 * R <= inst.consultas <= N * 2 * R + 2 * (2**R - 1)
print("OK  SH |C|=3840/432/144: N*n0*R <= T <= N*n0*R + n0*(2^R-1); T(3840,2) = 93 696")

# 8) Variante con temperatura |C| = 432 = 144*3 (k_max = 4): peor caso 432 * 150 consultas
inst = instancia_peor_caso([4, 3, 3, 2, 2, 3], 150)
assert inst.L == 6 and inst.N == 432
backtracking(inst, podar=True)
assert inst.consultas == 432 * 150 == 64800
print("OK  |C|=432 (con temperatura): peor caso = 64 800 consultas")

# 9) Coordinate search con k_max = 4, |C| = 144: una pasada = sum(k_i) * n0 consultas
inst = Instancia(k=[4, 3, 3, 2, 2], M=150, seed=5)
_, st = coordinate_search(inst, s=2, I=4, rng=random.Random(0))
assert inst.consultas == st["pasadas"] * (4 + 3 + 3 + 2 + 2) * 2 <= 4 * 5 * 4 * 2
print("OK  Coordinate search k_max=4: consultas = pasadas*sum(k_i)*n0 <= I*5*k_max*n0")
