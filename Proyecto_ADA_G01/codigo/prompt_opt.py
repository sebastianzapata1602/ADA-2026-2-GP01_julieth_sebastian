"""
Optimizacion de configuraciones de prompt bajo presupuesto de consultas.
Proyecto semestral - Analisis y Diseno de Algoritmos 2026-2.

Modelo sintetico (simula el LLM sin GPU):
  - L = 5 categorias (Rol, Estrategia, Formato, Verificacion, Recordatorio),
    la categoria c tiene k_c opciones. N = k_1 * ... * k_L configuraciones.
  - Universo de reglas de formato U = {0..r-1}  (bitmask de r bits).
  - Cada opcion (c, o) "cubre" un subconjunto de reglas S[c][o].
  - Conflictos OCULTOS: algunos pares de opciones de categorias distintas se anulan
    (si ambas se eligen, ninguna aporta reglas) -> NO independencia. Los algoritmos
    no conocen los conflictos: solo el LLM (la consulta) los revela.
  - Cada instancia de prueba i exige un conjunto de reglas R_i.
  - Consulta(theta, i) = 1 si R_i esta contenido en las reglas efectivas de theta,
    0 si no (evaluacion todo-o-nada). Cada llamada cuenta como 1 consulta al LLM.
  - Precision real acc(theta) = (1/M) * sum_i Consulta(theta, i).
"""
import itertools
import math
import random

CATEGORIAS = ["Rol", "Estrategia", "Formato", "Verificacion", "Recordatorio"]


class Instancia:
    """Problema generado: opciones, conflictos, instancias de prueba y contador de consultas."""

    def __init__(self, k, M, r=12, q=0.18, reglas_min=2, reglas_max=4, p_conf=0.08, seed=0, L=5):
        rng = random.Random(seed)
        if not isinstance(k, int):
            L = len(k)                      # k como lista: una entrada por categoria (L se deduce)
        self.L = L
        self.k = [k] * L if isinstance(k, int) else list(k)
        self.M = M
        self.r = r
        # S[c][o] = bitmask de reglas que cubre la opcion o de la categoria c
        self.S = [[sum(1 << b for b in range(r) if rng.random() < q) for _ in range(kc)] for kc in self.k]
        # conflictos[(c,o)] = conjunto de (c2,o2) con los que choca
        self.conf = {}
        for c1 in range(L):
            for c2 in range(c1 + 1, L):
                for o1 in range(self.k[c1]):
                    for o2 in range(self.k[c2]):
                        if rng.random() < p_conf:
                            self.conf.setdefault((c1, o1), set()).add((c2, o2))
                            self.conf.setdefault((c2, o2), set()).add((c1, o1))
        # R[i] = bitmask de reglas que exige la instancia i
        self.R = [sum(1 << b for b in rng.sample(range(r), rng.randint(reglas_min, reglas_max))) for _ in range(M)]
        self.consultas = 0

    @property
    def N(self):
        return math.prod(self.k)

    def cobertura(self, theta):
        """Reglas efectivas de una configuracion (parcial o completa): union de las opciones no anuladas."""
        cov = 0
        for c, o in enumerate(theta):
            anulada = any((c2, theta[c2]) in self.conf.get((c, o), ()) for c2 in range(len(theta)) if c2 != c)
            if not anulada:
                cov |= self.S[c][o]
        return cov

    def consulta(self, cov, i):
        """UNA consulta al LLM simulado: exito (1) si la configuracion cumple todas las reglas de la instancia i."""
        self.consultas += 1
        return 1 if (self.R[i] & ~cov) == 0 else 0

    def precision_real(self, theta):
        """Precision exacta (solo para medir calidad en experimentos; NO cuenta consultas)."""
        cov = self.cobertura(theta)
        return sum(1 for Ri in self.R if (Ri & ~cov) == 0) / self.M

    def configuraciones(self):
        return itertools.product(*[range(kc) for kc in self.k])


def instancia_peor_caso(k, M, r=12, seed=0):
    """Instancia adversaria: TODOS los pares de opciones de categorias distintas chocan.
    Toda configuracion completa tiene precision 0, pero la cota optimista nunca puede
    descartar ramas (la ultima categoria, sola, cubre todas las reglas). La poda no corta nada."""
    inst = Instancia(k, M, r=r, p_conf=1.0, seed=seed)
    todas = (1 << r) - 1
    inst.S[-1] = [todas] * inst.k[-1]
    return inst


# ---------------------------------------------------------------------------
# Algoritmo 1: Backtracking con poda por cota superior (EXACTO)
# ---------------------------------------------------------------------------
def backtracking(inst, podar=True):
    """Devuelve (mejor_config, mejor_precision, stats). Evalua cada hoja en las M instancias."""
    L, M = inst.L, inst.M
    # union_suf[d] = union de reglas de TODAS las opciones de las categorias d..L-1
    union_suf = [0] * (L + 1)
    for d in range(L - 1, -1, -1):
        union_suf[d] = union_suf[d + 1]
        for s in inst.S[d]:
            union_suf[d] |= s
    mejor = {"cfg": None, "aciertos": -1}
    stats = {"nodos": 0, "hojas": 0, "podas": 0}

    def cota(parcial):
        # Cota optimista (usa solo lo DECLARADO por cada instruccion, no consulta al LLM):
        # supone que no hay conflictos (las interacciones son ocultas, solo el LLM las revela)
        # y que las categorias restantes aportan TODAS sus reglas.
        cov = union_suf[len(parcial)]
        for c, o in enumerate(parcial):
            cov |= inst.S[c][o]
        return sum(1 for Ri in inst.R if (Ri & ~cov) == 0)

    def rec(parcial):
        stats["nodos"] += 1
        if len(parcial) == L:                       # hoja: M consultas al LLM
            stats["hojas"] += 1
            cov = inst.cobertura(parcial)
            aciertos = sum(inst.consulta(cov, i) for i in range(M))
            if aciertos > mejor["aciertos"]:
                mejor["aciertos"], mejor["cfg"] = aciertos, tuple(parcial)
            return
        for o in range(inst.k[len(parcial)]):
            parcial.append(o)
            if podar and cota(parcial) <= mejor["aciertos"]:
                stats["podas"] += 1                 # la rama no puede superar a la mejor
            else:
                rec(parcial)
            parcial.pop()

    rec([])
    return mejor["cfg"], mejor["aciertos"] / M, stats


def fuerza_bruta(inst):
    """Referencia ingenua para verificar exactitud: evalua las N configuraciones en las M instancias."""
    mejor, mejor_cfg = -1, None
    for theta in inst.configuraciones():
        cov = inst.cobertura(theta)
        a = sum(inst.consulta(cov, i) for i in range(inst.M))
        if a > mejor:
            mejor, mejor_cfg = a, theta
    return mejor_cfg, mejor / inst.M


# ---------------------------------------------------------------------------
# Estimacion por muestreo (comun a los algoritmos con presupuesto)
# Cada consulta toma una instancia al azar (con reemplazo) -> Bernoulli(acc(theta)).
# ---------------------------------------------------------------------------
def evaluar_muestra(inst, theta, muestra):
    cov = inst.cobertura(theta)
    return sum(inst.consulta(cov, i) for i in muestra)


# ---------------------------------------------------------------------------
# Algoritmo 2: Successive Halving (Divide y Venceras por rondas)
# ---------------------------------------------------------------------------
def successive_halving(inst, r0, rng):
    """Ronda j: n_j = ceil(N/2^j) supervivientes, cada uno con r_j = r0*2^j preguntas.
    Al final de la ronda se conserva la mitad mejor. Devuelve (ganadora, stats)."""
    S = list(inst.configuraciones())
    r = r0
    rondas, detalle = 0, []
    while len(S) > 1:
        muestra = [rng.randrange(inst.M) for _ in range(r)]    # mismas preguntas para todos en la ronda
        puntajes = [(evaluar_muestra(inst, th, muestra), th) for th in S]
        detalle.append((len(S), r, len(S) * r))
        puntajes.sort(key=lambda x: -x[0])
        S = [th for _, th in puntajes[: math.ceil(len(S) / 2)]]
        r *= 2
        rondas += 1
    return S[0], {"rondas": rondas, "detalle": detalle}


def costo_sh_formula(N, r0):
    """Costo exacto: sum_{j=0}^{R-1} n_j * r_j con n_j = ceil(N/2^j), r_j = r0*2^j."""
    total, n, r = 0, N, r0
    while n > 1:
        total += n * r
        n, r = math.ceil(n / 2), r * 2
    return total


# ---------------------------------------------------------------------------
# Algoritmo 3: Busqueda local por descenso de coordenadas
# ---------------------------------------------------------------------------
def coordinate_search(inst, s, I, rng, inicio=None, exacta=False):
    """Fija L-1 categorias y prueba las k_c opciones de la restante con s preguntas cada una.
    Una pasada = sum_c k_c * s consultas. Para tras I pasadas o si una pasada no cambia nada.
    exacta=True evalua con las M instancias (s = M) para aislar el efecto de los optimos locales."""
    theta = list(inicio) if inicio is not None else [rng.randrange(kc) for kc in inst.k]
    pasadas = 0
    for _ in range(I):
        pasadas += 1
        muestra = range(inst.M) if exacta else [rng.randrange(inst.M) for _ in range(s)]
        cambio = False
        for c in range(inst.L):
            mejor_o, mejor_p = theta[c], -1
            for o in range(inst.k[c]):
                cand = theta[:c] + [o] + theta[c + 1:]
                p = evaluar_muestra(inst, cand, muestra)
                if p > mejor_p:
                    mejor_o, mejor_p = o, p
            if mejor_o != theta[c]:
                theta[c], cambio = mejor_o, True
        if not cambio:
            break
    return tuple(theta), {"pasadas": pasadas}


# ---------------------------------------------------------------------------
# Algoritmo 4: reparto del presupuesto B
# ---------------------------------------------------------------------------
def reparto_uniforme(inst, B, rng):
    """Cada configuracion recibe b = floor(B/N) preguntas; gana la de mayor promedio."""
    configs = list(inst.configuraciones())
    b = B // len(configs)
    mejor, mejor_th, ceros = -1, None, 0
    for th in configs:
        a = evaluar_muestra(inst, th, [rng.randrange(inst.M) for _ in range(b)])
        ceros += (a == 0)
        if a > mejor:
            mejor, mejor_th = a, th
    return mejor_th, {"b": b, "frac_ceros": ceros / len(configs)}


def ucb1(inst, B, rng):
    """Variante elegida: bandido multi-brazo UCB1 (Auer et al., 2002).
    Cada brazo = configuracion; cada tiro = 1 consulta sobre una pregunta al azar.
    Indice: media_i + sqrt(2 ln t / n_i). Recomienda el brazo mas jugado."""
    import numpy as np
    configs = list(inst.configuraciones())
    N = len(configs)
    covs = [inst.cobertura(th) for th in configs]
    n = np.zeros(N)
    s = np.zeros(N)
    t = 0
    for a in range(N):                       # inicializacion: un tiro por brazo
        s[a] += inst.consulta(covs[a], rng.randrange(inst.M)); n[a] += 1; t += 1
    while t < B:                             # cada paso: O(N) para el argmax -> T = O(B*N)
        a = int(np.argmax(s / n + np.sqrt(2 * math.log(t) / n)))
        s[a] += inst.consulta(covs[a], rng.randrange(inst.M)); n[a] += 1; t += 1
    a = int(np.lexsort((s / n, n))[-1])      # brazo mas jugado (desempate: mayor media)
    return configs[a], {"tiros": t}
