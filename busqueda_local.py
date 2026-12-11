"""
Variante 2 - Busqueda local por descenso de coordenadas (Proyecto Oraculo, AyD 2026-II).

Se busca sobre las 100 instancias de `busqueda` con el oraculo real:
    oraculo.evaluar(config, busqueda, semilla=1).precision
Una "pasada" recorre las 5 ranuras; en cada una, con las otras fijas, se eligen
las opciones de esa ranura. Para tras I pasadas o si una pasada no cambia nada.

La UNICA funcion que cambia segun la regla es `_elegir_opcion` (la que elige el indice
de la ranura en turno). El resto (Medidor, busqueda_local) es el descenso de coordenadas
original: solo le pasa `regla` a `_elegir_opcion`.

  regla 0: version original.
  regla 1: al terminar la pasada, se prueba un indice nuevo en CUALQUIER ranura; si la
           precision sube, se acepta.
  regla 2: en cada ranura se guardan los dos mejores indices y se siguen los dos caminos;
           se devuelve el de mayor precision.
  regla 3: las ranuras se parten en dos grupos; la busqueda corre en cada grupo con el otro
           grupo fijo; se devuelve la mejor.
"""
import os
import random

RANURAS = ["rol", "estrategia", "formato", "estilo", "cierre"]   # mismo orden que oraculo.RANURAS
K = 8                                                            # opciones por ranura (indices 0..7)
L = len(RANURAS)


class Medidor:
    """Precision de una configuracion sobre las instancias de busqueda (con memoria)."""

    def __init__(self, oraculo, instancias, semilla=1, temperatura=0.0):
        self.oraculo, self.instancias = oraculo, instancias
        self.semilla, self.temperatura = semilla, temperatura
        self.memo = {}

    def config(self, theta):
        d = {r: int(o) for r, o in zip(RANURAS, theta)}
        d["temperatura"] = self.temperatura
        return d

    def __call__(self, theta):
        t = tuple(theta)
        if t not in self.memo:
            r = self.oraculo.evaluar(self.config(t), self.instancias, semilla=self.semilla)
            self.memo[t] = r.precision
        return self.memo[t]


def _mejor_opcion(medir, theta, c):
    """Con las otras ranuras fijas, prueba las K opciones de la ranura c; solo cambia si una mejora."""
    mejor, mejor_p = list(theta), medir(theta)
    for o in range(K):
        if o == theta[c]:
            continue
        cand = list(theta[:c]) + [o] + list(theta[c + 1:])
        p = medir(cand)
        if p > mejor_p:
            mejor, mejor_p = cand, p
    return mejor


def _elegir_opcion(medir, caminos, c, regla=0, ultima=False):
    """FUNCION MODIFICADA: elige el indice de la ranura c (la del turno).

    `caminos` es la lista de configuraciones que se siguen (una sola en las reglas 0 y 1).
    `ultima` indica que c es la ultima ranura de la pasada. Devuelve la nueva lista de caminos.
    """
    if regla == 3:
        # Dos grupos de ranuras: camino 0 solo mueve el grupo A, camino 1 solo el grupo B.
        if len(caminos) == 1:
            caminos = [list(caminos[0]), list(caminos[0])]
        mitad = (L + 1) // 2
        nuevos = []
        for p, th in enumerate(caminos):
            en_su_grupo = (c < mitad) == (p == 0)
            nuevos.append(_mejor_opcion(medir, th, c) if en_su_grupo else list(th))
        return nuevos

    if regla == 2:
        # Se guardan los dos mejores indices y se siguen los dos caminos.
        actuales = {tuple(t) for t in caminos}
        cands = {}
        for th in caminos:
            for o in range(K):
                cand = tuple(list(th[:c]) + [o] + list(th[c + 1:]))
                cands[cand] = medir(cand)
        orden = sorted(cands.items(), key=lambda kv: (-kv[1], kv[0] not in actuales))
        return [list(t) for t, _ in orden[:2]]

    # Reglas 0 y 1: un solo camino.
    nuevo = _mejor_opcion(medir, caminos[0], c)
    if regla == 1 and ultima:
        # Fin de la pasada: probar un indice nuevo en CUALQUIER ranura; si la precision sube, se acepta.
        for c2 in range(L):
            for o in range(K):
                if o == nuevo[c2]:
                    continue
                cand = nuevo[:c2] + [o] + nuevo[c2 + 1:]
                if medir(cand) > medir(nuevo):
                    nuevo = cand
    return [nuevo]


def busqueda_local(oraculo, instancias, I=5, regla=0, seed=0, inicio=None, semilla_oraculo=1):
    """Descenso de coordenadas. Devuelve (theta, precision, info)."""
    medir = Medidor(oraculo, instancias, semilla=semilla_oraculo)
    rng = random.Random(seed)
    theta0 = list(inicio) if inicio is not None else [rng.randrange(K) for _ in range(L)]
    caminos, pasadas = [theta0], 0
    for _ in range(I):
        pasadas += 1
        antes = [tuple(t) for t in caminos]
        for c in range(L):
            caminos = _elegir_opcion(medir, caminos, c, regla, ultima=(c == L - 1))
        if [tuple(t) for t in caminos] == antes:      # convergencia: la pasada no cambio nada
            break
    theta = tuple(max(caminos, key=lambda t: medir(t)))
    return theta, medir(theta), {"pasadas": pasadas, "configs_evaluadas": len(medir.memo), "inicio": tuple(theta0)}


def guardar_salida(nombre, regla, theta, precision, info, n_instancias, carpeta="sustentacion"):
    """Imprime y guarda sustentacion/salida_regla<N>.txt (configuracion + precision sobre las instancias)."""
    texto = "\n".join([
        f"Integrante: {nombre}",
        f"Variante: Busqueda local   Regla: {regla}",
        "Configuracion elegida: " + ", ".join(f"{r}={o}" for r, o in zip(RANURAS, theta)) + ", temperatura=0.0",
        f"Precision sobre las {n_instancias} instancias de busqueda: {precision:.1%}",
        f"Pasadas: {info['pasadas']}   Configuraciones evaluadas: {info['configs_evaluadas']}",
    ])
    print(texto)
    os.makedirs(os.path.join(carpeta, "capturas"), exist_ok=True)
    with open(os.path.join(carpeta, f"salida_regla{regla}.txt"), "w", encoding="utf-8") as f:
        f.write(texto + "\n")
    return texto
