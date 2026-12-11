# Optimización de prompts bajo presupuesto de consultas

Proyecto semestral — Análisis y Diseño de Algoritmos 2026-2 · Grupo 01.
Autores: Juan Sebastian Zapata Zapata y Julieth Maryori Vallejos Sanchez.

## Archivos

| Archivo | Qué contiene |
| --- | --- |
| `prompt_opt.py` | Generador de instancias sintéticas + los algoritmos: backtracking con poda (exacto), Successive Halving, Coordinate Search, reparto uniforme y UCB1 (variante elegida) |
| `tests.py` | Pruebas de corrección: backtracking = fuerza bruta, conteos exactos de consultas |
| `experimentos.py` | Validación experimental: mide tiempos y consultas para 6 tamaños de N, genera las gráficas |
| `graficas/` | `e1_backtracking.png`, `e2_successive_halving.png`, `e3_coordinate_search.png`, `e4_reparto_presupuesto.png` |
| `resultados.json` | Todos los números medidos |
| `experimentos_rubrica.py` | Validación con los parámetros del enunciado: |C| = 3 840, n = 150, k_max = 4, |C| = 144 y 432 (sección 9 del informe; la gráfica es la Figura 5). Genera `graficas/e6_parametros_enunciado.png` y `resultados_rubrica.json` |

## Cómo reproducir

Requiere Python 3.10+ con `numpy` y `matplotlib` (funciona igual en Colab).

```
python3 tests.py          # < 1 s
python3 experimentos.py   # ~30 s, escribe graficas/ y resultados.json
python3 experimentos_rubrica.py   # ~90 s, parámetros del enunciado (|C| = 3 840, n = 150)
```

Todo es determinista (semillas fijas), salvo los tiempos de reloj, que varían un poco entre máquinas.

## Modelo sintético (resumen)

- 5 categorías con k opciones cada una → N = k⁵ configuraciones; M instancias de prueba.
- Cada instrucción declara qué reglas de formato cubre (bitmask). Cada instancia exige un conjunto de reglas.
- Hay **conflictos ocultos** entre pares de instrucciones (si ambas se eligen, se anulan): esto crea dependencia entre categorías y solo el "LLM" los revela.
- `consulta(θ, i)` = 1 si la configuración θ cumple todas las reglas de la instancia i (todo-o-nada). Cada llamada suma 1 al contador `inst.consultas` (= una llamada a GPU).
