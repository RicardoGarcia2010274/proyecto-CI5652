import random
import time
from typing import Callable
from assignment_2.grasp import Graph, _mejora_local


def funcion_evaluacion(solucion: dict[int, int]) -> int:
    return len(set(solucion.values())) if solucion else 0


def aco_algorithm(
    grafo: Graph,
    tiempo_limite: float = 30.0,
    num_hormigas: int = 6,
    alpha: float = 1.0,
    beta: float = 4.5,
    rho: float = 0.40,
    q: float = 20.0,
    usar_mejora_local: bool = True,
    deadline: float | None = None,
    on_best: Callable[[dict[int, int], int], None] | None = None,
    semilla: int | None = None,
) -> dict[int, int]:
    """
    ACO de alto rendimiento para Coloración de Grafos:
      - Mapeo interno a índices contiguos 0..N-1 (listas planas en lugar de dicts).
      - Evaporación diferida O(1) mediante factor de escala.
      - Cálculo vectorizado en bucle único para la heurística RLF.
      - Mejora local aplicada solo a la mejor hormiga de cada iteración (Acción Daemon).
    """
    if num_hormigas <= 0:
        raise ValueError("num_hormigas debe ser mayor que cero")
    if not (0.0 < rho <= 1.0):
        raise ValueError("rho debe estar en (0, 1]")

    rng = random.Random(semilla)
    inicio = time.perf_counter()

    vertices_orig = list(grafo.adj_list.keys())
    n = len(vertices_orig)
    if n == 0:
        return {}

    # 1. Mapeo rápido ID original <-> índice 0..n-1
    id_a_idx = {v_id: idx for idx, v_id in enumerate(vertices_orig)}
    adj = [
        [id_a_idx[vec] for vec in grafo.adj_list[v_id] if vec in id_a_idx]
        for v_id in vertices_orig
    ]
    grados = [len(vecinos) for vecinos in adj]

    # Matriz de feromonas n x n (solo se usa la parte no adyacente)
    tau = [[1.0] * n for _ in range(n)]
    escala_evap = 1.0
    factor_evap = 1.0 - rho

    mejor_global_idx: list[int] | None = None
    mejor_k_global = n + 1
    iteracion = 0

    while (time.perf_counter() - inicio) < tiempo_limite:
        iteracion += 1
        soluciones_iter: list[tuple[list[int], int]] = []

        # 2. Construcción de soluciones de la colonia
        for _ in range(num_hormigas):
            if (time.perf_counter() - inicio) >= tiempo_limite:
                break

            sol_idx, k = _construir_hormiga_rapida(
                n, adj, grados, tau, alpha, beta, rng
            )
            soluciones_iter.append((sol_idx, k))

        if not soluciones_iter:
            break

        # Ordenar hormigas de la iteración por número de colores (menor es mejor)
        soluciones_iter.sort(key=lambda x: x[1])
        mejor_iter_sol, mejor_iter_k = soluciones_iter[0]

        # 3. Acción Daemon: aplicar _mejora_local SOLO a la mejor hormiga de la iteración
        if usar_mejora_local and (time.perf_counter() - inicio) < tiempo_limite:
            sol_dict = {vertices_orig[i]: mejor_iter_sol[i] for i in range(n)}
            sol_mejorada = _mejora_local(grafo, sol_dict, rng)
            k_mejorada = funcion_evaluacion(sol_mejorada)
            if k_mejorada < mejor_iter_k:
                mejor_iter_k = k_mejorada
                mejor_iter_sol = [sol_mejorada[v_id] for v_id in vertices_orig]
                soluciones_iter[0] = (mejor_iter_sol, mejor_iter_k)

        if mejor_iter_k < mejor_k_global:
            mejor_k_global = mejor_iter_k
            mejor_global_idx = mejor_iter_sol[:]

        # 4. Evaporación diferida en O(1)
        escala_evap *= factor_evap

        # Re-escalar cada 200 iteraciones para evitar overflow numérico
        if iteracion % 200 == 0 or escala_evap < 1e-12:
            for u in range(n):
                fila = tau[u]
                for v in range(n):
                    fila[v] *= escala_evap
            escala_evap = 1.0

        # 5. Depósito elitista (Top 20% + mejor global) ajustado por escala_evap
        top_k = max(1, num_hormigas // 5)
        inv_escala = 1.0 / escala_evap

        for sol_idx, k in soluciones_iter[:top_k]:
            _depositar_rapido(tau, sol_idx, k, (q / k) * inv_escala)

        if mejor_global_idx is not None:
            _depositar_rapido(
                tau, mejor_global_idx, mejor_k_global, (q / mejor_k_global) * inv_escala
            )

    if mejor_global_idx is None:
        return {}

    return {vertices_orig[i]: mejor_global_idx[i] for i in range(n)}


def _construir_hormiga_rapida(
    n: int,
    adj: list[list[int]],
    grados: list[int],
    tau: list[list[float]],
    alpha: float,
    beta: float,
    rng: random.Random,
) -> tuple[list[int], int]:
    """Construcción DSATUR + ACO optimizada con arreglos planos."""
    coloreo = [-1] * n
    saturacion = [0] * n
    # prohibidos[u] guarda el conjunto de colores usados por vecinos de u
    prohibidos: list[set[int]] = [set() for _ in range(n)]
    clases_color: list[list[int]] = []
    sin_colorear = [True] * n
    restantes = n

    # Pre-vincular funciones locales para evitar lookups de atributos en bucles
    rand_uniform = rng.uniform
    rand_choice = rng.choice

    while restantes > 0:
        # 1. Selección DSATUR en una pasada lineal O(N)
        mejor_v = -1
        mejor_sat = -1
        mejor_grado = -1
        for u in range(n):
            if sin_colorear[u]:
                sat = saturacion[u]
                if sat > mejor_sat or (sat == mejor_sat and grados[u] > mejor_grado):
                    mejor_sat = sat
                    mejor_grado = grados[u]
                    mejor_v = u

        v = mejor_v
        sin_colorear[v] = False
        restantes -= 1

        prohibidos_v = prohibidos[v]
        num_colores = len(clases_color)
        colores_validos = [c for c in range(num_colores) if c not in prohibidos_v]

        if not colores_validos:
            color_elegido = num_colores
            clases_color.append([v])
        elif len(colores_validos) == 1:
            # Si solo hay 1 color válido, no hace falta calcular probabilidades ni ruleta
            color_elegido = colores_validos[0]
            clases_color[color_elegido].append(v)
        else:
            # 2. Heurística RLF en una sola pasada sobre los vecinos de v
            bloqueos_por_color = [0] * num_colores
            for w in adj[v]:
                if sin_colorear[w]:
                    for c_proh in prohibidos[w]:
                        bloqueos_por_color[c_proh] += 1

            fila_tau_v = tau[v]
            pesos = []
            suma_pesos = 0.0

            for c in colores_validos:
                vertices_c = clases_color[c]
                tau_vc = sum(fila_tau_v[u] for u in vertices_c) / len(vertices_c)
                eta_vc = 1.0 + bloqueos_por_color[c]
                peso = (tau_vc ** alpha) * (eta_vc ** beta)
                pesos.append(peso)
                suma_pesos += peso

            if suma_pesos <= 0.0:
                color_elegido = rand_choice(colores_validos)
            else:
                umbral = rand_uniform(0.0, suma_pesos)
                acumulado = 0.0
                color_elegido = colores_validos[-1]
                for c, peso in zip(colores_validos, pesos):
                    acumulado += peso
                    if acumulado >= umbral:
                        color_elegido = c
                        break

            clases_color[color_elegido].append(v)

        coloreo[v] = color_elegido

        # 3. Propagar restricción a vecinos no coloreados
        for w in adj[v]:
            if sin_colorear[w]:
                proh_w = prohibidos[w]
                if color_elegido not in proh_w:
                    proh_w.add(color_elegido)
                    saturacion[w] += 1

    return coloreo, len(clases_color)


def _depositar_rapido(
    tau: list[list[float]],
    sol_idx: list[int],
    k: int,
    delta: float,
) -> None:
    """Agrupa vértices por color y actualiza tau de forma simétrica."""
    grupos: list[list[int]] = [[] for _ in range(k)]
    for v, c in enumerate(sol_idx):
        if c < k:
            grupos[c].append(v)

    for vertices in grupos:
        m = len(vertices)
        for i in range(m):
            u = vertices[i]
            fila_u = tau[u] 
            for j in range(i + 1, m):
                v = vertices[j]
                nuevo = fila_u[v] + delta
                fila_u[v] = nuevo
                tau[v][u] = nuevo