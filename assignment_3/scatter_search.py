"""Búsqueda Dispersa (Scatter Search) con Reenlazado de Caminos para Coloración de Grafos."""

from __future__ import annotations

import itertools
import random
import time
from collections.abc import Callable

from assignment_2.genetic_algorithm import (
    Individual,
    count_conflicts,
    gen_gcp_binary_search,
    initialize_population,
    mutate,
)
from assignment_3.memetic_algorithm import AMPaX, local_search_conflicts
from common.representation import Graph


def _align_colors(
    ref: Individual,
    other: Individual,
    vertices: list[int],
    k: int,
) -> tuple[int, dict[int, int]]:
    """
    Calcula la matriz de coincidencia entre dos coloraciones y construye un mapeo
    greedy de colores de `other` -> `ref` invariante a permutaciones de etiquetas.

    Retorna: (matched_vertices, color_map_other_to_ref)
    """
    counts = [[0] * k for _ in range(k)]
    for v in vertices:
        c1 = ref[v]
        c2 = other[v]
        if 0 <= c1 < k and 0 <= c2 < k:
            counts[c1][c2] += 1

    pairs = []
    for c1 in range(k):
        row = counts[c1]
        for c2 in range(k):
            if row[c2] > 0:
                pairs.append((row[c2], c1, c2))
    pairs.sort(reverse=True)

    used_c1: set[int] = set()
    used_c2: set[int] = set()
    mapping: dict[int, int] = {}
    matched = 0

    for cnt, c1, c2 in pairs:
        if c1 not in used_c1 and c2 not in used_c2:
            used_c1.add(c1)
            used_c2.add(c2)
            mapping[c2] = c1
            matched += cnt

    remaining_c1 = [c for c in range(k) if c not in used_c1]
    for c2 in range(k):
        if c2 not in mapping:
            mapping[c2] = remaining_c1.pop() if remaining_c1 else c2

    return matched, mapping


def coloring_distance(
    sol_a: Individual,
    sol_b: Individual,
    vertices: list[int],
    k: int,
) -> float:
    """
    Distancia normalizada en [0.0, 1.0] entre dos coloraciones, invariante al
    renombramiento de colores (proporción de vértices que difieren tras alinear).
    """
    if not vertices:
        return 0.0
    matched, _ = _align_colors(sol_a, sol_b, vertices, k)
    return 1.0 - (matched / len(vertices))


def path_relinking(
    graph: Graph,
    origin: Individual,
    guide: Individual,
    vertices: list[int],
    k: int,
    max_steps: int = 80,
    deadline: float | None = None,
) -> tuple[Individual, int]:
    """
    Reenlazado de caminos desde `origin` hacia `guide` (alineado por clases de color).
    Evalúa movimientos de forma incremental y retorna la mejor solución del camino.
    """
    _, mapping = _align_colors(origin, guide, vertices, k)
    target = {v: mapping.get(guide[v], guide[v]) for v in vertices}

    current = origin.copy()
    diff = [v for v in vertices if current[v] != target[v]]
    cur_conflicts = count_conflicts(graph, current)

    if len(diff) <= 1 or cur_conflicts == 0:
        return current, cur_conflicts

    best_sol = current.copy()
    best_conf = cur_conflicts

    # Si la diferencia es muy grande, avanzamos en bloques proporcionales para acotar el costo
    step_batch = max(1, len(diff) // max_steps) if len(diff) > max_steps else 1

    while len(diff) > 1:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        if best_conf == 0:
            break

        # Muestrear candidatos en diff si hay muchos para mantener O(deg) rápido
        sample = diff if len(diff) <= 25 else random.sample(diff, 25)
        scored_moves: list[tuple[int, int]] = []

        for v in sample:
            old_c = current[v]
            new_c = target[v]
            delta = 0
            for nbr in graph.adj_list.get(v, ()):
                c_nbr = current[nbr]
                if c_nbr == new_c:
                    delta += 1
                elif c_nbr == old_c:
                    delta -= 1
            scored_moves.append((delta, v))

        scored_moves.sort(key=lambda x: x[0])
        chosen_batch = scored_moves[:step_batch]

        for _, v in chosen_batch:
            old_c = current[v]
            new_c = target[v]
            if old_c == new_c:
                continue
            delta = 0
            for nbr in graph.adj_list.get(v, ()):
                c_nbr = current[nbr]
                if c_nbr == new_c:
                    delta += 1
                elif c_nbr == old_c:
                    delta -= 1
            current[v] = new_c
            cur_conflicts += delta
            diff.remove(v)

        if cur_conflicts < best_conf:
            best_conf = cur_conflicts
            best_sol = current.copy()

    return best_sol, best_conf


def _update_reference_set(
    candidates: list[tuple[int, Individual]],
    vertices: list[int],
    k: int,
    ref_size: int,
    min_diversity_dist: float = 0.02,
) -> list[tuple[int, Individual]]:
    """
    Construye/actualiza el RefSet con:
      - b1 = ref_size // 2 mejores soluciones por calidad (evitando duplicados).
      - b2 = ref_size - b1 soluciones más diversas respecto al RefSet actual.
    """
    if not candidates:
        return []

    sorted_cands = sorted(candidates, key=lambda x: x[0])
    b1 = max(1, ref_size // 2)

    ref_set: list[tuple[int, Individual]] = []
    remaining: list[tuple[int, Individual]] = []

    for conf, ind in sorted_cands:
        if len(ref_set) < b1:
            is_duplicate = any(
                coloring_distance(ind, r_ind, vertices, k) < min_diversity_dist
                for _, r_ind in ref_set
            )
            if not is_duplicate:
                ref_set.append((conf, ind))
            else:
                remaining.append((conf, ind))
        else:
            remaining.append((conf, ind))

    # Si no se llenó b1 por duplicados, completar con los mejores restantes
    while len(ref_set) < b1 and remaining:
        ref_set.append(remaining.pop(0))

    # Completar b2 maximizando la distancia mínima al RefSet (diversidad)
    while len(ref_set) < ref_size and remaining:
        best_idx = 0
        best_min_dist = -1.0
        for idx, (_, ind) in enumerate(remaining):
            min_d = min(
                coloring_distance(ind, r_ind, vertices, k) for _, r_ind in ref_set
            )
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_idx = idx
        ref_set.append(remaining.pop(best_idx))

    return ref_set


def scatter_search_gcp(
    graph: Graph,
    k: int,
    pop_size: int = 30,
    max_generations: int = 200,
    mutation_rate: float = 0.01,
    seed_coloring: dict[int, int] | None = None,
    deadline: float | None = None,
    early_stop_gens: int | None = 40,
    ref_size: int = 10,
    relink_ratio: float = 0.3,
    num_parents: int = 3,
    q: int | None = 1,
    ls_rate: float = 0.5,
    ls_iters: int = 100,
) -> tuple[Individual | None, int]:
    """
    Búsqueda dispersa con conjunto de referencia diverso (calidad + distancia)
    y reenlazado de caminos para un porcentaje `relink_ratio` de pares en cada generación.
    """
    vertices = sorted(list(graph.adj_list.keys()))
    raw_pop = initialize_population(graph, pop_size, k, seed_coloring)

    pool: list[tuple[int, Individual]] = []
    best_overall: Individual | None = None
    min_conflicts = float("inf")

    for ind in raw_pop:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        improved_ind = (
            local_search_conflicts(graph, ind, k, max_iters=ls_iters // 2, deadline=deadline)
            if ls_iters > 0 and random.random() < ls_rate
            else ind
        )
        conf = count_conflicts(graph, improved_ind)
        pool.append((conf, improved_ind))
        if conf < min_conflicts:
            min_conflicts = conf
            best_overall = improved_ind.copy()
        if min_conflicts == 0:
            return best_overall, 0

    ref_set = _update_reference_set(pool, vertices, k, ref_size=ref_size)
    gens_without_improvement = 0

    for _ in range(max_generations):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        if len(ref_set) < 2:
            break

        new_candidates: list[tuple[int, Individual]] = list(ref_set)
        improved = False

        # (b) Reenlazado de caminos para un porcentaje `relink_ratio` de pares del RefSet
        all_pairs = list(itertools.combinations(range(len(ref_set)), 2))
        num_relink = max(1, int(round(len(all_pairs) * relink_ratio)))
        selected_pairs = random.sample(all_pairs, min(num_relink, len(all_pairs)))

        for i, j in selected_pairs:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            sol_i = ref_set[i][1]
            sol_j = ref_set[j][1]
            relinked, r_conf = path_relinking(
                graph, sol_i, sol_j, vertices, k, deadline=deadline
            )
            if ls_iters > 0 and r_conf > 0 and random.random() < ls_rate:
                relinked = local_search_conflicts(
                    graph, relinked, k, max_iters=ls_iters, deadline=deadline
                )
                r_conf = count_conflicts(graph, relinked)

            new_candidates.append((r_conf, relinked))
            if r_conf < min_conflicts:
                min_conflicts = r_conf
                best_overall = relinked.copy()
                improved = True
            if min_conflicts == 0:
                return best_overall, 0

        # Combinación multi-parental (AMPaX) de subconjuntos del RefSet + mejora local
        if len(ref_set) >= num_parents:
            for _ in range(max(2, ref_size // 2)):
                if deadline is not None and time.perf_counter() >= deadline:
                    break
                chosen = random.sample(ref_set, num_parents)
                parents = [ind for _, ind in chosen]
                child = AMPaX(graph, parents, vertices, k, q=q)
                child = mutate(child, vertices, k, mutation_rate)
                if ls_iters > 0 and random.random() < ls_rate:
                    child = local_search_conflicts(
                        graph, child, k, max_iters=ls_iters, deadline=deadline
                    )
                c_conf = count_conflicts(graph, child)
                new_candidates.append((c_conf, child))
                if c_conf < min_conflicts:
                    min_conflicts = c_conf
                    best_overall = child.copy()
                    improved = True
                if min_conflicts == 0:
                    return best_overall, 0

        if improved:
            gens_without_improvement = 0
        else:
            gens_without_improvement += 1
            if early_stop_gens is not None and gens_without_improvement >= early_stop_gens:
                break

        ref_set = _update_reference_set(new_candidates, vertices, k, ref_size=ref_size)

    return best_overall, int(min_conflicts) if min_conflicts != float("inf") else -1


def scatter_gcp_search(
    graph: Graph,
    pop_size: int = 30,
    max_gen: int = 200,
    mutation_rate: float = 0.01,
    ref_size: int = 10,
    relink_ratio: float = 0.3,
    num_parents: int = 3,
    q: int | None = 1,
    ls_rate: float = 0.5,
    ls_iters: int = 100,
    deadline: float | None = None,
    on_best: Callable[[dict[int, int], int], None] | None = None,
    search_strategy: str = "descend",
    early_stop_gens: int | None = 40,
    verbose: bool = False,
) -> dict[int, int] | None:
    """
    Minimiza el número cromático usando Búsqueda Dispersa sobre búsqueda de k con DSatur.
    """
    return gen_gcp_binary_search(
        graph,
        pop_size=pop_size,
        max_gen=max_gen,
        mutation_rate=mutation_rate,
        deadline=deadline,
        on_best=on_best,
        search_strategy=search_strategy,
        early_stop_gens=early_stop_gens,
        verbose=verbose,
        fixed_k_solver=scatter_search_gcp,
        solver_kwargs={
            "ref_size": ref_size,
            "relink_ratio": relink_ratio,
            "num_parents": num_parents,
            "q": q,
            "ls_rate": ls_rate,
            "ls_iters": ls_iters,
        },
    )
