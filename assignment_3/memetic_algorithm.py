__all__ = ["Graph"]

import random
import time
from collections.abc import Callable

from common.representation import Graph

from assignment_1.dsatur import dSatur
from assignment_2.genetic_algorithm import (
    Individual,
    count_conflicts,
    create_individual,
    gen_gcp_binary_search,
    initialize_population,
    mutate,
    tournament_selection,
)

def AMPaX(
    graph: Graph,
    parents: list[Individual],
    vertices: list[int],
    k: int,
    q: int | None = None,
) -> Individual:
    """
    Cruce multi-parental adaptativo (AMPaX) para el GCP.

    En cada color de salida selecciona la clase de color más grande entre los padres
    elegibles, impidiendo volver a elegir al mismo padre durante `q` pasos.
    """
    num_parents = len(parents)
    if num_parents == 0:
        return create_individual(vertices, k)

    if q is None:
        q = max(1, num_parents // 2)

    # parent_classes[i][c] = conjunto de vértices sin asignar que tienen color c en el padre i
    parent_classes: list[dict[int, set[int]]] = []
    for parent in parents:
        classes: dict[int, set[int]] = {}
        for v in vertices:
            classes.setdefault(parent[v], set()).add(v)
        parent_classes.append(classes)

    # Recordamos: Individual = dict[int, int]
    child: Individual = {v: -1 for v in vertices}
    unassigned = set(vertices)
    cooldown = [0] * num_parents

    for c_out in range(k):
        if not unassigned:
            break

        # Padres permitidos (no son "tabú") que aún tienen clases no vacías
        eligible = [
            i for i in range(num_parents)
            if cooldown[i] == 0 and any(parent_classes[i].values())
        ]
        # Respaldo si q es grande o los únicos padres con clases siguen en enfriamiento
        if not eligible:
            eligible = [
                i for i in range(num_parents)
                if any(parent_classes[i].values())
            ]
        if not eligible:
            break

        # Buscar la clase de color más grande entre los padres elegibles (desempate aleatorio)
        best_size = -1
        best_candidates: list[tuple[int, int]] = []
        for i in eligible:
            for color, verts in parent_classes[i].items():
                size = len(verts)
                if size > best_size:
                    best_size = size
                    best_candidates = [(i, color)]
                elif size == best_size:
                    best_candidates.append((i, color))

        if best_size <= 0:
            break

        chosen_p, chosen_color = random.choice(best_candidates)
        chosen_vertices = list(parent_classes[chosen_p][chosen_color])

        # Asignar c_out en el hijo y remover esos vértices de todos los padres
        for v in chosen_vertices:
            child[v] = c_out
            unassigned.remove(v)
            for i in range(num_parents):
                parent_classes[i][parents[i][v]].discard(v)

        # Actualizar contador de enfriamiento q
        for i in range(num_parents):
            if cooldown[i] > 0:
                cooldown[i] -= 1
        cooldown[chosen_p] = q

    # Asignación voraz para los vértices que quedaron en -1
    remaining = list(unassigned)
    random.shuffle(remaining)
    for v in remaining:
        conflict_counts = [0] * k
        for nbr in graph.adj_list.get(v, ()):
            c_nbr = child[nbr]
            if c_nbr != -1:
                conflict_counts[c_nbr] += 1

        min_conf = min(conflict_counts)
        best_colors = [c for c, cnt in enumerate(conflict_counts) if cnt == min_conf]
        child[v] = random.choice(best_colors)

    return child


def local_search_conflicts(
    graph: Graph,
    coloring: Individual,
    k: int,
    max_iters: int = 100,
    tabu_tenure: int = 7,
    deadline: float | None = None,
) -> Individual:
    """
    Mejora local incremental (1-movimiento con lista tabú corta) sobre vértices en conflicto.
    """
    if k <= 1 or max_iters <= 0:
        return coloring

    current = coloring.copy()
    node_conflicts: dict[int, int] = {}
    conflicting: list[int] = []
    conflicting_set: set[int] = set()
    total_conflicts_x2 = 0

    for u, nbrs in graph.adj_list.items():
        cu = current[u]
        cnt = sum(1 for v in nbrs if current[v] == cu)
        node_conflicts[u] = cnt
        total_conflicts_x2 += cnt
        if cnt > 0:
            conflicting.append(u)
            conflicting_set.add(u)

    total_conflicts = total_conflicts_x2 // 2
    if total_conflicts == 0:
        return current

    best = current.copy()
    best_conflicts = total_conflicts
    tabu_until: dict[tuple[int, int], int] = {}

    for it in range(max_iters):
        if total_conflicts == 0 or not conflicting:
            break
        if deadline is not None and (it & 15) == 0 and time.perf_counter() >= deadline:
            break

        # Elegir un vértice en conflicto al azar
        v = random.choice(conflicting)
        old_c = current[v]
        old_v_conf = node_conflicts[v]

        color_counts = [0] * k
        for nbr in graph.adj_list[v]:
            color_counts[current[nbr]] += 1

        # Evaluar movimientos a otros colores respetando tabú o aspiración
        best_new_c = -1
        best_delta = float("inf")
        best_candidates: list[int] = []

        for c in range(k):
            if c == old_c:
                continue
            delta = color_counts[c] - old_v_conf
            is_tabu = tabu_until.get((v, c), -1) > it
            aspiration = (total_conflicts + delta) < best_conflicts
            if is_tabu and not aspiration:
                continue
            if delta < best_delta:
                best_delta = delta
                best_candidates = [c]
            elif delta == best_delta:
                best_candidates.append(c)

        if not best_candidates:
            # Si todos están tabú, permitir el mejor movimiento no-igual
            for c in range(k):
                if c == old_c:
                    continue
                delta = color_counts[c] - old_v_conf
                if delta < best_delta:
                    best_delta = delta
                    best_candidates = [c]
                elif delta == best_delta:
                    best_candidates.append(c)

        if not best_candidates:
            continue

        new_c = random.choice(best_candidates)
        current[v] = new_c
        tabu_until[(v, old_c)] = it + tabu_tenure + random.randint(0, 3)

        # Actualización incremental de conflictos en v y sus vecinos
        total_conflicts += int(best_delta)
        node_conflicts[v] = color_counts[new_c]
        if node_conflicts[v] == 0 and v in conflicting_set:
            conflicting_set.remove(v)
            conflicting.remove(v)

        for nbr in graph.adj_list[v]:
            c_nbr = current[nbr]
            if c_nbr == old_c:
                node_conflicts[nbr] -= 1
                if node_conflicts[nbr] == 0 and nbr in conflicting_set:
                    conflicting_set.remove(nbr)
                    conflicting.remove(nbr)
            elif c_nbr == new_c:
                node_conflicts[nbr] += 1
                if nbr not in conflicting_set:
                    conflicting_set.add(nbr)
                    conflicting.append(nbr)

        if total_conflicts < best_conflicts:
            best_conflicts = total_conflicts
            best = current.copy()

    return best


def _select_distinct_parents(
    scored_pop: list[tuple[float, int, Individual]],
    num_parents: int,
    tournament_size: int = 3,
) -> list[Individual]:
    """Selecciona `num_parents` padres por torneo procurando evitar duplicados."""
    parents: list[Individual] = []
    seen_ids: set[int] = set()
    max_attempts = num_parents * 4

    for _ in range(max_attempts):
        if len(parents) >= num_parents:
            break
        candidate = tournament_selection(scored_pop, tournament_size=tournament_size)
        cid = id(candidate)
        if cid not in seen_ids or len(scored_pop) < num_parents:
            parents.append(candidate)
            seen_ids.add(cid)

    while len(parents) < num_parents:
        parents.append(tournament_selection(scored_pop, tournament_size=tournament_size))

    return parents


def memetic_algorithm_gcp(
    graph: Graph,
    k: int,
    pop_size: int = 60,
    max_generations: int = 300,
    mutation_rate: float = 0.01,
    seed_coloring: dict[int, int] | None = None,
    deadline: float | None = None,
    early_stop_gens: int | None = 50,
    num_parents: int = 3,
    q: int | None = None,
    ls_rate: float = 0.5,
    ls_iters: int = 100,
) -> tuple[Individual | None, int]:
    """
    Algoritmo memético para coloración de grafos usando AMPaX (>=3 padres) y mejora local.
    """
    vertices = sorted(list(graph.adj_list.keys()))
    population = initialize_population(graph, pop_size, k, seed_coloring)

    best_overall_solution = None
    min_conflicts = float("inf")
    gens_without_improvement = 0

    for _ in range(max_generations):
        if deadline is not None and time.perf_counter() >= deadline:
            break

        improved = False
        scored_pop: list[tuple[float, int, Individual]] = []
        for ind in population:
            conflicts = count_conflicts(graph, ind)
            fitness = 1.0 / (1.0 + conflicts)
            scored_pop.append((fitness, conflicts, ind))

            if conflicts < min_conflicts:
                min_conflicts = conflicts
                best_overall_solution = ind.copy()
                improved = True

        if min_conflicts == 0:
            break

        if improved:
            gens_without_improvement = 0
        else:
            gens_without_improvement += 1
            if early_stop_gens is not None and gens_without_improvement >= early_stop_gens:
                break

        scored_pop.sort(key=lambda x: x[0], reverse=True)
        new_population = [scored_pop[0][2]]  # Elitismo

        while len(new_population) < pop_size:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            parents = _select_distinct_parents(scored_pop, num_parents)
            child = AMPaX(graph, parents, vertices, k, q=q)
            child = mutate(child, vertices, k, mutation_rate)
            if ls_iters > 0 and random.random() < ls_rate:
                child = local_search_conflicts(
                    graph, child, k, max_iters=ls_iters, deadline=deadline
                )
            new_population.append(child)

        population = new_population

    return best_overall_solution, int(min_conflicts) if min_conflicts != float("inf") else -1


def meme_gcp_search(
    graph: Graph,
    pop_size: int = 60,
    max_gen: int = 300,
    mutation_rate: float = 0.01,
    num_parents: int = 3,
    q: int | None = None,
    ls_rate: float = 0.5,
    ls_iters: int = 100,
    deadline: float | None = None,
    on_best: Callable[[dict[int, int], int], None] | None = None,
    search_strategy: str = "descend",
    early_stop_gens: int | None = 50,
    verbose: bool = False,
) -> dict[int, int] | None:
    """
    Encuentra el número cromático usando el algoritmo memético sobre búsqueda de k con DSatur.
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
        fixed_k_solver=memetic_algorithm_gcp,
        solver_kwargs={
            "num_parents": num_parents,
            "q": q,
            "ls_rate": ls_rate,
            "ls_iters": ls_iters,
        },
    )
