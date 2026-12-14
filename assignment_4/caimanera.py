"""Metaheurística Caimanera adaptada al problema de k-coloración de grafos (GCP).

Basada en la metaheurística de fútbol callejero descrita en
``Fase4MetaheuristicaMochila.pdf``: parte de una solución factible inicial
(DSatur) y ejecuta "caimaneras" (partidos locales) donde se convoca un grupo
reducido de vértices (zona caliente alrededor de las clases de color más
pequeñas + vecinos/suplentes) y se resuelve exactamente (o hasta un tope de
evaluaciones) el subproblema inducido manteniendo fijo el resto del grafo.
"""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from collections.abc import Callable

from assignment_1.dsatur import dSatur_alt
from common.representation import Graph


def _build_adjacency(graph: Graph) -> tuple[list[int], dict[int, set[int]]]:
    """Normaliza la lista de adyacencia e incluye vértices aislados."""
    adj: dict[int, set[int]] = {
        v: set(nbrs) for v, nbrs in graph.adj_list.items()
    }
    for nbrs in tuple(adj.values()):
        for u in nbrs:
            adj.setdefault(u, set())
    if all(0 <= v < graph.num_vertices for v in adj):
        for v in range(graph.num_vertices):
            adj.setdefault(v, set())
    for u, nbrs in tuple(adj.items()):
        for v in tuple(nbrs):
            adj.setdefault(v, set()).add(u)
    vertices = sorted(adj)
    return vertices, adj


def _compact_coloring(coloring: dict[int, int]) -> dict[int, int]:
    """Reenumera los colores activos de forma contigua en 0..K-1."""
    palette = {c: idx for idx, c in enumerate(sorted(set(coloring.values())))}
    return {v: palette[c] for v, c in coloring.items()}


def solucion_inicial(graph: Graph, vertices: list[int]) -> dict[int, int]:
    """Genera una coloración factible inicial usando DSatur."""
    raw = dSatur_alt(graph)
    coloring = {v: raw.get(v, 0) for v in vertices}
    return _compact_coloring(coloring)


def valor(coloring: dict[int, int]) -> tuple[int, int, int]:
    """Evalúa una coloración válida (mayor tupla es mejor).

    - Componente 0 (objetivo principal): ``-K`` (menos colores es mejor).
    - Componente 1 (holgura / desempate): ``-min_class_size`` (preferir que
      la clase de color más pequeña tenga menos vértices para facilitar su
      eliminación en la siguiente caimanera).
    - Componente 2 (desempate secundario): ``sum(|V_c|^2)`` (concentrar
      vértices en clases dominantes).
    """
    if not coloring:
        return (0, 0, 0)
    counts = Counter(coloring.values())
    k = len(counts)
    min_size = min(counts.values())
    sum_sq = sum(cnt * cnt for cnt in counts.values())
    return (-k, -min_size, sum_sq)


def _score_from_sizes(class_sizes: dict[int, int]) -> tuple[int, int, int]:
    """Calcula el mismo vector de evaluación a partir de los tamaños por color."""
    active_sizes = [sz for sz in class_sizes.values() if sz > 0]
    if not active_sizes:
        return (0, 0, 0)
    return (-len(active_sizes), -min(active_sizes), sum(s * s for s in active_sizes))


def convocar(
    vertices: list[int],
    adj: dict[int, set[int]],
    coloring: dict[int, int],
    class_members: dict[int, set[int]],
    rng: random.Random,
    por_lado: int,
    ancho: float,
    alcance: float,
) -> list[int]:
    """Convoca un grupo de hasta ``2 * por_lado`` vértices para una caimanera.

    - ``T`` (titulares): vértices de la clase de color objetivo (cercana a la
      clase más pequeña, controlada por ``ancho``) más otros de clases pequeñas
      cercanas según ``alcance``.
    - ``S`` (suplentes): vecinos de ``T`` (preferentemente de clases pequeñas o
      cercanas, según ``alcance``) para habilitar reacomodos coordinados.
    """
    sorted_colors = sorted(class_members, key=lambda c: (len(class_members[c]), c))
    if not sorted_colors:
        return []

    # Punto de la jugada c = 0 + |N(0, ancho)| en el ranking de clases pequeñas.
    c_idx = min(len(sorted_colors) - 1, abs(int(round(rng.gauss(0.0, ancho)))))
    target_color = sorted_colors[c_idx]

    titulares: list[int] = []
    chosen: set[int] = set()

    # Prioridad 1: vértices de la clase objetivo (si cabe entera, mejor).
    target_verts = list(class_members[target_color])
    rng.shuffle(target_verts)
    for v in target_verts[:por_lado]:
        titulares.append(v)
        chosen.add(v)

    # Completar titulares con clases cercanas a c_idx usando pesos por alcance.
    if len(titulares) < por_lado:
        pool: list[int] = []
        weights: list[float] = []
        for idx, color in enumerate(sorted_colors):
            if color == target_color:
                continue
            w = math.exp(-abs(idx - c_idx) / max(1e-6, alcance))
            for v in class_members[color]:
                if v not in chosen:
                    pool.append(v)
                    weights.append(w)
        while len(titulares) < por_lado and pool:
            pick_idx = rng.choices(range(len(pool)), weights=weights, k=1)[0]
            v = pool.pop(pick_idx)
            weights.pop(pick_idx)
            titulares.append(v)
            chosen.add(v)

    # Suplentes: vecinos de los titulares (permiten liberar colores bloqueados).
    neighbor_candidates: list[int] = []
    neighbor_seen: set[int] = set()
    color_rank = {color: idx for idx, color in enumerate(sorted_colors)}
    for u in titulares:
        for v in adj[u]:
            if v not in chosen and v not in neighbor_seen:
                neighbor_seen.add(v)
                neighbor_candidates.append(v)

    suplentes: list[int] = []
    if neighbor_candidates:
        # Mitad cercanos en ranking de tamaño de clase, mitad al azar.
        near_quota = por_lado // 2
        n_weights = [
            math.exp(-abs(color_rank[coloring[v]] - c_idx) / max(1e-6, alcance))
            for v in neighbor_candidates
        ]
        while len(suplentes) < near_quota and neighbor_candidates:
            pick_idx = rng.choices(
                range(len(neighbor_candidates)), weights=n_weights, k=1
            )[0]
            v = neighbor_candidates.pop(pick_idx)
            n_weights.pop(pick_idx)
            suplentes.append(v)
            chosen.add(v)

        rng.shuffle(neighbor_candidates)
        for v in neighbor_candidates:
            if len(suplentes) >= por_lado:
                break
            suplentes.append(v)
            chosen.add(v)

    # Si faltan suplentes, completar al azar entre los restantes.
    if len(suplentes) < por_lado and len(chosen) < len(vertices):
        remaining = [v for v in vertices if v not in chosen]
        need = min(por_lado - len(suplentes), len(remaining))
        if need > 0:
            suplentes.extend(rng.sample(remaining, need))

    return titulares + suplentes


def mejor_alineacion(
    adj: dict[int, set[int]],
    coloring: dict[int, int],
    class_sizes: dict[int, int],
    jugadores: list[int],
    rng: random.Random,
    max_evals: int,
) -> dict[int, int] | None:
    """Resuelve el subproblema sobre ``jugadores`` manteniendo el resto fijo.

    Usa búsqueda exacta con podas (branch-and-bound + forward checking + orden
    DSatur) acotada por ``max_evals`` nodos explorados. Como parte de la
    asignación actual como solución incumbente, nunca empeora ni produce
    conflictos.
    """
    if not jugadores:
        return None

    group_set = set(jugadores)

    # Calcular tamaños de clase y colores activos en la parte fija del grafo.
    fixed_sizes = dict(class_sizes)
    for v in jugadores:
        c = coloring[v]
        fixed_sizes[c] -= 1
        if fixed_sizes[c] == 0:
            del fixed_sizes[c]

    fixed_colors = sorted(fixed_sizes)
    # Incluir a lo sumo un color libre (para simetría) si hace falta fallback.
    current_used = set(fixed_sizes) | {coloring[v] for v in jugadores}
    max_color_id = max(current_used) if current_used else -1
    extra_color = next(
        (c for c in range(max_color_id + 2) if c not in fixed_sizes), 0
    )

    # Colores candidatos por vértice según vecinos fijos.
    sub_adj: dict[int, list[int]] = {}
    base_domain: dict[int, list[int]] = {}

    # Ordenar colores fijos de mayor clase a menor (promueve vaciar clases chicas).
    ordered_fixed = sorted(fixed_colors, key=lambda c: (-fixed_sizes[c], c))

    for v in jugadores:
        blocked = set()
        sub_nbrs = []
        for u in adj[v]:
            if u in group_set:
                sub_nbrs.append(u)
            else:
                blocked.add(coloring[u])
        sub_adj[v] = sub_nbrs
        dom = [c for c in ordered_fixed if c not in blocked]
        if extra_color not in blocked:
            dom.append(extra_color)
        base_domain[v] = dom

    # Incumbente inicial: la coloración actual de los jugadores.
    best_assign = {v: coloring[v] for v in jugadores}
    best_score = _score_from_sizes(class_sizes)
    best_k = -best_score[0]

    assign: dict[int, int] = {}
    cur_sizes = dict(fixed_sizes)
    unassigned = set(jugadores)
    evals = 0

    def dfs() -> None:
        nonlocal best_assign, best_score, best_k, evals
        if evals >= max_evals:
            return
        evals += 1

        if not unassigned:
            score = _score_from_sizes(cur_sizes)
            if score > best_score:
                best_score = score
                best_k = -score[0]
                best_assign = dict(assign)
            elif score == best_score and rng.random() < 0.25:
                best_assign = dict(assign)
            return

        # Cota inferior de K: si ya usamos >= best_k colores y no podemos
        # mejorar la holgura respecto a best_score, podar si supera best_k.
        active_k = len(cur_sizes)
        if active_k > best_k:
            return

        # Selección estilo DSatur dentro del subproblema.
        best_v = -1
        best_choices: list[int] = []
        best_key = (10**9, -1)

        for v in unassigned:
            used_by_sub = {assign[u] for u in sub_adj[v] if u in assign}
            choices = [c for c in base_domain[v] if c not in used_by_sub]
            if not choices:
                return  # Forward checking: vértice sin colores disponibles.
            key = (len(choices), -len(sub_adj[v]))
            if key < best_key:
                best_key = key
                best_v = v
                best_choices = choices

        unassigned.remove(best_v)
        for c in best_choices:
            was_present = c in cur_sizes
            # No abrir un color nuevo si ya alcanzamos best_k colores.
            if not was_present and len(cur_sizes) >= best_k:
                continue

            assign[best_v] = c
            cur_sizes[c] = cur_sizes.get(c, 0) + 1

            dfs()

            cur_sizes[c] -= 1
            if cur_sizes[c] == 0:
                del cur_sizes[c]
            del assign[best_v]

            if evals >= max_evals:
                break

        unassigned.add(best_v)

    dfs()

    if best_score > _score_from_sizes(class_sizes):
        return best_assign
    return None


def caimanera_gcp(
    graph: Graph,
    *,
    por_lado: int = 5,
    paciencia: int = 3000,
    minutos: int = 20000,
    ancho: float | None = None,
    alcance: float | None = None,
    max_evals: int | None = None,
    tiempo_max: float | None = None,
    deadline: float | None = None,
    seed: int | None = None,
    on_best: Callable[[dict[int, int], int], None] | None = None,
) -> dict[int, int]:
    """Ejecuta la metaheurística Caimanera para minimizar colores en GCP."""
    if por_lado < 1 or paciencia < 1 or minutos < 1:
        raise ValueError("por_lado, paciencia y minutos deben ser positivos.")

    rng = random.Random(seed)
    vertices, adj = _build_adjacency(graph)
    if not vertices:
        return {}

    start_time = time.perf_counter()
    if tiempo_max is not None:
        t_deadline = start_time + tiempo_max
        effective_deadline = (
            min(deadline, t_deadline) if deadline is not None else t_deadline
        )
    else:
        effective_deadline = deadline

    coloring = solucion_inicial(graph, vertices)
    best_coloring = dict(coloring)
    best_k = len(set(coloring.values()))
    if on_best is not None:
        on_best(best_coloring, best_k)

    # Estructuras incrementales de clases de color.
    class_members: dict[int, set[int]] = {}
    for v, c in coloring.items():
        class_members.setdefault(c, set()).add(v)
    class_sizes: dict[int, int] = {c: len(vs) for c, vs in class_members.items()}

    # Parámetros adaptativos por defecto (análogos a los de la mochila).
    eval_budget = max_evals if max_evals is not None else min(4096, 1 << (2 * por_lado))

    sin_gol = 0
    minuto = 0
    while minuto < minutos and sin_gol < paciencia and best_k > 1:
        if effective_deadline is not None and time.perf_counter() >= effective_deadline:
            break

        minuto += 1
        k_actual = len(class_sizes)
        eff_ancho = ancho if ancho is not None else max(2.0, k_actual / 6.0)
        eff_alcance = alcance if alcance is not None else max(1.5, k_actual / 10.0)

        jugadores = convocar(
            vertices,
            adj,
            coloring,
            class_members,
            rng,
            por_lado,
            eff_ancho,
            eff_alcance,
        )
        nueva = mejor_alineacion(
            adj, coloring, class_sizes, jugadores, rng, eval_budget
        )

        if nueva is not None:
            old_k = len(class_sizes)
            for v, new_c in nueva.items():
                old_c = coloring[v]
                if old_c == new_c:
                    continue
                class_members[old_c].remove(v)
                class_sizes[old_c] -= 1
                if class_sizes[old_c] == 0:
                    del class_sizes[old_c]
                    del class_members[old_c]
                coloring[v] = new_c
                class_members.setdefault(new_c, set()).add(v)
                class_sizes[new_c] = class_sizes.get(new_c, 0) + 1

            new_k = len(class_sizes)
            if new_k < old_k:
                # ¡Gol! Bajó el número de colores.
                sin_gol = 0
                if new_k < best_k:
                    best_k = new_k
                    best_coloring = _compact_coloring(coloring)
                    if on_best is not None:
                        on_best(best_coloring, best_k)
            else:
                # Mejoró la holgura (desempate), pero sin bajar K todavía.
                sin_gol += 1
        else:
            sin_gol += 1

    return best_coloring
