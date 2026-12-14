"""Búsqueda exacta de factibilidad para una cantidad fija de colores."""

from __future__ import annotations

import time
from collections.abc import Mapping

from common.representation import Graph


def exact_k_coloring(
    graph: Graph,
    k: int,
    deadline: float | None = None,
    preferred_coloring: Mapping[int, int] | None = None,
) -> tuple[dict[int, int] | None, bool]:
    """Busca una coloración de k colores con DSATUR y poda por dominios.

    El segundo valor indica si la búsqueda terminó exhaustivamente. Si vence
    ``deadline``, retorna la mejor respuesta disponible (ninguna o una solución)
    junto con ``False``; por tanto, un resultado negativo no prueba inviabilidad.
    """
    if k < 1:
        raise ValueError("k debe ser positivo.")

    adjacency = {
        vertex: set(neighbors) for vertex, neighbors in graph.adj_list.items()
    }
    for neighbors in tuple(adjacency.values()):
        for neighbor in neighbors:
            adjacency.setdefault(neighbor, set())
    if all(0 <= vertex < graph.num_vertices for vertex in adjacency):
        for vertex in range(graph.num_vertices):
            adjacency.setdefault(vertex, set())
    for vertex, neighbors in tuple(adjacency.items()):
        for neighbor in tuple(neighbors):
            adjacency.setdefault(neighbor, set()).add(vertex)

    vertices = sorted(adjacency)
    if not vertices:
        return {}, True
    if any(vertex in adjacency[vertex] for vertex in vertices):
        return None, True

    index = {vertex: position for position, vertex in enumerate(vertices)}
    neighbors = [
        {index[neighbor] for neighbor in adjacency[vertex]}
        for vertex in vertices
    ]
    degree = [len(items) for items in neighbors]
    colors = [-1] * len(vertices)
    neighbor_color_counts = [[0] * k for _ in vertices]
    neighbor_color_masks = [0] * len(vertices)
    color_usage = [0] * k
    uncolored = set(range(len(vertices)))
    all_colors_mask = (1 << k) - 1
    timed_out = False

    def next_unused_color() -> int:
        return next(
            (color for color, count in enumerate(color_usage) if count == 0),
            k,
        )

    def prepare_node() -> tuple[int, list[int]] | None:
        vertex = max(
            uncolored,
            key=lambda item: (
                neighbor_color_masks[item].bit_count(),
                degree[item],
            ),
        )
        first_unused = next_unused_color()
        available = [
            color
            for color in range(k)
            if not neighbor_color_masks[vertex] & (1 << color)
            and (color_usage[color] > 0 or color == first_unused)
        ]
        if not available:
            return None

        def impact(color: int) -> int:
            return sum(
                not (neighbor_color_masks[neighbor] & (1 << color))
                for neighbor in neighbors[vertex]
                if neighbor in uncolored
            )

        preferred = (
            preferred_coloring.get(vertices[vertex], -1)
            if preferred_coloring is not None
            else -1
        )
        available.sort(key=lambda color: (color != preferred, impact(color)))
        return vertex, available

    def unassign_color(vertex: int, color: int) -> None:
        color_bit = 1 << color
        for neighbor in neighbors[vertex]:
            neighbor_color_counts[neighbor][color] -= 1
            if neighbor_color_counts[neighbor][color] == 0:
                neighbor_color_masks[neighbor] &= ~color_bit
        color_usage[color] -= 1
        colors[vertex] = -1

    # Cada elemento de la pila es [vertex, available, next_idx, active_color].
    stack: list[list[object]] = []
    if uncolored:
        root = prepare_node()
        if root is not None:
            root_vertex, root_available = root
            uncolored.remove(root_vertex)
            stack.append([root_vertex, root_available, 0, -1])

    found = not uncolored and not stack
    while stack:
        if deadline is not None and time.perf_counter() >= deadline:
            timed_out = True
            break

        frame = stack[-1]
        vertex = frame[0]  # type: ignore[assignment]
        available = frame[1]  # type: ignore[assignment]
        active_color = frame[3]  # type: ignore[assignment]

        if active_color != -1:
            unassign_color(vertex, active_color)
            frame[3] = -1

        pushed_child = False
        while frame[2] < len(available):  # type: ignore[operator]
            if deadline is not None and time.perf_counter() >= deadline:
                timed_out = True
                break

            color = available[frame[2]]  # type: ignore[index]
            frame[2] += 1  # type: ignore[operator]

            colors[vertex] = color
            color_usage[color] += 1
            color_bit = 1 << color
            for neighbor in neighbors[vertex]:
                neighbor_color_counts[neighbor][color] += 1
                neighbor_color_masks[neighbor] |= color_bit

            forward_feasible = all(
                neighbor_color_masks[neighbor] != all_colors_mask
                for neighbor in neighbors[vertex]
                if neighbor in uncolored
            )
            if not forward_feasible:
                unassign_color(vertex, color)
                continue

            if not uncolored:
                found = True
                break

            child = prepare_node()
            if child is None:
                unassign_color(vertex, color)
                continue

            frame[3] = color
            child_vertex, child_available = child
            uncolored.remove(child_vertex)
            stack.append([child_vertex, child_available, 0, -1])
            pushed_child = True
            break

        if found or timed_out:
            break

        if not pushed_child:
            uncolored.add(vertex)
            stack.pop()

    if not found:
        return None, not timed_out
    return {vertex: colors[index[vertex]] for vertex in vertices}, True
