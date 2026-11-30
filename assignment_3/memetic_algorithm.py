__all__ = ["Graph"]

import random

from common.representation import Graph

from assignment_1.dsatur import dSatur
from assignment_2.genetic_algorithm import *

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
