"""Metaheurística Neural Shell Projection para k-coloración de grafos."""

from __future__ import annotations

import random
import time
from math import tanh
from dataclasses import dataclass, field
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Protocol

from common.representation import Graph


class NetworkXGraphLike(Protocol):
    """Interfaz mínima de un grafo NetworkX no dirigido."""

    @property
    def nodes(self) -> Iterable[int]: ...

    def neighbors(self, node: int) -> Iterable[int]: ...


GraphInput = Graph | Mapping[int, Iterable[int]] | NetworkXGraphLike


@dataclass
class _Shell:
    """Agente efímero con posición y firmas de coloraciones que debe evitar."""

    position: int
    known_failures: set[int] = field(default_factory=set)
    recent_actions: list[tuple[float, ...]] = field(default_factory=list)


class NeuralShellColoring:
    """Busca una coloración de ``k`` colores mediante la metaheurística NSP.

    La Red de Polis conserva la coloración activa, una matriz ``M`` de refuerzos
    por vértice y color, y los pesos de una política lineal que todos los Shells
    actualizan en línea. Una lista tabú compartida bloquea reversiones recientes,
    salvo que el movimiento mejore el mejor costo global. Los Shells recorren
    vértices conflictivos mediante movimientos locales. Si un Shell termina con
    conflictos, muere: su coloración completa se registra, sus parejas nodo-color
    reciben dolor en ``M`` y la firma se difunde a los otros Shells para evitar
    repetirla. El Parásito perturba una vecindad cuando la búsqueda deja de mejorar.

    ``graph`` puede ser el ``Graph`` del proyecto, un diccionario de adyacencia
    o un grafo no dirigido compatible con la interfaz de NetworkX.
    """

    def __init__(
        self,
        graph: GraphInput,
        k: int,
        *,
        shell_count: int = 5,
        shell_budget: int = 15,
        max_stagnation: int = 25,
        parasite_radius: int = 3,
        reward: float = 1.0,
        penalty: float = 0.25,
        learning_rate: float = 0.1,
        exploration_rate: float = 0.33,
        death_penalty: float = 0.2,
        tabu_tenure: int = 13,
        seed: int | None = None,
        initial_coloring: Mapping[int, int] | None = None,
    ) -> None:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k debe ser un entero positivo.")
        if shell_count < 1 or shell_budget < 1 or max_stagnation < 1:
            raise ValueError(
                "shell_count, shell_budget y max_stagnation deben ser positivos."
            )
        if parasite_radius < 0:
            raise ValueError("parasite_radius no puede ser negativo.")
        if reward < 0 or penalty < 0:
            raise ValueError("reward y penalty no pueden ser negativos.")
        if learning_rate <= 0 or not 0 <= exploration_rate <= 1:
            raise ValueError("learning_rate debe ser positivo y exploration_rate estar en 0..1.")
        if death_penalty < 0:
            raise ValueError("death_penalty no puede ser negativo.")
        if not isinstance(tabu_tenure, int) or isinstance(tabu_tenure, bool):
            raise ValueError("tabu_tenure debe ser un entero no negativo.")
        if tabu_tenure < 0:
            raise ValueError("tabu_tenure debe ser un entero no negativo.")

        self.adjacency = self._normalize_graph(graph)
        self.vertices = sorted(self.adjacency)
        self.k = k
        self.shell_count = shell_count
        self.shell_budget = shell_budget
        self.max_stagnation = max_stagnation
        self.parasite_radius = parasite_radius
        self.reward = reward
        self.penalty = penalty
        self.learning_rate = learning_rate
        self.exploration_rate = exploration_rate
        self.death_penalty = death_penalty
        self.tabu_tenure = tabu_tenure
        self._tabu_until: dict[tuple[int, int], int] = {}
        self._move_step = 0
        self._policy_weights = [0.0, 1.0, 0.25, 0.1, 0.0]
        self._random = random.Random(seed)
        self._index = {vertex: i for i, vertex in enumerate(self.vertices)}

        if initial_coloring is None:
            self.coloring = {
                vertex: self._random.randrange(k) for vertex in self.vertices
            }
        else:
            if set(initial_coloring) != set(self.vertices):
                raise ValueError("initial_coloring debe cubrir todos los vértices.")
            if any(
                not isinstance(color, int)
                or isinstance(color, bool)
                or not 0 <= color < k
                for color in initial_coloring.values()
            ):
                raise ValueError("Los colores iniciales deben pertenecer a 0..k-1.")
            self.coloring = dict(initial_coloring)
        self._neighbor_color_counts = {
            vertex: [
                sum(
                    self.coloring[neighbor] == color
                    for neighbor in self.adjacency[vertex]
                )
                for color in range(k)
            ]
            for vertex in self.vertices
        }
        self._zobrist = [
            [self._random.getrandbits(64) for _ in range(k)]
            for _ in self.vertices
        ]
        self._state_hash = 0
        for vertex in self.vertices:
            self._state_hash ^= self._zobrist[self._index[vertex]][
                self.coloring[vertex]
            ]
        self._failed_solutions: dict[int, set[tuple[int, ...]]] = {}
        self.M: list[list[float]] = [
            [0.0 for _ in range(k)] for _ in self.vertices
        ]
        self._current_cost = self._global_conflicts()

    @staticmethod
    def _normalize_graph(graph: GraphInput) -> dict[int, set[int]]:
        """Copia el grafo a listas de vecinos simétricas e incluye aislados."""
        adjacency: dict[int, set[int]] = {}

        if isinstance(graph, Graph):
            adjacency = {
                vertex: set(neighbors)
                for vertex, neighbors in graph.adj_list.items()
            }
            for neighbors in graph.adj_list.values():
                for vertex in neighbors:
                    adjacency.setdefault(vertex, set())

            # Graph usa índices 0..n-1 en los DIMACS del proyecto; así también
            # se recuperan los vértices aislados que su loader no materializa.
            if all(0 <= vertex < graph.num_vertices for vertex in adjacency):
                for vertex in range(graph.num_vertices):
                    adjacency.setdefault(vertex, set())
        elif isinstance(graph, Mapping):
            adjacency = {
                vertex: set(neighbors) for vertex, neighbors in graph.items()
            }
            for neighbors in tuple(adjacency.values()):
                for vertex in neighbors:
                    adjacency.setdefault(vertex, set())
        else:
            for vertex in graph.nodes:
                adjacency[vertex] = set(graph.neighbors(vertex))

        for vertex, neighbors in tuple(adjacency.items()):
            for neighbor in tuple(neighbors):
                adjacency.setdefault(neighbor, set()).add(vertex)
        return adjacency

    def _local_conflicts(self, vertex: int, color: int) -> int:
        """Consulta en tiempo constante los conflictos locales del color."""
        return self._neighbor_color_counts[vertex][color]

    def _global_conflicts(self) -> int:
        """Cuenta cada arista monocromática una sola vez."""
        return sum(
            self.coloring[vertex] == self.coloring[neighbor]
            for vertex, neighbors in self.adjacency.items()
            for neighbor in neighbors
            if vertex <= neighbor
        )

    def _conflicting_vertices(self) -> list[tuple[int, int]]:
        """Retorna vértices con conflictos, ordenados de mayor a menor conflicto."""
        conflicting = [
            (vertex, self._local_conflicts(vertex, self.coloring[vertex]))
            for vertex in self.vertices
        ]
        return sorted(
            (item for item in conflicting if item[1] > 0),
            key=lambda item: (-item[1], item[0]),
        )

    def _would_repeat_failure(
        self, vertex: int, color: int, known_failures: set[int]
    ) -> bool:
        """Comprueba si un movimiento recrearía exactamente una solución fallida."""
        index = self._index[vertex]
        old_color = self.coloring[vertex]
        state_hash = self._state_hash ^ self._zobrist[index][old_color]
        state_hash ^= self._zobrist[index][color]
        if state_hash not in known_failures:
            return False

        signature = list(self._state_signature())
        signature[index] = color
        return tuple(signature) in self._failed_solutions.get(state_hash, set())

    def _state_signature(self) -> tuple[int, ...]:
        """Representa la coloración completa en el orden estable de vértices."""
        return tuple(self.coloring[vertex] for vertex in self.vertices)

    def _set_color(self, vertex: int, color: int) -> None:
        """Actualiza color e índice Zobrist para consultar fallos en tiempo constante."""
        index = self._index[vertex]
        old_color = self.coloring[vertex]
        if old_color != color:
            self._current_cost += (
                self._neighbor_color_counts[vertex][color]
                - self._neighbor_color_counts[vertex][old_color]
            )
            for neighbor in self.adjacency[vertex]:
                self._neighbor_color_counts[neighbor][old_color] -= 1
                self._neighbor_color_counts[neighbor][color] += 1
            self._state_hash ^= self._zobrist[index][old_color]
            self._state_hash ^= self._zobrist[index][color]
            self.coloring[vertex] = color

    def _action_features(
        self, vertex: int, color: int, old_conflicts: int, new_conflicts: int
    ) -> tuple[float, ...]:
        """Codifica el movimiento con señales locales, memoria y cambio de color."""
        degree = max(1, len(self.adjacency[vertex]))
        memory = tanh(self.M[self._index[vertex]][color] / 5.0)
        return (
            1.0,
            (old_conflicts - new_conflicts) / degree,
            -new_conflicts / degree,
            memory,
            float(color != self.coloring[vertex]),
        )

    def _predict_action(self, features: tuple[float, ...]) -> float:
        """Predice el valor de una acción con los pesos compartidos de la Polis."""
        return sum(
            weight * feature
            for weight, feature in zip(self._policy_weights, features)
        )

    def _learn_from_action(
        self, features: tuple[float, ...], observed_reward: float
    ) -> None:
        """Actualiza en línea el modelo lineal compartido mediante LMS normalizado."""
        prediction = self._predict_action(features)
        error = observed_reward - prediction
        norm = 1.0 + sum(feature * feature for feature in features)
        step = self.learning_rate * error / norm
        self._policy_weights = [
            max(-5.0, min(5.0, weight + step * feature))
            for weight, feature in zip(self._policy_weights, features)
        ]

    def _choose_color(
        self,
        vertex: int,
        old_conflicts: int,
        known_failures: set[int],
        current_cost: int,
        best_cost: int,
    ) -> tuple[int, int, tuple[float, ...]] | None:
        """Puntúa movimientos legales, evitando acciones tabú salvo aspiración."""
        candidates: list[tuple[float, int, int, tuple[float, ...]]] = []
        deferred: list[
            tuple[float, int, int, tuple[float, ...], int]
        ] = []
        for color in range(self.k):
            if color == self.coloring[vertex]:
                continue
            if self._would_repeat_failure(vertex, color, known_failures):
                continue
            conflicts = self._local_conflicts(vertex, color)
            features = self._action_features(
                vertex, color, old_conflicts, conflicts
            )
            score = self._predict_action(features)
            move_cost = current_cost + conflicts - old_conflicts
            tabu_expiry = self._tabu_until.get((vertex, color), -1)
            is_tabu = tabu_expiry >= self._move_step
            if is_tabu and move_cost >= best_cost:
                deferred.append(
                    (score, color, conflicts, features, tabu_expiry)
                )
            else:
                candidates.append((score, color, conflicts, features))

        if not candidates and deferred:
            earliest_expiry = min(candidate[4] for candidate in deferred)
            candidates = [
                candidate[:4]
                for candidate in deferred
                if candidate[4] == earliest_expiry
            ]
        if not candidates:
            return None

        if (
            len(candidates) > 1
            and self._random.random() < self.exploration_rate
        ):
            _, color, conflicts, features = self._random.choice(candidates)
            return color, conflicts, features

        highest_score = max(candidate[0] for candidate in candidates)
        best = [candidate for candidate in candidates if candidate[0] == highest_score]
        if len(best) > 1:
            highest_memory = max(
                self.M[self._index[vertex]][candidate[1]] for candidate in best
            )
            best = [
                candidate
                for candidate in best
                if self.M[self._index[vertex]][candidate[1]] == highest_memory
            ]
        _, color, conflicts, features = self._random.choice(best)
        return color, conflicts, features

    def _deploy_shell(self, shell: _Shell, best_cost: int) -> None:
        """Opera hasta agotar señal y deja el Shell en su último vértice."""
        current = shell.position
        current_cost = self._current_cost
        for _ in range(self.shell_budget):
            self._move_step += 1
            old_color = self.coloring[current]
            old_conflicts = self._local_conflicts(current, old_color)
            choice = self._choose_color(
                current,
                old_conflicts,
                shell.known_failures,
                current_cost,
                best_cost,
            )
            if choice is None:
                break
            new_color, new_conflicts, features = choice
            observed_reward = (
                old_conflicts - new_conflicts
            ) / max(1, len(self.adjacency[current]))
            self._learn_from_action(features, observed_reward)
            shell.recent_actions.append(features)
            if len(shell.recent_actions) > 5:
                shell.recent_actions.pop(0)

            self._set_color(current, new_color)
            current_cost = self._current_cost
            if self.tabu_tenure > 0:
                self._tabu_until[(current, old_color)] = (
                    self._move_step + self.tabu_tenure
                )
            self.M[self._index[current]][new_color] += self.reward
            if new_conflicts < old_conflicts:
                self.M[self._index[current]][old_color] -= self.penalty
            if new_conflicts > old_conflicts:
                self.M[self._index[current]][old_color] -= self.penalty

            candidates = [
                neighbor
                for neighbor in self.adjacency[current]
                if self.coloring[neighbor]
                == self.coloring[current]
            ]
            if not candidates:
                conflicting = self._conflicting_vertices()
                if not conflicting:
                    break
                current = self._random.choice(conflicting)[0]
            else:
                current = self._random.choice(candidates)
        shell.position = current

    def _record_shell_death(
        self,
        shell: _Shell,
        shells: list[_Shell],
        start_cost: int,
        end_cost: int,
    ) -> _Shell:
        """Registra dolor, difunde la coloración fallida y reemplaza al Shell muerto."""
        if end_cost >= start_cost:
            for age, features in enumerate(reversed(shell.recent_actions[-3:])):
                terminal_reward = -self.death_penalty * (0.5**age)
                self._learn_from_action(features, terminal_reward)

        signature = self._state_signature()
        state_hash = self._state_hash
        failures = self._failed_solutions.setdefault(state_hash, set())
        if signature not in failures:
            failures.add(signature)
            for vertex, color in zip(self.vertices, signature):
                self.M[self._index[vertex]][color] -= self.penalty

        for other_shell in shells:
            other_shell.known_failures.add(state_hash)
        return _Shell(
            position=shell.position,
            known_failures=set(shell.known_failures) | {state_hash},
        )

    def _parasite(self, start: int) -> None:
        """Penaliza y recolorea al azar la bola BFS de radio ``parasite_radius``."""
        distances = {start: 0}
        queue = deque([start])
        while queue:
            vertex = queue.popleft()
            if distances[vertex] == self.parasite_radius:
                continue
            for neighbor in self.adjacency[vertex]:
                if neighbor not in distances:
                    distances[neighbor] = distances[vertex] + 1
                    queue.append(neighbor)

        for vertex in distances:
            row = self.M[self._index[vertex]]
            old_color = self.coloring[vertex]
            row[old_color] -= self.penalty
            alternatives = [color for color in range(self.k) if color != old_color]
            if alternatives:
                self._set_color(vertex, self._random.choice(alternatives))

    def _penalize_stalled_nodes(self) -> None:
        """Reduce el atractivo de los colores actuales cuando no mejora el mejor."""
        for vertex, _ in self._conflicting_vertices():
            self.M[self._index[vertex]][self.coloring[vertex]] -= self.penalty

    def solve(
        self, max_iterations: int = 1000, *, deadline: float | None = None
    ) -> tuple[dict[int, int], int, list[int]]:
        """Ejecuta NSP y retorna (mejor coloración, conflictos, historial).

        El historial comienza con el costo de la asignación inicial y registra
        en cada ciclo el mejor costo global encontrado hasta ese momento. Cada
        Shell que termina con costo no nulo muere y es reemplazado en su posición.
        """
        if not isinstance(max_iterations, int) or isinstance(max_iterations, bool):
            raise ValueError("max_iterations debe ser un entero no negativo.")
        if max_iterations < 0:
            raise ValueError("max_iterations debe ser un entero no negativo.")

        current_cost = self._current_cost
        best_cost = current_cost
        best_coloring = self.coloring.copy()
        history = [best_cost]
        stagnation = 0
        initial_conflicts = self._conflicting_vertices()
        shells = [
            _Shell(vertex, set(self._failed_solutions))
            for vertex, _ in initial_conflicts[: self.shell_count]
        ]
        while initial_conflicts and len(shells) < self.shell_count:
            vertex, _ = initial_conflicts[len(shells) % len(initial_conflicts)]
            shells.append(_Shell(vertex, set(self._failed_solutions)))

        for _ in range(max_iterations):
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if best_cost == 0:
                break

            cycle_improved = False
            for index, shell in enumerate(shells):
                conflicting = self._conflicting_vertices()
                if not conflicting:
                    break
                conflicting_nodes = {vertex for vertex, _ in conflicting}
                if shell.position not in conflicting_nodes:
                    shell.position = conflicting[index % len(conflicting)][0]

                start_cost = self._current_cost
                self._deploy_shell(shell, best_cost)
                current_cost = self._current_cost
                if current_cost < best_cost:
                    best_cost = current_cost
                    best_coloring = self.coloring.copy()
                    cycle_improved = True
                if current_cost == 0:
                    break

                shells[index] = self._record_shell_death(
                    shell, shells, start_cost, current_cost
                )

            if cycle_improved:
                stagnation = 0
            else:
                stagnation += 1
                self._penalize_stalled_nodes()

            if stagnation >= self.max_stagnation:
                conflicting = self._conflicting_vertices()
                if conflicting:
                    vertex, _ = self._random.choice(conflicting)
                    self._parasite(vertex)
                stagnation = 0

                current_cost = self._current_cost
                if current_cost < best_cost:
                    best_cost = current_cost
                    best_coloring = self.coloring.copy()

            history.append(best_cost)

        return best_coloring, best_cost, history


if __name__ == "__main__":
    # Petersen: ciclo exterior, radios y estrella interior; 3 colores bastan.
    petersen = Graph(num_vertices=10)
    for vertex in range(5):
        petersen.add_edge(vertex, (vertex + 1) % 5)
        petersen.add_edge(vertex, vertex + 5)
        petersen.add_edge(vertex + 5, ((vertex + 2) % 5) + 5)

    solver = NeuralShellColoring(petersen, k=3, seed=42)
    coloring, conflicts, convergence = solver.solve(max_iterations=1000)
    print(f"Coloración: {coloring}")
    print(f"Conflictos: {conflicts}")
    print(f"Historial de costo: {convergence}")