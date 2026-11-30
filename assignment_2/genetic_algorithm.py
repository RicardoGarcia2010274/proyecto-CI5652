__all__ = ["Graph"]

import random
import time
from collections.abc import Callable

from common.representation import Graph

from assignment_1.dsatur import dSatur

# Definición de tipos para mayor claridad
Individual = dict[int, int]

def count_conflicts(graph: Graph, coloring: dict[int, int]) -> int:
    """
    Cuenta cuántos nodos conectados tienen el mismo color.
    Complejidad: O(E) donde E es el número de aristas.
    """
    conflicts = 0
    for u, neighbors in graph.adj_list.items():
        color_u = coloring[u]
        for v in neighbors:
            if color_u == coloring[v]:
                conflicts += 1

    # Hay que tomar en cuenta que la arista se toma en cuenta dos veces
    # Una en u -> v y otra en v -> u
    return conflicts // 2

def calculate_fitness(graph: Graph, coloring: dict[int, int]) -> float:
    """
    Calcula la aptitud del individuo. 
    Retorna 1.0 si es una coloración válida sin conflictos.
    """
    conflicts = count_conflicts(graph, coloring)
    return 1.0 / (1.0 + conflicts)

def create_individual(vertices: list[int], k: int) -> Individual:
    """Crea un individuo asignando aleatoriamente un color de 0 a k-1 a cada vértice."""
    return {v: random.randint(0, k - 1) for v in vertices}

def initialize_population(
    graph: Graph, 
    population_size: int, 
    k: int, 
    seed_coloring: dict[int, int] | None = None
) -> list[Individual]:
    """
    Genera una población inicial inyectando la semilla de DSatur reparada inteligentemente.
    """
    vertices = sorted(list(graph.adj_list.keys()))
    population = []
    
    if seed_coloring is not None:
        # Reparamos la semilla para adaptarla al k actual de forma óptima
        repaired_seed = repair_seed_coloring(graph, seed_coloring, k)
        population.append(repaired_seed)
    
    # Completar el resto de la población con individuos aleatorios
    while len(population) < population_size:
        population.append(create_individual(vertices, k))
        
    return population

def uniform_crossover(parent1: Individual, parent2: Individual, vertices: list[int]) -> Individual:
    """Cruce uniforme: cada color se hereda de uno de los padres con 50% de probabilidad."""
    child = {}
    for v in vertices:
        child[v] = parent1[v] if random.random() < 0.5 else parent2[v]
    return child

def two_point_crossover(parent1: Individual, parent2: Individual, vertices: list[int]) -> Individual:
    n = len(vertices)
    if n < 3:
        return parent1.copy()
    
    pt1 = random.randint(1, n - 2)
    pt2 = random.randint(pt1 + 1, n - 1)
    
    child = {}
    for i, v in enumerate(vertices):
        if pt1 <= i < pt2:
            child[v] = parent1[v]
        else:
            child[v] = parent2[v]
    return child

def mutate(individual: Individual, vertices: list[int], k: int, mutation_rate: float) -> Individual:
    mutated = individual.copy()
    for v in vertices:
        if random.random() < mutation_rate:
            mutated[v] = random.randint(0, k - 1)
    return mutated

# --- # 

def tournament_selection(scored_pop: list[tuple[float, int, Individual]], tournament_size: int = 3) -> Individual:
    """Selecciona el mejor individuo entre un subconjunto aleatorio (torneo)."""
    competitors = random.sample(scored_pop, tournament_size)
    competitors.sort(key=lambda x: x[0], reverse=True) # Ordenar por fitness descendente
    return competitors[0][2] # Retorna el genotipo del ganador

# def
# for generation in range(max_generations):
    #     Padres <- seleccionarPadres(Población)
    #     Hijos <- recombinar(Padres)
    #     Hijos <- mutar(Hijos)
    #     Población <- seleccionarSobreviviente(Población, Hijos)
    # retornar decodificar(mejor individuo en Población)

def repair_seed_coloring(graph: Graph, seed_coloring: dict[int, int], k: int) -> dict[int, int]:
    """
    Reasigna de forma inteligente los colores >= k para minimizar conflictos
    con los vecinos, preservando la estructura global de DSatur.
    """
    repaired = seed_coloring.copy()
    
    # Identificar nodos que tienen un color fuera del rango [0, k-1]
    out_of_bounds = [v for v, c in repaired.items() if c >= k]
    
    # Ordenar por grado descendente (los nodos con más conexiones se reparan primero)
    out_of_bounds.sort(key=lambda v: len(graph.adj_list.get(v, set())), reverse=True)
    
    for u in out_of_bounds:
        # Contar cuántos vecinos tienen cada color disponible en el rango [0, k-1]
        color_conflicts = {c: 0 for c in range(k)}
        for neighbor in graph.adj_list.get(u, set()):
            neighbor_color = repaired[neighbor]
            if neighbor_color < k:
                color_conflicts[neighbor_color] += 1
        
        # Elegir el color en [0, k-1] que produzca la menor cantidad de conflictos
        best_color = min(color_conflicts, key=color_conflicts.get)
        repaired[u] = best_color
        
    return repaired

def genetic_algorithm_gcp(
    graph: Graph, 
    k: int, 
    pop_size: int = 100, 
    max_generations: int = 500, 
    mutation_rate: float = 0.05,
    seed_coloring: dict[int, int] | None = None,
    deadline: float | None = None,
    early_stop_gens: int | None = 50,
) -> tuple[Individual | None, int]:
    """
    Bucle principal del algoritmo genético para coloración de grafos.
    """
    vertices = sorted(list(graph.adj_list.keys()))
    # Pasamos la semilla a la inicialización
    population = initialize_population(graph, pop_size, k, seed_coloring)
    
    best_overall_solution = None
    min_conflicts = float('inf')
    gens_without_improvement = 0
    
    for generation in range(max_generations):
        if deadline is not None and time.perf_counter() >= deadline:
            break

        improved = False
        scored_pop = []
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
            parent1 = tournament_selection(scored_pop)
            parent2 = tournament_selection(scored_pop)
            child = two_point_crossover(parent1, parent2, vertices)
            child = mutate(child, vertices, k, mutation_rate)
            new_population.append(child)
            
        population = new_population
        
    return best_overall_solution, int(min_conflicts) if min_conflicts != float('inf') else -1

def gen_gcp_binary_search(
    graph: Graph, 
    pop_size: int = 100, 
    max_gen: int = 500, 
    mutation_rate: float = 0.005,
    deadline: float | None = None,
    on_best: Callable[[dict[int, int], int], None] | None = None,
    search_strategy: str = "descend",
    early_stop_gens: int | None = 50,
    verbose: bool = False,
    fixed_k_solver: Callable[..., tuple[Individual | None, int]] | None = None,
    solver_kwargs: dict | None = None,
) -> dict[int, int] | None:
    """
    Encuentra el número cromático usando búsqueda descendente o binaria potenciada con DSatur.
    """
    solver = fixed_k_solver or genetic_algorithm_gcp
    extra_kwargs = solver_kwargs or {}
    max_degree = max(len(neighbors) for neighbors in graph.adj_list.values()) if graph.adj_list else 0
    
    # Ejecutamos DSatur una vez para obtener la cota superior y la semilla inicial
    dsatur_colors = dSatur(graph)
    dsatur_k = len(set(dsatur_colors.values())) if dsatur_colors else len(graph.adj_list)
    
    low = 1
    high = min(dsatur_k, max_degree + 1)

    best_k = high
    best_coloring = dsatur_colors  # Respaldo inicial garantizado por DSatur
    if on_best is not None and best_coloring is not None:
        on_best(best_coloring, best_k)

    def _solve_k(target_k: int) -> tuple[Individual | None, int]:
        return solver(
            graph,
            target_k,
            pop_size=pop_size,
            max_generations=max_gen,
            mutation_rate=mutation_rate,
            seed_coloring=best_coloring,
            deadline=deadline,
            early_stop_gens=early_stop_gens,
            **extra_kwargs,
        )

    if search_strategy == "descend":
        current_k = best_k - 1
        while current_k >= 1:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            if verbose:
                print(f"[descend] Probando k = {current_k} (mejor actual = {best_k})")

            solution, conflicts = _solve_k(current_k)

            if conflicts == 0 and solution is not None:
                best_k = current_k
                best_coloring = solution
                if on_best is not None:
                    on_best(best_coloring, best_k)
                current_k -= 1
            else:
                break
        return best_coloring
    
    while low <= high:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        mid = (low + high) // 2
        if verbose:
            print(f"[binary] Probando k = {mid} (Rango: [{low}, {high}])")
        
        solution, conflicts = _solve_k(mid)
        
        if conflicts == 0 and solution is not None:
            best_k = mid
            best_coloring = solution
            if on_best is not None:
                on_best(best_coloring, best_k)
            high = mid - 1  # Intentamos con un k más estricto (menor)
        else:
            low = mid + 1   # Con 'mid' no bastó, necesitamos subir
            
    return best_coloring