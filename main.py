import concurrent.futures
import datetime as dt
import functools
import inspect
import multiprocessing
import os
import random
import time
from pathlib import Path

from assignment_1.dsatur import dSatur_alt
from assignment_1.local_search import ils, local_search
from assignment_1.local_search_ia import ils_mejorada
from assignment_1.local_search import local_search
from assignment_2.local_search_specialized_ia import tabu_search_ia, simulated_annealing_ia
from assignment_2.genetic_algorithm import gen_gcp_binary_search
from assignment_2.local_search_specialized import tabu_search, simulated_annealing
from assignment_2.grasp import grasp
from assignment_2.local_search_specialized import simulated_annealing, tabu_search
from assignment_2.local_search_specialized_ia import simulated_annealing_ia, tabu_search_ia
from assignment_2.genetic_algorithm import gen_gcp_binary_search, genetic_algorithm_gcp
from assignment_3.memetic_algorithm import meme_gcp_search
from assignment_3.aco_algorithm import aco_algorithm
from common.loader import load_dimacs_col
from common.results import (
    append_run_record,
    compute_gap_pct,
    compute_group_stats,
    print_global_summary,
    save_best_solution_if_better,
    validate_and_normalize_coloring,
)

TIMEOUT_SECONDS = 200.0
BASE_SEED = 42
MAX_WORKERS = max(1, (os.cpu_count() or 2) - 2)
RESULTS_CSV = Path("results/benchmark_runs.csv")
SOLUTIONS_DIR = Path("solutions")


def _accepts_kwarg(func, kwarg_name: str) -> bool:
    """Verifica si una función (o functools.partial) acepta un argumento por nombre."""
    try:
        sig = inspect.signature(func)
    except (ValueError, TypeError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def _worker_target(solver_func, graph, timeout_seconds, seed, shared_best, queue):
    """Ejecuta el solver en un proceso separado midiendo su tiempo exacto."""
    try:
        try:
            os.nice(10)
        except OSError:
            pass

        if seed is not None:
            random.seed(seed)

        kwargs = {}
        if _accepts_kwarg(solver_func, "deadline"):
            # Margen de 0.5s para retornar limpiamente antes del terminate()
            kwargs["deadline"] = time.perf_counter() + max(0.1, timeout_seconds - 0.5)
        if _accepts_kwarg(solver_func, "on_best"):
            def _on_best(coloring, k):
                if k < shared_best.get("k", float("inf")):
                    shared_best["k"] = k
                    shared_best["coloring"] = dict(coloring)
            kwargs["on_best"] = _on_best

        start_ns = time.perf_counter_ns()
        result = solver_func(graph, **kwargs)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
        queue.put((result, elapsed_ms, None))
    except Exception as e:
        queue.put((None, 0.0, e))


def _run_with_timeout(solver_func, graph, timeout_seconds, seed=None, manager=None):
    """Ejecuta un solver con timeout y recupera la mejor solución parcial si se agota el tiempo."""
    own_manager = manager is None
    mgr = multiprocessing.Manager() if own_manager else manager
    queue = multiprocessing.Queue()
    try:
        shared_best = mgr.dict()
        p = multiprocessing.Process(
            target=_worker_target,
            args=(solver_func, graph, timeout_seconds, seed, shared_best, queue),
        )

        p.start()
        p.join(timeout=timeout_seconds)

        if p.is_alive():
            p.terminate()
            p.join()
            partial_coloring = shared_best.get("coloring")
            return partial_coloring, timeout_seconds * 1000.0, True

        if queue.empty():
            partial_coloring = shared_best.get("coloring")
            return partial_coloring, timeout_seconds * 1000.0, True

        result, elapsed_ms, error = queue.get()
        if error:
            raise error

        return result, elapsed_ms, False
    finally:
        queue.close()
        queue.join_thread()
        if own_manager:
            mgr.shutdown()


def build_solver_configs():
    """
    Retorna la lista de configuraciones a evaluar: (algoritmo, nombre_config, callable, es_determinista).
    Incluye algoritmos de entregas anteriores y distintas configuraciones de parámetros.
    """
    return [
        # Entrega 1
        ("DSatur", "default", dSatur_alt, True),
        ("Búsqueda Local", "default", local_search, False),
        ("ILS", "default", ils, False),
        ("ILS IA", "default", ils_mejorada, False),
        # Entrega 2
        ("Tabú", "default", tabu_search, False),
        ("Tabú IA", "default", tabu_search_ia, False),
        ("Recocido Simulado", "default", simulated_annealing, False),
        ("Recocido Simulado IA", "default", simulated_annealing_ia, False),
        ("GRASP", "default", grasp, False),
        # Entonación de Algoritmo Genético
        (
            "Algoritmo Genético",
            "pop=50, mut=0.01, descend",
            functools.partial(
                gen_gcp_binary_search,
                pop_size=50,
                max_gen=300,
                mutation_rate=0.01,
                search_strategy="descend",
            ),
            False,
        ),
        (
            "Algoritmo Genético",
            "pop=100, mut=0.005, descend",
            functools.partial(
                gen_gcp_binary_search,
                pop_size=100,
                max_gen=500,
                mutation_rate=0.005,
                search_strategy="descend",
            ),
            False,
        ),
        # Entrega 3
        (
            "Algoritmo Memético",
            "pop=30, p=3, q=1, ls=0.8x150",
            functools.partial(
                meme_gcp_search,
                pop_size=30,
                max_gen=300,
                mutation_rate=0.005,
                num_parents=3,
                q=1,
                ls_rate=0.8,
                ls_iters=150,
                search_strategy="descend",
            ),
            False,
        ),
        (
            "Algoritmo Memético",
            "pop=30, p=5, q=2, ls=0.8x150",
            functools.partial(
                meme_gcp_search,
                pop_size=30,
                max_gen=300,
                mutation_rate=0.005,
                num_parents=5,
                q=2,
                ls_rate=0.8,
                ls_iters=150,
                search_strategy="descend",
            ),
            False,
        ),
        
        # ("ACO", "default", aco_gcp, False),
    ]


def run_dimacs_benchmark(
    file_path: str,
    known_optimal_k: int,
    timeout_seconds: float = TIMEOUT_SECONDS,
    n_executions: int = 10,
    solvers=None,
    csv_path: Path = RESULTS_CSV,
    solutions_dir: Path = SOLUTIONS_DIR,
    max_workers: int = MAX_WORKERS,
) -> list[dict]:
    """Ejecuta todas las configuraciones sobre una instancia DIMACS en paralelo limitado, guarda resultados y reporta estadísticas."""
    print(f"\n--- Analizando: {file_path} (BKS K={known_optimal_k}) [workers={max_workers}] ---")
    graph = load_dimacs_col(file_path)
    edge_count = sum(len(nbrs) for nbrs in graph.adj_list.values()) // 2
    print(f"Vértices: {graph.num_vertices} | Aristas: {edge_count}")

    if solvers is None:
        solvers = build_solver_configs()

    tasks = []
    records_by_cfg: dict[tuple[str, str], list[dict]] = {}
    for alg_name, cfg_name, solver_func, is_deterministic in solvers:
        records_by_cfg[(alg_name, cfg_name)] = []
        n_runs = 1 if is_deterministic else n_executions
        for run_idx in range(n_runs):
            seed = None if is_deterministic else BASE_SEED + run_idx
            tasks.append((alg_name, cfg_name, solver_func, run_idx, seed))

    with multiprocessing.Manager() as manager:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, max_workers)) as executor:
            future_to_meta = {
                executor.submit(
                    _run_with_timeout,
                    solver_func,
                    graph,
                    timeout_seconds,
                    seed,
                    manager,
                ): (alg_name, cfg_name, run_idx, seed)
                for alg_name, cfg_name, solver_func, run_idx, seed in tasks
            }

            for future in concurrent.futures.as_completed(future_to_meta):
                alg_name, cfg_name, run_idx, seed = future_to_meta[future]
                color_mapping, elapsed_ms, timed_out = future.result()

                is_valid, k, conflicts, _ = validate_and_normalize_coloring(graph, color_mapping)
                gap_pct = compute_gap_pct(k, known_optimal_k) if is_valid else None

                if is_valid:
                    saved, beat_bks, sol_path = save_best_solution_if_better(
                        solutions_dir=solutions_dir,
                        instance_path=file_path,
                        graph=graph,
                        coloring=color_mapping,
                        bks=known_optimal_k,
                        algorithm=alg_name,
                        config=cfg_name,
                        seed=seed,
                        elapsed_ms=elapsed_ms,
                    )
                    if saved:
                        tag = "🏆 NUEVO RÉCORD (< BKS)!" if beat_bks else "★ Nueva mejor solución guardada"
                        print(f"    [{tag}] {sol_path} -> K={k} (BKS={known_optimal_k}) por {alg_name} [{cfg_name}]")

                record = {
                    "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                    "instance": Path(file_path).name,
                    "num_vertices": graph.num_vertices,
                    "bks": known_optimal_k,
                    "algorithm": alg_name,
                    "config": cfg_name,
                    "run_id": run_idx,
                    "seed": seed if seed is not None else "",
                    "k": k if is_valid else "",
                    "gap_pct": round(gap_pct, 4) if gap_pct is not None else "",
                    "time_ms": round(elapsed_ms, 3),
                    "timed_out": timed_out,
                    "is_valid": is_valid,
                    "conflicts": conflicts,
                }
                append_run_record(csv_path, record)
                records_by_cfg[(alg_name, cfg_name)].append(
                    {
                        **record,
                        "k": k if is_valid else None,
                    }
                )

    instance_summaries = []
    for alg_name, cfg_name, _, _ in solvers:
        run_records = records_by_cfg[(alg_name, cfg_name)]
        stats = compute_group_stats(run_records, known_optimal_k)
        stats.update({"instance": Path(file_path).name, "bks": known_optimal_k, "algorithm": alg_name, "config": cfg_name})
        instance_summaries.append(stats)

        if stats["best_k"] is not None:
            print(
                f"  -> [{alg_name} | {cfg_name}] "
                f"Mejor K: {stats['best_k']} (Gap: {stats['best_gap_pct']:.2f}%) | "
                f"Prom K: {stats['mean_k']:.2f}±{stats['std_k']:.2f} (Med: {stats['median_k']:.1f}, Gap: {stats['mean_gap_pct']:.2f}%) | "
                f"T_prom: {stats['mean_time_ms']:.1f}±{stats['std_time_ms']:.1f} ms | "
                f"Timeouts: {stats['timeouts']}/{stats['n_runs']}"
            )
        else:
            print(
                f"  -> [{alg_name} | {cfg_name}] Sin soluciones válidas "
                f"(Timeouts: {stats['timeouts']}/{stats['n_runs']})."
            )

    return instance_summaries


if __name__ == "__main__":
    instances = [
        ("data/dsjc250.5.col", 28),
        ("data/dsjc500.1.col", 12),
        ("data/dsjc1000.1.col", 20),
        ("data/dsjc1000.5.col", 85),
        ("data/dsjc1000.9.col", 223),
        ("data/le450_25c.col", 25),
        ("data/le450_25d.col", 25),
        ("data/flat300_28_0.col", 28),
        ("data/flat1000_50_0.col", 50),
        ("data/flat1000_76_0.col", 76),
    ]

    all_summaries = []
    for path, bks in instances:
        # Cambia n_executions acorde a lo necesario
        # all_summaries.extend(run_dimacs_benchmark(path, known_optimal_k=bks, n_executions=3))

        # Entonación piloto: timeout corto y 3 corridas; para el benchmark final usar TIMEOUT_SECONDS y n_executions=10
        all_summaries.extend(
            run_dimacs_benchmark(path, known_optimal_k=bks, timeout_seconds=60.0, n_executions=3)
        )
    print_global_summary(all_summaries)
