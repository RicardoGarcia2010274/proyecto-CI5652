"""Utilidades para validar, persistir, verificar y resumir resultados de coloración."""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

from common.loader import load_dimacs_col
from common.representation import Graph

CSV_FIELDNAMES = [
    "timestamp",
    "instance",
    "num_vertices",
    "bks",
    "algorithm",
    "config",
    "run_id",
    "seed",
    "k",
    "gap_pct",
    "time_ms",
    "timed_out",
    "is_valid",
    "conflicts",
]


def count_coloring_conflicts(graph: Graph, coloring: dict[int, int]) -> int:
    """Cuenta aristas monocromáticas en una coloración dada."""
    conflicts = 0
    for u, neighbors in graph.adj_list.items():
        if u not in coloring:
            return -1
        color_u = coloring[u]
        for v in neighbors:
            if v not in coloring:
                return -1
            if color_u == coloring[v]:
                conflicts += 1
    return conflicts // 2


def validate_and_normalize_coloring(
    graph: Graph, coloring: dict[int, int] | None
) -> tuple[bool, int, int, list[int] | None]:
    """
    Valida que la coloración cubra el grafo sin conflictos y normaliza los colores a 0..k-1.

    Retorna: (is_valid, k, conflicts, normalized_list)
    """
    if not coloring:
        return False, 0, -1, None

    conflicts = count_coloring_conflicts(graph, coloring)
    if conflicts < 0:
        return False, 0, conflicts, None

    n = max(graph.num_vertices, max(coloring.keys()) + 1)
    color_map: dict[int, int] = {}
    normalized: list[int] = []
    for v in range(n):
        raw_c = coloring.get(v, 0)
        if raw_c not in color_map:
            color_map[raw_c] = len(color_map)
        normalized.append(color_map[raw_c])

    k = len(color_map)
    is_valid = conflicts == 0
    return is_valid, k, conflicts, normalized


def compute_gap_pct(k: float, bks: int) -> float:
    """Calcula el gap porcentual respecto a la mejor solución conocida (BKS)."""
    if bks <= 0:
        return 0.0
    return ((k - bks) / bks) * 100.0


def _solution_file_path(solutions_dir: Path, instance_path: str) -> Path:
    stem = Path(instance_path).name
    for suffix in (".txt", ".col"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return solutions_dir / f"{stem}_best.json"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def save_best_solution_if_better(
    solutions_dir: str | Path,
    instance_path: str,
    graph: Graph,
    coloring: dict[int, int] | None,
    bks: int,
    algorithm: str,
    config: str,
    seed: int | None,
    elapsed_ms: float,
) -> tuple[bool, bool, Path | None]:
    """
    Guarda la coloración en disco solo si es válida y mejora el mejor K guardado.

    Retorna: (saved, beat_bks, file_path)
    """
    is_valid, k, conflicts, normalized = validate_and_normalize_coloring(graph, coloring)
    if not is_valid or normalized is None:
        return False, False, None

    sol_path = _solution_file_path(Path(solutions_dir), instance_path)
    if sol_path.exists():
        try:
            with open(sol_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if int(existing.get("k", float("inf"))) <= k:
                return False, False, sol_path
        except (OSError, ValueError, TypeError):
            pass

    payload = {
        "instance": Path(instance_path).name,
        "num_vertices": graph.num_vertices,
        "k": k,
        "bks": bks,
        "gap_pct": round(compute_gap_pct(k, bks), 4),
        "algorithm": algorithm,
        "config": config,
        "seed": seed,
        "elapsed_ms": round(elapsed_ms, 3),
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "verified_conflicts": conflicts,
        "coloring": normalized,
    }
    _atomic_write_json(sol_path, payload)
    return True, k < bks, sol_path


def verify_solution_file(col_path: str, sol_path: str) -> dict[str, Any]:
    """Verifica de forma independiente un archivo de solución JSON contra su grafo DIMACS."""
    graph = load_dimacs_col(col_path)
    with open(sol_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    coloring_list = data.get("coloring", [])
    coloring_dict = {i: int(c) for i, c in enumerate(coloring_list)}
    is_valid, k, conflicts, _ = validate_and_normalize_coloring(graph, coloring_dict)

    return {
        "instance": Path(col_path).name,
        "solution_file": str(sol_path),
        "reported_k": data.get("k"),
        "verified_k": k,
        "conflicts": conflicts,
        "is_valid": is_valid and k == data.get("k"),
        "algorithm": data.get("algorithm"),
        "config": data.get("config"),
    }


def append_run_record(csv_path: str | Path, record: dict[str, Any]) -> None:
    """Agrega una fila de ejecución al CSV de resultados."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow({field: record.get(field, "") for field in CSV_FIELDNAMES})


def compute_group_stats(records: list[dict[str, Any]], bks: int) -> dict[str, Any]:
    """Calcula estadísticas descriptivas para un conjunto de corridas de una configuración."""
    valid_ks = [int(r["k"]) for r in records if r["is_valid"] and r["k"] is not None]
    times = [float(r["time_ms"]) for r in records]
    timeouts = sum(1 for r in records if r["timed_out"])
    n_runs = len(records)

    if not valid_ks:
        return {
            "n_runs": n_runs,
            "valid_runs": 0,
            "timeouts": timeouts,
            "best_k": None,
            "worst_k": None,
            "mean_k": None,
            "median_k": None,
            "std_k": None,
            "best_gap_pct": None,
            "mean_gap_pct": None,
            "mean_time_ms": statistics.mean(times) if times else 0.0,
            "std_time_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
        }

    best_k = min(valid_ks)
    mean_k = statistics.mean(valid_ks)
    return {
        "n_runs": n_runs,
        "valid_runs": len(valid_ks),
        "timeouts": timeouts,
        "best_k": best_k,
        "worst_k": max(valid_ks),
        "mean_k": mean_k,
        "median_k": statistics.median(valid_ks),
        "std_k": statistics.stdev(valid_ks) if len(valid_ks) > 1 else 0.0,
        "best_gap_pct": compute_gap_pct(best_k, bks),
        "mean_gap_pct": compute_gap_pct(mean_k, bks),
        "mean_time_ms": statistics.mean(times) if times else 0.0,
        "std_time_ms": statistics.stdev(times) if len(times) > 1 else 0.0,
    }


def print_global_summary(all_summaries: list[dict[str, Any]]) -> None:
    """Imprime un resumen agregado por algoritmo/configuración sobre todas las instancias."""
    if not all_summaries:
        return

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in all_summaries:
        key = (row["algorithm"], row["config"])
        grouped.setdefault(key, []).append(row)

    print("\n================ RESUMEN GLOBAL POR CONFIGURACIÓN ================")
    for (alg, cfg), rows in grouped.items():
        valid_rows = [r for r in rows if r["best_k"] is not None]
        if not valid_rows:
            print(f"- {alg} [{cfg}]: Sin soluciones válidas.")
            continue

        avg_best_gap = statistics.mean(r["best_gap_pct"] for r in valid_rows)
        avg_mean_gap = statistics.mean(r["mean_gap_pct"] for r in valid_rows)
        avg_time = statistics.mean(r["mean_time_ms"] for r in rows)
        bks_hits = sum(1 for r in valid_rows if r["best_k"] <= r["bks"])
        total_timeouts = sum(r["timeouts"] for r in rows)
        total_runs = sum(r["n_runs"] for r in rows)

        print(
            f"- {alg} [{cfg}] | "
            f"Gap mejor prom: {avg_best_gap:.2f}% | "
            f"Gap medio prom: {avg_mean_gap:.2f}% | "
            f"BKS alcanzados: {bks_hits}/{len(rows)} | "
            f"T_prom: {avg_time:.1f} ms | "
            f"Timeouts: {total_timeouts}/{total_runs}"
        )


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "verify":
        result = verify_solution_file(sys.argv[2], sys.argv[3])
        print(json.dumps(result, indent=2, ensure_ascii=False))
        sys.exit(0 if result["is_valid"] else 1)
    print("Uso: python -m common.results verify <archivo.col> <solucion_best.json>")
