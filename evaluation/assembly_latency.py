#!/usr/bin/env python3
"""Tiempo de ensamblado de las listas que recibe la segunda etapa.

El ensamblado convierte los arreglos de puntajes e identificadores que
devuelve la búsqueda en:

* la lista de candidatos que recibe un reordenador, con un índice; o
* tres listas ordenadas de documento y puntaje que recibe la fusión, con tres
  índices.

El cronómetro cubre solo esa conversión. La búsqueda se ejecuta antes, sin
cronometrarla, y la fusión o el reordenamiento quedan fuera. El ensamblado no
se extrapola: opera siempre sobre los mismos top-100 resultados.

Examples:
    python -m evaluation.assembly_latency --n 2000000
    python -m evaluation.assembly_latency --n 4000000
    python -m evaluation.assembly_latency --aggregate
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import statistics
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import torch

from evaluation.measurement import (
    BATCH_SIZE,
    N_MEASURE,
    SEED,
    summarize_batch_means,
    summarize_latencies,
    validate_complete_batches,
)
from evaluation.search_latency import (
    INDEX_COUNTS,
    TOP_K,
    build_indexes,
    load_queries,
    query_vectors,
)

try:
    from ranx import Run
except ImportError:  # pragma: no cover - el servidor de ejecución sí lo tiene
    Run = None

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "results" / "assembly_latency"
N_REPS = 3
MODEL_NAMES = ("e5-large", "bge-m3", "jina-v5-small")


def sync_all_gpus() -> None:
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)


def scope_name(count: int) -> str:
    return "one_index" if count == 1 else "three_indexes"


def document_ids(n_docs: int) -> list[str]:
    """Identificadores de documento compartidos por los tres índices."""
    return [f"doc-{index}" for index in range(n_docs)]


def search_results(indexes: list, matrix: np.ndarray, count: int) -> list:
    """Obtiene top-100 reales; esta llamada queda fuera del cronómetro."""
    return [index.search(matrix, TOP_K) for index in indexes[:count]]


def assemble_candidate_lists(results: list, doc_ids: list[str]) -> list[list[str]]:
    """Convierte un resultado por consulta en una lista de documentos."""
    _, indices = results[0]
    return [
        [doc_ids[int(index)] for index in row if int(index) >= 0]
        for row in indices
    ]


def assemble_fusion_runs(
    results: list,
    doc_ids: list[str],
    query_ids: list[str],
) -> list[list[object]]:
    """Construye las tres listas que consume CombMNZ para cada consulta."""
    if Run is None:
        raise RuntimeError("El paquete ranx es necesario para medir el ensamblado")
    assembled = []
    for row_index, query_id in enumerate(query_ids):
        runs = []
        for name, (scores, indices) in zip(MODEL_NAMES, results):
            local = {
                doc_ids[int(index)]: float(score)
                for score, index in zip(scores[row_index], indices[row_index])
                if int(index) >= 0
            }
            runs.append(Run({query_id: local}, name=name))
        assembled.append(runs)
    return assembled


def assemble_results(
    results: list,
    doc_ids: list[str],
    query_ids: list[str],
    count: int,
) -> list[list[object]]:
    if count == 1:
        return assemble_candidate_lists(results, doc_ids)
    return assemble_fusion_runs(results, doc_ids, query_ids)


def _timed_assembly(
    results: list,
    doc_ids: list[str],
    query_ids: list[str],
    count: int,
) -> float:
    """Cronometra solo la construcción; no incluye búsqueda ni fusión."""
    sync_all_gpus()
    started = time.perf_counter_ns()
    assembled = assemble_results(results, doc_ids, query_ids, count)
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    if len(assembled) != len(query_ids):
        raise RuntimeError("El ensamblado no cubrió todas las consultas")
    return elapsed_ms


def warmup(
    indexes: list,
    doc_ids: list[str],
    vectors: np.ndarray,
    query_ids: list[str],
) -> None:
    warmup_count = max(BATCH_SIZE, 2 * BATCH_SIZE)
    for count in INDEX_COUNTS:
        for size in (1, BATCH_SIZE):
            matrix = vectors[:size]
            results = search_results(indexes, matrix, count)
            _timed_assembly(results, doc_ids, query_ids[:size], count)
        results = search_results(indexes, vectors[:warmup_count], count)
        for start in range(0, warmup_count, BATCH_SIZE):
            matrix = vectors[start : start + BATCH_SIZE]
            ids = query_ids[start : start + BATCH_SIZE]
            results = search_results(indexes, matrix, count)
            _timed_assembly(results, doc_ids, ids, count)


def measure_scale(
    n_docs: int,
    n_reps: int,
    rows: list[dict[str, str]],
    vectors: np.ndarray,
    indexes: list,
    doc_ids: list[str],
) -> dict:
    query_ids = [row["query_id"] for row in rows]
    validate_complete_batches(
        [BATCH_SIZE] * (len(vectors) // BATCH_SIZE),
        len(vectors),
        BATCH_SIZE,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    warmup(indexes, doc_ids, vectors, query_ids)

    raw = {
        ("batch_1", count): []
        for count in INDEX_COUNTS
    }
    raw.update({("batch_32", count): [] for count in INDEX_COUNTS})
    repeat_summaries = {
        ("batch_1", count): []
        for count in INDEX_COUNTS
    }
    repeat_summaries.update({("batch_32", count): [] for count in INDEX_COUNTS})

    for rep in range(1, n_reps + 1):
        log.info("Scale %d, repetition %d/%d", n_docs, rep, n_reps)
        for request_index, query_id in enumerate(query_ids):
            matrix = vectors[request_index : request_index + 1]
            order = INDEX_COUNTS if request_index % 2 == 0 else tuple(
                reversed(INDEX_COUNTS)
            )
            for count in order:
                results = search_results(indexes, matrix, count)
                latency_ms = _timed_assembly(
                    results,
                    doc_ids,
                    [query_id],
                    count,
                )
                raw[("batch_1", count)].append(
                    {
                        "scope": scope_name(count),
                        "rep": rep,
                        "query_id": query_id,
                        "latency_ms": f"{latency_ms:.6f}",
                    }
                )

        for batch_index, start in enumerate(range(0, len(query_ids), BATCH_SIZE)):
            query_chunk = query_ids[start : start + BATCH_SIZE]
            matrix = vectors[start : start + BATCH_SIZE]
            order = INDEX_COUNTS if batch_index % 2 == 0 else tuple(
                reversed(INDEX_COUNTS)
            )
            for count in order:
                results = search_results(indexes, matrix, count)
                latency_ms = _timed_assembly(
                    results,
                    doc_ids,
                    query_chunk,
                    count,
                )
                raw[("batch_32", count)].append(
                    {
                        "scope": scope_name(count),
                        "rep": rep,
                        "batch_index": batch_index,
                        "n_queries": BATCH_SIZE,
                        "query_ids": ";".join(query_chunk),
                        "latency_ms": f"{latency_ms:.6f}",
                    }
                )

        for count in INDEX_COUNTS:
            batch1_rows = [
                float(row["latency_ms"])
                for row in raw[("batch_1", count)]
                if int(row["rep"]) == rep
            ]
            repeat_summaries[("batch_1", count)].append(
                summarize_latencies(batch1_rows)
            )
            batch_rows = [
                row
                for row in raw[("batch_32", count)]
                if int(row["rep"]) == rep
            ]
            repeat_summaries[("batch_32", count)].append(
                summarize_batch_means(
                    [float(row["latency_ms"]) for row in batch_rows],
                    [int(row["n_queries"]) for row in batch_rows],
                )
            )

    raw_paths = {}
    for request_kind in ("batch_1", "batch_32"):
        for count in INDEX_COUNTS:
            suffix = scope_name(count)
            path = OUT_DIR / f"scale_{n_docs}_{request_kind}_{suffix}.csv"
            rows_out = raw[(request_kind, count)]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=list(rows_out[0]),
                    lineterminator="\n",
                )
                writer.writeheader()
                writer.writerows(rows_out)
            try:
                raw_paths[f"{request_kind}_{suffix}"] = str(
                    path.relative_to(REPO_ROOT)
                )
            except ValueError:
                raw_paths[f"{request_kind}_{suffix}"] = str(path)

    return {
        "n_docs": n_docs,
        "n_queries": len(rows),
        "n_reps": n_reps,
        "batch_size": BATCH_SIZE,
        "top_k": TOP_K,
        "seed": SEED,
        "query_ids_sha256": hashlib.sha256(
            "\n".join(query_ids).encode("utf-8")
        ).hexdigest(),
        "raw": raw_paths,
        "unidad_de_cronometro": (
            "conversión de top-100 de búsqueda en listas para reordenar o fusionar; "
            "excluye búsqueda y segunda etapa"
        ),
        "modes": {
            request_kind: {
                scope_name(count): {
                    "assembly": (
                        "candidate_list" if count == 1 else "fusion_runs"
                    ),
                    "repetitions": repeat_summaries[(request_kind, count)],
                }
                for count in INDEX_COUNTS
            }
            for request_kind in ("batch_1", "batch_32")
        },
    }


def _median_metrics(entries: list[dict], numeric_keys: list[str]) -> dict:
    return {
        key: statistics.median(entry[key] for entry in entries)
        for key in numeric_keys
    }


def aggregate(n_reps: int) -> None:
    scales = {}
    for path in sorted(OUT_DIR.glob("scale_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if int(data["n_reps"]) != n_reps:
            raise SystemExit(
                f"La escala {data['n_docs']} tiene {data['n_reps']} repeticiones; "
                f"se esperaban {n_reps}"
            )
        if int(data["n_queries"]) != N_MEASURE:
            raise SystemExit(
                f"La escala {data['n_docs']} tiene {data['n_queries']} consultas; "
                f"se esperaban {N_MEASURE}"
            )
        scales[int(data["n_docs"])] = data
    if not {2_000_000, 4_000_000} <= set(scales):
        raise SystemExit("Faltan las mediciones de 2 y 4 millones de documentos")

    summary = {
        "n_queries": N_MEASURE,
        "n_reps": n_reps,
        "scales": {},
        "total_uses_scale": 4_000_000,
        "note": (
            "El ensamblado no se extrapola: convierte los mismos top-100 a "
            "cualquier escala. El total usa la medición de 4 millones."
        ),
    }
    for n_docs, data in sorted(scales.items()):
        metrics = {}
        for request_kind in ("batch_1", "batch_32"):
            metrics[request_kind] = {}
            for scope, mode in data["modes"][request_kind].items():
                entries = mode["repetitions"]
                keys = (
                    ["p50_ms", "p95_ms", "mean_ms"]
                    if request_kind == "batch_1"
                    else [
                        "batch_mean_p50_ms",
                        "batch_mean_p95_ms",
                        "mean_ms_per_query",
                    ]
                )
                metrics[request_kind][scope] = _median_metrics(entries, keys)
        summary["scales"][str(n_docs)] = metrics

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "summary.md").write_text(
        "\n".join(
            [
                "# Tiempo de ensamblado de listas",
                "",
                "| Escala | Lote | Ruta | P50 (ms/consulta) | P95 (ms/consulta) | Media (ms/consulta) |",
                "| ---: | --- | --- | ---: | ---: | ---: |",
            ]
            + [
                f"| {n_docs} | {request_kind} | {scope} | "
                f"{values['p50_ms' if request_kind == 'batch_1' else 'batch_mean_p50_ms']:.3f} | "
                f"{values['p95_ms' if request_kind == 'batch_1' else 'batch_mean_p95_ms']:.3f} | "
                f"{values['mean_ms' if request_kind == 'batch_1' else 'mean_ms_per_query']:.3f} |"
                for n_docs, metrics in sorted(summary["scales"].items())
                for request_kind in ("batch_1", "batch_32")
                for scope, values in metrics[request_kind].items()
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    log.info("Wrote %s", summary_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=[2_000_000, 4_000_000])
    parser.add_argument("--reps", type=int, default=N_REPS)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        aggregate(args.reps)
        return
    if args.n is None:
        raise SystemExit("--n es obligatorio salvo con --aggregate")
    if Run is None:
        raise SystemExit("No está instalado ranx")
    rows = load_queries()
    vectors = query_vectors(rows)
    indexes, build_seconds = build_indexes(args.n)
    doc_ids = document_ids(args.n)
    summary = measure_scale(
        args.n,
        args.reps,
        rows,
        vectors,
        indexes,
        doc_ids,
    )
    summary["build_seconds"] = build_seconds
    (OUT_DIR / f"scale_{args.n}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    log.info("Wrote scale %d", args.n)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    main()
