#!/usr/bin/env python3
"""Latencia de búsqueda en índices planos sintéticos.

Mide la búsqueda en uno y en tres índices, con una consulta por lote y con
lotes de 32.  No incluye codificación de consultas, fusión ni evaluación.
Los índices son sintéticos porque solo interesa su costo; las consultas son
las mismas 3200 del resto del banco de costo y sus vectores se generan de
forma determinista.

Usage:
    python -m evaluation.search_latency --n 2000000
    python -m evaluation.search_latency --n 4000000
    python -m evaluation.search_latency --aggregate
"""

from __future__ import annotations

import argparse
import csv
import gc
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

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = REPO_ROOT / "results" / "efficiency" / "queries.csv"
OUT_DIR = REPO_ROOT / "results" / "search_latency"
TOP_K = 100
DIM = 1024
N_REPS = 3
N_MODELS = 3
INDEX_COUNTS = (1, 3)
TARGET_DOCS = 14_000_000


def load_queries() -> list[dict[str, str]]:
    with QUERIES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "measure"]
    if len(rows) != N_MEASURE:
        raise SystemExit(
            f"queries.csv tiene {len(rows)} consultas de medida; se esperaban {N_MEASURE}"
        )
    if len(rows) % BATCH_SIZE:
        raise SystemExit("La muestra no se divide en lotes completos de 32")
    return rows


def query_vectors(rows: list[dict[str, str]]) -> np.ndarray:
    rng = np.random.default_rng(SEED + 1)
    vectors = rng.standard_normal((len(rows), DIM), dtype=np.float32)
    return vectors


def _sync_all_gpus() -> None:
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)


def _timed(function):
    _sync_all_gpus()
    started = time.perf_counter_ns()
    result = function()
    _sync_all_gpus()
    return result, (time.perf_counter_ns() - started) / 1e6


def build_indexes(n_docs: int) -> tuple[list, float]:
    import faiss

    faiss.omp_set_num_threads(1)
    rng = np.random.default_rng(SEED)
    started = time.perf_counter()
    indexes = []
    chunk = 100_000
    for model_index in range(N_MODELS):
        log.info("Building synthetic index %d with %d docs", model_index + 1, n_docs)
        cpu_index = faiss.IndexFlatIP(DIM)
        added = 0
        while added < n_docs:
            size = min(chunk, n_docs - added)
            vectors = rng.standard_normal((size, DIM), dtype=np.float32)
            cpu_index.add(vectors)
            added += size
            del vectors
        options = faiss.GpuMultipleClonerOptions()
        options.shard = True
        options.useFloat16 = True
        indexes.append(faiss.index_cpu_to_all_gpus(cpu_index, co=options))
        del cpu_index
        gc.collect()
    _sync_all_gpus()
    return indexes, time.perf_counter() - started


def _search(indexes, matrix: np.ndarray, count: int) -> None:
    for index in indexes[:count]:
        index.search(matrix, TOP_K)


def _warmup(indexes, vectors: np.ndarray) -> None:
    warmup_queries = vectors[: max(BATCH_SIZE, 2 * BATCH_SIZE)]
    for count in INDEX_COUNTS:
        _timed(lambda count=count: _search(indexes, warmup_queries[:1], count))
        for start in range(0, len(warmup_queries), BATCH_SIZE):
            chunk = warmup_queries[start : start + BATCH_SIZE]
            if len(chunk) == BATCH_SIZE:
                _timed(lambda chunk=chunk, count=count: _search(indexes, chunk, count))


def measure_scale(
    n_docs: int,
    n_reps: int,
    rows: list[dict[str, str]],
    vectors: np.ndarray,
    indexes,
) -> dict:
    query_ids = [row["query_id"] for row in rows]
    _warmup(indexes, vectors)
    validate_complete_batches(
        [BATCH_SIZE] * (len(vectors) // BATCH_SIZE),
        len(vectors),
        BATCH_SIZE,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)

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
            order = INDEX_COUNTS if request_index % 2 == 0 else tuple(reversed(INDEX_COUNTS))
            for count in order:
                _result, latency_ms = _timed(
                    lambda matrix=matrix, count=count: _search(indexes, matrix, count)
                )
                raw[("batch_1", count)].append(
                    {
                        "scope": "one_index" if count == 1 else "three_indexes",
                        "rep": rep,
                        "query_id": query_id,
                        "latency_ms": f"{latency_ms:.6f}",
                    }
                )

        for batch_index, start in enumerate(range(0, len(query_ids), BATCH_SIZE)):
            query_chunk = query_ids[start : start + BATCH_SIZE]
            matrix = vectors[start : start + BATCH_SIZE]
            order = INDEX_COUNTS if batch_index % 2 == 0 else tuple(reversed(INDEX_COUNTS))
            for count in order:
                _result, latency_ms = _timed(
                    lambda matrix=matrix, count=count: _search(indexes, matrix, count)
                )
                raw[("batch_32", count)].append(
                    {
                        "scope": "one_index" if count == 1 else "three_indexes",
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
            suffix = "one_index" if count == 1 else "three_indexes"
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

    summary = {
        "n_docs": n_docs,
        "n_queries": len(rows),
        "n_reps": n_reps,
        "batch_size": BATCH_SIZE,
        "dimension": DIM,
        "top_k": TOP_K,
        "seed": SEED,
        "query_ids_sha256": hashlib.sha256(
            "\n".join(query_ids).encode("utf-8")
        ).hexdigest(),
        "raw": raw_paths,
        "modes": {
            request_kind: {
                ("one_index" if count == 1 else "three_indexes"): {
                    "repetitions": repeat_summaries[(request_kind, count)],
                }
                for count in INDEX_COUNTS
            }
            for request_kind in ("batch_1", "batch_32")
        },
    }
    return summary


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
    if not {2, 4} <= {n // 1_000_000 for n in scales}:
        raise SystemExit("Las escalas deben ser de 2 y 4 millones")

    summary = {"n_queries": N_MEASURE, "n_reps": n_reps, "scales": {}, "extrapolated_14m": {}}
    for n_docs, data in sorted(scales.items()):
        metrics = {}
        for request_kind in ("batch_1", "batch_32"):
            metrics[request_kind] = {}
            for count_name, mode in data["modes"][request_kind].items():
                entries = mode["repetitions"]
                if request_kind == "batch_1":
                    keys = ["p50_ms", "p95_ms", "mean_ms"]
                else:
                    keys = ["batch_mean_p50_ms", "batch_mean_p95_ms", "mean_ms_per_query"]
                metrics[request_kind][count_name] = _median_metrics(entries, keys)
        summary["scales"][str(n_docs)] = metrics

    for request_kind in ("batch_1", "batch_32"):
        summary["extrapolated_14m"][request_kind] = {}
        for count_name in ("one_index", "three_indexes"):
            values_2m = summary["scales"]["2000000"][request_kind][count_name]
            values_4m = summary["scales"]["4000000"][request_kind][count_name]
            extrapolated = {}
            for key in values_2m:
                slope = (values_4m[key] - values_2m[key]) / 2.0
                intercept = values_2m[key] - slope * 2.0
                extrapolated[key] = intercept + slope * 14.0
            summary["extrapolated_14m"][request_kind][count_name] = extrapolated

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "summary.md").write_text(
        "\n".join(
            [
                "# Latencia de búsqueda a 14 millones de documentos",
                "",
                "| Lote | Índices | P50 (ms/consulta) | P95 (ms/consulta) | Media (ms/consulta) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            + [
                f"| {request_kind} | {count_name} | "
                f"{values['p50_ms' if request_kind == 'batch_1' else 'batch_mean_p50_ms']:.3f} | "
                f"{values['p95_ms' if request_kind == 'batch_1' else 'batch_mean_p95_ms']:.3f} | "
                f"{values['mean_ms' if request_kind == 'batch_1' else 'mean_ms_per_query']:.3f} |"
                for request_kind in ("batch_1", "batch_32")
                for count_name, values in summary["extrapolated_14m"][request_kind].items()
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
    rows = load_queries()
    vectors = query_vectors(rows)
    indexes, build_seconds = build_indexes(args.n)
    summary = measure_scale(args.n, args.reps, rows, vectors, indexes)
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
