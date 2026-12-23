#!/usr/bin/env python3
"""Utilidades comunes para las mediciones de latencia y lotes.

La latencia de un lote es un solo tiempo compartido por todas sus consultas.
De ella puede derivarse la media por consulta ``latencia / size``, pero no
latencias individuales.  Este módulo mantiene esa distinción explícita en los
nombres de las funciones y de los campos.
"""

from __future__ import annotations

import math
import statistics
from typing import Iterable, Sequence


N_MEASURE = 3200
N_WARMUP = 50
BATCH_SIZE = 32
SEED = 42


def nearest_rank_percentile(values: Iterable[float], quantile: float) -> float:
    """Percentil empírico por rango más cercano, con ``0 < quantile <= 1``."""
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("No hay valores para calcular el percentil")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("El cuantil debe estar en (0, 1]")
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]


def summarize_latencies(values: Iterable[float]) -> dict[str, float | int]:
    """Resumen de latencias individuales, en milisegundos."""
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("No hay latencias para resumir")
    return {
        "n": len(ordered),
        "mean_ms": statistics.fmean(ordered),
        "p50_ms": statistics.median(ordered),
        "p95_ms": nearest_rank_percentile(ordered, 0.95),
    }


def summarize_batch_means(
    batch_latencies_ms: Sequence[float],
    batch_sizes: Sequence[int],
) -> dict[str, float | int]:
    """Resumen de las medias por consulta derivadas de latencias de lote.

    ``mean_ms_per_query`` es el promedio ponderado por el número de consultas,
    no el promedio simple de las medias.  Los percentiles son los de las
    medias de los lotes, que no equivalen a percentiles de consultas
    individuales.
    """
    if len(batch_latencies_ms) != len(batch_sizes):
        raise ValueError("Las latencias y los tamaños de lote no coinciden")
    if not batch_latencies_ms:
        raise ValueError("No hay lotes para resumir")
    if any(size <= 0 for size in batch_sizes):
        raise ValueError("Todos los lotes deben tener al menos una consulta")

    means = [
        float(latency) / int(size)
        for latency, size in zip(batch_latencies_ms, batch_sizes)
        if float(latency) >= 0.0
    ]
    if len(means) != len(batch_latencies_ms):
        raise ValueError("Las latencias de lote deben ser no negativas")

    total_queries = sum(int(size) for size in batch_sizes)
    return {
        "n_batches": len(batch_sizes),
        "n_queries": total_queries,
        "mean_ms_per_query": sum(float(value) for value in batch_latencies_ms) / total_queries,
        "batch_mean_p50_ms": statistics.median(means),
        "batch_mean_p95_ms": nearest_rank_percentile(means, 0.95),
    }


def validate_complete_batches(
    batch_sizes: Sequence[int],
    expected_queries: int,
    batch_size: int,
) -> None:
    """Valida una partición completa en lotes del tamaño pedido."""
    if batch_size <= 0:
        raise ValueError("El tamaño de lote debe ser positivo")
    if sum(batch_sizes) != expected_queries:
        raise ValueError(
            f"Los lotes suman {sum(batch_sizes)} consultas; se esperaban {expected_queries}"
        )
    if any(size != batch_size for size in batch_sizes):
        raise ValueError("La muestra no se divide en lotes completos del tamaño pedido")
    if len(batch_sizes) * batch_size != expected_queries:
        raise ValueError("El número de lotes no corresponde a la muestra")
