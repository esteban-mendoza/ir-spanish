#!/usr/bin/env python3
"""Costo de extremo a extremo por composición y razones de la segunda etapa.

El costo por consulta se obtiene emparejando las mediciones de los mismos IDs
de consulta (lote 1) o de los mismos lotes completos (lote 32).  La búsqueda
se extrapola por consulta o por lote de 2 a 4 millones; el ensamblado usa la
medición de 4 millones, porque opera sobre los mismos top-100; la codificación
se midió una vez y se reutiliza en las tres repeticiones.

El resultado del total es una composición de componentes medidos por separado,
no una ejecución integral.  Las razones de la segunda etapa se recalculan con
el método de bootstrap: remuestreo de consultas dentro de cada repetición,
10 000 réplicas y mediana de las razones.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import statistics
from pathlib import Path

import numpy as np

from evaluation.measurement import (
    BATCH_SIZE,
    N_MEASURE,
    SEED,
    nearest_rank_percentile,
    summarize_batch_means,
    summarize_latencies,
)

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
EFFICIENCY_DIR = RESULTS_DIR / "efficiency"
FIRST_STAGE_DIR = RESULTS_DIR / "first_stage"
SEARCH_DIR = RESULTS_DIR / "search_latency"
ASSEMBLY_DIR = RESULTS_DIR / "assembly_latency"
QUERIES_PATH = EFFICIENCY_DIR / "queries.csv"

N_REPS = 3
N_BOOTSTRAP = 10_000
SCALES = (2_000_000, 4_000_000)
TARGET_DOCS = 14_000_000

SYSTEM_ROUTES = {
    "fusion": {
        "label": "Fusion B1 (CombMNZ)",
        "encoders": ("e5", "bge", "jina"),
        "scope": "three_indexes",
        "stage": "fusion",
        "qenc_summary_route": "all",
    },
    "bge": {
        "label": "bge-reranker-v2-m3",
        "encoders": ("jina",),
        "scope": "one_index",
        "stage": "bge",
        "qenc_summary_route": "jina",
    },
    "jina-v3": {
        "label": "jina-reranker-v3",
        "encoders": ("jina",),
        "scope": "one_index",
        "stage": "jina-v3",
        "qenc_summary_route": "jina",
    },
    "colbert": {
        "label": "jina-colbert-v2",
        "encoders": ("jina",),
        "scope": "one_index",
        "stage": "colbert",
        "qenc_summary_route": "jina",
    },
}


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Falta el archivo {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_sample_qids() -> list[str]:
    rows = [
        row
        for row in _read_rows(QUERIES_PATH)
        if row["split"] == "measure"
    ]
    qids = [row["query_id"] for row in rows]
    if len(qids) != N_MEASURE or len(set(qids)) != N_MEASURE:
        raise SystemExit(
            f"queries.csv tiene {len(qids)} consultas de medida únicas; "
            f"se esperaban {N_MEASURE}"
        )
    if len(qids) % BATCH_SIZE:
        raise SystemExit("La muestra no se divide en lotes completos")
    return qids


def sample_groups(qids: list[str]) -> list[list[str]]:
    return [
        qids[start : start + BATCH_SIZE]
        for start in range(0, len(qids), BATCH_SIZE)
    ]


def _validate_b1_rows(
    rows: list[dict[str, str]],
    expected: list[str],
    label: str,
) -> None:
    ids = [row["query_id"] for row in rows]
    if len(ids) != len(expected) or len(set(ids)) != len(ids):
        raise SystemExit(
            f"{label}: {len(ids)} filas o identificadores duplicados"
        )
    if set(ids) != set(expected):
        raise SystemExit(f"{label}: los identificadores no coinciden con la muestra")


def _validate_b32_rows(
    rows: list[dict[str, str]],
    groups: list[list[str]],
    label: str,
) -> None:
    by_batch: dict[int, list[str]] = {}
    for row in rows:
        batch_index = int(row["batch_index"])
        if int(row["n_queries"]) != BATCH_SIZE:
            raise SystemExit(f"{label}: el lote {batch_index} no tiene 32 consultas")
        by_batch[batch_index] = row["query_ids"].split(";")
    if set(by_batch) != set(range(len(groups))):
        raise SystemExit(f"{label}: faltan lotes o hay índices inesperados")
    for batch_index, expected_group in enumerate(groups):
        if by_batch[batch_index] != expected_group:
            raise SystemExit(
                f"{label}: el lote {batch_index} no coincide con la muestra"
            )


def _load_b1(path: Path, expected: list[str], label: str) -> dict[str, float]:
    rows = _read_rows(path)
    _validate_b1_rows(rows, expected, label)
    return {row["query_id"]: float(row["latency_ms"]) for row in rows}


def _load_b32(
    path: Path,
    groups: list[list[str]],
    label: str,
) -> dict[int, float]:
    rows = _read_rows(path)
    _validate_b32_rows(rows, groups, label)
    return {int(row["batch_index"]): float(row["latency_ms"]) for row in rows}


def _rep_b1_map(
    rows: list[dict[str, str]],
    expected: list[str],
    label: str,
) -> dict[int, dict[str, float]]:
    by_rep: dict[int, dict[str, float]] = {rep: {} for rep in range(1, N_REPS + 1)}
    for row in rows:
        rep = int(row["rep"])
        qid = row["query_id"]
        if rep not in by_rep:
            raise SystemExit(f"{label}: repetición inesperada {rep}")
        if qid in by_rep[rep]:
            raise SystemExit(f"{label}: consulta duplicada {qid} en repetición {rep}")
        by_rep[rep][qid] = float(row["latency_ms"])
    for rep, mapping in by_rep.items():
        _validate_b1_rows(
            [{"query_id": qid} for qid in mapping],
            expected,
            f"{label} repetición {rep}",
        )
    return by_rep


def _rep_b32_map(
    rows: list[dict[str, str]],
    groups: list[list[str]],
    label: str,
) -> dict[int, dict[int, float]]:
    by_rep: dict[int, list[dict[str, str]]] = {
        rep: [] for rep in range(1, N_REPS + 1)
    }
    for row in rows:
        rep = int(row["rep"])
        if rep not in by_rep:
            raise SystemExit(f"{label}: repetición inesperada {rep}")
        by_rep[rep].append(row)
    result: dict[int, dict[int, float]] = {}
    for rep, rep_rows in by_rep.items():
        _validate_b32_rows(rep_rows, groups, f"{label} repetición {rep}")
        result[rep] = {
            int(row["batch_index"]): float(row["latency_ms"])
            for row in rep_rows
        }
    return result


def _load_search_b1(scope: str, n_docs: int) -> dict[int, dict[str, float]]:
    rows = _read_rows(
        SEARCH_DIR / f"scale_{n_docs}_batch_1_{scope}.csv"
    )
    return _rep_b1_map(rows, SAMPLE_IDS, f"búsqueda {n_docs} {scope} b1")


def _load_search_b32(scope: str, n_docs: int) -> dict[int, dict[int, float]]:
    rows = _read_rows(
        SEARCH_DIR / f"scale_{n_docs}_batch_32_{scope}.csv"
    )
    return _rep_b32_map(rows, GROUPS, f"búsqueda {n_docs} {scope} b32")


def _load_assembly_b1(scope: str) -> dict[int, dict[str, float]]:
    rows = _read_rows(
        ASSEMBLY_DIR / f"scale_4000000_batch_1_{scope}.csv"
    )
    return _rep_b1_map(rows, SAMPLE_IDS, f"ensamblado {scope} b1")


def _load_assembly_b32(scope: str) -> dict[int, dict[int, float]]:
    rows = _read_rows(
        ASSEMBLY_DIR / f"scale_4000000_batch_32_{scope}.csv"
    )
    return _rep_b32_map(rows, GROUPS, f"ensamblado {scope} b32")


def linear_extrapolate(value_2m: float, value_4m: float) -> float:
    """Recta por (2, valor_2m) y (4, valor_4m), evaluada en 14."""
    slope = (value_4m - value_2m) / 2.0
    intercept = value_2m - slope * 2.0
    return intercept + slope * 14.0


def _search_14_b1(scope: str) -> dict[int, dict[str, float]]:
    at_2m = _load_search_b1(scope, 2_000_000)
    at_4m = _load_search_b1(scope, 4_000_000)
    result: dict[int, dict[str, float]] = {}
    for rep in range(1, N_REPS + 1):
        if set(at_2m[rep]) != set(at_4m[rep]):
            raise SystemExit(f"búsqueda {scope}: claves distintas entre escalas")
        values = {
            qid: linear_extrapolate(at_2m[rep][qid], at_4m[rep][qid])
            for qid in SAMPLE_IDS
        }
        result[rep] = values
    return result


def _search_14_b32(scope: str) -> dict[int, dict[int, float]]:
    at_2m = _load_search_b32(scope, 2_000_000)
    at_4m = _load_search_b32(scope, 4_000_000)
    result: dict[int, dict[int, float]] = {}
    for rep in range(1, N_REPS + 1):
        if set(at_2m[rep]) != set(at_4m[rep]):
            raise SystemExit(f"búsqueda {scope}: claves distintas entre escalas")
        result[rep] = {
            batch_index: linear_extrapolate(
                at_2m[rep][batch_index],
                at_4m[rep][batch_index],
            )
            for batch_index in range(len(GROUPS))
        }
    return result


def _load_stage_b1(system: str) -> dict[int, dict[str, float]]:
    result = {}
    for rep in range(1, N_REPS + 1):
        path = EFFICIENCY_DIR / "batch1" / "raw" / f"{system}_rep{rep}.csv"
        result[rep] = _load_b1(path, SAMPLE_IDS, f"segunda etapa {system} rep {rep}")
    return result


def _load_stage_b32(system: str) -> dict[int, dict[int, float]]:
    result = {}
    for rep in range(1, N_REPS + 1):
        path = EFFICIENCY_DIR / "batch32" / "raw" / f"{system}_rep{rep}.csv"
        result[rep] = _load_b32(
            path,
            GROUPS,
            f"segunda etapa {system} rep {rep}",
        )
    return result


def _load_qenc_b1() -> dict[str, dict[str, float]]:
    return {
        model: _load_b1(
            FIRST_STAGE_DIR / f"{model}_batch1.csv",
            SAMPLE_IDS,
            f"codificación {model} b1",
        )
        for model in ("e5", "bge", "jina")
    }


def _load_qenc_b32() -> dict[str, dict[int, float]]:
    return {
        model: _load_b32(
            FIRST_STAGE_DIR / f"{model}_batch32.csv",
            GROUPS,
            f"codificación {model} b32",
        )
        for model in ("e5", "bge", "jina")
    }


def _route_values_b1(encoders: tuple[str, ...]) -> np.ndarray:
    return sum(
        np.asarray([QENC_B1[model][qid] for qid in SAMPLE_IDS], dtype=float)
        for model in encoders
    )


def _route_values_b32(encoders: tuple[str, ...]) -> dict[int, float]:
    return {
        batch_index: sum(
            QENC_B32[model][batch_index] for model in encoders
        )
        for batch_index in range(len(GROUPS))
    }


def _aggregate_rep_summaries(
    summaries: list[dict],
    keys: list[str],
) -> dict[str, float]:
    return {
        key: statistics.median(summary[key] for summary in summaries)
        for key in keys
    }


def _composition_b1(system: str) -> tuple[dict[int, dict], dict]:
    config = SYSTEM_ROUTES[system]
    stage = _load_stage_b1(config["stage"])
    search = SEARCH_B1[config["scope"]]
    assembly = ASSEMBLY_B1[config["scope"]]
    encoders = np.asarray(
        [float(QENC_B1[model][qid]) for model in config["encoders"] for qid in SAMPLE_IDS]
    ).reshape(len(config["encoders"]), len(SAMPLE_IDS))
    encoding = encoders.sum(axis=0)
    rep_summaries = []
    totals_by_rep = {}
    for rep in range(1, N_REPS + 1):
        totals = [
            float(encoding[index])
            + search[rep][qid]
            + assembly[rep][qid]
            + stage[rep][qid]
            for index, qid in enumerate(SAMPLE_IDS)
        ]
        totals_by_rep[rep] = totals
        rep_summaries.append(summarize_latencies(totals))
    summary = _aggregate_rep_summaries(
        rep_summaries,
        ["p50_ms", "p95_ms", "mean_ms"],
    )
    summary.update({"n_queries": N_MEASURE, "n_reps": N_REPS})
    return totals_by_rep, summary


def _composition_b32(system: str) -> tuple[dict[int, dict], dict]:
    config = SYSTEM_ROUTES[system]
    stage = _load_stage_b32(config["stage"])
    search = SEARCH_B32[config["scope"]]
    assembly = ASSEMBLY_B32[config["scope"]]
    encoding = _route_values_b32(config["encoders"])
    rep_summaries = []
    totals_by_rep = {}
    for rep in range(1, N_REPS + 1):
        totals = [
            encoding[batch_index]
            + search[rep][batch_index]
            + assembly[rep][batch_index]
            + stage[rep][batch_index]
            for batch_index in range(len(GROUPS))
        ]
        totals_by_rep[rep] = totals
        rep_summaries.append(
            summarize_batch_means(totals, [BATCH_SIZE] * len(GROUPS))
        )
    summary = _aggregate_rep_summaries(
        rep_summaries,
        [
            "batch_mean_p50_ms",
            "batch_mean_p95_ms",
            "mean_ms_per_query",
        ],
    )
    summary.update(
        {
            "n_queries": N_MEASURE,
            "n_batches": len(GROUPS),
            "n_reps": N_REPS,
        }
    )
    return totals_by_rep, summary


def _official_p50(system: str, scenario: str) -> dict[str, float]:
    config = SYSTEM_ROUTES[system]
    qenc_row = next(
        row
        for row in FIRST_STAGE_SUMMARY["routes"]
        if row["route"] == config["qenc_summary_route"]
    )
    search = SEARCH_SUMMARY["extrapolated_14m"][f"batch_{scenario}"][
        config["scope"]
    ]
    assembly = ASSEMBLY_SUMMARY["scales"]["4000000"][f"batch_{scenario}"][
        config["scope"]
    ]
    stage_row = next(
        row
        for row in EFFICIENCY_SUMMARY["systems"]
        if row["system"] == config["stage"]
    )
    if scenario == "1":
        return {
            "query_encoding_p50_ms": qenc_row["batch_1_query_p50_ms"],
            "search_p50_ms": search["p50_ms"],
            "assembly_p50_ms": assembly["p50_ms"],
            "second_stage_p50_ms": stage_row["batch_1"]["query_p50_ms"],
        }
    return {
        "query_encoding_p50_ms": qenc_row["batch_32_batch_mean_p50_ms"],
        "search_p50_ms": search["batch_mean_p50_ms"],
        "assembly_p50_ms": assembly["batch_mean_p50_ms"],
        "second_stage_p50_ms": stage_row["batch_32"]["batch_mean_p50_ms"],
    }


def _paired_arrays(system: str) -> list[tuple[np.ndarray, np.ndarray]]:
    pairs = []
    for rep in range(1, N_REPS + 1):
        system_values = np.asarray(
            [STAGE_B1[system][rep][qid] for qid in SAMPLE_IDS],
            dtype=float,
        )
        fusion_values = np.asarray(
            [STAGE_B1["fusion"][rep][qid] for qid in SAMPLE_IDS],
            dtype=float,
        )
        pairs.append((system_values, fusion_values))
    return pairs


def bootstrap_median_ratio_ci(
    pairs: list[tuple[np.ndarray, np.ndarray]],
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEED,
    chunk: int = 500,
) -> tuple[float, float]:
    """Intervalo bootstrap de la razón de medianas, como en el banco anterior."""
    rng = np.random.default_rng(seed)
    rep_ratios = []
    for system_values, fusion_values in pairs:
        count = len(system_values)
        ratios = np.empty(n_boot, dtype=float)
        for start in range(0, n_boot, chunk):
            size = min(chunk, n_boot - start)
            indices = rng.integers(0, count, size=(size, count))
            ratios[start : start + size] = np.median(
                system_values[indices], axis=1
            ) / np.median(fusion_values[indices], axis=1)
        rep_ratios.append(ratios)
    combined = np.median(np.stack(rep_ratios), axis=0)
    combined.sort()
    low = combined[int(0.025 * n_boot)]
    high = combined[int(0.975 * n_boot)]
    return float(low), float(high)


def _ratio_summary(system: str, n_boot: int = N_BOOTSTRAP) -> dict:
    if system == "fusion":
        return {
            "label": SYSTEM_ROUTES[system]["label"],
            "p50_ratio_over_fusion": 1.0,
            "p50_ratio_ci": [1.0, 1.0],
            "p95_ratio_over_fusion": 1.0,
            "throughput_ratio_over_fusion_b1": 1.0,
            "throughput_ratio_over_fusion_b32": 1.0,
            "throughput_ratio_fusion_over_system_b1": 1.0,
            "throughput_ratio_fusion_over_system_b32": 1.0,
        }
    pairs = _paired_arrays(system)
    p50_ratios = []
    p95_ratios = []
    for system_values, fusion_values in pairs:
        p50_ratios.append(
            statistics.median(system_values) / statistics.median(fusion_values)
        )
        p95_ratios.append(
            nearest_rank_percentile(system_values, 0.95)
            / nearest_rank_percentile(fusion_values, 0.95)
        )
    low, high = bootstrap_median_ratio_ci(pairs, n_boot=n_boot)
    stage_row = next(
        row
        for row in EFFICIENCY_SUMMARY["systems"]
        if row["system"] == system
    )
    ratio_b1 = stage_row["throughput_ratio_b1"]
    ratio_b32 = stage_row["throughput_ratio_b32"]
    return {
        "label": SYSTEM_ROUTES[system]["label"],
        "p50_ratio_over_fusion": statistics.median(p50_ratios),
        "p50_ratio_ci": [low, high],
        "p95_ratio_over_fusion": statistics.median(p95_ratios),
        "throughput_ratio_over_fusion_b1": ratio_b1,
        "throughput_ratio_over_fusion_b32": ratio_b32,
        "throughput_ratio_fusion_over_system_b1": 1.0 / ratio_b1,
        "throughput_ratio_fusion_over_system_b32": 1.0 / ratio_b32,
    }


def _write_total_output() -> None:
    baseline = {}
    totals = {}
    for scenario in ("1", "32"):
        if scenario == "1":
            baseline_totals, baseline_summary = _composition_b1("fusion")
        else:
            baseline_totals, baseline_summary = _composition_b32("fusion")
        baseline[scenario] = (baseline_totals, baseline_summary)

    for system in SYSTEM_ROUTES:
        for scenario in ("1", "32"):
            totals[(system, scenario)] = (
                baseline[scenario]
                if system == "fusion"
                else (
                    _composition_b1(system)
                    if scenario == "1"
                    else _composition_b32(system)
                )
            )

    output = {
        "sample": {
            "n_measure": N_MEASURE,
            "batch_size": BATCH_SIZE,
            "n_batches": len(GROUPS),
            "n_reps": N_REPS,
        },
        "method": {
            "search_extrapolation": "linear per query or batch from 2M and 4M to 14M",
            "assembly_scale": 4_000_000,
            "composition": (
                "sum of paired query or batch observations; for batch 32, "
                "batch total divided by 32"
            ),
        },
        "systems": {},
    }
    for system, config in SYSTEM_ROUTES.items():
        entry = {"label": config["label"], "batch_1": {}, "batch_32": {}}
        for scenario in ("1", "32"):
            totals_by_rep, summary = totals[(system, scenario)]
            baseline_totals_by_rep, _ = baseline[scenario]
            if scenario == "1":
                p50_ratios = [
                    statistics.median(totals_by_rep[rep])
                    / statistics.median(baseline_totals_by_rep[rep])
                    for rep in range(1, N_REPS + 1)
                ]
                p95_ratios = [
                    nearest_rank_percentile(totals_by_rep[rep], 0.95)
                    / nearest_rank_percentile(baseline_totals_by_rep[rep], 0.95)
                    for rep in range(1, N_REPS + 1)
                ]
                entry["batch_1"] = {
                    **summary,
                    "ratio_p50_over_fusion": statistics.median(p50_ratios),
                    "ratio_p95_over_fusion": statistics.median(p95_ratios),
                    "component_p50_ms": _official_p50(system, scenario),
                }
            else:
                p50_ratios = [
                    statistics.median(
                        [value / BATCH_SIZE for value in totals_by_rep[rep]]
                    )
                    / statistics.median(
                        [value / BATCH_SIZE for value in baseline_totals_by_rep[rep]]
                    )
                    for rep in range(1, N_REPS + 1)
                ]
                p95_ratios = [
                    nearest_rank_percentile(
                        [value / BATCH_SIZE for value in totals_by_rep[rep]],
                        0.95,
                    )
                    / nearest_rank_percentile(
                        [value / BATCH_SIZE for value in baseline_totals_by_rep[rep]],
                        0.95,
                    )
                    for rep in range(1, N_REPS + 1)
                ]
                entry["batch_32"] = {
                    **summary,
                    "ratio_p50_over_fusion": statistics.median(p50_ratios),
                    "ratio_p95_over_fusion": statistics.median(p95_ratios),
                    "component_p50_ms": _official_p50(system, scenario),
                }
        output["systems"][system] = entry

    total_path = EFFICIENCY_DIR / "total_summary.json"
    total_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Costo compuesto de extremo a extremo",
        "",
        "Los totales emparejan las mediciones de cada consulta o lote. La búsqueda "
        "se extrapola a 14 millones por consulta o lote; el ensamblado usa la "
        "medición de 4 millones. El P50 del total no es la suma de los P50 de "
        "sus componentes.",
        "",
        "| Sistema | Escenario | Codificación P50 | Búsqueda P50 | Ensamblado P50 | Segunda etapa P50 | Total P50 | Total P95 | Razón P50 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for system, entry in output["systems"].items():
        for scenario in ("batch_1", "batch_32"):
            values = entry[scenario]
            component = values["component_p50_ms"]
            if scenario == "batch_1":
                p50 = values["p50_ms"]
                p95 = values["p95_ms"]
            else:
                p50 = values["batch_mean_p50_ms"]
                p95 = values["batch_mean_p95_ms"]
            lines.append(
                f"| {entry['label']} | {scenario} | "
                f"{component['query_encoding_p50_ms']:.3f} | "
                f"{component['search_p50_ms']:.3f} | "
                f"{component['assembly_p50_ms']:.3f} | "
                f"{component['second_stage_p50_ms']:.3f} | "
                f"{p50:.3f} | {p95:.3f} | {values['ratio_p50_over_fusion']:.3f} |"
            )
    (EFFICIENCY_DIR / "total_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    log.info("Wrote %s", total_path)


def _write_ratios_output(n_boot: int) -> None:
    ratios = {
        "method": {
            "bootstrap": (
                "resample queries within each repetition; median ratio across "
                "repetitions; 95% percentile interval"
            ),
            "n_boot": n_boot,
            "seed": SEED,
            "ratio": "system over fusion",
        },
        "systems": {},
    }
    for system in SYSTEM_ROUTES:
        ratios["systems"][system] = _ratio_summary(system, n_boot=n_boot)

    ratio_path = EFFICIENCY_DIR / "stage_comparisons.json"
    ratio_path.write_text(
        json.dumps(ratios, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Comparación de la segunda etapa",
        "",
        "La razón divide cada reordenador entre la fusión. El intervalo es el "
        "bootstrap de 95 % de la razón de P50; las razones de P95 y de "
        "*throughput* son descriptivas.",
        "",
        "| Sistema | Razón P50 | IC 95 % | Razón P95 | QPS del sistema / fusión b1 | QPS del sistema / fusión b32 | Fusión / sistema b32 |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for system, values in ratios["systems"].items():
        lines.append(
            f"| {values['label']} | {values['p50_ratio_over_fusion']:.3f} | "
            f"[{values['p50_ratio_ci'][0]:.3f}, {values['p50_ratio_ci'][1]:.3f}] | "
            f"{values['p95_ratio_over_fusion']:.3f} | "
            f"{values['throughput_ratio_over_fusion_b1']:.6f} | "
            f"{values['throughput_ratio_over_fusion_b32']:.6f} | "
            f"{values['throughput_ratio_fusion_over_system_b32']:.1f} |"
        )
    (EFFICIENCY_DIR / "stage_comparisons.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    log.info("Wrote %s", ratio_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=N_BOOTSTRAP)
    args = parser.parse_args()
    if args.bootstrap <= 0:
        raise SystemExit("--bootstrap debe ser positivo")

    global SAMPLE_IDS, GROUPS
    global QENC_B1, QENC_B32
    global SEARCH_B1, SEARCH_B32
    global ASSEMBLY_B1, ASSEMBLY_B32
    global STAGE_B1
    global FIRST_STAGE_SUMMARY, SEARCH_SUMMARY, ASSEMBLY_SUMMARY, EFFICIENCY_SUMMARY

    SAMPLE_IDS = load_sample_qids()
    GROUPS = sample_groups(SAMPLE_IDS)
    QENC_B1 = _load_qenc_b1()
    QENC_B32 = _load_qenc_b32()
    FIRST_STAGE_SUMMARY = json.loads(
        (FIRST_STAGE_DIR / "summary.json").read_text(encoding="utf-8")
    )
    SEARCH_SUMMARY = json.loads(
        (SEARCH_DIR / "summary.json").read_text(encoding="utf-8")
    )
    ASSEMBLY_SUMMARY = json.loads(
        (ASSEMBLY_DIR / "summary.json").read_text(encoding="utf-8")
    )
    EFFICIENCY_SUMMARY = json.loads(
        (EFFICIENCY_DIR / "summary.json").read_text(encoding="utf-8")
    )
    for model, values in QENC_B1.items():
        if set(values) != set(SAMPLE_IDS):
            raise SystemExit(f"Codificación {model}: muestra incompleta")

    required_scopes = {
        config["scope"] for config in SYSTEM_ROUTES.values()
    }
    SEARCH_B1 = {
        scope: _search_14_b1(scope) for scope in required_scopes
    }
    SEARCH_B32 = {
        scope: _search_14_b32(scope) for scope in required_scopes
    }
    ASSEMBLY_B1 = {
        scope: _load_assembly_b1(scope) for scope in required_scopes
    }
    ASSEMBLY_B32 = {
        scope: _load_assembly_b32(scope) for scope in required_scopes
    }
    STAGE_B1 = {
        system: _load_stage_b1(system) for system in SYSTEM_ROUTES
    }
    for system in STAGE_B1:
        _load_stage_b32(system)

    for scope, values in SEARCH_B1.items():
        negatives = sum(
            value < 0
            for mapping in values.values()
            for value in mapping.values()
        )
        if negatives:
            raise SystemExit(
                f"Búsqueda {scope}: {negatives} extrapolaciones negativas"
            )
    for scope, values in SEARCH_B32.items():
        negatives = sum(
            value < 0
            for mapping in values.values()
            for value in mapping.values()
        )
        if negatives:
            raise SystemExit(
                f"Búsqueda {scope} b32: {negatives} extrapolaciones negativas"
            )

    _write_total_output()
    _write_ratios_output(args.bootstrap)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    main()
