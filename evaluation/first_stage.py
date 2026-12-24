#!/usr/bin/env python3
"""Measure the query-encoding cost of the extra first-stage retrievers.

The fusion pipeline uses three first-stage retrievers (e5-large, bge-m3 and
jina-v5-small); the rerankers use only jina-v5-small.  The query encoding of the
three models is measured on the same 3200-query sample used by the efficiency
benchmark; the difference between routes is e5-large + bge-m3, while jina-v5 is
common and cancels in the comparison.  It does not rebuild the 14M-document indexes: the
document embeddings were not retained in the cache, only the final runs.  The
result is therefore a lower bound on the extra first-stage cost, not a full
end-to-end measurement.

Usage:
    python -m evaluation.first_stage --model e5 --batch 1,32
    python -m evaluation.first_stage --model bge --batch 1,32
    python -m evaluation.first_stage --aggregate
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import torch

from evaluation.measurement import (
    BATCH_SIZE,
    N_MEASURE,
    N_WARMUP,
    summarize_batch_means,
    summarize_latencies,
    validate_complete_batches,
)
from utils.observability import log_ram_usage

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
QUERIES_PATH = REPO_ROOT / "results" / "efficiency" / "queries.csv"
OUT_DIR = REPO_ROOT / "results" / "first_stage"

TASK = "Given a web search query, retrieve relevant passages that answer the query"
QUERY_PREFIX = f"Instruct: {TASK}\nQuery: "

MODELS = {
    "e5": {
        "name": "intfloat/multilingual-e5-large-instruct",
        "max_length": 512,
        "prefix": QUERY_PREFIX,
    },
    "bge": {
        "name": "BAAI/bge-m3",
        "max_length": 8192,
        "prefix": "",
    },
    "jina": {
        "name": "jinaai/jina-embeddings-v5-text-small-retrieval",
        "max_length": 32768,
        "prefix": "",
        "prompt_name": "query",
        "torch_dtype": "bfloat16",
        "model_kwargs": {"attn_implementation": "sdpa"},
    },
}


def _load_queries() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    with QUERIES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return (
        [row for row in rows if row["split"] == "warmup"],
        [row for row in rows if row["split"] == "measure"],
    )


def _rss_mib() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def measure(model_key: str, batch_sizes: list[int], limit: int, warmup: int) -> None:
    from sentence_transformers import SentenceTransformer

    spec = MODELS[model_key]
    warmup_rows, measure_rows = _load_queries()
    warmup_rows = warmup_rows[:warmup]
    measure_rows = measure_rows[:limit]
    if len(measure_rows) != limit:
        raise SystemExit(
            f"La muestra tiene {len(measure_rows)} consultas de medida; se esperaban {limit}"
        )

    log.info("Loading %s ...", spec["name"])
    started = time.perf_counter()
    dtype = torch.bfloat16 if spec.get("torch_dtype") == "bfloat16" else torch.float16
    model_kwargs = {"torch_dtype": dtype}
    model_kwargs.update(spec.get("model_kwargs", {}))
    model = SentenceTransformer(
        spec["name"],
        device="cuda:0",
        model_kwargs=model_kwargs,
    )
    model.max_seq_length = spec["max_length"]
    load_seconds = time.perf_counter() - started
    log.info("Loaded %s in %.1fs", spec["name"], load_seconds)

    def encode(texts: list[str], batch_size: int):
        prefixed = [spec["prefix"] + text for text in texts]
        kwargs = {}
        if spec.get("prompt_name"):
            kwargs["prompt_name"] = spec["prompt_name"]
        return model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            **kwargs,
        )

    # Warmup outside the timed region.
    if warmup_rows:
        encode([row["query"] for row in warmup_rows], 8)
    torch.cuda.synchronize()

    rows: list[dict] = []
    latencies: list[float] = []
    for row in measure_rows:
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        encode([row["query"]], 1)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        latencies.append(elapsed_ms)
        rows.append(
            {
                "model": model_key,
                "query_id": row["query_id"],
                "latency_ms": f"{elapsed_ms:.6f}",
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = OUT_DIR / f"{model_key}_batch1.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["model", "query_id", "latency_ms"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    batch_qps: dict[str, float] = {}
    batch_sizes_seen: dict[int, list[int]] = {}
    batch_latencies_seen: dict[int, list[float]] = {}
    for batch_size in batch_sizes:
        if batch_size <= 1:
            batch_qps[str(batch_size)] = len(latencies) / (sum(latencies) / 1000.0)
            continue
        if len(measure_rows) % batch_size:
            raise SystemExit(
                f"La muestra de {len(measure_rows)} consultas no se divide en "
                f"lotes de {batch_size}"
            )
        texts = [row["query"] for row in measure_rows]
        batch_rows: list[dict] = []
        batch_latencies: list[float] = []
        batch_sizes: list[int] = []
        batch_path = OUT_DIR / f"{model_key}_batch{batch_size}.csv"

        torch.cuda.synchronize()
        loop_started = time.perf_counter_ns()
        for batch_index, start in enumerate(range(0, len(texts), batch_size)):
            chunk = texts[start : start + batch_size]
            query_ids = [
                row["query_id"] for row in measure_rows[start : start + batch_size]
            ]
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            encode(chunk, batch_size)
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            batch_latencies.append(elapsed_ms)
            batch_sizes.append(len(chunk))
            batch_rows.append(
                {
                    "model": model_key,
                    "batch_index": batch_index,
                    "n_queries": len(chunk),
                    "query_ids": ";".join(query_ids),
                    "latency_ms": f"{elapsed_ms:.6f}",
                }
            )
        torch.cuda.synchronize()
        elapsed_s = (time.perf_counter_ns() - loop_started) / 1e9
        batch_qps[str(batch_size)] = len(texts) / elapsed_s

        with batch_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "model",
                    "batch_index",
                    "n_queries",
                    "query_ids",
                    "latency_ms",
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(batch_rows)
        batch_sizes_seen[batch_size] = batch_sizes
        batch_latencies_seen[batch_size] = batch_latencies

    latency_summary = summarize_latencies(latencies)
    meta = {
        "model": model_key,
        "name": spec["name"],
        "max_length": spec["max_length"],
        "n": len(latencies),
        "load_seconds": load_seconds,
        "median_ms": latency_summary["p50_ms"],
        "p95_ms": latency_summary["p95_ms"],
        "mean_ms": latency_summary["mean_ms"],
        "batch_qps": batch_qps,
        "peak_rss_mib": _rss_mib(),
        "peak_vram_allocated_mib": torch.cuda.max_memory_allocated() / (1024**2),
        "peak_vram_reserved_mib": torch.cuda.max_memory_reserved() / (1024**2),
    }
    if 32 in batch_latencies_seen:
        batch_summary = summarize_batch_means(
            batch_latencies_seen[32],
            batch_sizes_seen[32],
        )
        meta.update(
            {
                "batch_32_n_batches": batch_summary["n_batches"],
                "batch_32_mean_ms_per_query": batch_summary["mean_ms_per_query"],
                "batch_32_batch_mean_p50_ms": batch_summary["batch_mean_p50_ms"],
                "batch_32_batch_mean_p95_ms": batch_summary["batch_mean_p95_ms"],
            }
        )
    meta_path = OUT_DIR / f"{model_key}.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    log.info("Wrote %s and %s", raw_path, meta_path)
    log_ram_usage()


def _read_batch1(model_key: str) -> dict[str, float]:
    path = OUT_DIR / f"{model_key}_batch1.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            row["query_id"]: float(row["latency_ms"])
            for row in csv.DictReader(handle)
        }


def _read_batch32(model_key: str) -> list[dict]:
    path = OUT_DIR / f"{model_key}_batch32.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [
        {
            "batch_index": int(row["batch_index"]),
            "n_queries": int(row["n_queries"]),
            "latency_ms": float(row["latency_ms"]),
        }
        for row in rows
    ]


ROUTES = (
    ("e5", ("e5",), "e5-large-instruct"),
    ("bge", ("bge",), "bge-m3"),
    ("jina", ("jina",), "jina-v5-small"),
    ("e5+bge", ("e5", "bge"), "e5-large-instruct + bge-m3"),
    ("all", ("e5", "bge", "jina"), "tres modelos"),
)


def aggregate() -> None:
    b1 = {key: _read_batch1(key) for key in MODELS}
    b32 = {key: _read_batch32(key) for key in MODELS}
    rows: list[dict] = []

    for route, members, label in ROUTES:
        common_queries = set.intersection(*(set(b1[member]) for member in members))
        if len(common_queries) != N_MEASURE:
            raise SystemExit(
                f"La ruta {route} tiene {len(common_queries)} consultas; "
                f"se esperaban {N_MEASURE}"
            )
        query_latencies = [
            sum(b1[member][query_id] for member in members)
            for query_id in sorted(common_queries)
        ]
        batch1_summary = summarize_latencies(query_latencies)

        batch_maps = {
            member: {row["batch_index"]: row for row in b32[member]}
            for member in members
        }
        common_batches = set.intersection(
            *(set(batch_maps[member]) for member in members)
        )
        batches = [batch_maps[members[0]][index] for index in sorted(common_batches)]
        if any(
            batch_maps[member][index]["n_queries"] != batch["n_queries"]
            for batch in batches
            for member in members
            for index in [batch["batch_index"]]
        ):
            raise SystemExit(f"Los lotes de la ruta {route} no coinciden")
        batch_latencies = [
            sum(batch_maps[member][index]["latency_ms"] for member in members)
            for index in sorted(common_batches)
        ]
        batch_sizes = [batch["n_queries"] for batch in batches]
        validate_complete_batches(batch_sizes, N_MEASURE, BATCH_SIZE)
        batch32_summary = summarize_batch_means(batch_latencies, batch_sizes)

        rows.append(
            {
                "route": route,
                "label": label,
                "n_queries": batch1_summary["n"],
                "batch_1_query_p50_ms": batch1_summary["p50_ms"],
                "batch_1_query_p95_ms": batch1_summary["p95_ms"],
                "batch_1_query_mean_ms": batch1_summary["mean_ms"],
                "batch_32_batch_mean_p50_ms": batch32_summary["batch_mean_p50_ms"],
                "batch_32_batch_mean_p95_ms": batch32_summary["batch_mean_p95_ms"],
                "batch_32_mean_ms_per_query": batch32_summary["mean_ms_per_query"],
                "batch_32_n_batches": batch32_summary["n_batches"],
                "batch_1_qps": 1000.0 / batch1_summary["mean_ms"],
                "batch_32_qps": 1000.0 / batch32_summary["mean_ms_per_query"],
            }
        )

    by_route = {row["route"]: row for row in rows}
    sample_meta = (
        json.loads((OUT_DIR.parent / "efficiency" / "queries.json").read_text(encoding="utf-8"))
        if (OUT_DIR.parent / "efficiency" / "queries.json").exists()
        else None
    )
    summary = {
        "sample": sample_meta,
        "routes": rows,
        "extra_encoding_ms_per_query_batch32": by_route["e5+bge"][
            "batch_32_mean_ms_per_query"
        ],
        "jina_encoding_ms_per_query_batch32": by_route["jina"][
            "batch_32_mean_ms_per_query"
        ],
        "total_encoding_ms_per_query_batch32": by_route["all"][
            "batch_32_mean_ms_per_query"
        ],
        "note": (
            "Codificación de consultas de e5-large, bge-m3 y jina-v5. La diferencia "
            "entre rutas es e5 + bge; jina es común y se cancela. En lotes de 32, "
            "los percentiles son los de las medias derivadas de las latencias de "
            "lote, no los de consultas individuales."
        ),
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    fields = [
        "route",
        "label",
        "n_queries",
        "batch_1_query_p50_ms",
        "batch_1_query_p95_ms",
        "batch_1_query_mean_ms",
        "batch_32_batch_mean_p50_ms",
        "batch_32_batch_mean_p95_ms",
        "batch_32_mean_ms_per_query",
        "batch_32_n_batches",
        "batch_1_qps",
        "batch_32_qps",
    ]
    with (OUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "## Lote de una consulta",
        "",
        "| Ruta | P50 (ms/consulta) | P95 (ms/consulta) | Media (ms/consulta) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['batch_1_query_p50_ms']:.3f} | "
            f"{row['batch_1_query_p95_ms']:.3f} | "
            f"{row['batch_1_query_mean_ms']:.3f} |"
        )
    lines += [
        "",
        "## Lotes de 32 consultas",
        "",
        "| Ruta | P50 de medias de lote (ms/consulta) | P95 de medias de lote (ms/consulta) | Media global (ms/consulta) | Lotes |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['label']} | {row['batch_32_batch_mean_p50_ms']:.3f} | "
            f"{row['batch_32_batch_mean_p95_ms']:.3f} | "
            f"{row['batch_32_mean_ms_per_query']:.3f} | "
            f"{row['batch_32_n_batches']} |"
        )
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote first-stage summary (%s)", OUT_DIR)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--batch", default=f"1,{BATCH_SIZE}")
    parser.add_argument("--n", type=int, default=N_MEASURE)
    parser.add_argument("--warmup", type=int, default=N_WARMUP)
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    if args.aggregate:
        aggregate()
        return
    if not args.model:
        raise SystemExit("--model is required unless --aggregate is used")
    batches = sorted({int(value) for value in args.batch.split(",") if value.strip()})
    measure(args.model, batches, args.n, args.warmup)


if __name__ == "__main__":
    main()
