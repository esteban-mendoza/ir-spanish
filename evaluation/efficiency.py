#!/usr/bin/env python3
"""Controlled second-stage efficiency benchmark (Experiment 3).

The benchmark measures the cost of the second stage only: fusion over three
top-100 runs, or reranking of the top-100 jina-v5 candidates.  First-stage
retrieval, model loading, corpus loading and metric evaluation are outside the
timed region.

Each system runs in its own process so that GPU memory is not shared between
models.  The driver interleaves systems across repetitions.  Raw per-query
latencies and one metadata record per system/repetition are written under
``results/efficiency``.

Examples:
    python -m evaluation.efficiency --mode pilot
    python -m evaluation.efficiency --mode run --reps 3 --batch 1,32
    python -m evaluation.efficiency --mode aggregate
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import os
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

# Keep CPU fusion reproducible.  ``utils`` uses setdefault, so these survive.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from ranx import Run, fuse

from evaluation.measurement import (
    BATCH_SIZE,
    N_MEASURE,
    N_WARMUP,
    SEED,
    summarize_batch_means,
    summarize_latencies,
    validate_complete_batches,
)
from rerankers import context
from utils import cache, data, retrieval

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path.home() / ".cache" / "messirve_embeddings"
OUT_DIR = REPO_ROOT / "results" / "efficiency"
QUERIES_PATH = OUT_DIR / "queries.csv"
QUERY_SAMPLE_META = OUT_DIR / "queries.json"
DOC_LOOKUP_PATH = CACHE_DIR / "efficiency" / "doc_lookup.json"

N_REPS = 3
TOP_K = 100

SYSTEMS = ("fusion", "bge", "jina-v3", "colbert")
LABELS = {
    "fusion": "Fusion B1 (CombMNZ)",
    "bge": "bge-reranker-v2-m3",
    "jina-v3": "jina-reranker-v3",
    "colbert": "jina-colbert-v2",
}

FUSION_MODELS = (
    ("e5-large", "intfloat/multilingual-e5-large-instruct", 512, 512),
    ("bge-m3", "BAAI/bge-m3", 8192, 8192),
    ("jina-v5-small", "jinaai/jina-embeddings-v5-text-small-retrieval", 32768, 32768),
)
JINA_MODEL = "jinaai/jina-embeddings-v5-text-small-retrieval"
JINA_Q_LEN = 32768
JINA_D_LEN = 32768

BGE_MODEL = "BAAI/bge-reranker-v2-m3"
# Native maximum of the concatenated query--document input.  The batch size
# is capped by the same quadratic budget as the production reranker; the
# environment overrides preserve the old fixed-batch benchmark.
BGE_MAX_LENGTH = int(os.environ.get("BGE_MAX_LENGTH", str(context.BGE_MAX_LENGTH)))
BGE_BATCH_SIZE = int(os.environ.get("BGE_BATCH_SIZE", str(context.MAX_BATCH)))
JINA_V3_MODEL = "jinaai/jina-reranker-v3"
JINA_V3_MAX_QUERY = 1024
JINA_V3_MAX_DOC = 8192
COLBERT_MODEL = "jinaai/jina-colbert-v2"
COLBERT_MAX_QUERY = 32
# Native maximum per document (8192-token input context).
COLBERT_MAX_DOC = int(os.environ.get("COLBERT_MAX_DOC_LENGTH", str(context.COLBERT_MAX_DOC_LENGTH)))
COLBERT_DOC_BATCH = int(os.environ.get("COLBERT_DOC_BATCH", str(context.MAX_BATCH)))

PRODUCTION_RUNS = {
    "fusion": CACHE_DIR / "fusions_stage_b" / "combmnz__e5-large+bge-m3+jina-v5-small.lz4",
    "bge": CACHE_DIR
    / "BAAI__bge-reranker-v2-m3"
    / "over__jinaai__jina-embeddings-v5-text-small-retrieval"
    / "full_v1.2_q8192_d8192_nofilter"
    / "retrieval_run.lz4",
    "jina-v3": CACHE_DIR
    / "jinaai__jina-reranker-v3"
    / "over__jinaai__jina-embeddings-v5-text-small-retrieval"
    / "full_v1.2_q1024_d8192_nofilter"
    / "retrieval_run.lz4",
    "colbert": CACHE_DIR
    / "jinaai__jina-colbert-v2"
    / "over__jinaai__jina-embeddings-v5-text-small-retrieval"
    / "full_v1.2_q32_d8192_nofilter"
    / "retrieval_run.lz4",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _rss_mib() -> float:
    """Peak resident set size of this process in MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _rss_current_mib() -> float:
    """Tamaño residente actual del proceso, en MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float(_rss_mib())


def _reset_rss_peak() -> None:
    """Reinicia el máximo de RSS del proceso cuando el núcleo lo permite."""
    try:
        with open("/proc/self/clear_refs", "w", encoding="ascii") as handle:
            handle.write("5\n")
    except OSError:
        pass


def _cuda_index(device: str) -> int:
    if not device.startswith("cuda"):
        return 0
    _, _, index = device.partition(":")
    return int(index) if index else 0


def _reset_gpu_peak(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.reset_peak_memory_stats(_cuda_index(device))


def _gpu_peak_mib(device: str) -> tuple[float, float]:
    if not device.startswith("cuda"):
        return 0.0, 0.0
    import torch

    index = _cuda_index(device)
    allocated = torch.cuda.max_memory_allocated(index) / (1024**2)
    reserved = torch.cuda.max_memory_reserved(index) / (1024**2)
    return allocated, reserved


def _gpu_current_mib(device: str) -> tuple[float, float]:
    if not device.startswith("cuda"):
        return 0.0, 0.0
    import torch

    index = _cuda_index(device)
    allocated = torch.cuda.memory_allocated(index) / (1024**2)
    reserved = torch.cuda.memory_reserved(index) / (1024**2)
    return allocated, reserved


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize(_cuda_index(device))


def _scenario_dir(batch_size: int) -> Path:
    return OUT_DIR / f"batch{int(batch_size)}"


def _timed_call(device: str, function):
    """Ejecuta una llamada completa y devuelve su resultado y pared en ms."""
    _sync(device)
    started = time.perf_counter_ns()
    result = function()
    _sync(device)
    return result, (time.perf_counter_ns() - started) / 1e6


def _top_docs(run_dict: dict[str, dict[str, float]], query_id: str, k: int = TOP_K) -> list[str]:
    docs = run_dict.get(query_id, {})
    ordered = sorted(docs.items(), key=lambda item: (-item[1], item[0]))
    return [doc_id for doc_id, _ in ordered[:k]]


def _load_subset(path: Path, query_ids: list[str]) -> dict[str, dict[str, float]]:
    """Load a ranx run and keep only the requested queries."""
    run = retrieval.load_run(path)
    full = run.to_dict()
    subset = {query_id: full[query_id] for query_id in query_ids if query_id in full}
    del run, full
    gc.collect()
    log.info("Loaded %s (%d/%d queries)", path.name, len(subset), len(query_ids))
    return subset


def _fusion_run_path(model: tuple[str, str, int, int]) -> Path:
    _, name, q_len, d_len = model
    base = cache.cache_base(
        CACHE_DIR, name, data.COUNTRY, data.DATASET_VERSION, q_len, d_len, data.MAX_WORD_COUNT
    )
    return cache.run_cache_path(base)


def _jina_run_path() -> Path:
    base = cache.cache_base(
        CACHE_DIR,
        JINA_MODEL,
        data.COUNTRY,
        data.DATASET_VERSION,
        JINA_Q_LEN,
        JINA_D_LEN,
        data.MAX_WORD_COUNT,
    )
    return cache.run_cache_path(base)


# ---------------------------------------------------------------------------
# Query sample and inputs
# ---------------------------------------------------------------------------
def _load_query_map() -> dict[str, str]:
    dataset_cache_dir = cache.dataset_cache_base(
        CACHE_DIR, data.COUNTRY, data.DATASET_VERSION, data.MAX_WORD_COUNT
    )
    _qrels, query_map = data.get_pruned_qrels_and_queries(
        data.COUNTRY,
        data.DATASET_VERSION,
        kept_doc_ids=None,
        dataset_cache_dir=dataset_cache_dir,
        num_workers=1,
    )
    return query_map


def _run_query_ids(path: Path) -> set[str]:
    run = retrieval.load_run(path)
    query_ids = set(run.to_dict())
    del run
    gc.collect()
    return query_ids


def ensure_queries(seed: int = SEED) -> None:
    """Create the fixed 3200 + 50 eligible query sample once.

    The sample must have lists for all first-stage inputs of the fusion and
    for the top-100 candidate list that feeds the rerankers.  The pilot uses a
    prefix of the same measurement sample, so it does not change the full
    benchmark's queries.
    """
    n_measure, n_warmup = N_MEASURE, N_WARMUP
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if QUERIES_PATH.exists():
        with QUERIES_PATH.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        measured = sum(1 for row in rows if row["split"] == "measure")
        warmup = sum(1 for row in rows if row["split"] == "warmup")
        if measured == n_measure and warmup == n_warmup:
            log.info("Reusing %s (%d measure, %d warmup)", QUERIES_PATH, measured, warmup)
            return

    query_map = _load_query_map()
    eligible = set(query_map)
    input_paths = {_fusion_run_path(model) for model in FUSION_MODELS}
    input_paths.add(_jina_run_path())
    for path in sorted(input_paths):
        eligible &= _run_query_ids(path)

    rng = random.Random(seed)
    all_ids = sorted(eligible)
    needed = n_measure + n_warmup
    if needed > len(all_ids):
        raise SystemExit(f"Not enough eligible queries: {len(all_ids)} < {needed}")
    sample = rng.sample(all_ids, needed)
    warmup_ids, measure_ids = sample[:n_warmup], sample[n_warmup:]

    with QUERIES_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["query_id", "split", "query", "n_chars"],
            lineterminator="\n",
        )
        writer.writeheader()
        for split, ids in (("warmup", warmup_ids), ("measure", measure_ids)):
            for query_id in ids:
                text = query_map[query_id]
                writer.writerow(
                    {
                        "query_id": query_id,
                        "split": split,
                        "query": text,
                        "n_chars": len(text),
                    }
                )
    QUERY_SAMPLE_META.write_text(
        json.dumps(
            {
                "seed": seed,
                "n_measure": len(measure_ids),
                "n_warmup": len(warmup_ids),
                "eligible_queries": len(all_ids),
                "measure_sha256": hashlib.sha256(
                    "\n".join(measure_ids).encode("utf-8")
                ).hexdigest(),
                "warmup_sha256": hashlib.sha256(
                    "\n".join(warmup_ids).encode("utf-8")
                ).hexdigest(),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    log.info("Wrote %s (%d measure, %d warmup)", QUERIES_PATH, len(measure_ids), len(warmup_ids))


def _read_queries() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not QUERIES_PATH.exists():
        raise SystemExit(f"Missing {QUERIES_PATH}; run --mode pilot or --mode run first")
    with QUERIES_PATH.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    warmup = [row for row in rows if row["split"] == "warmup"]
    measure = [row for row in rows if row["split"] == "measure"]
    return warmup, measure


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------
class FusionSystem:
    name = "fusion"

    def __init__(self, query_ids: list[str], query_map: dict[str, str]) -> None:
        del query_map
        self.query_ids = query_ids
        run_dicts = []
        for model in FUSION_MODELS:
            path = _fusion_run_path(model)
            run_dicts.append(_load_subset(path, query_ids))

        common = set(query_ids)
        for run_dict in run_dicts:
            common &= set(run_dict)
        self.query_ids = [query_id for query_id in query_ids if query_id in common]
        if not self.query_ids:
            raise SystemExit("No query has all three fusion runs")

        self.per_query: dict[str, list[Run]] = {}
        for query_id in self.query_ids:
            self.per_query[query_id] = [
                Run({query_id: run_dict[query_id]}, name=model[0])
                for model, run_dict in zip(FUSION_MODELS, run_dicts)
            ]
        log.info("Fusion prepared for %d queries", len(self.query_ids))

    def score_one(self, query_id: str) -> tuple[list[str], float]:
        started = time.perf_counter_ns()
        fused = fuse(self.per_query[query_id], norm="min-max", method="mnz", params={})
        scores = fused.to_dict()[query_id]
        order = [doc_id for doc_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))]
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        return order, elapsed_ms

    def score_batch(self, query_ids: list[str]) -> tuple[dict[str, list[str]], float]:
        # La fusión no agrupa consultas en un modelo: el lote es solo la
        # agrupación de solicitudes que comparten el cronómetro del worker.
        orders: dict[str, list[str]] = {}
        elapsed_ms = 0.0
        for query_id in query_ids:
            order, query_ms = self.score_one(query_id)
            orders[query_id] = order
            elapsed_ms += query_ms
        return orders, elapsed_ms

    def close(self) -> None:
        self.per_query.clear()


def _bge_length(model, query: str, document: str) -> int:
    """Longitud exacta del par consulta--documento, truncada al tope del modelo."""
    try:
        ids = model.tokenizer(
            query,
            document,
            add_special_tokens=True,
            truncation=True,
            max_length=BGE_MAX_LENGTH,
        )["input_ids"]
        return min(BGE_MAX_LENGTH, len(ids))
    except Exception:
        return min(BGE_MAX_LENGTH, context.estimate_tokens(query) + context.estimate_tokens(document))


def _bge_scores(model, pairs: list[tuple[str, str]]) -> list[float]:
    """Score bge pairs with the production length-aware batching."""
    lengths = [_bge_length(model, query, document) for query, document in pairs]
    scores = [0.0] * len(pairs)
    for batch in context.length_aware_batches(lengths, max_batch=BGE_BATCH_SIZE):
        batch_pairs = [pairs[index] for index in batch]
        output = model.predict(
            batch_pairs,
            batch_size=len(batch_pairs),
            show_progress_bar=False,
        )
        for index, score in zip(batch, output):
            scores[index] = float(score)
    return scores


def _colbert_length(model, document: str) -> int:
    """Longitud exacta del documento, truncada al tope y con la marca de documento."""
    try:
        ids = model.tokenizer(
            document,
            add_special_tokens=True,
            truncation=True,
            max_length=COLBERT_MAX_DOC,
        )["input_ids"]
        return min(COLBERT_MAX_DOC, len(ids) + 1)
    except Exception:
        return min(COLBERT_MAX_DOC, context.estimate_tokens(document))


def _colbert_doc_embeddings(model, documents: list[str]):
    """Encode ColBERT documents with the production length-aware batching."""
    lengths = [_colbert_length(model, document) for document in documents]
    embeddings: list = [None] * len(documents)
    for batch in context.length_aware_batches(lengths, max_batch=COLBERT_DOC_BATCH):
        batch_documents = [documents[index] for index in batch]
        output = model.encode(
            batch_documents,
            is_query=False,
            batch_size=len(batch_documents),
            show_progress_bar=False,
        )
        for index, embedding in zip(batch, output):
            embeddings[index] = embedding
    return embeddings


class BgeSystem:
    name = "bge"

    def __init__(
        self,
        query_ids: list[str],
        query_map: dict[str, str],
        candidates: dict[str, list[str]],
        doc_lookup: dict[str, str],
        device: str,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.query_ids = [query_id for query_id in query_ids if query_id in candidates]
        self.query_map = query_map
        self.candidates = candidates
        self.doc_lookup = doc_lookup
        self.device = device
        started = time.perf_counter()
        self.model = CrossEncoder(BGE_MODEL, max_length=BGE_MAX_LENGTH, device=device)
        self.load_seconds = time.perf_counter() - started
        log.info("Loaded %s in %.1fs", BGE_MODEL, self.load_seconds)

    def _pairs(self, query_ids: list[str]) -> tuple[list[tuple[str, str]], list[tuple[str, int, int]]]:
        pairs: list[tuple[str, str]] = []
        spans: list[tuple[str, int, int]] = []
        for query_id in query_ids:
            start = len(pairs)
            query_text = self.query_map[query_id]
            for doc_id in self.candidates[query_id]:
                pairs.append((query_text, self.doc_lookup.get(doc_id, "")))
            spans.append((query_id, start, len(pairs)))
        return pairs, spans

    def _orders(self, scores, spans: list[tuple[str, int, int]]) -> dict[str, list[str]]:
        orders: dict[str, list[str]] = {}
        for query_id, start, end in spans:
            local_scores = [float(value) for value in scores[start:end]]
            doc_ids = self.candidates[query_id]
            order = sorted(zip(doc_ids, local_scores), key=lambda item: (-item[1], item[0]))
            orders[query_id] = [doc_id for doc_id, _ in order]
        return orders

    def score_one(self, query_id: str) -> tuple[list[str], float]:
        pairs, spans = self._pairs([query_id])
        _sync(self.device)
        started = time.perf_counter_ns()
        scores = _bge_scores(self.model, pairs)
        _sync(self.device)
        order = self._orders(scores, spans)[query_id]
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        return order, elapsed_ms

    def score_batch(self, query_ids: list[str]) -> tuple[dict[str, list[str]], float]:
        pairs, spans = self._pairs(query_ids)
        _sync(self.device)
        started = time.perf_counter_ns()
        scores = _bge_scores(self.model, pairs)
        _sync(self.device)
        orders = self._orders(scores, spans)
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        return orders, elapsed_ms

    def close(self) -> None:
        del self.model


class JinaV3System:
    name = "jina-v3"

    def __init__(
        self,
        query_ids: list[str],
        query_map: dict[str, str],
        candidates: dict[str, list[str]],
        doc_lookup: dict[str, str],
        device: str,
    ) -> None:
        from transformers import AutoModel

        self.query_ids = [query_id for query_id in query_ids if query_id in candidates]
        self.query_map = query_map
        self.candidates = candidates
        self.doc_lookup = doc_lookup
        self.device = device
        started = time.perf_counter()
        self.model = AutoModel.from_pretrained(
            JINA_V3_MODEL, torch_dtype="auto", trust_remote_code=True
        )
        self.model.to(device)
        self.model.eval()
        self.load_seconds = time.perf_counter() - started
        log.info("Loaded %s in %.1fs", JINA_V3_MODEL, self.load_seconds)

    def _docs(self, query_id: str) -> list[str]:
        return [self.doc_lookup.get(doc_id, "") for doc_id in self.candidates[query_id]]

    def score_one(self, query_id: str) -> tuple[list[str], float]:
        docs = self._docs(query_id)
        _sync(self.device)
        started = time.perf_counter_ns()
        reranked = self.model.rerank(
            self.query_map[query_id],
            docs,
            max_query_length=JINA_V3_MAX_QUERY,
            max_doc_length=JINA_V3_MAX_DOC,
        )
        _sync(self.device)
        order = [self.candidates[query_id][item["index"]] for item in reranked]
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        return order, elapsed_ms

    def score_batch(self, query_ids: list[str]) -> tuple[dict[str, list[str]], float]:
        _sync(self.device)
        started = time.perf_counter_ns()
        orders = {query_id: self.score_one(query_id)[0] for query_id in query_ids}
        _sync(self.device)
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        return orders, elapsed_ms

    def close(self) -> None:
        del self.model


class ColbertSystem:
    name = "colbert"

    def __init__(
        self,
        query_ids: list[str],
        query_map: dict[str, str],
        candidates: dict[str, list[str]],
        doc_lookup: dict[str, str],
        device: str,
    ) -> None:
        _patch_pylate_dense()
        from pylate import models

        self.query_ids = [query_id for query_id in query_ids if query_id in candidates]
        self.query_map = query_map
        self.candidates = candidates
        self.doc_lookup = doc_lookup
        self.device = device
        started = time.perf_counter()
        self.model = models.ColBERT(
            model_name_or_path=COLBERT_MODEL,
            query_prefix="[QueryMarker]",
            document_prefix="[DocumentMarker]",
            attend_to_expansion_tokens=True,
            trust_remote_code=True,
            device=device,
            query_length=COLBERT_MAX_QUERY,
            document_length=COLBERT_MAX_DOC,
        )
        self.model._text_length = self.model._input_length
        self.load_seconds = time.perf_counter() - started
        log.info("Loaded %s in %.1fs", COLBERT_MODEL, self.load_seconds)

    def _docs(self, query_id: str) -> list[str]:
        return [self.doc_lookup.get(doc_id, "") for doc_id in self.candidates[query_id]]

    def score_one(self, query_id: str) -> tuple[list[str], float]:
        from pylate.scores import colbert_scores_pairwise

        docs = self._docs(query_id)
        _sync(self.device)
        started = time.perf_counter_ns()
        query_emb = self.model.encode(
            [self.query_map[query_id]], is_query=True, batch_size=1, show_progress_bar=False
        )
        doc_embs = _colbert_doc_embeddings(self.model, docs)
        scores = colbert_scores_pairwise([query_emb[0]] * len(doc_embs), doc_embs)
        _sync(self.device)
        order = sorted(
            zip(self.candidates[query_id], [float(score) for score in scores]),
            key=lambda item: (-item[1], item[0]),
        )
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        return [doc_id for doc_id, _ in order], elapsed_ms

    def score_batch(self, query_ids: list[str]) -> tuple[dict[str, list[str]], float]:
        _sync(self.device)
        started = time.perf_counter_ns()
        orders = {query_id: self.score_one(query_id)[0] for query_id in query_ids}
        _sync(self.device)
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        return orders, elapsed_ms

    def close(self) -> None:
        del self.model


def _patch_pylate_dense() -> None:
    """Make pylate load jina-colbert-v2's projection layer.

    Copied from rerankers/jina_colbert_v2.py: the checkpoint has no modules.json,
    so SentenceTransformer creates [Transformer, Pooling] and pylate expects
    [Transformer, Dense].  The projection weights are loaded directly.
    """
    from pylate.models.Dense import Dense as PylateDense
    from sentence_transformers.models import Dense as SentenceTransformerDense
    from sentence_transformers.util import import_from_string

    if getattr(PylateDense, "_efficiency_patched", False):
        return

    def _fixed_from_st(dense):
        if not isinstance(dense, SentenceTransformerDense):
            from safetensors import safe_open
            from transformers.utils import cached_file

            path = cached_file(COLBERT_MODEL, "model.safetensors")
            with safe_open(path, framework="pt", device="cpu") as handle:
                weight = handle.get_tensor("linear.weight")
            model = PylateDense(
                in_features=weight.shape[1],
                out_features=weight.shape[0],
                bias=False,
            )
            model.load_state_dict({"linear.weight": weight})
            return model

        dense_keys = {
            "in_features",
            "out_features",
            "bias",
            "activation_function",
            "init_weight",
            "init_bias",
            "use_residual",
        }
        config = dense.get_config_dict()
        config["activation_function"] = import_from_string(
            config.get("activation_function", "torch.nn.modules.linear.Identity")
        )()
        filtered = {key: value for key, value in config.items() if key in dense_keys}
        model = PylateDense(**filtered)
        model.load_state_dict(dense.state_dict())
        return model

    PylateDense.from_sentence_transformers = staticmethod(_fixed_from_st)
    PylateDense._efficiency_patched = True


# ---------------------------------------------------------------------------
# Document-text cache
# ---------------------------------------------------------------------------
def _load_doc_cache() -> dict[str, str]:
    if not DOC_LOOKUP_PATH.exists():
        return {}
    with DOC_LOOKUP_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def prepare_doc_lookup(query_ids: list[str]) -> None:
    """Build the candidate-document text cache once, outside every worker.

    Loading the 14M-document eswiki corpus in each worker is wasteful: each
    reranker worker only needs the documents that appear in the 550 sample
    queries.  The cache lives in the HuggingFace cache directory, not in git.
    """
    cache = _load_doc_cache()
    jina_run = _load_subset(_jina_run_path(), query_ids)
    needed = {doc_id for query_id in query_ids for doc_id in _top_docs(jina_run, query_id)}
    del jina_run
    gc.collect()
    if needed and needed <= set(cache):
        log.info("Document cache already covers %d candidates", len(needed))
        return

    doc_ids, doc_texts, _ = data.load_corpus(1)
    lookup = {
        doc_id: text
        for doc_id, text in zip(doc_ids, doc_texts)
        if doc_id in needed
    }
    del doc_ids, doc_texts
    gc.collect()
    DOC_LOOKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = DOC_LOOKUP_PATH.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(lookup, handle, ensure_ascii=False)
    os.replace(tmp, DOC_LOOKUP_PATH)
    log.info("Wrote document cache %s (%d/%d candidates)", DOC_LOOKUP_PATH, len(lookup), len(needed))


def _load_inputs(system: str, query_ids: list[str]) -> tuple[dict[str, str], dict[str, list[str]], dict[str, str]]:
    query_map_all = _load_query_map()
    query_map = {query_id: query_map_all[query_id] for query_id in query_ids}
    del query_map_all
    gc.collect()

    if system == "fusion":
        return query_map, {}, {}

    jina_run = _load_subset(_jina_run_path(), query_ids)
    candidates = {query_id: _top_docs(jina_run, query_id) for query_id in query_ids if query_id in jina_run}
    del jina_run
    gc.collect()

    needed = {doc_id for docs in candidates.values() for doc_id in docs}
    cache = _load_doc_cache()
    missing = needed - set(cache)
    if missing:
        raise SystemExit(
            f"Document cache is missing {len(missing)} candidates; run --mode pilot or --mode run first"
        )
    doc_lookup = {doc_id: cache[doc_id] for doc_id in needed}
    log.info("Document lookup: %d candidates from cache", len(doc_lookup))
    return query_map, candidates, doc_lookup


def _build_system(system: str, query_ids: list[str], query_map: dict[str, str],
                  candidates: dict[str, list[str]], doc_lookup: dict[str, str], device: str):
    if system == "fusion":
        return FusionSystem(query_ids, query_map)
    if system == "bge":
        return BgeSystem(query_ids, query_map, candidates, doc_lookup, device)
    if system == "jina-v3":
        return JinaV3System(query_ids, query_map, candidates, doc_lookup, device)
    if system == "colbert":
        return ColbertSystem(query_ids, query_map, candidates, doc_lookup, device)
    raise ValueError(system)


def _write_latency_rows(
    system: str,
    rep: int,
    batch_size: int,
    rows: list[dict],
) -> Path:
    raw_dir = _scenario_dir(batch_size) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{system}_rep{rep}.csv"
    if batch_size <= 1:
        fieldnames = ["system", "rep", "query_id", "latency_ms"]
    else:
        fieldnames = [
            "system",
            "rep",
            "batch_index",
            "n_queries",
            "query_ids",
            "latency_ms",
        ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def worker(args: argparse.Namespace) -> None:
    warmup_rows, measure_rows = _read_queries()
    warmup_ids = [row["query_id"] for row in warmup_rows[: args.warmup]]
    measure_ids = [row["query_id"] for row in measure_rows[: args.n]]
    if args.warmup and not warmup_ids:
        raise SystemExit("No warmup queries available")
    all_ids = warmup_ids + measure_ids
    query_map, candidates, doc_lookup = _load_inputs(args.system, all_ids)

    # Fusion runs on CPU; do not touch the CUDA context for it.
    device = "cpu" if args.system == "fusion" else args.device

    if args.system == "fusion":
        # Fusion needs the three runs; load them inside FusionSystem.
        system = FusionSystem(all_ids, query_map)
    else:
        system = _build_system(
            args.system, all_ids, query_map, candidates, doc_lookup, device
        )

    valid = set(system.query_ids)
    missing = [query_id for query_id in all_ids if query_id not in valid]
    if missing:
        raise SystemExit(
            f"{len(missing)} de {len(all_ids)} consultas no tienen entradas para "
            f"{args.system}; regenera la muestra"
        )
    if len(args.batch) != 1:
        raise SystemExit("El worker mide un solo tamaño de lote por proceso")
    batch_size = int(args.batch[0])
    if batch_size > 1:
        if len(measure_ids) % batch_size:
            raise SystemExit(
                f"La muestra de {len(measure_ids)} consultas no se divide en "
                f"lotes de {batch_size}"
            )
        validate_complete_batches(
            [batch_size] * (len(measure_ids) // batch_size),
            len(measure_ids),
            batch_size,
        )

    # Warmup is deliberately outside the timed region.
    for query_id in warmup_ids:
        system.score_one(query_id)

    _sync(device)
    rss_baseline = _rss_current_mib()
    rss_baseline_peak = _rss_mib()
    _reset_rss_peak()
    vram_baseline = _gpu_current_mib(device)
    _reset_gpu_peak(device)

    rows: list[dict] = []
    batch_latencies: list[float] = []
    batch_sizes: list[int] = []
    loop_started = time.perf_counter_ns()
    if batch_size <= 1:
        for query_id in measure_ids:
            _result, latency_ms = _timed_call(
                device, lambda query_id=query_id: system.score_one(query_id)
            )
            rows.append(
                {
                    "system": args.system,
                    "rep": args.rep,
                    "query_id": query_id,
                    "latency_ms": f"{latency_ms:.6f}",
                }
            )
    else:
        for batch_index, start in enumerate(range(0, len(measure_ids), batch_size)):
            chunk = measure_ids[start : start + batch_size]
            _result, latency_ms = _timed_call(
                device, lambda chunk=chunk: system.score_batch(chunk)
            )
            batch_latencies.append(latency_ms)
            batch_sizes.append(len(chunk))
            rows.append(
                {
                    "system": args.system,
                    "rep": args.rep,
                    "batch_index": batch_index,
                    "n_queries": len(chunk),
                    "query_ids": ";".join(chunk),
                    "latency_ms": f"{latency_ms:.6f}",
                }
            )
    elapsed_s = (time.perf_counter_ns() - loop_started) / 1e9
    raw_path = _write_latency_rows(args.system, args.rep, batch_size, rows)

    if batch_size <= 1:
        latency_summary = summarize_latencies(
            float(row["latency_ms"]) for row in rows
        )
    else:
        latency_summary = summarize_batch_means(batch_latencies, batch_sizes)
    qps = len(measure_ids) / elapsed_s if elapsed_s > 0 else 0.0
    rss_peak = _rss_mib()
    vram_peak = _gpu_peak_mib(device)
    meta = {
        "system": args.system,
        "label": LABELS[args.system],
        "rep": args.rep,
        "n": len(measure_ids),
        "batch_size": batch_size,
        "n_batches": len(rows) if batch_size > 1 else None,
        "device": device,
        "load_seconds": getattr(system, "load_seconds", None),
        "elapsed_s": elapsed_s,
        "qps": qps,
        "rss_baseline_mib": rss_baseline,
        "rss_baseline_peak_mib": rss_baseline_peak,
        "rss_peak_mib": rss_peak,
        "rss_peak_increment_mib": max(0.0, rss_peak - rss_baseline),
        "vram_allocated_baseline_mib": vram_baseline[0],
        "vram_allocated_peak_mib": vram_peak[0],
        "vram_allocated_peak_increment_mib": max(
            0.0, vram_peak[0] - vram_baseline[0]
        ),
        "vram_reserved_baseline_mib": vram_baseline[1],
        "vram_reserved_peak_mib": vram_peak[1],
        "vram_reserved_peak_increment_mib": max(
            0.0, vram_peak[1] - vram_baseline[1]
        ),
    }
    if batch_size <= 1:
        meta.update(latency_summary)
    else:
        meta.update(latency_summary)
        meta["docs_per_s"] = qps * TOP_K if args.system != "fusion" else None
    meta_dir = _scenario_dir(batch_size) / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_path = meta_dir / f"{args.system}_rep{args.rep}.json"
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=False)
    log.info(
        "%s rep=%d batch=%d qps=%.3f",
        args.system,
        args.rep,
        batch_size,
        qps,
    )
    log.info("Wrote %s and %s", raw_path, meta_path)
    system.close()


# ---------------------------------------------------------------------------
# Driver and aggregation
# ---------------------------------------------------------------------------
def pilot(args: argparse.Namespace) -> None:
    ensure_queries(args.seed)
    if any(system != "fusion" for system in args.systems):
        warmup, measure = _read_queries()
        prepare_doc_lookup([row["query_id"] for row in warmup + measure])
    for batch_size in args.batch:
        for system in args.systems:
            cmd = [
                sys.executable,
                "-m",
                "evaluation.efficiency",
                "--mode",
                "worker",
                "--system",
                system,
                "--rep",
                "0",
                "--n",
                str(args.n),
                "--warmup",
                str(args.warmup),
                "--batch",
                str(batch_size),
                "--device",
                args.device,
            ]
            log.info("Pilot batch=%d: %s", batch_size, " ".join(cmd))
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def run(args: argparse.Namespace) -> None:
    ensure_queries(args.seed)
    if any(system != "fusion" for system in args.systems):
        warmup, measure = _read_queries()
        prepare_doc_lookup([row["query_id"] for row in warmup + measure])
    for rep in range(1, args.reps + 1):
        combinations = [
            (system, batch_size)
            for system in args.systems
            for batch_size in args.batch
        ]
        random.Random(args.seed + rep).shuffle(combinations)
        for system, batch_size in combinations:
            meta_path = (
                _scenario_dir(batch_size)
                / "metadata"
                / f"{system}_rep{rep}.json"
            )
            if meta_path.exists() and not args.force:
                log.info(
                    "Run rep=%d batch=%d: %s ya existe; se omite",
                    rep,
                    batch_size,
                    system,
                )
                continue
            cmd = [
                sys.executable,
                "-m",
                "evaluation.efficiency",
                "--mode",
                "worker",
                "--system",
                system,
                "--rep",
                str(rep),
                "--n",
                str(args.n),
                "--warmup",
                str(args.warmup),
                "--batch",
                str(batch_size),
                "--device",
                args.device,
            ]
            log.info(
                "Run rep=%d batch=%d: %s",
                rep,
                batch_size,
                " ".join(cmd),
            )
            subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    aggregate(args)


def _read_meta(batch_size: int) -> dict[tuple[str, int], dict]:
    metas: dict[tuple[str, int], dict] = {}
    meta_dir = _scenario_dir(batch_size) / "metadata"
    for path in sorted(meta_dir.glob("*_rep*.json")):
        with path.open(encoding="utf-8") as handle:
            meta = json.load(handle)
        if int(meta.get("rep", 0)) >= 1:
            metas[(meta["system"], int(meta["rep"]))] = meta
    return metas


def _memory_summary(entries: list[dict]) -> dict[str, float]:
    return {
        "rss_baseline_mib": statistics.median(
            entry["rss_baseline_mib"] for entry in entries
        ),
        "rss_peak_mib": max(
            max(entry["rss_peak_mib"], entry["rss_baseline_mib"])
            for entry in entries
        ),
        "rss_peak_increment_mib": max(
            entry["rss_peak_increment_mib"] for entry in entries
        ),
        "vram_allocated_baseline_mib": statistics.median(
            entry["vram_allocated_baseline_mib"] for entry in entries
        ),
        "vram_allocated_peak_mib": max(
            max(
                entry["vram_allocated_peak_mib"],
                entry["vram_allocated_baseline_mib"],
            )
            for entry in entries
        ),
        "vram_allocated_peak_increment_mib": max(
            entry["vram_allocated_peak_increment_mib"] for entry in entries
        ),
        "vram_reserved_baseline_mib": statistics.median(
            entry["vram_reserved_baseline_mib"] for entry in entries
        ),
        "vram_reserved_peak_mib": max(
            max(
                entry["vram_reserved_peak_mib"],
                entry["vram_reserved_baseline_mib"],
            )
            for entry in entries
        ),
        "vram_reserved_peak_increment_mib": max(
            entry["vram_reserved_peak_increment_mib"] for entry in entries
        ),
    }


def _scenario_summary(
    metas: dict[tuple[str, int], dict],
    system: str,
    batch_size: int,
) -> dict | None:
    entries = [
        meta
        for (name, _rep), meta in metas.items()
        if name == system and int(meta["batch_size"]) == batch_size
    ]
    if not entries:
        return None
    if len(entries) != N_REPS:
        raise SystemExit(
            f"{system} tiene {len(entries)} repeticiones completas; se esperaban {N_REPS}"
        )
    if len({entry["n"] for entry in entries}) != 1:
        raise SystemExit(f"Los tamaños de muestra de {system} no coinciden")
    if int(entries[0]["n"]) != N_MEASURE:
        raise SystemExit(
            f"{system} midió {entries[0]['n']} consultas; se esperaban {N_MEASURE}"
        )

    result: dict[str, float | int | None] = {
        "n_reps": len(entries),
        "n_queries": int(entries[0]["n"]),
        "batch_size": batch_size,
        "qps": statistics.median(entry["qps"] for entry in entries),
    }
    if batch_size <= 1:
        result.update(
            {
                "query_p50_ms": statistics.median(
                    entry["p50_ms"] for entry in entries
                ),
                "query_p95_ms": statistics.median(
                    entry["p95_ms"] for entry in entries
                ),
                "query_mean_ms": statistics.median(
                    entry["mean_ms"] for entry in entries
                ),
            }
        )
    else:
        if int(entries[0]["n_batches"]) != N_MEASURE // BATCH_SIZE:
            raise SystemExit(
                f"{system} tiene {entries[0]['n_batches']} lotes; "
                f"se esperaban {N_MEASURE // BATCH_SIZE}"
            )
        result.update(
            {
                "n_batches": int(entries[0]["n_batches"]),
                "batch_mean_p50_ms": statistics.median(
                    entry["batch_mean_p50_ms"] for entry in entries
                ),
                "batch_mean_p95_ms": statistics.median(
                    entry["batch_mean_p95_ms"] for entry in entries
                ),
                "mean_ms_per_query": statistics.median(
                    entry["mean_ms_per_query"] for entry in entries
                ),
            }
        )
    result.update(_memory_summary(entries))
    return result


def _throughput_ratio(
    metas: dict[tuple[str, int], dict],
    system: str,
    batch_size: int,
) -> float:
    ratios = []
    for rep in sorted(rep for (name, rep) in metas if name == system):
        if ("fusion", rep) not in metas:
            continue
        ratios.append(
            metas[(system, rep)]["qps"]
            / metas[("fusion", rep)]["qps"]
        )
    if not ratios:
        raise SystemExit(f"Faltan repeticiones emparejadas para {system}")
    return statistics.median(ratios)


SUMMARY_FIELDS = [
    "system",
    "label",
    "n_reps",
    "batch_1_query_p50_ms",
    "batch_1_query_p95_ms",
    "batch_1_query_mean_ms",
    "batch_1_qps",
    "batch_32_batch_mean_p50_ms",
    "batch_32_batch_mean_p95_ms",
    "batch_32_mean_ms_per_query",
    "batch_32_qps",
    "batch_32_n_batches",
    "throughput_ratio_b1",
    "throughput_ratio_b32",
    "batch_1_rss_baseline_mib",
    "batch_1_rss_peak_mib",
    "batch_1_rss_peak_increment_mib",
    "batch_1_vram_allocated_baseline_mib",
    "batch_1_vram_allocated_peak_mib",
    "batch_1_vram_allocated_peak_increment_mib",
    "batch_1_vram_reserved_baseline_mib",
    "batch_1_vram_reserved_peak_mib",
    "batch_1_vram_reserved_peak_increment_mib",
    "batch_32_rss_baseline_mib",
    "batch_32_rss_peak_mib",
    "batch_32_rss_peak_increment_mib",
    "batch_32_vram_allocated_baseline_mib",
    "batch_32_vram_allocated_peak_mib",
    "batch_32_vram_allocated_peak_increment_mib",
    "batch_32_vram_reserved_baseline_mib",
    "batch_32_vram_reserved_peak_mib",
    "batch_32_vram_reserved_peak_increment_mib",
]


def aggregate(_args: argparse.Namespace) -> None:
    metas_by_size = {1: _read_meta(1), 32: _read_meta(32)}
    systems = [
        system
        for system in SYSTEMS
        if any(name == system for name, _rep in metas_by_size[1])
    ]
    if not systems:
        raise SystemExit("No hay metadatos de mediciones completas")

    summary: list[dict] = []
    flat_rows: list[dict] = []
    for system in systems:
        batch_1 = _scenario_summary(metas_by_size[1], system, 1)
        batch_32 = _scenario_summary(metas_by_size[32], system, 32)
        if batch_1 is None or batch_32 is None:
            raise SystemExit(f"Faltan escenarios para {system}")
        ratio_b1 = _throughput_ratio(metas_by_size[1], system, 1)
        ratio_b32 = _throughput_ratio(metas_by_size[32], system, 32)
        summary.append(
            {
                "system": system,
                "label": LABELS[system],
                "n_reps": batch_1["n_reps"],
                "batch_1": batch_1,
                "batch_32": batch_32,
                "throughput_ratio_b1": ratio_b1,
                "throughput_ratio_b32": ratio_b32,
            }
        )
        flat_rows.append(
            {
                "system": system,
                "label": LABELS[system],
                "n_reps": batch_1["n_reps"],
                "batch_1_query_p50_ms": batch_1["query_p50_ms"],
                "batch_1_query_p95_ms": batch_1["query_p95_ms"],
                "batch_1_query_mean_ms": batch_1["query_mean_ms"],
                "batch_1_qps": batch_1["qps"],
                "batch_32_batch_mean_p50_ms": batch_32["batch_mean_p50_ms"],
                "batch_32_batch_mean_p95_ms": batch_32["batch_mean_p95_ms"],
                "batch_32_mean_ms_per_query": batch_32["mean_ms_per_query"],
                "batch_32_qps": batch_32["qps"],
                "batch_32_n_batches": batch_32["n_batches"],
                "throughput_ratio_b1": ratio_b1,
                "throughput_ratio_b32": ratio_b32,
                "batch_1_rss_baseline_mib": batch_1["rss_baseline_mib"],
                "batch_1_rss_peak_mib": batch_1["rss_peak_mib"],
                "batch_1_rss_peak_increment_mib": batch_1[
                    "rss_peak_increment_mib"
                ],
                "batch_1_vram_allocated_peak_mib": batch_1[
                    "vram_allocated_peak_mib"
                ],
                "batch_1_vram_allocated_baseline_mib": batch_1[
                    "vram_allocated_baseline_mib"
                ],
                "batch_1_vram_allocated_peak_increment_mib": batch_1[
                    "vram_allocated_peak_increment_mib"
                ],
                "batch_1_vram_reserved_baseline_mib": batch_1[
                    "vram_reserved_baseline_mib"
                ],
                "batch_1_vram_reserved_peak_mib": batch_1[
                    "vram_reserved_peak_mib"
                ],
                "batch_1_vram_reserved_peak_increment_mib": batch_1[
                    "vram_reserved_peak_increment_mib"
                ],
                "batch_32_rss_baseline_mib": batch_32["rss_baseline_mib"],
                "batch_32_rss_peak_mib": batch_32["rss_peak_mib"],
                "batch_32_rss_peak_increment_mib": batch_32[
                    "rss_peak_increment_mib"
                ],
                "batch_32_vram_allocated_baseline_mib": batch_32[
                    "vram_allocated_baseline_mib"
                ],
                "batch_32_vram_allocated_peak_mib": batch_32[
                    "vram_allocated_peak_mib"
                ],
                "batch_32_vram_allocated_peak_increment_mib": batch_32[
                    "vram_allocated_peak_increment_mib"
                ],
                "batch_32_vram_reserved_baseline_mib": batch_32[
                    "vram_reserved_baseline_mib"
                ],
                "batch_32_vram_reserved_peak_mib": batch_32[
                    "vram_reserved_peak_mib"
                ],
                "batch_32_vram_reserved_peak_increment_mib": batch_32[
                    "vram_reserved_peak_increment_mib"
                ],
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample_meta = (
        json.loads(QUERY_SAMPLE_META.read_text(encoding="utf-8"))
        if QUERY_SAMPLE_META.exists()
        else None
    )
    summary_path = OUT_DIR / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=SUMMARY_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(flat_rows)
    with (OUT_DIR / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "sample": sample_meta,
                "systems": summary,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )

    lines = [
        "## Lote de una consulta",
        "",
        "| Sistema | Reps | P50 (ms/consulta) | P95 (ms/consulta) | Media (ms/consulta) | QPS |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in flat_rows:
        lines.append(
            f"| {row['label']} | {row['n_reps']} | "
            f"{row['batch_1_query_p50_ms']:.3f} | "
            f"{row['batch_1_query_p95_ms']:.3f} | "
            f"{row['batch_1_query_mean_ms']:.3f} | "
            f"{row['batch_1_qps']:.3f} |"
        )
    lines += [
        "",
        "## Lotes de 32 consultas",
        "",
        "| Sistema | Reps | P50 de medias de lote (ms/consulta) | P95 de medias de lote (ms/consulta) | Media global (ms/consulta) | QPS | Lotes por repetición |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in flat_rows:
        lines.append(
            f"| {row['label']} | {row['n_reps']} | "
            f"{row['batch_32_batch_mean_p50_ms']:.3f} | "
            f"{row['batch_32_batch_mean_p95_ms']:.3f} | "
            f"{row['batch_32_mean_ms_per_query']:.3f} | "
            f"{row['batch_32_qps']:.3f} | "
            f"{row['batch_32_n_batches']} |"
        )
    lines += [
        "",
        "## Memoria",
        "",
        "RSS en MiB; VRAM en MiB. La base se toma después de cargar los insumos "
        "y calentar. La base es la mediana de las tres repeticiones; el pico es "
        "el máximo y el incremento "
        "corresponde al máximo registrado durante la medición.",
        "",
        "| Sistema | Lote | RSS base | RSS pico | RSS incremento | VRAM asignada base | VRAM asignada pico | VRAM asignada incremento | VRAM reservada pico |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in flat_rows:
        for prefix, label in (("batch_1", 1), ("batch_32", 32)):
            lines.append(
                f"| {row['label']} | {label} | "
                f"{row[f'{prefix}_rss_baseline_mib']:.1f} | "
                f"{row[f'{prefix}_rss_peak_mib']:.1f} | "
                f"{row[f'{prefix}_rss_peak_increment_mib']:.1f} | "
                f"{row[f'{prefix}_vram_allocated_baseline_mib']:.1f} | "
                f"{row[f'{prefix}_vram_allocated_peak_mib']:.1f} | "
                f"{row[f'{prefix}_vram_allocated_peak_increment_mib']:.1f} | "
                f"{row[f'{prefix}_vram_reserved_peak_mib']:.1f} |"
            )
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("Wrote %s, summary.json and summary.md", summary_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_batch(value: str) -> list[int]:
    values = [int(part) for part in value.split(",") if part.strip()]
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("batch sizes must be positive integers")
    return sorted(set(values))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["regenerate", "pilot", "run", "worker", "aggregate"],
        default="pilot",
    )
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--reps", type=int, default=N_REPS)
    parser.add_argument("--n", type=int, default=N_MEASURE)
    parser.add_argument("--warmup", type=int, default=N_WARMUP)
    parser.add_argument("--batch", type=_parse_batch, default=[1, 32])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = build_parser().parse_args()
    if args.mode == "pilot":
        pilot(args)
    elif args.mode == "run":
        run(args)
    elif args.mode == "regenerate":
        ensure_queries(args.seed)
    elif args.mode == "worker":
        if not args.system:
            raise SystemExit("--system is required with --mode worker")
        worker(args)
    else:
        aggregate(args)


if __name__ == "__main__":
    main()
