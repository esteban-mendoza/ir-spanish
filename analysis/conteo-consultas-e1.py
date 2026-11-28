"""Conteo de consultas ganadas y perdidas en el experimento 1 (P6).

La tesis lee la diferencia de Recall@100 de la fusión frente a
``jina-v5-small`` en consultas: cuántas consultas recupera la fusión y no la
referencia, y cuántas al revés. Como casi todas las consultas de la partición
de prueba tienen un solo documento relevante, restringimos el conteo a esas
consultas (Recall@100 es 0 o 1 en ellas) y reportamos el saldo.

Este script **no repite ninguna recuperación**: carga los dos *runs* cacheados
y las *qrels*, y evalúa Recall@100 por consulta. Se ejecuta en el servidor,
que es la única copia con los *runs* y el entorno ``proyecto``::

    /home/jmendoza/miniconda3/envs/proyecto/bin/python \
        analysis/conteo-consultas-e1.py

Salida: ``results/evaluation/e1_consultas.csv``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils import retrieval

from evaluation.compare import load_qrels, per_query_scores

CACHE = Path.home() / ".cache" / "messirve_embeddings"
FUSION = CACHE / "fusions_stage_b" / "combmnz__e5-large+bge-m3+jina-v5-small.lz4"
REFERENCE = (
    CACHE
    / "jinaai__jina-embeddings-v5-text-small-retrieval"
    / "full_v1.2_q32768_d32768_nofilter"
    / "retrieval_run.lz4"
)
OUT = REPO / "results" / "evaluation" / "e1_consultas.csv"
FIELDS = [
    "n_queries",
    "n_single_relevant",
    "gained",
    "lost",
    "net",
    "mean_diff_all",
    "mean_diff_single",
]


def main() -> None:
    for path in (FUSION, REFERENCE):
        if not path.exists():
            raise SystemExit(f"Falta el run {path}")

    qrels = load_qrels()
    qids = list(qrels.keys())
    relevant = np.array(
        [sum(1 for score in qrels[qid].values() if score > 0) for qid in qids],
        dtype=np.int64,
    )
    single = relevant == 1

    fusion = retrieval.load_run(FUSION)
    fusion.name = "CombMNZ"
    reference = retrieval.load_run(REFERENCE)
    reference.name = "jina-v5-small"

    fusion_scores = per_query_scores(qrels, fusion, "recall@100")
    reference_scores = per_query_scores(qrels, reference, "recall@100")
    if not (len(qids) == fusion_scores.size == reference_scores.size):
        raise SystemExit(
            f"Desalineación: {len(qids)} qrels, {fusion_scores.size} fusión, "
            f"{reference_scores.size} referencia"
        )

    fusion_single = fusion_scores[single]
    reference_single = reference_scores[single]
    gained = int(np.sum((fusion_single > 0.5) & (reference_single <= 0.5)))
    lost = int(np.sum((fusion_single <= 0.5) & (reference_single > 0.5)))

    row = {
        "n_queries": len(qids),
        "n_single_relevant": int(single.sum()),
        "gained": gained,
        "lost": lost,
        "net": gained - lost,
        "mean_diff_all": float(np.mean(fusion_scores) - np.mean(reference_scores)),
        "mean_diff_single": float(
            np.mean(fusion_single) - np.mean(reference_single)
        ),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerow(row)

    print(f"Escrito {OUT}")
    for key in FIELDS:
        print(f"  {key}: {row[key]}")
    print(
        "  comprobación: la media de la diferencia en todas las consultas "
        f"({row['mean_diff_all']:.9f}) debe coincidir con e1_recall.csv"
    )


if __name__ == "__main__":
    main()
