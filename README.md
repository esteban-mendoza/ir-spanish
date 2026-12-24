# Rank Fusion for Spanish Information Retrieval

**Evaluación de estrategias de fusión de rangos (*rank fusion*) en la recuperación de información en español: un análisis sobre el conjunto de datos MessIRve**

Thesis project by **Jorge Esteban Mendoza Ortiz**, advised by **Dra. Helena Gómez Adorno** (IIMAS-UNAM).

---

## Overview

This project investigates whether combining the ranked results of multiple open-source retrieval models through rank fusion algorithms can improve information retrieval effectiveness in Spanish, and whether such hybrid systems can match or surpass proprietary baselines reported in the literature.

We evaluate on [**MessIRve**](https://huggingface.co/datasets/spanish-ir/messirve) — a large-scale Spanish IR dataset with ~700,000 queries derived from real search intents via Google's autocomplete API, paired with relevant passages from Spanish Wikipedia.

**Metrics:** nDCG@10, Recall@100, MRR@10, MAP, Precision@10, and Precision@50.

## Research Questions

1. Does rank fusion of lexical and semantic retrieval models improve relevance over individual models for Spanish IR?
2. How do BordaFuse, Condorcet, CombMNZ, RBC, ISR, and RRF compare against themselves?
3. How does rank fusion alghorithms compare against reranker models?
4. Can open-source hybrid systems match or surpass proprietary baselines (e.g., OpenAI's `text-embedding-3-large`) on MessIRve?

## Retrieval Models

### Models for initial retrieval

#### Lexical

| Model                                         | Type           | Reference                  |
| --------------------------------------------- | -------------- | -------------------------- |
| [BM25](https://github.com/castorini/pyserini) | Sparse lexical | Robertson & Zaragoza, 2009 |

#### Dense (Dual-Encoders)

| Model                                                                                                  | Parameters | Reference       |
| ------------------------------------------------------------------------------------------------------ | ---------- | --------------- |
| [multilingual-e5-large-instruct](https://huggingface.co/intfloat/multilingual-e5-large-instruct)       | 560M       | Microsoft, 2024 |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3)                                                           | 568M       | BAAI, 2024      |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)                               | 600M       | Qwen, 2025      |
| [jina-embeddings-v5-text-small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small-retrieval) | 677M       | Jina AI, 2026   |

#### Sparse (Learned Sparse)

| Model                                               | Type                           | Reference        |
| --------------------------------------------------- | ------------------------------ | ---------------- |
| [SPLADE-v3](https://huggingface.co/naver/splade-v3) | Learned sparse representations | Naver Labs, 2024 |

### Neural rerankers

#### Late Interaction

| Model                                                            | Type                           | Reference     |
| ---------------------------------------------------------------- | ------------------------------ | ------------- |
| [Jina-ColBERT-v2](https://huggingface.co/jinaai/jina-colbert-v2) | ColBERT-style late interaction | Jina AI, 2024 |

#### Cross-Encoders (Rerankers)

| Model                                                                | Reference     |
| -------------------------------------------------------------------- | ------------- |
| [bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | BAAI, 2024    |
| [jina-reranker-v3](https://huggingface.co/jinaai/jina-reranker-v3)   | Jina AI, 2025 |

The rerankers use their native maximum context: 8,192 tokens combined for
`bge-reranker-v2-m3`, 8,192 per document for `jina-reranker-v3` (inside its
shared 131k-token window) and 8,192 per document for `jina-colbert-v2`. The
32-token ColBERT query budget is a query-expansion setting, not a context
limit. The measured truncation of the previous caps is in
`results/reranker_context/truncation.md`.

## Rank Fusion Algorithms

| Algorithm                        | Type                               | Reference              |
| -------------------------------- | ---------------------------------- | ---------------------- |
| **CombMNZ**                      | Score-based (weighted combination) | Fox & Shaw, 1994       |
| **BordaFuse**                    | Score-based (positional)           | Aslam & Montague, 2001 |
| **Condorcet**                    | Graph-based (pairwise majority)    | Montague & Aslam, 2002 |
| **Reciprocal Rank Fusion (RRF)** | Score-based                        | Cormack et al., 2009   |
| **ISR**                          | Score-based (inverse square rank)  | Mourão et al., 2014    |
| **Rank-Biased Centroids (RBC)**  | Score-based (rank-biased overlap)  | Bailey et al., 2017    |

## Experimental Design

| Experiment       | Description                                                                                                                                                      |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Experiment 1** | Fusion vs. individual models — does combining ranked lists improve over the best single model?                                                                   |
| **Experiment 2** | Comparison of fusion algorithms — RRF vs. BordaFuse vs. Condorcet vs. CombMNZ vs. RBC vs. ISR                                                                    |
| **Experiment 3** | Fusion vs. rerankers — how do rank fusion methods compare against Jina-ColBERT-v2 (late interaction), bge-reranker-v2-m3, and jina-reranker-v3 (cross-encoders)? |
| **Experiment 4** | Open-source hybrid systems vs. proprietary baselines reported on MessIRve                                                                                        |

## Cost measurements (Experiment 3)

The online cost benchmark uses a fixed sample of **3,200 test queries plus 50 warmup queries**, with 100 complete batches of 32. The same query IDs are used for query encoding, search latency, assembly, and the second stage; the sample is stored in `results/efficiency/queries.csv`. The run of 2026-12-23/24 is documented in `notes/results.md`.

- **Query encoding:** one pass per model on one GPU with batch size 1 and 32. The timer covers the complete call, including prompt construction and batching.
- **Search latency:** one and three synthetic flat indexes at 2M and 4M vectors, extrapolated to 14M; the same 3,200 query IDs are used with one fixed random vector per query, and search is timed separately from fusion.
- **Assembly:** converts the top 100 search results into one candidate list for a reranker or three ranked lists for fusion. It is measured at 2M and 4M, excludes search and the second stage, and is not extrapolated; the composed total uses the 4M measurement.
- **Second stage:** fusion in CPU with one thread and rerankers on `cuda:0`, measured in separate processes for batch size 1 and 32. The timer covers the full worker call (preparation, inference, and ordering), with GPU synchronization; it excludes model/data loading, first-stage retrieval, and evaluation. QPS measures the complete loop, including gaps between calls.
- **Memory:** each batch size runs in its own process. The baseline is captured after loading inputs and warmup, and the table reports baseline, peak, and increment for RSS, allocated VRAM, and reserved VRAM.

For batch size 1, the reported P50 and P95 are empirical quantiles of the 3,200 individual latencies. For batch size 32, they are quantiles of the 100 averages derived from batch latencies, summarized by the median across three repetitions. They are **not** percentiles of individual query latencies. With batch size 32, only `bge-reranker-v2-m3` groups queries in one model pass; fusion, `jina-reranker-v3`, and `jina-colbert-v2` group requests but process queries sequentially.

The end-to-end cost pairs query encoding, search, assembly, and second-stage observations for each query or batch. Search is extrapolated per query or batch to 14M, assembly uses the 4M measurement, and the single query-encoding pass is reused across repetitions. The total P50 and P95 are therefore **not** sums of component quantiles. See `results/efficiency/total_summary.json` and `stage_comparisons.json` for the composed totals and recomputed second-stage ratios with bootstrap intervals.

Index-memory measurements and offline document encoding do not depend on the query sample and were not rerun; the earlier measurements remain valid for those components.

### Reproduce

On the IIMAS server, with the `proyecto` environment Python:

```bash
bash scripts/run_cost_3200.sh
```

The script writes one log per stage under `logs/cost_3200_*.log`; the driver log is `logs/run_cost_3200_master.log`. The sample can be regenerated with:

```bash
python -m evaluation.efficiency --mode regenerate
```

The assembly measurement and the composed cost are reproduced with:

```bash
bash scripts/run_cost_assembly.sh
```

The second-stage runner skips workers whose metadata already exists, so an interrupted run can be resumed; use `--force` to replace a worker. Query encoding, search, assembly, composition, and validation live in `evaluation/first_stage.py`, `evaluation/search_latency.py`, `evaluation/assembly_latency.py`, `evaluation/cost_composition.py`, and `evaluation/measurement.py`. Unit tests run with `python -m unittest discover -s tests`. Structured results are under `results/efficiency/`, `results/first_stage/`, `results/search_latency/`, and `results/assembly_latency/`. The older `results/efficiency/e3_end_to_end_2026-12-01.json` is retained as a historical file and is not the current total.

## Metrics

| Metric           | Description                                                                                                                              |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| **nDCG@10**      | Normalized Discounted Cumulative Gain at rank 10 — measures ranking quality with graded relevance, giving higher weight to top positions |
| **Recall@100**   | Fraction of relevant documents retrieved in the top 100 results                                                                          |
| **MRR@10**       | Mean Reciprocal Rank at 10 — average of the reciprocal rank of the first relevant result, considering only the top 10                    |
| **MAP**          | Mean Average Precision — mean of average precision scores across all queries                                                             |
| **Precision@10** | Fraction of relevant documents in the top 10 results                                                                                     |
| **Precision@50** | Fraction of relevant documents in the top 50 results                                                                                     |

## Statistical Comparison

- Paired two-sided Student's t-test. The paired permutation test code remains available, but the thesis no longer reports it.
- Bonferroni simultaneous intervals: level $1-0.05/m$ per experiment across both primary metrics (E1 $m=2$, E2 $m=30$, E3 $m=6$) and a practical margin of 0.01. Each interval is classified as superiority, inferiority, practical equivalence within $\pm0.01$, or indeterminate. The margin is justified with three anchors (1,701 queries; 1.96 %/1.11 % relative; 4--20 times the minimum detectable effect) and a sensitivity analysis from 0.005 to 0.05. The final decision layer is `analysis/decisiones-confirmatorias.py`.
- Holm–Bonferroni and Benjamini–Hochberg wrappers remain in `evaluation/significance.py` as historical utilities; they no longer decide the thesis.

Implemented with `scipy` and `statsmodels`; `evaluation/significance.py` keeps a
thin wrapper API so the experiment scripts do not depend on their internals.

## Complementarity

RBO is implemented in `evaluation/rbo.py` using the MIT-licensed `ranked-overlap` package.

## Dataset

- **MessIRve v1.2** ([HuggingFace](https://huggingface.co/datasets/spanish-ir/messirve))
- **Corpus:** [eswiki_20240401_corpus](https://huggingface.co/datasets/spanish-ir/eswiki_20240401_corpus) — Spanish Wikipedia paragraphs
- **Split:** ~80% train / ~20% test (partitioned by Wikipedia article)
- **Test set constraints:** `match_score = 1`, `expanded_search = False`

## Tech Stack

| Tool                                                     | Purpose                                                             |
| -------------------------------------------------------- | ------------------------------------------------------------------- |
| [`ranx`](https://github.com/AmenRa/ranx)                 | Rank fusion and evaluation metrics                                  |
| [`scipy`](https://scipy.org/)                            | Paired t-test and permutation test                                  |
| [`statsmodels`](https://www.statsmodels.org/)            | Confidence intervals and multiple-testing corrections               |
| [`sentence-transformers`](https://www.sbert.net/)        | Dense and sparse embedding models                                   |
| [`pyserini`](https://github.com/castorini/pyserini)      | BM25 indexing and retrieval                                         |
| [`datasets`](https://huggingface.co/docs/datasets)       | Loading MessIRve and the Wikipedia corpus from HuggingFace          |
| [`faiss-gpu`](https://github.com/facebookresearch/faiss) | GPU-accelerated exact nearest-neighbour search                      |

## Hardware

| Component | Specification                 |
| --------- | ----------------------------- |
| GPU 0     | NVIDIA RTX A5000 (24 GB VRAM) |
| GPU 1     | NVIDIA RTX A5000 (24 GB VRAM) |
| CUDA      | 12.2                          |
| Driver    | 535.154.05                    |

## Logs and results

Each run writes its log to `logs/` and its outputs to `results/`. Both directories are versioned: commit them with the code that produced them so the run can be audited. If they grow too large, prune them in a separate commit; don't leave them out of git from the start. Only run logs that support a claim not captured by `results/` are kept; currently these are the memory-limit records for Stage B (B2/B3).

## Setup

Requires [Miniconda](https://docs.anaconda.com/miniconda/) (or any conda distribution).

**Create and populate the environment:**

```bash
git clone <repo-url>
cd proyecto
bash scripts/setup_env.sh
```

This creates a conda environment named `ir-messirve`, installs `faiss-gpu` via conda,
and installs all remaining dependencies via pip from `requirements.txt`.

**Activate the environment:**

```bash
conda activate ir-messirve
```

**Run a baseline:**

```bash
python baselines/e5_large.py
```

**Add a new dependency:**

```bash
# If available on pip:
pip install <package>
# Then pin it:
echo "<package>>=<version>" >> requirements.txt

# If it requires conda (e.g. another GPU library):
conda install -c <channel> <package>
```

**Remove the environment entirely:**

```bash
conda remove -n ir-messirve --all -y
```

## License

Code, notebooks, figures and documentation in this repository are licensed under
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/), the same
license as the thesis. See [`LICENSE`](LICENSE) for the full legal text. The
Latin Modern font in `analysis/fonts/` is distributed under the
[GUST Font License](analysis/fonts/GUST-FONT-LICENSE.txt). Datasets and model
weights used in the experiments are not part of this repository and keep their
own licenses.
