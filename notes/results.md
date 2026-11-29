# Results

## Selección sobre el subconjunto piloto de entrenamiento (2026-10-27)

El subconjunto piloto de 10 000 artículos es el **entorno de selección**: 317 750 documentos, 156 949 consultas y 161 644 juicios, con el filtro `match_score == 1` y `expanded_search == False`. La partición de prueba se usa para evaluar y para el análisis descriptivo de estabilidad; no para elegir. No se usa la partición de entrenamiento completa.

| modelo | nDCG@10 | Recall@100 |
| --- | ---: | ---: |
| `jina-v5-small` | 0.6075 | 0.9758 |
| `bge-m3` | 0.5629 | 0.9477 |
| `e5-large` | 0.5452 | 0.9513 |
| `Qwen3-Embedding-0.6B` | 0.5317 | 0.9307 |
| `splade-v3` | 0.2380 | 0.6928 |
| `BM25` | 0.2251 | 0.6779 |

El trío `e5-large` + `bge-m3` + `jina-v5-small` con CombMNZ es la mejor de las 57 fusiones (0.6253 / 0.9809); la segunda es `bge-m3` + `jina-v5-small` (0.6210; Δ = −0.0043, IC 95 % [−0.0050, −0.0036]) y la tercera el cuarteto con `Qwen3` (0.6207; Δ = −0.0047, IC [−0.0052, −0.0041]). La ventaja es distinguible de cero pero menor que el umbral práctico de 0.01; la regla del top-3 individual y la simplicidad resuelven el empate. CombMNZ es el mejor de los seis algoritmos: 0.6253 frente a RBC 0.6220, RRF 0.6186, Condorcet 0.6183, ISR 0.6163 y BordaFuse 0.6154.

La estabilidad piloto–prueba es alta: modelos individuales Spearman 1.0000 y Kendall 1.0000 (mismo orden); 57 fusiones Spearman 0.9726 y Kendall 0.8784 (trío mejor en ambos, top-3 3/3, top-5 3/5); algoritmos Spearman 0.9429 y Kendall 0.8667 (CombMNZ mejor en ambos). La diferencia del top-5 se debe a dos combinaciones mixtas con SPLADE que la prueba coloca 4.ª y 5.ª y el piloto más abajo; quedan por debajo del trío.

Detalle: `results/train_pilot/README.md`, `selection.md`, `stability.md`, `sweep_all/` y `algorithm_check_six/`; métricas de prueba en `results/test_selection/`. La tesis debe reescribirse con esta selección; la limitación residual es el corpus cerrado.

## Resultados previos

| Model                         | nDCG@10 | Recall@100 |
| ----------------------------- | ------: | ---------: |
| BM25                          |   0.179 |      0.558 |
| MIRACL-mdpr-es                |   0.284 |      0.658 |
| E5-large                      |   0.463 |      0.865 |
| E5-large-ft-messirve          |   0.491 |      0.887 |
| OpenAI-text-embedding-3-large |   0.476 |      0.916 |

## Mis resultados (max_seq_length)

| Model                                   | length | nDCG@10 | Recall@100 | MRR@10 |    MAP |   P@10 |   P@50 |
| --------------------------------------- | -----: | ------: | ---------: | -----: | -----: | -----: | -----: |
| BM25                                    |    N/A |  0.1848 |     0.5725 | 0.1483 | 0.1575 | 0.0311 | 0.0102 |
| splade-v3                               |    512 |  0.1956 |     0.5725 | 0.1580 | 0.1666 | 0.0326 | 0.0103 |
| qwen3-embedding-0.6b                    | 32,768 |  0.4468 |     0.8423 | 0.3886 | 0.3947 | 0.0651 | 0.0163 |
| multilingual-e5-large-instruct          |    512 |  0.4675 |     0.8666 | 0.4079 | 0.4140 | 0.0676 | 0.0168 |
| bge-m3                                  |  8,192 |  0.4818 |     0.8741 | 0.4206 | 0.4264 | 0.0696 | 0.0171 |
| jina-embeddings-v5-text-small-retrieval | 32,768 |  0.5115 |     0.9039 | 0.4481 | 0.4538 | 0.0733 | 0.0178 |

## Rerankings

| Model              |                                    from | nDCG@10 | Recall@100 | MRR@10 |    MAP |   P@10 |   P@50 |
| ------------------ | --------------------------------------: | ------: | ---------: | -----: | -----: | -----: | -----: |
| jina-reranker-v3   | jina-embeddings-v5-text-small-retrieval |  0.5792 |     0.9039 | 0.5167 | 0.5201 | 0.0798 | 0.0182 |
| bge-reranker-v2-m3 | jina-embeddings-v5-text-small-retrieval |  0.5771 |     0.9039 | 0.5125 | 0.5159 | 0.0802 | 0.0183 |
| jina-colbert-v2    | jina-embeddings-v5-text-small-retrieval |  0.5020 |     0.9039 | 0.4359 | 0.4423 | 0.0732 | 0.0180 |

### Truncación de las entradas de los reordenadores (2026-11-03)

Medición en CPU sobre 500 consultas de prueba y sus 48 638 documentos candidatos únicos (50 000 pares); detalle en `results/reranker_context/truncation.md`.

| Entrada | Mediana | P95 | P99 | Máximo | Sobre el tope anterior | Sobre 8 192 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bge-reranker-v2-m3` combinada | 109 | 268 | 397 | 1 376 | 0.29 % sobre 512 | 0.00 % |
| `jina-colbert-v2` documento | 99 | 258 | 386 | 1 363 | 2.80 % sobre 300 | 0.00 % |
| `jina-reranker-v3` documento | 112 | 292 | 436 | 1 576 | — | 0.00 % |

Las consultas tienen 25--28 tokens como máximo, así que los topes de 32 (ColBERT) y 1 024 (`jina-reranker-v3`) no truncan. El contexto máximo solo cambia la cola larga de `bge` y ColBERT; `jina-reranker-v3` ya cubría todos los documentos con 8 192.

## Fusiones (max_seq_length)

| model                         | strategy  | params   | ndcg@10 | recall@100 | mrr@10 | map    | precision@10 | precision@50 |
| ----------------------------- | --------- | -------- | ------- | ---------- | ------ | ------ | ------------ | ------------ |
| e5-large+bge-m3+jina-v5-small | mnz       |          | 0.5517  | 0.9231     | 0.4878 | 0.4929 | 0.0775       | 0.0183       |
| e5-large+bge-m3+jina-v5-small | rbc       | phi=0.95 | 0.5485  | 0.9206     | 0.4835 | 0.4884 | 0.0775       | 0.0182       |
| e5-large+bge-m3+jina-v5-small | rrf       | k=60     | 0.5450  | 0.9234     | 0.4806 | 0.4859 | 0.0770       | 0.0183       |
| e5-large+bge-m3+jina-v5-small | isr       |          | 0.5382  | 0.9230     | 0.4743 | 0.4798 | 0.0763       | 0.0183       |
| e5-large+bge-m3+jina-v5-small | bordafuse |          | 0.5414  | 0.9234     | 0.4776 | 0.4831 | 0.0764       | 0.0183       |
| e5-large+bge-m3+jina-v5-small | condorcet |          | 0.5422  | 0.8918     | 0.4791 | 0.4837 | 0.0763       | 0.0177       |

## Dos métricas primarias: decisión de tres vías y umbral práctico (2026-11-29)

La tesis decide con el intervalo $t$ pareado de $\mu_A-\mu_B$ al nivel $1-0.05/m$, con una familia por métrica primaria ($m=1$ en E1, $m=15$ en E2 y $m=3$ en E3), y un margen práctico de 0.01. Cada intervalo se clasifica en cuatro categorías: «supera», «es superado», «equivalente» dentro de $\pm0.01$ o «indeterminado» si cruza un límite. La regla sigue el marco de equivalencia de Sakai (2025); el margen se justifica con tres anclas y se analiza su sensibilidad en `results/evaluation/sensibilidad-umbral.csv`. La capa que produce estos números es `analysis/decisiones-confirmatorias.py`, que lee los CSV de `results/evaluation/` sin repetir ninguna corrida. Las tablas del apéndice se regeneran con `analysis/generar-tablas-apendice.py`.

### E1: la fusión de referencia frente a jina-v5-small

| comparación | métrica | Δ | IC 95 % | lectura |
| --- | --- | ---: | --- | --- |
| CombMNZ vs. jina-v5-small | nDCG@10 | +0.0402 | [0.0391, 0.0413] | la fusión supera |
| CombMNZ vs. jina-v5-small | Recall@100 | +0.0192 | [0.0183, 0.0202] | la fusión supera |

Las otras cinco fusiones frente a jina-v5-small son descriptivas: en nDCG@10 van de +0.0268 (ISR) a +0.0402 (CombMNZ); en Recall@100, de −0.0120 (Condorcet) a +0.0195 (RRF y BordaFuse). En consultas con un solo relevante, la fusión recupera el documento en 5 092 consultas en las que jina-v5-small no lo recupera y lo pierde en 1 901: un saldo de 3 191.

### E2: los seis algoritmos sobre los tres modelos densos

En nDCG@10, CombMNZ supera a ISR (Δ = +0.01346, IC al 99.67 % [+0.01244, +0.01448]); once pares son equivalentes dentro de ±0.01 y tres quedan indeterminados: CombMNZ–Condorcet (0.00952, [0.00859, 0.01046]), CombMNZ–BordaFuse (0.01030, [0.00951, 0.01109]) y RBC–ISR (0.01029, [0.00928, 0.01130]). En Recall@100, los cinco algoritmos distintos de Condorcet son equivalentes entre sí, y todos superan a Condorcet (diferencias de 0.02873 a 0.03155). El detalle de los 15 pares está en `results/evaluation/decisiones.csv`, en `clasificacion-tres-vias.csv` y en la tabla A.5 del apéndice.

### E3: la fusión frente a los reordenadores

| comparación | métrica | Δ | IC 98.33 % | lectura |
| --- | --- | ---: | --- | --- |
| Fusión vs. bge-reranker-v2-m3 | nDCG@10 | −0.0254 | [−0.0270, −0.0237] | supera el reordenador |
| Fusión vs. jina-reranker-v3 | nDCG@10 | −0.0275 | [−0.0291, −0.0259] | supera el reordenador |
| Fusión vs. jina-colbert-v2 | nDCG@10 | +0.0497 | [0.0479, 0.0515] | supera la fusión |
| Fusión vs. los tres | Recall@100 | +0.0192 | [0.0180, 0.0204] | supera la fusión |

Los tres reordenadores tienen Recall@100 = 0.9039, el de su lista de entrada; la ventaja de cobertura de la fusión es estructural.

### Verificación con la prueba de permutación

La prueba de permutación pareada ($B=10\,000$) coincide con la prueba $t$ en las 38 comparaciones confirmatorias al nivel $0.05/m$; el detalle está en `results/evaluation/permutacion.csv` y en la tabla A.7. La permutación verifica la hipótesis de ausencia de diferencia; la equivalencia se lee del intervalo simultáneo.

### Sensibilidad al umbral

La clasificación de las 38 comparaciones para márgenes de 0.005 a 0.05 está en `results/evaluation/sensibilidad-umbral.csv` y en la tabla A.8. Al 0.02, la superioridad de E2 en nDCG@10 desaparece y las cuatro superioridades de Recall@100 de E1/E3 quedan indeterminadas; al 0.005 aparecen diecisiete superioridades. El margen de 0.01 es el primario.

### Conteos de los análisis descriptivos

- P3: ganancias negativas con CombMNZ, RBC, RRF e ISR: 23, 23, 42 y 27 de 57.
- P4: añadir BM25 sube Recall@100 en 27 de los 31 pares y baja nDCG@10 en 30.
- P5: el Recall@100 de BM25 (0.572457) y el de splade-v3 (0.572471) coinciden al redondear en 0.5725, pero no son idénticos.
- P6: véase E1.

## Etapa B: BordaFuse por combinación

| # | Combinación | Modelos | Tiempo (s) | nDCG@10 | Recall@100 | Estado |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| B1 | e5-large+bge-m3+jina-v5-small | 3 | 595.0 | 0.5414 | 0.9234 | completa |
| B2 | bm25+splade-v3+qwen3-0.6b+e5-large+bge-m3+jina-v5-small | 6 | 1 519 (hasta el OOM) | — | — | OOM, sin resultado |
| B3 | splade-v3+qwen3-0.6b+e5-large+bge-m3+jina-v5-small | 5 | 1 259.8 | 0.4962 | 0.9237 | completa |
| B4 | splade-v3+e5-large+jina-v5-small | 3 | 651.2 | 0.4658 | 0.9119 | completa |
| B5 | splade-v3+jina-v5-small | 2 | 394.1 | 0.3858 | 0.8904 | completa |
| B6 | qwen3-0.6b+e5-large+bge-m3+jina-v5-small | 4 | 846.5 | 0.5363 | 0.9228 | completa |

B2 con los cuatro algoritmos rápidos sí terminó (CombMNZ 0.5277, RBC 0.5309, ISR 0.5234 y RRF 0.4985 de nDCG@10), así que la inviabilidad es específica de BordaFuse con seis listas, no de la combinación de seis modelos. La combinación completa tampoco mejora el nDCG@10 de B1 con esos algoritmos.

## Evaluación exhaustiva con cuatro algoritmos (57 subconjuntos)

La etapa A se completó con los cuatro algoritmos rápidos: 228 fusiones (57 subconjuntos × 4) en `results/fuse_sweep/results.csv`. Los tiempos medidos fueron 2.35 h para CombMNZ, 2.50 h para RBC, 2.55 h para RRF y 2.83 h para ISR.

**El mejor subconjunto es el mismo en los cuatro algoritmos:** `e5-large+bge-m3+jina-v5-small`.

| Algoritmo | Mejor subconjunto | nDCG@10 | Recall@100 | Media tam. 3 | Media tam. 6 |
| --- | --- | ---: | ---: | ---: | ---: |
| CombMNZ | `e5+bge-m3+jina` | 0.5517 | 0.9231 | 0.4843 | 0.5277 |
| RBC (φ=0.95) | `e5+bge-m3+jina` | 0.5485 | 0.9206 | 0.4825 | 0.5309 |
| RRF (k=60) | `e5+bge-m3+jina` | 0.5450 | 0.9234 | 0.4563 | 0.4985 |
| ISR | `e5+bge-m3+jina` | 0.5382 | 0.9230 | 0.4805 | 0.5234 |

La media por tamaño crece con el número de modelos en los cuatro algoritmos, pero el máximo global está en un trío: añadir más listas sube el promedio y baja el máximo. CombMNZ y RBC son casi intercambiables (0.5517 frente a 0.5485); RRF es el más débil en las combinaciones pequeñas y el más fuerte en recall; ISR queda entre ambos.

Los valores de la tabla anterior de este documento (CombMNZ y RBC) siguen siendo válidos; esta sección añade la comparación entre algoritmos.

## Fusiones exhaustivas (57 subconjuntos, longitudes nativas)

Barrido completo con CombMNZ y RBC $\varphi = 0.95$. El CSV completo está en `results/fuse_sweep/results.csv`.

### Mejores por nDCG@10

| Combinación | Estrategia | nDCG@10 | Recall@100 |
| --- | --- | ---: | ---: |
| e5-large+bge-m3+jina-v5-small | combmnz | 0.5517 | 0.9231 |
| e5-large+bge-m3+jina-v5-small | rbc | 0.5485 | 0.9206 |
| qwen3-0.6b+e5-large+bge-m3+jina-v5-small | combmnz | 0.5482 | 0.9228 |
| qwen3-0.6b+e5-large+bge-m3+jina-v5-small | rbc | 0.5462 | 0.9193 |
| bge-m3+jina-v5-small | combmnz | 0.5445 | 0.9184 |
| splade-v3+qwen3-0.6b+e5-large+bge-m3+jina-v5-small | combmnz | 0.5400 | 0.9225 |
| splade-v3+qwen3-0.6b+e5-large+bge-m3+jina-v5-small | rbc | 0.5396 | 0.9157 |
| bge-m3+jina-v5-small | rbc | 0.5388 | 0.9177 |
| splade-v3+e5-large+bge-m3+jina-v5-small | combmnz | 0.5382 | 0.9217 |
| qwen3-0.6b+bge-m3+jina-v5-small | combmnz | 0.5379 | 0.9164 |

### Mejores por Recall@100

| Combinación | Estrategia | nDCG@10 | Recall@100 |
| --- | --- | ---: | ---: |
| bm25+qwen3-0.6b+e5-large+bge-m3+jina-v5-small | combmnz | 0.5372 | 0.9269 |
| bm25+e5-large+bge-m3+jina-v5-small | combmnz | 0.5339 | 0.9259 |
| bm25+splade-v3+qwen3-0.6b+e5-large+bge-m3+jina-v5-small | combmnz | 0.5277 | 0.9256 |
| bm25+splade-v3+e5-large+bge-m3+jina-v5-small | combmnz | 0.5208 | 0.9241 |
| e5-large+bge-m3+jina-v5-small | combmnz | 0.5517 | 0.9231 |

## RBO entre modelos de primera etapa (p = 0.95, top-100)

Promedio sobre las consultas de prueba. Los pares con BM25 usan 169 963 consultas (BM25 no recupera 92). Calculado con `ranked-overlap` 0.1.0 (MIT), que implementa la ecuación de Webber et al. (2010).

| Modelo A | Modelo B | RBO |
| --- | --- | ---: |
| bm25 | splade-v3 | 0.1704 |
| bm25 | qwen3-0.6b | 0.1740 |
| bm25 | e5-large | 0.1617 |
| bm25 | bge-m3 | 0.1598 |
| bm25 | jina-v5-small | 0.1721 |
| splade-v3 | qwen3-0.6b | 0.1718 |
| splade-v3 | e5-large | 0.1515 |
| splade-v3 | bge-m3 | 0.1668 |
| splade-v3 | jina-v5-small | 0.1777 |
| qwen3-0.6b | e5-large | 0.3804 |
| qwen3-0.6b | bge-m3 | 0.3905 |
| qwen3-0.6b | jina-v5-small | 0.4849 |
| e5-large | bge-m3 | 0.4118 |
| e5-large | jina-v5-small | 0.4081 |
| bge-m3 | jina-v5-small | 0.4176 |

## E5: RBO y ganancia

La ganancia se mide como nDCG@10 de la fusión menos nDCG@10 del mejor miembro; la complementariedad de una combinación es el promedio de los RBO de sus pares. Se calcula para los cuatro algoritmos de la evaluación exhaustiva, sobre las 57 combinaciones de la etapa A:

| Algoritmo | nDCG@10: Pearson (IC 95 %) | nDCG@10: Spearman | Recall@100: Pearson (IC 95 %) | Recall@100: Spearman |
| --- | --- | ---: | --- | ---: |
| CombMNZ | 0.678 (0.521–0.808) | 0.716 | 0.253 (−0.025–0.553) | 0.360 |
| RBC (φ=0.95) | 0.661 (0.504–0.789) | 0.689 | 0.311 (0.028–0.623) | 0.434 |
| RRF (k=60) | 0.749 (0.586–0.874) | 0.764 | 0.258 (−0.019–0.547) | 0.360 |
| ISR | 0.681 (0.537–0.799) | 0.710 | 0.280 (−0.002–0.583) | 0.393 |

En el subconjunto de tres o más modelos (42 combinaciones), la correlación con nDCG@10 se mantiene en los cuatro: 0.682, 0.661, 0.778 y 0.676.

La relación con nDCG@10 es **positiva y estable**: el intervalo al 95 % queda entero por encima de 0.5 en los cuatro algoritmos, con un rango de 0.66 a 0.75. La conclusión no depende de haber elegido CombMNZ; RRF es el que muestra la asociación más fuerte y RBC la más débil, pero la diferencia entre ambos es menor que el ancho de sus intervalos.

Con Recall@100 la relación es **débil y no concluyente**: 0.25–0.31, y solo RBC excluye el cero por poco (0.028). La complementariedad explica la ganancia en la métrica primaria, no en el recall.

La lectura sustantiva no cambia: las combinaciones con RBO alto —los tríos y cuartetos densos— son las que más mejoran sobre su mejor miembro. La complementariedad léxico-semántica por sí sola no explica la ganancia; los pares mixtos tienen RBO bajo y no siempre superan a su mejor miembro denso.

Archivos: `results/e5/summary_all.md` y `summary_all.json` (tabla comparativa), `rbo_gain_{combmnz,rbc,rrf,isr}.csv` y `summary_{rbc,rrf,isr}.json`, más `rbo_gain.csv` y `summary.json` de CombMNZ.

## E4: líneas base

La tabla descriptiva está en `results/e4/baselines.md`: la mejor fusión (0.5517 / 0.9231) supera a `text-embedding-3-large` (0.476 / 0.916); el mejor reranker (0.5792 / 0.9039) la supera en nDCG@10 pero no en Recall@100.

## E3: eficiencia de la segunda etapa

Banco controlado de 500 consultas de prueba, tres repeticiones y orden intercalado, con los runs de contexto máximo (2026-11-08). La latencia se midió con lote 1 en una sola GPU y el throughput con lote 1 y 32. La fusión corre en CPU con un hilo; los rerankers, en `cuda:0`. Los tiempos excluyen la carga de modelos, la carga del corpus y la primera etapa; la evaluación de métricas queda fuera del cronómetro. Los valores son la mediana de las tres repeticiones; los intervalos son un *bootstrap* de 10 000 remuestras sobre las consultas.

| Sistema | Mediana (ms) | P95 (ms) | Razón mediana | IC 95 % | Razón P95 | Throughput b1 rel. | Throughput b32 rel. | VRAM pico (MiB) | RSS pico (MiB) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Fusión B1 (CombMNZ) | 1.875 | 2.069 | 1.000 | [1.000, 1.000] | 1.000 | 1.000 | 1.000 | — | 8 353 |
| `bge-reranker-v2-m3` | 2 280.052 | 3 991.581 | 1 216.300 | [1 193.458, 1 249.642] | 1 929.276 | 0.0012 | 0.0237 | 5 560 | 9 400 |
| `jina-reranker-v3` | 792.687 | 1 334.413 | 422.861 | [408.945, 435.104] | 644.970 | 0.0034 | 0.0253 | 3 153 | 8 377 |
| `jina-colbert-v2` | 846.922 | 1 537.167 | 451.151 | [439.471, 464.807] | 743.366 | 0.0032 | 0.0233 | 5 709 | 8 292 |

En la **segunda etapa**, la fusión es **dos o tres órdenes de magnitud más barata** que los rerankers. La mediana de latencia pasa de 1.9 ms a 0.79–2.28 s; los cross-encoders son 1 216 y 423 veces más lentos, y `jina-colbert-v2`, 451 veces. Con lote 32 la brecha se reduce a 40–43 veces, pero no desaparece. La ganancia de nDCG@10 de los cross-encoders (+0.025 a +0.028) se paga con ese costo; `jina-colbert-v2` queda por debajo de la fusión (0.5020) y es más costoso que `jina-reranker-v3` a contexto máximo.

**Alcance del costo.** Estas razones son de la **segunda etapa**: suponen las listas de candidatos ya calculadas. La fusión necesita tres recuperadores de primera etapa (`e5-large`, `bge-m3` y `jina-v5-small`) y los rerankers solo uno (`jina-v5-small`). La codificación de los tres se midió aparte (sección siguiente): **57.53 ms/consulta con lote 1** y **2.41 ms/consulta con lote 32**; de ellos, **27.96 ms** y **1.28 ms** corresponden a los dos recuperadores extra de la fusión. Es una cota inferior: no incluye la búsqueda en los índices ni el costo de mantener tres índices. Sumando la codificación total, la fusión queda en **~59.4 ms** (lote 1) o **~23.8 ms** (lote 32), frente a 847–2 280 ms de los rerankers. La ventaja relativa baja de 1 216× a **~39×** frente a `bge-reranker-v2-m3`, **~14×** frente a `jina-reranker-v3` y **~15×** frente a `jina-colbert-v2` (lote 1); con lote 32, a ~42×, ~40× y ~43×. La ventaja se reduce, pero no desaparece.

La razón de throughput del lote 1 no coincide exactamente con la inversa de la razón de latencia mediana porque el throughput usa la media de las latencias y es más sensible a valores atípicos. Por eso la comparación principal es la mediana y el p95; el throughput se reporta como complemento. La memoria también importa: `bge-reranker-v2-m3` reserva 5 832 MiB de VRAM y la fusión de seis listas con BordaFuse no cabe en 125 GiB (B2), mientras que B3, con cinco, queda al límite.

Archivos: `results/efficiency/summary.csv`, `summary.json`, `summary.md`, `raw/` y `metadata/`; log en `logs/efficiency_maxctx_run.log`. La corrida anterior (512/300) quedó archivada en `results/efficiency/prev_context512_300/`.

## E3: primera etapa (codificación de consultas)

La diferencia de primera etapa entre las dos rutas son los dos recuperadores extra de la fusión: `e5-large` y `bge-m3`. `jina-v5-small` es común y se cancela. Medimos la codificación de consultas sobre las mismas 500 consultas, con una GPU, lote 1 y lote 32.

| Modelo | Mediana b1 (ms) | P95 b1 (ms) | QPS b1 | QPS b32 | RSS pico (MiB) | VRAM pico (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `e5-large` | 14.649 | 15.965 | 67.27 | 1 436.70 | 2 358 | 1 113 |
| `bge-m3` | 13.306 | 14.813 | 73.93 | 1 700.67 | 4 077 | 1 111 |
| `jina-v5-small` | 29.574 | 31.774 | 33.40 | 890.70 | 2 209 | 1 275 |

Costo adicional de los dos recuperadores extra (e5 + bge): **27.96 ms/consulta en lote 1** y **1.28 ms/consulta en lote 32**. Codificación total de la primera etapa (e5 + bge + jina): **57.53 ms/consulta en lote 1** y **2.41 ms/consulta en lote 32**.

Es una **cota inferior** de la primera etapa: no incluye la búsqueda en los índices ni el costo de almacenar y mantener tres índices. Con esa cota, el costo de la fusión queda en ~59.4 ms/consulta (lote 1) o ~23.8 ms (lote 32) frente a 847–2 280 ms de los rerankers. La ventaja relativa baja de 1 216× a ~39× en el caso más desfavorable, pero sigue siendo de varias veces. Para el costo total habría que medir la búsqueda en los índices; no está incluida.

Archivos: `results/first_stage/summary.csv`, `summary.json`, `summary.md`, `e5.json`, `bge.json`, `jina.json`, `e5_batch1.csv`, `bge_batch1.csv`, `jina_batch1.csv`; log en `logs/first_stage.log`.

## E3: codificación de documentos e índices

Medimos la codificación de **20 000 documentos** en una muestra estratificada por deciles de longitud (2 000 por decil), con la configuración de producción de cada modelo: bandas de longitud, lote y prompts, en una GPU, tras 1 000 documentos de calentamiento y con tres repeticiones. La secuencia usada fue 512 para `e5-large` y 2 048 para `bge-m3` y `jina-v5-small`; el máximo de la muestra es 696 palabras y el del corpus, 9 757, así que los últimos segmentos usarían bandas más largas y estas horas son una cota inferior.

| Modelo | Secuencia | Lote | docs/s | IC 95 % | Horas a 14 M | VRAM pico (MiB) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `e5-large` | 512 | 128 | 615.0 | [554.8, 684.4] | 6.35 | 2 519 |
| `bge-m3` | 2 048 | 32 | 560.4 | [514.3, 601.9] | 6.96 | 2 629 |
| `jina-v5-small` | 2 048 | 32 | 213.8 | [197.4, 229.4] | 18.25 | 9 957 |

La ruta de un modelo (`jina-v5-small`) tarda **18.25 h** y su índice ocupa **53.59 GiB**; la de tres modelos tarda **31.56 h** y ocupa **160.76 GiB**. El costo adicional de `e5-large` + `bge-m3` es **13.31 h** y **107.18 GiB**. El espacio medido coincide con el cálculo: 4 096 bytes por vector (1 024 dimensiones en float32) y una sobrecarga de 45 bytes en un índice de 20 000 vectores.

La codificación de consultas de esta misma sesión dio 14.80 ms (`e5-large`), 13.19 ms (`bge-m3`) y 30.31 ms (`jina-v5-small`) en lote 1; la ruta de un modelo queda en 30.31 ms y la de tres en 58.30 ms. En lote 32 son 1.09 y 2.19 ms por consulta. Son valores compatibles con la medición anterior de `results/first_stage/`; la diferencia es de 1–3 %.

La codificación de documentos es un costo **fuera de línea**: no se suma al costo por consulta. La medición se hizo en una GPU; la producción usó dos, pero no medimos el escalamiento a dos GPU.

Archivos: `results/encoding_cost/summary.{json,csv,md}`, `sample.json`, `docs/`, `query/`, `index/` y `raw/`; logs en `logs/encoding_cost.log` y `logs/encoding_cost_auto.log`.

## Índices y almacenamiento

Los 8 353 MiB de RSS de la fusión son los tres *runs* cargados, no los índices. El corpus tiene 14 047 759 documentos y los tres modelos densos producen vectores de 1 024 dimensiones; con `faiss.IndexFlatIP`:

| Representación | Un índice | Tres índices |
| --- | ---: | ---: |
| `float32` (CPU/disco) | 53.59 GiB | 160.76 GiB |
| `float16` (GPU, sharded) | 26.79 GiB | 80.38 GiB |
| `int8` (cuantización, no usada) | 13.40 GiB | 40.19 GiB |

La fusión necesita los tres índices: 160.8 GiB no caben en 125 GiB de RAM, y 80.4 GiB no caben en 48 GiB de las dos A5000. Un solo índice (53.6 GiB en RAM o 26.8 GiB en GPU, 13.4 por GPU) sí cabe: la ruta del reranker es viable en este servidor; la fusión con índices planos, no. El disco sí alcanza (399 GB libres; 172.6 GB de índices), pero el límite es la memoria de trabajo.

### Medición con índices proxy

Se construyeron tres índices `IndexFlatIP` sintéticos de $N$ documentos y 1 024 dimensiones, copiados a las dos GPU con `shard=True` y `useFloat16=True`, y se muestreó la memoria cada segundo. La columna útil es la de **nuestro proceso** (`nvidia-smi --query-compute-apps` filtrado por PID): `torch.cuda.memory_reserved` marca 0 en todas las fases porque FAISS usa su propio asignador y es invisible para PyTorch.

| $N$ | Tras índice 1 | Tras índice 2 | Tras índice 3 | Por GPU (3 índices) | Total (2 GPU) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 M | 3 708 MiB | 7 210 MiB | 10 714 MiB | 10.5 GiB | 20.9 GiB |
| 4 M | 5 666 MiB | 11 126 MiB | 16 592 MiB | 16.2 GiB | 32.4 GiB |

El incremento por índice y por GPU se ajusta a

$$
M(N) \approx 1\,543 + 980 \cdot N_{\text{millones}} \ \text{MiB},
$$

donde 980 MiB por millón coincide con el tamaño teórico de la mitad `float16` de los vectores (976.6 MiB) y los 1 543 MiB fijos son compatibles con el búfer temporal de FAISS (~1.5 GiB por dispositivo). A 14 M la fórmula da **15 263 MiB por índice y por GPU**, es decir **44.7 GiB por GPU** y **89.4 GiB en total**: más que los 24 GiB de una tarjeta y más que los 48 GiB de las dos.

RSS del proceso durante la construcción: 20.9–22.0 GiB con 2 M y 33.2–34.0 GiB con 4 M; durante la búsqueda baja a 10.5–10.6 GiB. La memoria de los índices en GPU **no se libera entre construcciones** (3 708 → 7 210 → 10 714), que es el supuesto del argumento de viabilidad.

Archivos: `results/scaled_efficiency/memtrace_{2000000,4000000}.csv`, `scale_{2000000,4000000}.json`; log en `logs/scaled_efficiency.log`.

### Comparación de cómputo de extremo a extremo (extrapolada a 14 M)

Sumando los componentes medidos por separado y extrapolando la búsqueda con el ajuste lineal, el costo por consulta a 14 M en lote 1 sería:

| Ruta | Codificación | Búsqueda | Segunda etapa | Total | Razón frente a F3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| F3 (tres índices + fusión) | 57.5 ms | 125.7 ms | 8.2 ms | **191.4 ms** | 1.00 |
| `bge-reranker-v2-m3` | 29.6 ms | 41.9 ms | 2 280.1 ms | 2 351.6 ms | 12.3× |
| `jina-reranker-v3` | 29.6 ms | 41.9 ms | 792.7 ms | 864.2 ms | 4.5× |
| `jina-colbert-v2` | 29.6 ms | 41.9 ms | 846.9 ms | 918.4 ms | 4.8× |

La ventaja de la fusión baja a **4.5–12.3×** cuando se incluye la búsqueda, porque a 14 M la búsqueda en tres índices (125.7 ms) pesa más que la fusión misma (8.2 ms). Es una **extrapolación** de componentes medidos: la codificación es real a 14 M, el reranker es real, y la búsqueda viene del ajuste lineal de 2 M y 4 M. No hay una ejecución a 14 M con tres índices porque no caben.

Con esto, la conclusión del experimento 3 queda en dos planos: la fusión es **4.5–12.3× más barata en cómputo** por consulta, y **no es desplegable** en este servidor con índices planos (44.7 GiB por GPU frente a 24). El reranker es más caro pero cabe.

Una variante comprimida (SQ8, IVF-PQ) requeriría reconstruir los índices y repetir la evaluación; no se puede extrapolar.

## Límites de recursos de la etapa B

La etapa B se ejecutó en el servidor del IIMAS (125 GiB de RAM, sin swap). B2 —BordaFuse sobre los seis modelos— no terminó: el RSS muestreado llegó a 123 196 256 kB (117.5 GiB) y el 2026-10-20, a las 21:54:29, el cgroup de la sesión registró `oom_kill=1`. El proceso desapareció a las 21:59:40 con código de salida 137 y sin traza de Python. La memoria disponible llegó a 0 kB y el servidor dejó de responder por varios minutos. El pico es una cota inferior: el muestreo era cada 15 s.

Las configuraciones que sí terminaron fueron B1, B3, B4, B5 y B6. B6 (cuatro modelos) tardó 846.5 s; B3 (cinco modelos) tardó 1 259.8 s y alcanzó un RSS de 105 018 624 kB (100.2 GiB), con 19.4 GB de memoria disponible en el pico; B1, B4 y B5 (tres, tres y dos modelos) tardaron 595.0 s, 651.2 s y 394.1 s. El contraste es nítido: con BordaFuse, cinco modelos caben con poco margen y seis no caben. El costo de BordaFuse no es lineal con el número de listas y la combinación completa no es viable en este servidor; no se imputa el resultado de B2.

Condorcet B1 (tres modelos) terminó en 6 567 s (1.82 h) con 0.5422 de nDCG@10 y 0.8918 de Recall@100. No se ejecutó en combinaciones mayores. No hay una medición de OOM para Condorcet: se descarta como alternativa práctica por el tiempo observado y por su menor recall, no por una falla de memoria comprobada.

Evidencia: `logs/fuse_stage_b_b2_oom_watch.log`, `logs/fuse_stage_b_b2_rss.log`, `logs/fuse_stage_b_b2_memory.log`, `logs/fuse_stage_b_b3_oom_watch.log`, `logs/fuse_stage_b_b3_rss.log`, `logs/fuse_stage_b_b3_memory.log` y `logs/run_b2_b3.log`. En el monitor de B3, `oom_kill=1` es el contador heredado de B2 y no aumentó durante B3.
