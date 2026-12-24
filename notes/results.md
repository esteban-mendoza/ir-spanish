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

La tesis decide con el intervalo $t$ pareado de $\mu_A-\mu_B$ al nivel $1-0.05/m$, con una familia por experimento en las dos métricas primarias ($m=2$ en E1, $m=30$ en E2 y $m=6$ en E3), y un margen práctico de 0.01. Cada intervalo se clasifica en cuatro categorías: «supera», «es superado», «equivalente» dentro de $\pm0.01$ o «indeterminado» si cruza un límite. La regla sigue el marco de equivalencia de Sakai (2025); el margen se justifica con tres anclas y se analiza su sensibilidad en `results/evaluation/sensibilidad-umbral.csv`. La capa que produce estos números es `analysis/decisiones-confirmatorias.py`, que lee los CSV de `results/evaluation/` sin repetir ninguna corrida. Las tablas del apéndice se regeneran con `analysis/generar-tablas-apendice.py`.

### E1: la fusión de referencia frente a jina-v5-small

| comparación | métrica | Δ | IC 97.5 % | lectura |
| --- | --- | ---: | --- | --- |
| CombMNZ vs. jina-v5-small | nDCG@10 | +0.0402 | [0.0390, 0.0415] | la fusión supera |
| CombMNZ vs. jina-v5-small | Recall@100 | +0.0192 | [0.0181, 0.0203] | la fusión supera |

Las otras cinco fusiones frente a jina-v5-small son descriptivas: en nDCG@10 van de +0.0268 (ISR) a +0.0402 (CombMNZ); en Recall@100, de −0.0120 (Condorcet) a +0.0195 (RRF y BordaFuse). En consultas con un solo relevante, la fusión recupera el documento en 5 092 consultas en las que jina-v5-small no lo recupera y lo pierde en 1 901: un saldo de 3 191.

### E2: los seis algoritmos sobre los tres modelos densos

En nDCG@10, CombMNZ supera a ISR (Δ = +0.01346, IC al 99.83 % [+0.01237, +0.01455]); once pares son equivalentes dentro de ±0.01 y tres quedan indeterminados: CombMNZ–Condorcet (0.00952, [0.00852, 0.01052]), CombMNZ–BordaFuse (0.01030, [0.00946, 0.01115]) y RBC–ISR (0.01029, [0.00921, 0.01137]). En Recall@100, los cinco algoritmos distintos de Condorcet son equivalentes entre sí, y todos superan a Condorcet (diferencias de 0.02873 a 0.03155). El detalle de los 15 pares está en `results/evaluation/decisiones.csv`, en `clasificacion-tres-vias.csv` y en la tabla A.6 del apéndice.

### E3: la fusión frente a los reordenadores

| comparación | métrica | Δ | IC 99.17 % | lectura |
| --- | --- | ---: | --- | --- |
| Fusión vs. bge-reranker-v2-m3 | nDCG@10 | −0.0254 | [−0.0272, −0.0236] | supera el reordenador |
| Fusión vs. jina-reranker-v3 | nDCG@10 | −0.0275 | [−0.0293, −0.0258] | supera el reordenador |
| Fusión vs. jina-colbert-v2 | nDCG@10 | +0.0497 | [0.0477, 0.0517] | supera la fusión |
| Fusión vs. los tres | Recall@100 | +0.0192 | [0.0179, 0.0205] | supera la fusión |

Los tres reordenadores tienen Recall@100 = 0.9039, el de su lista de entrada; la ventaja de cobertura de la fusión es estructural.

### Sensibilidad al umbral

La clasificación de las 38 comparaciones para márgenes de 0.005 a 0.05 está en `results/evaluation/sensibilidad-umbral.csv` y en la tabla A.7. Al 0.02, la superioridad de E2 en nDCG@10 pasa a equivalencia y las cuatro superioridades de Recall@100 de E1/E3 quedan indeterminadas; al 0.005 aparecen diecisiete superioridades. El margen de 0.01 es el primario.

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

## E3: primera etapa (codificación de consultas)

La corrida del 2026-12-23 al 24 usó una muestra fija y común de **3200 consultas de prueba**, más 50 de calentamiento (`results/efficiency/queries.csv` y `queries.json`). Las 3200 consultas forman 100 lotes completos de 32. La muestra se extrajo de las 170 055 consultas con listas en los tres recuperadores de la fusión y en el de candidatos para los reordenadores.

La codificación se midió una vez por modelo en una GPU, con lote 1 y con lotes de 32. El cronómetro rodea la llamada completa, incluye los prefijos y la construcción de lotes, y excluye la carga del modelo. Con lote 1 se reportan P50 y P95 de las 3200 latencias individuales. Con lotes de 32 se reportan P50 y P95 de las 100 medias por consulta derivadas de las latencias de lote; no son percentiles de consultas individuales. Las rutas `e5+bge` y `tres modelos` suman las latencias de los mismos IDs o de los mismos lotes, pero no son una medición conjunta en un solo proceso.

| Ruta | P50 b1 (ms/consulta) | P95 b1 (ms/consulta) | P50 de medias de lote b32 (ms/consulta) | P95 de medias de lote b32 (ms/consulta) |
| --- | ---: | ---: | ---: | ---: |
| `e5-large-instruct` | 14.769 | 14.954 | 0.670 | 0.732 |
| `bge-m3` | 13.515 | 13.733 | 0.571 | 0.592 |
| `jina-v5-small` | 30.953 | 31.215 | 1.110 | 1.143 |
| `e5-large-instruct` + `bge-m3` | 28.294 | 28.629 | 1.239 | 1.297 |
| Tres modelos | 59.269 | 59.753 | 2.355 | 2.429 |

La ruta de tres modelos costó en media **59.365 ms/consulta** con lote 1 y **2.353 ms/consulta** con lote 32. El P95 sigue de cerca al P50 porque la distribución es estrecha; los atípicos del lote 1 se recogen en la media y en los QPS, disponibles en `summary.json`.

Archivos: `results/first_stage/summary.{csv,json,md}`, `e5.json`, `bge.json`, `jina.json`, `{e5,bge,jina}_batch1.csv` y `{e5,bge,jina}_batch32.csv`.

## E3: primera etapa (búsqueda)

La búsqueda se midió sobre los índices planos sintéticos de 2 y 4 millones de vectores de 1 024 dimensiones, con las mismas 3200 consultas y un vector fijo por consulta. Se separó del costo de fusión y se midieron uno y tres índices. El cronómetro solo cubre la búsqueda. Hay tres repeticiones por escala y cada estadístico es la mediana de las tres; con lotes de 32 se usan las 100 medias por consulta derivadas de las latencias de lote.

Los valores a 14 millones se obtienen extrapolando por separado cada estadístico con una recta ajustada a las medianas de 2 y 4 millones:

| Lote | Índices | P50 (ms/consulta) | P95 (ms/consulta) |
| --- | ---: | ---: | ---: |
| 1 | Uno | 42.956 | 43.794 |
| 1 | Tres | 127.571 | 130.103 |
| 32 | Uno | 2.281 | 2.328 |
| 32 | Tres | 6.792 | 6.954 |

Archivos: `results/search_latency/summary.{json,md}`, `scale_{2000000,4000000}.json` y los CSV crudos por escala, repetición, lote y número de índices.

## E3: segunda etapa (fusión y reordenamiento)

Se midieron la fusión y los tres reordenadores con las mismas 3200 consultas, con las listas de candidatos ya calculadas. La fusión corre en CPU con un hilo y los reordenadores en `cuda:0`. Cada trabajador midió un solo tamaño de lote en su propio proceso, con 50 consultas de calentamiento, tres repeticiones y orden intercalado.

La latencia es el tiempo de pared de la llamada completa en el worker, con sincronización de GPU: incluye la preparación de pares o documentos, la inferencia y el ordenamiento. Excluye la carga de modelos y datos, la primera etapa y la evaluación. El QPS usa el ciclo completo, incluidos los intervalos entre llamadas. El **P50 y el P95 del lote 1** son los de las 3200 latencias por consulta; los del **lote 32** son los de las 100 medias por consulta de cada repetición. En los dos casos se resume con la mediana de las tres repeticiones.

| Sistema | P50 b1 (ms/consulta) | P95 b1 (ms/consulta) | P50 de medias de lote b32 (ms/consulta) | P95 de medias de lote b32 (ms/consulta) |
| --- | ---: | ---: | ---: | ---: |
| Fusión B1 (CombMNZ) | 1.895 | 2.101 | 1.879 | 1.932 |
| `bge-reranker-v2-m3` | 2 185.874 | 3 943.750 | 886.640 | 950.771 |
| `jina-reranker-v3` | 771.985 | 1 362.679 | 818.322 | 910.429 |
| `jina-colbert-v2` | 820.361 | 1 526.200 | 889.514 | 986.510 |

La fusión procesó entre **394 y 1 117 veces más consultas por segundo** que los reordenadores con lote 1 y entre **397 y 427 veces más** con lote 32. `bge-reranker-v2-m3` es el único que agrupa consultas en una misma inferencia con lote 32; la fusión, `jina-reranker-v3` y `jina-colbert-v2` agrupan las solicitudes pero procesan cada consulta por separado. Por eso los percentiles de lote 32 de esos tres sistemas describen una agrupación externa, no un batching de inferencia.

Las razones de P50 reordenador/fusión, recalculadas con el remuestreo de consultas dentro de cada repetición, son 1 153.4 para `bge-reranker-v2-m3` con IC 95 % [1 137.2, 1 180.3], 407.3 para `jina-reranker-v3` con [403.6, 410.8] y 432.9 para `jina-colbert-v2` con [428.9, 437.0]. Las razones de P95 son 1 877.5, 649.3 y 726.6, y la fusión procesa 425.5, 397.1 y 426.9 veces más consultas por segundo con lote 32. Archivos: `results/efficiency/stage_comparisons.{json,md}`.

La memoria se midió en procesos separados para lote 1 y lote 32. La base se toma después de cargar los insumos y las consultas de calentamiento y es la mediana de las tres repeticiones; el pico es el máximo. El RSS incluye modelos, datos y el banco de prueba, no los índices; el incremento activo es casi nulo porque el calentamiento ya reserva el espacio. La VRAM distingue memoria asignada y reservada.

| Sistema | Lote | RSS base (MiB) | RSS pico (MiB) | VRAM asignada base (MiB) | VRAM asignada pico (MiB) | VRAM reservada pico (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fusión B1 | 1 | 6 960.8 | 6 969.5 | — | — | — |
| Fusión B1 | 32 | 6 974.2 | 6 974.3 | — | — | — |
| `bge-reranker-v2-m3` | 1 | 7 973.1 | 7 974.1 | 2 175.1 | 5 732.7 | 20 786 |
| `bge-reranker-v2-m3` | 32 | 7 965.2 | 7 979.9 | 2 175.1 | 6 190.8 | 23 326 |
| `jina-reranker-v3` | 1 | 7 985.1 | 7 995.1 | 1 146.5 | 3 476.3 | 5 704 |
| `jina-reranker-v3` | 32 | 7 962.7 | 7 992.3 | 1 146.5 | 3 476.3 | 5 704 |
| `jina-colbert-v2` | 1 | 7 982.3 | 7 985.8 | 1 078.7 | 6 288.7 | 9 152 |
| `jina-colbert-v2` | 32 | 7 972.4 | 7 973.4 | 1 078.7 | 6 288.7 | 9 152 |

El pico reservado de `bge-reranker-v2-m3` con lote 32 llega a 23 326 MiB, cerca de los 24 564 MiB de la GPU. La memoria de los índices es un componente distinto y no se incluye en estas cifras.

Archivos: `results/efficiency/summary.{csv,json,md}`, `batch{1,32}/raw/` y `batch{1,32}/metadata/`. La validación de cobertura y conteos está en `logs/cost_3200_validate.log`.

## E3: ensamblado de listas

El ensamblado convierte los top-100 de búsqueda en la lista de candidatos del reordenador (un índice) o en las tres listas de la fusión (tres índices). El cronómetro excluye la búsqueda y la segunda etapa. Se midió con las mismas 3200 consultas y vectores, en 2 y 4 millones, con tres repeticiones y con lotes de 1 y 32. Con 4 millones, el P50/P95 es 0.049/0.120 ms por consulta con un índice y 1.122/3.100 ms con tres índices en lote 1; en lote 32 es 0.038/0.041 y 0.777/0.878 ms por consulta. La medición a 2 millones difiere entre escalas (véase `summary.md`); el total usa la de 4 millones, sin extrapolarla.

Archivos: `results/assembly_latency/summary.{json,md}`, `scale_{2000000,4000000}.json` y los cuatro CSV por escala y escenario. La validación está en `logs/cost_3200_assembly_validate.log`.

## E3: codificación de documentos e índices

Medimos la codificación de **20 000 documentos** en una muestra estratificada por deciles de longitud (2 000 por decil), con la configuración de producción de cada modelo: bandas de longitud, lote y prompts, en una GPU, tras 1 000 documentos de calentamiento y con tres repeticiones. La secuencia usada fue 512 para `e5-large` y 2 048 para `bge-m3` y `jina-v5-small`; el máximo de la muestra es 696 palabras y el del corpus, 9 757, así que los últimos segmentos usarían bandas más largas y estas horas son una cota inferior.

| Modelo | Secuencia | Lote | docs/s | IC 95 % | Horas a 14 M | VRAM pico (MiB) |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `e5-large` | 512 | 128 | 615.0 | [554.8, 684.4] | 6.35 | 2 519 |
| `bge-m3` | 2 048 | 32 | 560.4 | [514.3, 601.9] | 6.96 | 2 629 |
| `jina-v5-small` | 2 048 | 32 | 213.8 | [197.4, 229.4] | 18.25 | 9 957 |

La ruta de un modelo (`jina-v5-small`) tarda **18.25 h** y su índice ocupa **53.59 GiB**; la de tres modelos tarda **31.56 h** y ocupa **160.76 GiB**. El costo adicional de `e5-large` + `bge-m3` es **13.31 h** y **107.18 GiB**. El espacio medido coincide con el cálculo: 4 096 bytes por vector (1 024 dimensiones en float32) y una sobrecarga de 45 bytes en un índice de 20 000 vectores.

La codificación de documentos es un costo **fuera de línea**: no se suma al costo por consulta. La medición se hizo en una GPU; la producción usó dos, pero no medimos el escalamiento a dos GPU.

La parte de codificación de consultas de `results/encoding_cost/query/` pertenece a la muestra anterior de 500 consultas y queda como antecedente; la medición vigente es la de `results/first_stage/`.

Archivos: `results/encoding_cost/summary.{json,csv,md}`, `sample.json`, `docs/`, `query/`, `index/` y `raw/`.

## Índices y almacenamiento

La memoria de los índices es independiente de la muestra de consultas y no se repitió en la corrida de 3200. Los valores siguientes son los de la medición con índices proxy. El corpus tiene 14 047 759 documentos y los tres modelos densos producen vectores de 1 024 dimensiones; con `faiss.IndexFlatIP`:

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

Archivos: `results/scaled_efficiency/memtrace_{2000000,4000000}.csv`, `scale_{2000000,4000000}.json`.

### Composición de extremo a extremo

El total empareja por consulta o lote las cuatro mediciones en línea: codificación, búsqueda extrapolada por solicitud a 14 millones, ensamblado a 4 millones y segunda etapa. En el lote 32 divide la suma del lote entre 32. Los P50 y P95 son los de la distribución de esos totales; no son la suma de los percentiles de los componentes. La codificación se midió una sola vez y se reutiliza en las tres repeticiones.

| Sistema | Interactivo P50/P95 (ms) | Lotes de 32 P50/P95 (ms) | Razón de P50 |
| --- | ---: | ---: | ---: |
| Fusión B1 (CombMNZ) | 189.881 / 194.973 | 11.787 / 12.066 | 1.00 |
| `bge-reranker-v2-m3` | 2 259.471 / 4 017.048 | 890.081 / 954.223 | 11.89 |
| `jina-reranker-v3` | 846.306 / 1 438.037 | 821.817 / 913.745 | 4.45 |
| `jina-colbert-v2` | 893.791 / 1 599.445 | 892.915 / 989.843 | 4.71 |

Archivos: `results/efficiency/total_summary.{json,md}`. El archivo `results/efficiency/e3_end_to_end_2026-12-01.json` queda como antecedente de la muestra anterior.

Una variante comprimida (SQ8, IVF-PQ) requeriría reconstruir los índices y repetir la evaluación; no se puede extrapolar.

## Límites de recursos de la etapa B

La etapa B se ejecutó en el servidor del IIMAS (125 GiB de RAM, sin swap). B2 —BordaFuse sobre los seis modelos— no terminó: el RSS muestreado llegó a 123 196 256 kB (117.5 GiB) y el 2026-10-20, a las 21:54:29, el cgroup de la sesión registró `oom_kill=1`. El proceso desapareció a las 21:59:40 con código de salida 137 y sin traza de Python. La memoria disponible llegó a 0 kB y el servidor dejó de responder por varios minutos. El pico es una cota inferior: el muestreo era cada 15 s.

Las configuraciones que sí terminaron fueron B1, B3, B4, B5 y B6. B6 (cuatro modelos) tardó 846.5 s; B3 (cinco modelos) tardó 1 259.8 s y alcanzó un RSS de 105 018 624 kB (100.2 GiB), con 19.4 GB de memoria disponible en el pico; B1, B4 y B5 (tres, tres y dos modelos) tardaron 595.0 s, 651.2 s y 394.1 s. El contraste es nítido: con BordaFuse, cinco modelos caben con poco margen y seis no caben. El costo de BordaFuse no es lineal con el número de listas y la combinación completa no es viable en este servidor; no se imputa el resultado de B2.

Condorcet B1 (tres modelos) terminó en 6 567 s (1.82 h) con 0.5422 de nDCG@10 y 0.8918 de Recall@100. No se ejecutó en combinaciones mayores. No hay una medición de OOM para Condorcet: se descarta como alternativa práctica por el tiempo observado y por su menor recall, no por una falla de memoria comprobada.

Evidencia: `logs/fuse_stage_b_b2_oom_watch.log`, `logs/fuse_stage_b_b2_rss.log`, `logs/fuse_stage_b_b2_memory.log`, `logs/fuse_stage_b_b3_oom_watch.log`, `logs/fuse_stage_b_b3_rss.log`, `logs/fuse_stage_b_b3_memory.log` y `logs/run_b2_b3.log`. En el monitor de B3, `oom_kill=1` es el contador heredado de B2 y no aumentó durante B3.
