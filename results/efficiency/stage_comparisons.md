# Comparación de la segunda etapa

La razón divide cada reordenador entre la fusión. El intervalo es el bootstrap de 95 % de la razón de P50; las razones de P95 y de *throughput* son descriptivas.

| Sistema | Razón P50 | IC 95 % | Razón P95 | QPS del sistema / fusión b1 | QPS del sistema / fusión b32 | Fusión / sistema b32 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Fusion B1 (CombMNZ) | 1.000 | [1.000, 1.000] | 1.000 | 1.000000 | 1.000000 | 1.0 |
| bge-reranker-v2-m3 | 1153.368 | [1137.207, 1180.276] | 1877.525 | 0.000896 | 0.002350 | 425.5 |
| jina-reranker-v3 | 407.335 | [403.574, 410.761] | 649.301 | 0.002539 | 0.002518 | 397.1 |
| jina-colbert-v2 | 432.860 | [428.857, 436.982] | 726.587 | 0.002363 | 0.002342 | 426.9 |
