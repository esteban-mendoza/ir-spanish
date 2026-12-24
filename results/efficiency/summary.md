## Lote de una consulta

| Sistema | Reps | P50 (ms/consulta) | P95 (ms/consulta) | Media (ms/consulta) | QPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fusion B1 (CombMNZ) | 3 | 1.895 | 2.101 | 2.098 | 475.200 |
| bge-reranker-v2-m3 | 3 | 2185.874 | 3943.750 | 2351.467 | 0.425 |
| jina-reranker-v3 | 3 | 771.985 | 1362.679 | 828.625 | 1.207 |
| jina-colbert-v2 | 3 | 820.361 | 1526.200 | 890.640 | 1.123 |

## Lotes de 32 consultas

| Sistema | Reps | P50 de medias de lote (ms/consulta) | P95 de medias de lote (ms/consulta) | Media global (ms/consulta) | QPS | Lotes por repetición |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fusion B1 (CombMNZ) | 3 | 1.879 | 1.932 | 2.084 | 479.225 | 100 |
| bge-reranker-v2-m3 | 3 | 886.640 | 950.771 | 888.027 | 1.126 | 100 |
| jina-reranker-v3 | 3 | 818.322 | 910.429 | 828.510 | 1.207 | 100 |
| jina-colbert-v2 | 3 | 889.514 | 986.510 | 890.684 | 1.123 | 100 |

## Memoria

RSS en MiB; VRAM en MiB. La base se toma después de cargar los insumos y calentar. La base es la mediana de las tres repeticiones; el pico es el máximo y el incremento corresponde al máximo registrado durante la medición.

| Sistema | Lote | RSS base | RSS pico | RSS incremento | VRAM asignada base | VRAM asignada pico | VRAM asignada incremento | VRAM reservada pico |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fusion B1 (CombMNZ) | 1 | 6960.8 | 6969.5 | 0.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| Fusion B1 (CombMNZ) | 32 | 6974.2 | 6974.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| bge-reranker-v2-m3 | 1 | 7973.1 | 7974.1 | 0.0 | 2175.1 | 5732.7 | 3557.6 | 20786.0 |
| bge-reranker-v2-m3 | 32 | 7965.2 | 7979.9 | 0.0 | 2175.1 | 6190.8 | 4015.8 | 23326.0 |
| jina-reranker-v3 | 1 | 7985.1 | 7995.1 | 0.1 | 1146.5 | 3476.3 | 2329.8 | 5704.0 |
| jina-reranker-v3 | 32 | 7962.7 | 7992.3 | 0.1 | 1146.5 | 3476.3 | 2329.8 | 5704.0 |
| jina-colbert-v2 | 1 | 7982.3 | 7985.8 | 0.4 | 1078.7 | 6288.7 | 5210.0 | 9152.0 |
| jina-colbert-v2 | 32 | 7972.4 | 7973.4 | 0.4 | 1078.7 | 6288.7 | 5210.0 | 9152.0 |
