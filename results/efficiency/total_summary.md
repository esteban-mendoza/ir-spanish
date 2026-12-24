# Costo compuesto de extremo a extremo

Los totales emparejan las mediciones de cada consulta o lote. La búsqueda se extrapola a 14 millones por consulta o lote; el ensamblado usa la medición de 4 millones. El P50 del total no es la suma de los P50 de sus componentes.

| Sistema | Escenario | Codificación P50 | Búsqueda P50 | Ensamblado P50 | Segunda etapa P50 | Total P50 | Total P95 | Razón P50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fusion B1 (CombMNZ) | batch_1 | 59.269 | 127.571 | 1.122 | 1.895 | 189.881 | 194.973 | 1.000 |
| Fusion B1 (CombMNZ) | batch_32 | 2.355 | 6.792 | 0.777 | 1.879 | 11.787 | 12.066 | 1.000 |
| bge-reranker-v2-m3 | batch_1 | 30.953 | 42.956 | 0.049 | 2185.874 | 2259.471 | 4017.048 | 11.893 |
| bge-reranker-v2-m3 | batch_32 | 1.110 | 2.281 | 0.038 | 886.640 | 890.081 | 954.223 | 75.555 |
| jina-reranker-v3 | batch_1 | 30.953 | 42.956 | 0.049 | 771.985 | 846.306 | 1438.037 | 4.448 |
| jina-reranker-v3 | batch_32 | 1.110 | 2.281 | 0.038 | 818.322 | 821.817 | 913.745 | 69.707 |
| jina-colbert-v2 | batch_1 | 30.953 | 42.956 | 0.049 | 820.361 | 893.791 | 1599.445 | 4.705 |
| jina-colbert-v2 | batch_32 | 1.110 | 2.281 | 0.038 | 889.514 | 892.915 | 989.843 | 75.736 |
