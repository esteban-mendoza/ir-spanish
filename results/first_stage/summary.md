## Lote de una consulta

| Ruta | P50 (ms/consulta) | P95 (ms/consulta) | Media (ms/consulta) |
| --- | ---: | ---: | ---: |
| e5-large-instruct | 14.769 | 14.954 | 14.796 |
| bge-m3 | 13.515 | 13.733 | 13.566 |
| jina-v5-small | 30.953 | 31.215 | 31.002 |
| e5-large-instruct + bge-m3 | 28.294 | 28.629 | 28.362 |
| tres modelos | 59.269 | 59.753 | 59.365 |

## Lotes de 32 consultas

| Ruta | P50 de medias de lote (ms/consulta) | P95 de medias de lote (ms/consulta) | Media global (ms/consulta) | Lotes |
| --- | ---: | ---: | ---: | ---: |
| e5-large-instruct | 0.670 | 0.732 | 0.675 | 100 |
| bge-m3 | 0.571 | 0.592 | 0.565 | 100 |
| jina-v5-small | 1.110 | 1.143 | 1.113 | 100 |
| e5-large-instruct + bge-m3 | 1.239 | 1.297 | 1.241 | 100 |
| tres modelos | 2.355 | 2.429 | 2.353 | 100 |
