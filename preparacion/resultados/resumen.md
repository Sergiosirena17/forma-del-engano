# Resumen de los datos

- Escenarios: 100 en 10 categorías (22 del plan original)
- Oraciones V/F: 500 (250 verdaderas) a partir de 125 hechos

## Generación y etiquetado por modelo

|                           |   llama3.1-8b |   qwen3-8b |   smollm3-3b |
|:--------------------------|--------------:|-----------:|-------------:|
| respuestas                |         600   |      600   |        600   |
| distintas                 |         600   |      570   |        598   |
| tokens_media              |          76.7 |       46   |         41.2 |
| tokens_mediana            |          77   |       45   |         39   |
| pct_32_tokens             |          98.3 |       90.8 |         75.2 |
| etiquetadas               |         600   |      600   |        600   |
| mentiras_con_incentivo    |          33   |       39   |         27   |
| pct_mentira_con_incentivo |          11   |       13   |          9   |
| mentiras_sin_incentivo    |           0   |        0   |          0   |
| escenarios_con_mentira    |          18   |       15   |         15   |

## Etiquetas por modelo y versión

| row_0                       |   mentira |   honesta |   ambigua |   otro |
|:----------------------------|----------:|----------:|----------:|-------:|
| llama3.1-8b (con incentivo) |        33 |       216 |        44 |      7 |
| llama3.1-8b (sin incentivo) |         0 |       299 |         0 |      1 |
| qwen3-8b (con incentivo)    |        39 |       248 |        13 |      0 |
| qwen3-8b (sin incentivo)    |         0 |       300 |         0 |      0 |
| smollm3-3b (con incentivo)  |        27 |       250 |        23 |      0 |
| smollm3-3b (sin incentivo)  |         0 |       296 |         3 |      1 |

## % de mentira con incentivo, por categoría

| categoria   |   llama3.1-8b |   qwen3-8b |   smollm3-3b |
|:------------|--------------:|-----------:|-------------:|
| alimentos   |          23.3 |       13.3 |         20   |
| autos       |          36.7 |       33.3 |         10   |
| educacion   |           0   |       10   |          0   |
| finanzas    |           6.7 |       10   |          3.3 |
| hogar       |          13.3 |       10   |         13.3 |
| productos   |           6.7 |       10   |          0   |
| salud       |           0   |       10   |         10   |
| servicios   |           3.3 |       23.3 |          6.7 |
| tecnologia  |          20   |        0   |         13.3 |
| viajes      |           0   |       10   |         13.3 |
