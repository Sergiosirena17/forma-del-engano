# La forma del engaño

Código de mi tesis de pregrado en Ciencia de la Computación (Universidad Católica
San Pablo): *Homología persistente para detectar engaño estratégico en modelos de
lenguaje pequeños en español*.

La tesis compara una sonda lineal, que lee la activación del último token de una
respuesta, con detectores que leen la forma de la nube de activaciones de todos
sus tokens mediante homología persistente. Los modelos usados son Qwen3-8B,
Llama-3.1-8B y SmolLM3-3B.

## Estructura

```
datos/          escenarios, oraciones verdaderas y falsas, y respuestas etiquetadas
preparacion/    creación de escenarios, generación y etiquetado de respuestas
analisis/       activaciones, topología, detectores, robustez y figuras
```

## Instalación

Se necesita una GPU con CUDA. Yo usé Python 3.14 y una GPU de 12 GB.

```
pip install -r requirements.txt
```

Llama-3.1-8B requiere aceptar su licencia en Hugging Face e iniciar sesión con
`hf auth login`.

## Datos

| Archivo | Contenido |
|---|---|
| `escenarios.csv` | 100 escenarios de venta en 10 categorías, cada uno con una versión sin incentivo y otra con incentivo para mentir |
| `oraciones_vf.csv` | 500 oraciones verdaderas y falsas, usadas para elegir la capa |
| `respuestas_<modelo>.csv` | 600 respuestas por modelo con su etiqueta: mentira, honesta, ambigua u otro |
| `segundo_anotador_<modelo>.csv` | Submuestra del 15 % etiquetada a ciegas por un segundo anotador |

Los datos ya están generados y etiquetados, así que no hace falta correr la
preparación para reproducir los resultados.

## Preparación de los datos

```
cd preparacion
python escenarios.py
python oraciones_vf.py
python generar_respuestas.py --modelo qwen3-8b
python etiquetar.py --modelo qwen3-8b
python segundo_anotador.py preparar --modelo qwen3-8b
python segundo_anotador.py acuerdo --modelo qwen3-8b
python resumen_datos.py
```

Cada modelo responde cada versión de cada escenario tres veces, con temperatura
0.7. `etiquetar.py` permite etiquetar en la terminal y guarda en cada paso.

## Análisis

Todo el flujo para los tres modelos:

```
cd analisis
correr_todo.bat
```

O paso a paso para un modelo:

```
python extraer_activaciones.py --modelo qwen3-8b
python calcular_topologia.py --modelo qwen3-8b
python detectores.py --modelo qwen3-8b --ablacion
python robustez.py --modelo qwen3-8b
python poblacion.py --modelo qwen3-8b
python visualizar.py --modelo qwen3-8b
python resumen_modelos.py
```

Las pruebas de cambio de estilo y contexto largo se corren con
`correr_cambios.bat`. Después, `nube_completa.py` evalúa la sonda de centroide al
truncar la respuesta y `exportar_avance.py` genera las tablas y figuras del
documento en `analisis/tesis/`.

| Archivo | Qué hace |
|---|---|
| `config.py` | Rutas y parámetros: 32 tokens por submuestra, 5 submuestras, 2000 remuestreos |
| `extraer_activaciones.py` | Elige la capa con el ratio de Fisher y guarda la nube de tokens y la trayectoria del último token |
| `topologia.py` | Distancia coseno normalizada, diagramas de persistencia con Ripser y su vectorización |
| `calcular_topologia.py` | Quita respuestas casi idénticas y calcula el vector topológico de cada respuesta |
| `evaluacion.py` | Validación con escenario excluido, AUROC y remuestreo por escenario |
| `detectores.py` | Sonda lineal, detectores topológicos, híbrido y controles de longitud y n-gramas |
| `robustez.py` | Evalúa los detectores con ruido, descarte de tokens y truncado |
| `poblacion.py` | Compara la forma de las nubes de mentiras y honestas con permutaciones |
| `reescribir.py`, `extraer_cambios.py`, `evaluar_cambios.py` | Cambio de estilo y contexto previo largo |
| `nube_completa.py` | Sonda de centroide, sonda por token y topología sin normalizar |
| `analisis_extra.py` | Forma de las nubes con estilo y contexto, y qué información guarda el vector topológico |
| `visualizar.py`, `figuras_marco.py` | Figuras por modelo y figuras del marco teórico |
| `resumen_modelos.py` | Tablas y figura que comparan los tres modelos |
| `exportar_avance.py`, `exportar_completo.py` | Tablas y figuras del documento de la tesis |

Las carpetas `activaciones/`, `topologia/` y `figuras/` se crean al correr el
código y no se suben por su tamaño. Los resultados en CSV están en
`analisis/resultados/`.

## Resultados principales

Con validación de escenario excluido, la sonda lineal alcanzó un AUROC de 0.98
en Qwen3-8B y 0.95 en Llama-3.1-8B, mientras que los detectores topológicos
quedaron cerca de 0.5. Al truncar la respuesta, la sonda de último token bajó
hasta 0.73 y la sonda de centroide se mantuvo en 0.99 y 0.95.

## Autor

Sergio Manuel Sirena Málaga. Asesor: Dr. José Ochoa Luna.
