# Diseño del modelo

Primer modelo de la serie: un transformer de solo decodificador de unos 125M de parámetros de escala, que sigue de cerca el d12 de [nanochat](https://github.com/karpathy/nanochat) (MIT, ver [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)). Este documento registra qué se decidió, por qué, qué se midió y qué se espera antes de entrenar.

El código está en `src/model/` (`model.py`, `optim.py`, `flash_attention.py`, `common.py`).

## Configuración (M0)

| | Valor |
|---|---|
| Capas | 12 |
| `d_model` | 768 |
| Cabezas | 6, con `head_dim = 128` |
| Cabezas K/V | 6 (sin GQA; el código lo soporta con otro `n_kv_heads`) |
| MLP | `relu²`, `d_ff = 3072` (4 × `d_model`) |
| Vocabulario | 49,152 (nuestro tokenizador v1) |
| Contexto | 2048 |
| `rope_theta` | 100,000 |
| Ventanas de atención | `SSSL`: ventana de 512 tokens (un cuarto del contexto) en 3 de cada 4 capas, y la última siempre completa |

`ModelConfig.from_depth(depth)` reproduce el "dial" de nanochat: el ancho es `depth × 64` redondeado a un múltiplo de 128, las cabezas son `ancho / 128` y `d_ff = 4 × ancho`. `ModelConfig()` es igual a `from_depth(12)`.

## Tamaño

| Grupo | Parámetros |
|---|---|
| Embedding de entrada (`wte`) | 37,748,736 |
| Value embeddings (6 tablas de 49,152 × 768) | 226,492,416 |
| Capa de salida (`lm_head`, sin atar) | 37,748,736 |
| Matrices de los bloques | 84,935,088 |
| Escalares | 50 |
| **Total** | **386,925,026** |
| **Parámetros de escala** (matrices + `lm_head`) | **122,683,824** |

El objetivo de 125M se define sobre los **parámetros de escala**, igual que hace nanochat para fijar su horizonte de entrenamiento: las tablas de consulta (embeddings y value embeddings) casi no cuestan FLOPs. Con esa definición el modelo queda a −1.9% del objetivo. Medido sobre el total no tendría sentido: sin las tablas, el modelo tiene unos 85M.

| Cantidad | Valor |
|---|---|
| FLOPs por token (adelante + atrás) | 835,193,520 |
| KV cache por token (bf16) | 36,864 bytes |
| Tokens con la regla de nanochat (12 × parámetros de escala) | ~1.47B |

## Piezas

Lo mismo que el `GPT` de nanochat:

- RMSNorm **sin parámetros** y solo antes de cada subcapa (pre-norm), también tras el embedding.
- RoPE, QK-norm con factor 1.2 sobre `q` y `k`, y atención causal con FlashAttention 3 (o SDPA de respaldo).
- Sin biases. Embeddings sin atar.
- Value embeddings en capas alternas (la última siempre), con compuerta por cabeza.
- Escalares por capa (`resid_lambdas`, `x0_lambdas`), *smear* (mezcla del token anterior) y *backout* (resta de la señal de mitad del modelo).
- Softcap de 15 sobre los logits.
- Precisión explícita: pesos maestros en fp32 y cálculo en `COMPUTE_DTYPE` (bf16), sin `autocast`.
- Optimizador **Muon** para las matrices de los bloques y AdamW para el resto (`setup_optimizer()`). `optim.py` es una copia idéntica del original, con la parte de varias GPU incluida.
- Inicialización: `wte` normal con std 0.8, `lm_head` std 0.001, matrices uniformes con std `1/√d_model` (0.4× en la subida del MLP), proyecciones de salida en cero.
- Construcción en el dispositivo `meta` y creación de todos los datos en `init_weights()`.

## Desviaciones frente a nanochat

| Desviación | Motivo |
|---|---|
| Vocabulario de 49,152 tokens (el de ellos, 32,768) | nuestro tokenizador en español |
| Datos en español en vez de ClimbMix | el objetivo del proyecto |
| SwiGLU disponible como opción (`mlp="swiglu"`, `d_ff=2048`) | experimento contra `relu²`, con los mismos parámetros |

Todo lo demás sigue a nanochat. El modelo anterior usaba GQA 12:3 con `head_dim=64`; se descartó por fidelidad a la receta (ver "Decisiones").

## Decisiones y alternativas descartadas

- **Embeddings atados:** se descartaron. El optimizador de nanochat da tasas de aprendizaje distintas a `wte` y `lm_head`, y un parámetro atado solo puede estar en un grupo. Costo: 37.7M parámetros más.
- **Normas "sándwich" (también a la salida de cada subcapa):** se descartaron. Con una norma a la salida, cualquier vector pequeño se reescala a RMS 1, y la inicialización en cero de las proyecciones pierde sentido.
- **GQA 12:3 con `head_dim=64`:** se probó y se revirtió a la forma de nanochat. Con GQA las tablas de value embeddings eran 4 veces más chicas; sin él ocupan más memoria (ver abajo).
- **14 capas:** se consideró para acercarse a 125M cuando el modelo tenía GQA. Con la forma actual, 12 capas ya dan 122.7M.
- **MLP:** `relu²` como línea base, porque la inicialización y la receta de Muon están afinadas para él (con SwiGLU, la escala 0.4 daba la mitad de activaciones) y es más simple de portar a CUDA. SwiGLU queda como experimento.
- **Patrón de ventanas:** `SSSL` como nanochat. Con FA3 es unas 5 veces más rápido que SDPA con ventana (4.6 ms contra 23.2 ms por capa en la atención sola, con `B=8, T=2048`).

## Mediciones (RTX 4060, 8 GB, PyTorch 2.16 con CUDA 13.2)

| Prueba | Resultado |
|---|---|
| Pérdida inicial con tokens aleatorios | 10.8052 (ln 49,152 = 10.8027) |
| Sobreajuste de un batch pequeño | baja a ~0.003 en 150 pasos |
| Causalidad y RoPE | correctos |
| `B=1, T=2048`, eager | 9,020 tok/s, 5.00 GiB |
| `B=1, T=2048`, `torch.compile` | **10,575 tok/s**, 4.44 GiB |
| `B=2, T=1024`, eager | 9,081 tok/s, 5.00 GiB |
| `B=4, T=1024` | sin memoria (llegó a 6.45 GiB) |

Son 15 pasos por caso con datos aleatorios; no son un benchmark definitivo. A 10,575 tok/s el modelo rinde unos 8.8 TFLOPS, el 27% de los ~32 TFLOPS en bf16 medidos en esta GPU. La memoria obliga a usar acumulación de gradiente.

Bytes por token del tokenizador v1 sobre el conjunto de evaluación: 4.92 (web de México), 4.72 (otra web en español) y 4.95 (corpus latinoamericano), unos 4.9.

## Predicciones

**Fijadas el 2026-12-28, antes del primer entrenamiento. No se editan; los resultados van en la sección siguiente.**

Las cifras de pérdida salen de la ley de escala de Chinchilla (`L = 1.69 + 406.4/N^0.34 + 410.7/D^0.28`, coeficientes recordados de memoria y no verificados, ajustados con texto en inglés y otro tokenizador), con `N = 122.7M` y la conversión `bpb = pérdida / (ln 2 × bytes por token)`. La incertidumbre es grande.

| Predicción | Valor central | Intervalo | La refutaría |
|---|---|---|---|
| Velocidad en la 4060, con `torch.compile` y datos reales | 10,500 tok/s | 9,000 a 11,000 | menos de 9,000 |
| MFU en la 4060 | ~27% | 22% a 30% | |
| Pico de memoria con `B=1, T=2048` | 4.5 GiB | 4.2 a 5.0 | sin memoria |
| Tiempo para 1.47B tokens en la 4060 | ~39 h | 37 a 46 h | |
| Bits por byte de validación tras 1.47B tokens | ~1.2 | 1.05 a 1.35 | fuera del intervalo |
| Pérdida por token (nuestro tokenizador) tras 1.47B tokens | ~4.0 nats | 3.6 a 4.6 | fuera del intervalo |

Con más tokens, por la misma ley: ~1.12 bpb con 3B y ~1.03 con 10B.

**Comportamiento esperado tras 1.47B tokens:** genera español gramatical en frases cortas, con deriva de tema y datos inventados; no sigue instrucciones; las muestras mejoran visiblemente entre el 25% y el 100% del entrenamiento.

**Experimentos previstos** (mismos parámetros y datos, un solo cambio):

| Experimento | Predicción | Confianza |
|---|---|---|
| `relu²` contra SwiGLU | diferencia de bpb menor a 0.01 | baja; no sé cuál gana |
| `SSSL` contra `L` con contexto 2048 | diferencia de bpb menor a 0.005 | baja |

## Resultados

Primer entrenamiento: 1 H100 80 GB en Modal, `python -m src.training.train` con los valores por defecto (d12, lote de 524,288 tokens, `B=32`, `T=2048`), 2,808 pasos y 1.47B tokens sobre `pretrain_latam_v0`, 2026-12-29. Duración del entrenamiento: 49.3 min, a ~499,000 tok/s y 42% de MFU (pico de 989 TFLOPS), con 31.7 GiB de memoria. El costo es de unos $3.5 por la tarifa de la H100, estimado y no leído de la factura.

| Predicción | Predicho | Medido | Veredicto |
|---|---|---|---|
| Velocidad en la 4060, compilado, datos reales | 10,500 tok/s (9,000 a 11,000) | **21,850 tok/s** | refutada, el doble |
| MFU en la 4060 | ~27% (22 a 30) | ~57% (con 32 TFLOPS de pico; 59% con los 31 medidos después) | refutada |
| Pico de memoria, `B=1, T=2048` | 4.5 GiB (4.2 a 5.0) | 4.72 GiB | dentro del intervalo |
| Tiempo para 1.47B tokens en la 4060 | ~39 h (37 a 46) | no se corrió en la 4060; la velocidad medida da ~19 h | refutada por extrapolación |
| bpb de validación tras 1.47B tokens | ~1.2 (1.05 a 1.35) | **0.824** | refutada, fuera del intervalo |
| Pérdida por token tras 1.47B tokens | ~4.0 nats (3.6 a 4.6) | 2.99 nats (pérdida de entrenamiento suavizada, paso 2807) | refutada |
| Comportamiento | español gramatical en frases cortas, deriva de tema, datos inventados, no sigue instrucciones, mejora visible durante el entrenamiento | ver abajo | acertada |

La medida de 21,850 tok/s en la 4060 es de una corrida de 20 pasos con el lote completo, sin recompilaciones. No sé por qué la medición anterior (10,575 tok/s) salió la mitad.

**Curva de bpb de validación** (2.1M tokens de la validación, paso: bpb): 0: 3.124, 250: 1.075, 500: 0.988, 1000: 0.932, 1500: 0.891, 2000: 0.859, 2500: 0.838, 2808: **0.824**. Con la validación completa (3.86M tokens) en la 4060 y el archivo descargado: 0.832.

**Muestras.** Entre el paso 2000 y el 2808 mejoran: "mañana será viernes" pasa a "sábado" y "lo opuesto de caliente es caliente" a "frío". Al final escribe español fluido ("La capital de México es una de las ciudades más importantes del país…"), pero repite bucles ("el día de hoy, el día de hoy…"), se equivoca en datos (lista Urano dos veces entre los planetas) y no sabe aritmética (`x es 13 = 13 = 13…`). No hay muestras del 25% del entrenamiento, así que la comparación con el 100% no está completa.

**Cómo leer el bpb de 0.824.** Quedó muy por debajo del intervalo predicho, y ya iba por debajo de 1.2 al 20% del entrenamiento. La predicción salía de coeficientes de Chinchilla recordados de memoria, ajustados con inglés y otro tokenizador. Se comprobó si la validación era optimista (ver [el experimento](../experiments/2026-12-29-solapamiento-y-fuera-de-distribucion.md)): el 7.8% de las ventanas de 13 tokens de la validación aparecen en el entrenamiento y los documentos repetidos son más fáciles (0.64 bpb con más de 90% visto, 0.90 con nada visto), pero pesan poco, y el efecto sobre el total es de unos 0.015 bpb. Con 5,000 artículos de Wikipedia en español (0.4% de solapamiento) el modelo da **1.005 bpb**, también por debajo del intervalo. En nats por token las dos medidas son parecidas (2.90 la validación, 2.97 Wikipedia). Conclusión: la predicción fue pesimista, no hay una fuga seria, y la cifra se puede usar con la salvedad de que la validación comparte distribución con el entrenamiento. La pérdida de entrenamiento suavizada (2.99 nats, ~0.87 bpb) queda por encima de la validación; es un promedio móvil que va por detrás del modelo final.

**Pruebas del camino de varias GPU** (Modal, 20 pasos): con 1 H100, ~503,000 tok/s y 42.5% de MFU. Con 2 GPU (H200, asignada por Modal al mismo precio), ~1.07M tok/s y 45% de MFU; NCCL y el optimizador distribuido funcionan y se guarda un archivo de optimizador por rank. No se probaron más de 2 GPU ni reanudar un checkpoint de varias GPU.

## Pendiente y sin verificar

- El bpb fuera de distribución en otros registros (español informal mexicano, voseo): solo se midió Wikipedia. Tampoco se detectan paráfrasis entre entrenamiento y validación, solo repeticiones exactas.
- Comparar el bpb con modelos públicos pequeños sobre los mismos conjuntos, para saber si 0.82 y 1.005 son buenos.
- Evaluaciones de tareas en español (XStoryCloze-es y siguientes).
- Más de 2 GPU, y reanudar un checkpoint entrenado con varias GPU. La reanudación de una sola GPU no reproduce la trayectoria exacta: el estado del cargador es aproximado, como en nanochat.
- Los hiperparámetros de Muon y su escalado con el tamaño de lote se usaron tal cual los de nanochat, sin ajustarlos para este corpus.
- La ruta de KV cache (hoy lanza `NotImplementedError`).
- Pyright: quedan 15 errores en `optim.py` (copia de nanochat) y en un script de datos.
