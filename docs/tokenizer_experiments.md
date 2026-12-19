# Experimentos del tokenizador

Estado: las rondas de experimentos 1 a 8 están terminadas y dieron el tokenizador v1. Los números salen de `src/tokenizer/eval_tokenizer.py` y `src/tokenizer/eval_private_chat.py`.

## Montaje

- Biblioteca: `tokenizers` de Hugging Face fijada en `>=0.22,<1.0` (resuelta a 0.23.3). La versión 1.0.0 todavía no incluye una API de entrenamiento.
- Modelo: BPE a nivel de bytes, normalizador NFC, tokens especiales primero (6 con nombre más 26 ids reservados, 32 en total).
- Corpus de entrenamiento de los experimentos 1 a 5: `tokenizer_corpus_proto`, 1.017 GB, 280,751 documentos (México 36%, general 46%, España 7%, voseo 2%, inglés 8%). Ver `docs/corpus_design.md`.
- Patrón de pre-tokenización (la parte específica del español):

  ```
  ` ?\p{L}+` | <dígitos> | ` ?[^\s\p{L}\p{N}]+[\r\n]*` | `\s*[\r\n]+` | `\s+(?!\S)` | `\s+`
  ```

  Sin contracciones del inglés, sin puntuación pegada a la palabra siguiente (`¿` queda aparte) y con un espacio opcional pegado a las palabras.
- Entrenar cada tokenizador toma unos 28 segundos.
- Conjunto de evaluación: 5,000 documentos (`$DATA_DIR/eval/eval.parquet`), separado de los archivos de entrenamiento pero tomado de las mismas fuentes, así que es **de la misma distribución**. Las métricas son tokens por palabra (separada por espacios) y bytes por token. Todos los tokenizadores comparados ven el mismo texto.

Reproducir:

```
python src/tokenizer/train_tokenizer.py --digits d3l --vocab-size 32768 --name d3l_32k
python src/tokenizer/eval_tokenizer.py d3l_32k --baselines
```

## Experimento 1: cómo partir los dígitos (vocabulario de 32,768)

| Política | tokens / palabra | bytes / token | tokens / número | proporción del vocabulario que son solo dígitos |
|---|---|---|---|---|
| `d1` un dígito por token | 1.344 | 4.66 | 4.56 | 0.03% |
| `d3l` grupos de 3, de izquierda a derecha | 1.326 | 4.73 | 2.95 | 0.74% |
| `d3r` grupos de 3, alineados a la derecha | 1.326 | 4.73 | 3.01 | 0.87% |
| `o200k_base` | 1.399 | 4.48 | 2.46 | |
| `cl100k_base` | 1.650 | 3.80 | 2.46 | |

- La ida y vuelta (`decode(encode(x)) == x` tras NFC) falla en 0 de 5,000 documentos.
- `d3l` y `d3r` cuestan lo mismo. Su diferencia estaría en cómo un modelo aprende a copiar y sumar números, algo que una métrica del tokenizador no puede mostrar.
- Con 32,768 tokens faltan muchos grupos de 3 dígitos en el vocabulario (solo existen unos 240 de los 1,110 tokens de dígitos posibles), así que `5678` se convierte en `56 7 8` en lugar de `567 8`. Forzar todos los grupos de 1 a 3 dígitos en el vocabulario es el siguiente paso.

## Experimento 2: tamaño del vocabulario (`d3l`)

| Vocabulario | tokens / palabra | bytes / token | proporción de embeddings en un modelo de 125M (d=768, atados) |
|---|---|---|---|
| 16,384 | 1.436 | 4.36 | ~10% |
| 24,576 | 1.366 | 4.59 | ~15% |
| 32,768 | 1.326 | 4.73 | ~20% |
| 40,960 | 1.299 | 4.82 | ~25% |
| 49,152 | 1.280 | 4.90 | ~30% |
| 65,536 | 1.254 | 5.00 | ~40% |

Los rendimientos decrecen: cada 8k tokens más ahorran al principio un 3% de tokens y cerca de 1.5% alrededor de 48k, y cuestan cerca del 5% de los parámetros de un modelo de 125M. Estos números cambiarán con el corpus final, que es más grande.

Por fuente con 32,768 (`d3l`): LatamGPT mexicano 1.321, FineWeb-2 mexicano 1.315, otros dominios 1.356, contra `o200k_base` 1.409, 1.381 y 1.395.

## Experimento 3: chat informal mexicano (privado)

Un export privado de WhatsApp de dos personas que aceptaron que se use solo para medir: 27,837 mensajes, 129,662 palabras y una mediana de 16 caracteres por mensaje. El texto nunca se sube al repositorio, nunca se usa para entrenar y el script imprime solo agregados.

| Tokenizador | tokens / palabra | intervalo 95% | bytes / token | proporción de palabras distintas que cuestan 4 o más tokens |
|---|---|---|---|---|
| nuestro 16k | 1.597 | 1.540 a 1.671 | 3.08 | 8.9% |
| nuestro 24k | 1.542 | 1.486 a 1.611 | 3.20 | 7.0% |
| nuestro 32k | 1.501 | 1.447 a 1.568 | 3.28 | 6.1% |
| nuestro 48k | 1.440 | 1.390 a 1.501 | 3.42 | 4.9% |
| nuestro 64k | 1.394 | 1.348 a 1.449 | 3.53 | 4.1% |
| `o200k_base` | 1.394 | 1.371 a 1.422 | 3.53 | 3.4% |
| `cl100k_base` | 1.541 | 1.518 a 1.567 | 3.20 | 6.8% |

La ventaja sobre `o200k_base` en texto web (cerca de 5% menos tokens) se invierte en el chat informal (cerca de 8% más tokens con 32k). El corpus casi no tiene texto conversacional, así que la brecha es de datos. Es un solo chat, así que no representa todo el español informal mexicano. Los emojis no se midieron por separado.

Revisión de jerga mexicana (costo en tokens de ` palabra`, nuestro 32k): `ahorita`, `platicar` y `neta` toman 1 token (3, 3 y 2 con `o200k_base`); `wey`, `chido`, `órale`, `chamba` y `cuate` toman 2; `no manches` y `chingón` toman 3. `wey` aparece solo 64 veces en 914 MB de texto.

## Experimento 4: sumar texto informal mexicano al corpus

Los candidatos informales se encontraron con una segunda pasada por los archivos (`src/data/compute_informal_features.py`, hostname más conteos de jerga, risas, abreviaturas de chat, emojis y letras alargadas) y luego se volvieron a puntuar sobre el texto con una lista de jerga más estricta (`src/data/build_tokenizer_corpus.py --informal-share`). Un documento entra al cubo `informal` si cumple la regla de candidato, tiene identidad mexicana (dominio `.mx`, etiqueta de país México o 3 o más marcadores mexicanos) y no es ya voseo ni España.

Hallazgos sobre los candidatos:

- Solo 0.17 GB de texto utilizable califican (unos 19,000 documentos) de 13.1 M de documentos. La lista de jerga de la primera pasada es ruidosa (`fresa`, `morro`, `neta` como en "utilidad neta" y palabras parecidas coinciden con texto normal), así que el cubo se vuelve a puntuar sobre el texto y se descarta cerca del 37% de los candidatos.
- Sin el requisito de identidad mexicana, la mayoría de los documentos informales viene de España y Argentina (bandaancha.eu, elkonsultorio.es, taringa.net, forosperu.net) y no de México.
- Al leer 14 candidatos a mano: unos 5 eran de verdad informales (blogs personales, comentarios de videojuegos con risas, publicaciones con muchos emojis); el resto eran columnas, noticias o texto técnico.

Entrenamiento con el prototipo de 1 GB y una proporción informal (`d3l`, 32,768 tokens):

| Corpus | bytes informales | evaluación web: tokens / palabra | chat privado: tokens / palabra |
|---|---|---|---|
| sin cubo informal | 0% | 1.3260 | 1.501 |
| informal 05 | 6.6% | 1.3246 | 1.488 |
| informal 10 | 11.5% | 1.3241 | 1.474 |
| `o200k_base` | | 1.3993 | 1.394 |

- El cubo informal no perjudica la evaluación web y baja el costo en el chat cerca de 1.8% con 11.5% de texto informal. La ganancia es pequeña y los intervalos de bootstrap se solapan (no se calculó un intervalo pareado).
- La brecha que queda con `o200k_base` en el chat (cerca de 6%) no se cierra con estos datos. Con 64,000 tokens el costo en el chat iguala a `o200k_base`, así que el tamaño del vocabulario pesa más que esta cantidad de texto informal.
- La proporción real terminó por encima de la pedida porque los documentos informales son largos.

Costo de los emojis (tokens de ` <emoji>`, promedio de 16 emojis comunes): nuestro 32k 2.69, nuestro 32k con texto informal 2.50, nuestro 64k 2.38, `o200k_base` 1.81. Los emojis son frecuentes en el chat, así que explican parte de la brecha. Igual que con los dígitos, forzar los emojis más comunes en el vocabulario es una solución barata (unos 150 a 200 tokens).

## Experimento 5: forzar grupos de dígitos y emojis en el vocabulario

`src/tokenizer/force_tokens.py` agrega merges con la prioridad más baja para que cada cadena de 1 a 3 dígitos (1,110) y los 200 símbolos y emojis más frecuentes del corpus (cada uno con y sin espacio inicial) sean un solo token. Las codificaciones existentes no cambian. El tokenizador base se entrena con `--emoji-isolated` (cada símbolo es su propia pieza de pre-tokenización, así que los merges no cruzan los límites de un emoji) con 31,400 tokens; se agregan 1,344 tokens y 24 tokens reservados completan el vocabulario hasta 32,768 exactos. Los 1,510 objetivos se codifican como un solo token.

Corpus: prototipo con 11.5% de texto informal. Vocabulario de 32,768, `d3l`.

| | web: tokens / palabra | tokens / número | costo de emojis (16 comunes) | chat: tokens / palabra |
|---|---|---|---|---|
| sin forzar | 1.3241 | 2.98 | 2.50 | 1.474 |
| dígitos y emojis forzados | 1.3285 | 2.46 | 1.12 | 1.464 |
| `o200k_base` | 1.3993 | 2.46 | 1.81 | 1.394 |

- Los números ahora cuestan exactamente lo mismo que en `o200k_base`, y un grupo de dígitos siempre se tokeniza igual. Los emojis cuestan 1.12 tokens en promedio, por debajo de `o200k_base`.
- El precio es 0.3% más tokens en texto normal, porque 1,344 espacios ya no van a palabras.
- Aislar los emojis solo no cambia nada: el corpus prototipo tiene muy pocos emojis para que BPE aprenda algún merge de emoji, así que los vocabularios son idénticos.
- El chat privado casi no mejora (de 1.474 a 1.464) porque solo el 0.4% de sus mensajes contiene un emoji. Su brecha restante con `o200k_base` no se debe entonces a emojis ni a números.
- La lista de emojis salió de frecuencias en texto web, así que incluye símbolos decorativos (palomitas, viñetas, flechas) junto a caritas y corazones. Una lista curada más cercana al uso en chat sería mejor.

## Experimento 6: candidatos entrenados con el corpus de 5 GB

Corpus `tokenizer_corpus`: 4.94 GB, 1.29 M de documentos (México 37.1%, general 42.5%, informal 2.4%, España 7.4%, voseo 2.1%, inglés 8.5%). El cubo informal está limitado por la disponibilidad: solo existen 0.17 GB de candidatos y 0.119 GB sobreviven al puntaje sobre el texto. Construido con `src/data/build_tokenizer_corpus.py --total-gb 5 --informal-share 0.05` en 214 segundos.

Cada tamaño se entrenó dos veces, sin forzar (`u_*`) y con grupos de dígitos y emojis forzados (`f_*`, `src/tokenizer/train_forced_tokenizer.sh`), todos con `d3l` y emojis aislados. Cada entrenamiento toma unos 2 minutos.

| Vocabulario | tokens forzados agregados | web: tokens / palabra (sin forzar / forzado) | chat: tokens / palabra (sin forzar / forzado) | tokens / número (forzado) | proporción de embeddings en 125M (d=768) |
|---|---|---|---|---|---|
| 32,768 | 1,336 | 1.3251 / 1.3293 | 1.494 / 1.496 | 2.46 | ~20% |
| 49,152 | 1,222 | 1.2793 / 1.2810 | 1.441 / 1.440 | 2.46 | ~30% |
| 65,536 | 1,015 | 1.2530 / 1.2538 | 1.392 / 1.391 | 2.46 | ~40% |
| `o200k_base` (referencia) | | 1.3993 | 1.394 | 2.46 | |

- Forzar dígitos y emojis cuesta 0.3% con 32k, 0.13% con 48k y 0.06% con 65k, porque hacen falta menos espacios a medida que crece el vocabulario (ya existen más grupos de dígitos). Los emojis cuestan 1.12 tokens en promedio en todas las variantes forzadas (2.62 sin forzar).
- Chat: solo el tokenizador de 64k iguala a `o200k_base` (1.391 contra 1.394). Las variantes de 32k y 48k usan cerca de 7% y 3% más tokens.
- El corpus de 5 GB no mejoró el chat respecto al prototipo de 1 GB con 11.5% de texto informal (1.474 con 32k, sin forzar). El costo en el chat sigue la proporción de texto informal y no el tamaño del corpus. Repetir el cubo informal en el corpus del tokenizador es la siguiente prueba más barata.
- Ida y vuelta: 0 fallos en 5,000 documentos en todas las variantes.

## Experimento 7: repetir el cubo informal (49,152 tokens, forzado)

Entrenar con `--repeat informal:N` cuenta cada documento informal N veces. Solo cambian las frecuencias de las palabras; el corpus sigue siendo el mismo.

| Variante | peso informal efectivo | web: tokens / palabra | chat: tokens / palabra (intervalo 95%) | palabras distintas del chat que cuestan 4 o más tokens |
|---|---|---|---|---|
| `f_48k` (sin repetir) | 2.4% | 1.2810 | 1.440 (1.390 a 1.502) | 5.1% |
| `f_48k_inf4` | cerca de 9% | 1.2802 | 1.416 (1.369 a 1.473) | 4.8% |
| `f_48k_inf8` | cerca de 17% | 1.2796 | 1.407 (1.359 a 1.464) | 4.6% |
| `o200k_base` | | 1.3993 | 1.394 (1.371 a 1.422) | 3.4% |

- El costo en el chat baja de forma continua, de 3.3% por encima de `o200k_base` a 0.9% por encima, y la evaluación web no empeora (mejora 0.1%).
- Los rendimientos decrecen: ×4 da la mayor parte de la ganancia.
- Cautelas: el factor de repetición se eligió entre tres valores mirando el chat privado, y el cubo tiene solo unos 12,000 documentos distintos, así que un factor alto hace que el vocabulario se apoye en pocos sitios. La evaluación web no muestra daño por ahora.

## Experimento 8: lista de emojis curada y tokenizador v1

El tokenizador v1 combina las decisiones anteriores: 49,152 tokens, dígitos en grupos de 3 desde la izquierda, repetición ×4 del cubo informal y una lista curada de emojis de chat (`src/tokenizer/emojis_chat_es.txt`: caritas, corazones, gestos, símbolos de celebración, teléfono, dinero, comida y naturaleza, con y sin espacio inicial) en lugar de la lista tomada de frecuencias web. Se forzaron 1,319 tokens nuevos (1,605 cadenas objetivo) y se agregaron 8 tokens de relleno.

| | web: tokens / palabra | chat: tokens / palabra | tokens / número | costo de emojis (16 comunes) |
|---|---|---|---|---|
| `f_48k_inf4` (emojis de frecuencias web) | 1.2802 | 1.416 | 2.46 | 1.12 |
| **v1** (emojis curados) | 1.2803 | 1.417 | 2.46 | **1.00** |
| `o200k_base` | 1.3993 | 1.394 | 2.46 | 1.81 |

- La lista curada no cambia las métricas de texto, pero deja a los 16 emojis comunes en exactamente 1 token cada uno.
- El tokenizador pasa las comprobaciones de `src/tokenizer/check_tokenizer.py`: tamaño de vocabulario (múltiplo de 128), ids de tokens especiales, los 1,110 grupos de dígitos, todos los emojis curados, NFC e ida y vuelta en 2,009 textos.
- Límites que se ven en ejemplos: `jajaja` cuesta 2 tokens, la bandera de México son 2 tokens (dos indicadores regionales) y un tono de piel cuesta 1 token extra tras el emoji.

## Conclusiones

1. Dígitos: los grupos de 3 son 1.3% más baratos que los dígitos sueltos en general y cerca de 35% más baratos en números. Alinear a la izquierda o a la derecha empata en costo.
2. Vocabulario: se eligió 49,152, un punto medio que se acerca a `o200k_base` en el chat sin gastar el 40% de un modelo de 125M en embeddings, y que sirve también para un modelo de 1B, donde los embeddings pesan menos.
3. El tokenizador está ajustado a texto web y de prensa. La conversación informal necesita sus propios datos de entrenamiento (foros, comentarios, reseñas y, más adelante, diálogos sintéticos de atención al cliente). Reddit no es una opción: sus términos prohíben entrenar IA sin permiso explícito por escrito.
4. Para el chat, la proporción de texto informal en el entrenamiento importa más que el tamaño del corpus.

## Siguiente

- Decidir la alineación de los dígitos (izquierda o derecha); solo se resuelve con un modelo entrenado.
- Buscar más texto conversacional con licencia limpia (el cubo informal está limitado a 0.17 GB).
- Evaluar posibles tokens forzados de risas y jerga corta de chat (`jajaja`, `wey`).
- Probar el tokenizador con el modelo de referencia cuando exista.
