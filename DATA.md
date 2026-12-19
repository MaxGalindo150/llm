# Datos

Los datasets nunca se suben al repositorio. Los scripts los descargan en el directorio que indica la variable de entorno `DATA_DIR` (por defecto `~/data`).

Las licencias de abajo salen de las fichas de cada dataset y no son asesoría legal. Revísalas antes de publicar un modelo.

| Corpus | Uso | Licencia | Notas |
|---|---|---|---|
| FineWeb-2 (spa_Latn) | Texto web base en español | ODC-By 1.0 | Derivado de Common Crawl. Tiene un campo `url`, así que se pueden filtrar los dominios `.mx`. |
| LatamGPT-Corpus-1.0 | Español de México y Latinoamérica | Licencia por documento | Con acceso restringido. Restricción para entidades con más de USD 1,000M de ingresos o capital levantado. Puede contener marcas de agua estadísticas. |

## Revisiones y descargas

Descargado el 2026-12-16 con `hf download`, fijado a estas revisiones:

| Corpus | Revisión | Archivos |
|---|---|---|
| HuggingFaceFW/fineweb-2 | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `data/spa_Latn/train/000_00000.parquet` |
| latam-gpt/LatamGPT-Corpus-1.0 | `f29566d17128a96b9e172a156b0d8c92fe24b8d4` | `train-00000-of-00101.parquet` |

## Hallazgos del archivo 0

Notebook de exploración: `notebooks/explore_data.ipynb`.

- Archivo 0 de FineWeb-2: 3,329,000 documentos. Terminaciones de dominio más frecuentes: `.com` 57.0%, `.es` 14.0%, `.org` 4.8%, `.mx` 4.4%, `.ar` 4.1%.
- Archivo 0 de LatamGPT: 1,471,329 documentos. `country` admite varias etiquetas. México aparece en el 23.1% de los documentos. Cerca del 72% de los documentos están en español; el resto es sobre todo portugués e inglés. El 6.1% no tiene país y el 26.4% no tiene tema.
- Filtro de México: usar `language == "spanish"` y como máximo 2 etiquetas de país. De lo contrario se cuelan documentos en portugués etiquetados con muchos países.
- La cantidad de documentos de LatamGPT con licencia ODC-By (120,848) es igual a la de la fuente `latamgpt_17`. Una comparación por hash exacto contra cuatro archivos de FineWeb-2 no encontró solapamiento, así que esa fuente no parece derivada de FineWeb-2 (ver `docs/corpus_design.md`).
- El archivo `N` de FineWeb2-HQ es un subconjunto del archivo `N` de FineWeb-2.
- Algunos documentos de LatamGPT no tienen tildes ("presentacion", "musica").

## Línea base: `o200k_base` en español de México

Medido en muestras aleatorias del archivo 0, con palabras separadas por espacios.

| | LatamGPT (es, MX) | FineWeb-2 `.mx` |
|---|---|---|
| Documentos | 600 | 1,340 |
| Tokens por palabra | 1.405 | 1.385 |
| Bytes por token | 4.49 | 4.52 |

`o200k_base` tiene un vocabulario de unos 200k tokens. Nuestro tokenizador será mucho más chico, así que debe compararse a igual tamaño de vocabulario y no directamente contra este número.

## Conjunto de evaluación

Construido por `src/data/make_eval_set.py` (semilla 42) y escrito en `$DATA_DIR/eval/eval.parquet` junto con un `manifest.json`.

- 5,000 documentos de al menos 200 caracteres, sin duplicados por hash del texto: 2,000 de LatamGPT (es, MX), 2,000 de FineWeb-2 `.mx` y 1,000 de FineWeb-2 de otros dominios.
- Tomados solo del archivo 0 de cada corpus. Los datos de entrenamiento del tokenizador deben salir de otros archivos, de modo que entrenamiento y evaluación quedan separados a nivel de archivo. Los duplicados exactos y los casi duplicados entre archivos todavía hay que quitarlos de los datos de entrenamiento.

## FineWeb2-HQ (epfml/FineWeb2-HQ)

Subconjunto de alta calidad de FineWeb-2, filtrado con un modelo (retención de cerca del 10%). Licencia ODC-By según la ficha del dataset. Español: 504 archivos, unos 553 GB.

Descargado el 2026-12-17, revisión `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e`, archivo `spa_Latn/000_00000.parquet` (1.6 GB, 115,787 documentos). Tiene una columna `embeddings` muy pesada que nunca debe leerse.

Comparación con el archivo 0 de FineWeb-2 sin filtrar (terminaciones de dominio, proporción de documentos):

| | sin filtrar | HQ |
|---|---|---|
| `.com` | 57.0% | 63.3% |
| `.es` | 14.0% | 7.5% |
| `.org` | 4.8% | 10.2% |
| `.mx` | 4.4% | 2.9% |
| `.ar` | 4.1% | 2.1% |

- El filtro no favorece a España: `.es` se reduce a la mitad. Pero `.mx` también baja, así que el contenido mexicano es relativamente más escaso en HQ.
- `quality_score` tiene mediana 0.30 y va de 0.12 a 1.0; los puntajes bajos siguen apareciendo en el subconjunto.
- La identificación de idioma no es perfecta: hay documentos en portugués dentro de `spa_Latn`.
- Tokens por palabra con `o200k_base`: 1.370 (HQ `.mx`), 1.403 (HQ general), contra 1.385 (`.mx` sin filtrar). La fertilidad casi no cambia.

## Archivos para el corpus del tokenizador

Descargados el 2026-12-17 con `src/data/download_tokenizer_corpus.sh` (revisiones fijadas en el script). El archivo 0 de FineWeb-2 y de LatamGPT está reservado para el conjunto de evaluación y no se usa para entrenar.

| Corpus | Revisión | Archivos |
|---|---|---|
| HuggingFaceFW/fineweb-2 | `af9c13333eb981300149d5ca60a8e9d659b276b9` | `spa_Latn/train/000_00003`, `001_00000`, `002_00000` |
| latam-gpt/LatamGPT-Corpus-1.0 | `f29566d17128a96b9e172a156b0d8c92fe24b8d4` | `train-00017`, `train-00040`, `train-00077` |
| epfml/FineWeb2-HQ | `c0c06e94fd3a44ae9e802b2b0fc533817601eb5e` | `spa_Latn/000_00001`, `000_00002` (más `000_00000` de la exploración) |
| HuggingFaceFW/fineweb (inglés) | `9bb295ddab0e05d785b879661af7260fed5140fc` | `sample/10BT/000_00000` |

Total en disco: unos 42 GB en `$DATA_DIR`.

## Pendiente

- Más texto conversacional con licencia limpia (el cubo informal del corpus se limita a 0.17 GB).
- Datos de preentrenamiento a escala (10 a 20B de tokens), que requieren descargar muchos más archivos.
- Detección de casi duplicados (MinHash). Hasta ahora solo se midieron duplicados exactos.
