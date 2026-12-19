# Diseño del corpus del tokenizador

Estado: borrador con las decisiones tomadas hasta ahora. Notebooks de exploración: `notebooks/corpus_features.ipynb`, `notebooks/corpus_dialect.ipynb` y `notebooks/corpus_language.ipynb`.

## Objetivo

Una muestra de unos pocos GB que se parezca a los datos de preentrenamiento del modelo y que sirva para entrenar el tokenizador. El español de México es el núcleo, el resto del español latinoamericano se conserva, el español peninsular se reduce y se incluye algo de inglés. Sin código fuente.

## Dos etapas

1. **Características.** Una pasada por cada archivo escribe una tabla liviana por documento (sin texto): fuente, archivo, id del documento, dominio, etiqueta de país, largo, puntaje de idioma, proporción de tildes, marcadores de codificación, conteos de marcadores de dialecto y hash del texto.
2. **Muestreo.** Filtrar y muestrear son consultas sobre esa tabla, así que los umbrales y la mezcla pueden cambiar sin volver a leer los archivos. El mismo diseño está pensado para escalar al corpus de preentrenamiento.

El archivo 0 de FineWeb-2 y de LatamGPT está reservado para el conjunto de evaluación. Los datos de entrenamiento salen de otros archivos.

## Filtros decididos

| Filtro | Decisión |
|---|---|
| Largo mínimo | 200 caracteres (1,000 para la característica de proporción de tildes) |
| Proporción de tildes | descartar documentos con menos de 0.5% de letras acentuadas (la mediana es de ~2.2%) |
| Codificación | reparar las secuencias literales `\uXXXX` y limpiar el mojibake (volviendo a decodificar como cp1252, mac_roman o mac_latin2); descartar los documentos que sigan con 3 o más marcadores |
| Unicode | normalizar a NFC |
| Duplicados | hash exacto del texto normalizado, dentro de cada corpus y entre corpus |
| Idioma | LatamGPT: `language == "spanish"` (la etiqueta es confiable: el 99.9% de esos documentos está mayormente en español según ventanas de palabras vacías). FineWeb-2 y FineWeb2-HQ: `language_score >= 0.98` (descarta ~1.7%) y descartar los documentos con 50% o más de sus ventanas de 40 palabras detectadas como otro idioma (0.1-0.4%). Notebook: `notebooks/corpus_language.ipynb` |
| Tope de largo | 20,000 bytes por documento |

El mojibake con carácter perdido (`Ã` o `√` seguido de nada) no se repara: el byte que falta puede ser `é` o `í`, así que cualquier regla sería una conjetura.

## Cubos de dialecto

Los documentos se asignan a cubos según marcadores en el texto, no según el país. Excluir por país descartaría texto formal argentino o uruguayo, que casi no tiene voseo.

| Cubo | Regla |
|---|---|
| voseo | 3 o más marcadores de voseo |
| spain | 3 o más marcadores peninsulares, o dominio `.es` |
| mexico | 3 o más marcadores mexicanos, o dominio `.mx`, o etiqueta de país México en LatamGPT (máximo 2 etiquetas) |
| informal | candidato informal (risas, jerga, abreviaturas de chat, emojis) con identidad mexicana, que no sea voseo ni España; se vuelve a puntuar sobre el texto |
| general | todo lo demás |

Medido en muestras de 5,000 documentos largos (antes de existir el cubo informal):

| | voseo | spain | mexico | general |
|---|---|---|---|---|
| FineWeb-2 | 0.3% | 16.3% | 7.6% | 75.8% |
| LatamGPT | 0.8% | 0.2% | 28.3% | 70.6% |
| FineWeb2-HQ | 0.2% | 9.0% | 5.0% | 85.8% |

Notas:

- El voseo es raro (menos del 1% de los documentos), así que reducir su peso es barato.
- El cubo `mexico` mezcla dialecto y tema: los nombres de entidades (México, CDMX, IMSS, nombres de estados) se activan con textos sobre México escritos en español neutro. Los marcadores léxicos (ahorita, chamba, chido, güey) son la señal estricta de dialecto y son más raros.
- Los marcadores de España también atrapan textos religiosos y del Vaticano que usan `vosotros`.
- La cobertura (recall) de los marcadores de voseo todavía no está verificada.

## Contaminación por idioma

Medido en muestras de 5,000 documentos. Documentos con 20% o más de sus ventanas en otro idioma: FineWeb-2 1.5%, HQ 1.6%, LatamGPT 0.9%; con 50% o más: 0.4%, 0.2%, 0.08%. Más del 85% de eso es inglés (páginas bilingües, citas, reseñas); el portugués dentro de `spa_Latn` es de cerca del 0.1%. El clasificador por palabras vacías no distingue el español con pasajes en inglés de las páginas realmente bilingües, así que solo se usa el corte del 50%.

## Duplicados (hash exacto del texto normalizado)

Medido con `src/data/compute_hashes.py` sobre los 11 archivos descargados (13.5M de documentos de FineWeb-2, 0.34M de HQ y 5.8M de LatamGPT).

| | Resultado |
|---|---|
| Dentro de FineWeb-2 (4 archivos) | 10 duplicados (0.000%): ya viene deduplicado |
| Dentro de FineWeb2-HQ (3 archivos) | 0 |
| Dentro de LatamGPT (4 archivos) | 24,123 duplicados (0.415%; de 0.04% a 0.9% según la fuente) |
| LatamGPT contra FineWeb-2 / HQ | 0.02% / 0.00%: sin solapamiento (por azar serían ~2.7% si una fuente derivara de FineWeb-2) |
| HQ contra FineWeb-2 | el archivo `N` de HQ es un subconjunto del archivo `N` de FineWeb-2 (HQ `000_00000` coincide con FineWeb-2 `000_00000` en 114,448 de 115,787 documentos) |
| Archivos de entrenamiento contra el conjunto de evaluación | FineWeb-2: 0; LatamGPT: 31; HQ: 96 (todos de HQ `000_00000`) |

Consecuencias:

- Solo hace falta deduplicar de forma exacta dentro de LatamGPT.
- HQ `000_00000` no debe usarse para entrenar, porque es un subconjunto del archivo de evaluación. HQ `000_00001` y `000_00002` son subconjuntos de archivos de FineWeb-2 que no hemos descargado; si alguna vez se agregan esos archivos de FineWeb-2, el archivo `N` de HQ y el archivo `N` de FineWeb-2 no deben usarse juntos.
- La etapa de muestreo quita todo documento cuyo hash coincida con el conjunto de evaluación.
- La hipótesis anterior de que la fuente `latamgpt_17` de LatamGPT deriva de FineWeb-2 no se sostiene con hashes exactos. Un crawl distinto con otra extracción aún podría solaparse; eso requeriría detección de casi duplicados.

## Mezcla

Hipótesis inicial, ajustada con el conjunto de evaluación:

| Cubo | Proporción de bytes |
|---|---|
| México | ~35% |
| Latinoamérica general | ~45% |
| España | ~7% |
| Voseo | ~2% |
| Inglés | ~8% |

El corpus final se construyó con `--informal-share 0.05`. Como solo existen 0.17 GB de candidatos informales y el puntaje sobre el texto descarta cerca del 37%, el cubo informal quedó en 2.4%, tomado del cubo general. Composición del corpus de 4.94 GB: México 37.1%, general 42.5%, informal 2.4%, España 7.4%, voseo 2.1% e inglés 8.5%.

## Preguntas abiertas

- Cobertura de los marcadores de voseo (leer documentos informales de `.ar` que no fueron marcados).
- Detección de casi duplicados (MinHash). Solo se midieron duplicados exactos.
- Más texto conversacional con licencia limpia, porque el cubo informal está limitado por la disponibilidad.
