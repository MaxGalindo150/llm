# llm

**Un LLM de código abierto para español latinoamericano, con énfasis en el de México.**

La idea es tener **todo lo que tiene [nanochat](https://github.com/karpathy/nanochat) pero con el español como protagonista**: tokenizador, preentrenamiento, ajuste a chat, evaluación e inferencia, con datos y evaluaciones en español. Seguimos su receta (arquitectura, optimizador Muon y flujo de entrenamiento; MIT, ver [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) y cambiamos lo que depende del idioma. Empezamos con un modelo de unos 125M de parámetros de escala para validar todo el camino y después escalaremos a unos 1B. El código de entrenamiento se portará a C y CUDA, y el tokenizador a Rust cuando su diseño esté congelado.

Todo (código, pruebas, decisiones y procedencia de los datos) se documenta aquí, y también hay un [tutorial en español, desde cero](learn/) para quien quiera entender cómo se construye un LLM.

> **Estado:** trabajo inicial. Están hechos el tokenizador v1, el modelo de referencia en PyTorch con su optimizador y el corpus de preentrenamiento (12 GB de texto), que se está tokenizando. Sigue el bucle de entrenamiento.

## Hoja de ruta

| Hito | Qué | Estado |
|---|---|---|
| Datos | Descarga, filtros y conjunto de evaluación | Hecho |
| Tokenizador | BPE a nivel de bytes, 49,152 tokens | Hecho (v1) |
| M0 | Diseño del modelo (d12, 122.7M parámetros de escala) | Hecho |
| M1 | Modelo en PyTorch con Muon, FlashAttention 3 y estimadores de FLOPs | Hecho |
| M2 | Corpus de preentrenamiento y shards `uint16` | En curso (texto construido, tokenizando) |
| M3 | Bucle de entrenamiento con checkpoints y reanudación | Pendiente |
| M4 | Evaluación: bits por byte por fuente y tareas en español | Pendiente |
| M5 | Inferencia: KV cache, muestreo y chat por línea de comandos | Pendiente |
| M6 | Ajuste a chat (SFT) y su evaluación, con datos en español | Pendiente |
| M7 | Aprendizaje por refuerzo y herramienta de Python | Pendiente |
| M8 | Port a C y CUDA, kernel por kernel, contra PyTorch | Pendiente |

## Aprende cómo se construye un LLM

La carpeta [`learn/`](learn/) es un tutorial paso a paso, en español y sin requisitos previos. Cada capítulo parte de una pregunta sencilla, explica la idea con ejemplos chicos y enlaza al código real del proyecto.

| Capítulo | Estado |
|---|---|
| 1. [Tokenización](learn/01_tokenizacion/): de texto a números | En preparación |
| 2 a 6. Datos, modelo, entrenamiento, evaluación y C/CUDA | Pendiente |

## El modelo

Transformer de solo decodificador que sigue el d12 de nanochat: 12 capas, `d_model` de 768, 6 cabezas de 128, MLP `relu²`, contexto de 2048, ventanas de atención `SSSL` y value embeddings. Tiene **122.7M parámetros de escala** (386.9M en total, contando las tablas de consulta) y se entrena con Muon. Las decisiones, las desviaciones frente a nanochat, las mediciones y las predicciones previas al entrenamiento están en [docs/model_design.md](docs/model_design.md).

## Los datos

Español latinoamericano, con México como núcleo para la evaluación y el ajuste, y algo de inglés. El corpus de preentrenamiento (12 GB de texto) sale de FineWeb-2, FineWeb2-HQ y LatamGPT, con filtros de calidad, idioma, codificación y duplicados, y se reparte en cubos de dialecto (México, general, España, voseo e informal). El diseño y las mediciones están en [docs/corpus_design.md](docs/corpus_design.md), y las fuentes con sus licencias, en [DATA.md](DATA.md).

## El tokenizador

BPE a nivel de bytes con 49,152 tokens, pensado para el español latinoamericano:

- Los números se parten en grupos de 3 dígitos, y cada grupo de 1 a 3 dígitos es un solo token.
- 200 emojis de chat son un solo token.
- `¿` y `¡` nunca se pegan a la palabra siguiente, y no hay contracciones del inglés.
- Tokens especiales para chat y 26 reservados para uso futuro.

| Tokens por palabra (menos es mejor) | Este tokenizador | `o200k_base` (GPT-4o) |
|---|---|---|
| Español de web y prensa | **1.280** | 1.399 |
| Chat informal | 1.417 | 1.394 |
| Emoji (16 comunes) | **1.00** | 1.81 |

Las cifras de web vienen de las mismas fuentes que el entrenamiento; el chat informal se usó solo para medir. En español de 20 países latinoamericanos usa entre un 8% y un 11% menos tokens que `o200k_base`, con una variación de ±2% entre países. Los detalles y las advertencias están en [src/tokenizer/README.md](src/tokenizer/README.md), y cada experimento, en [docs/tokenizer_experiments.md](docs/tokenizer_experiments.md).

```
python src/tokenizer/check_tokenizer.py artifacts/tokenizer/v1/tokenizer.json
```

## Cómo trabajamos

- **Predicción primero.** Antes de correr un experimento se escribe qué se espera que pase. Ver [experiments/PLANTILLA.md](experiments/PLANTILLA.md).
- **Los resultados negativos cuentan** y se documentan igual.
- **Todo es reproducible** con las instrucciones del repositorio.
- **Honestidad sobre la fuente.** Si algo viene de un artículo, se dice; si no se verificó, no se afirma.

## Estructura

```
src/
  data/        descarga, conjunto de evaluación, características por documento, corpus y shards de preentrenamiento
  tokenizer/   entrenamiento, tokens forzados, evaluación y comprobaciones, con su propio README
  model/       modelo de referencia en PyTorch, optimizador Muon y atención con FlashAttention 3
artifacts/     artefactos pequeños y versionados (tokenizer/v1/tokenizer.json); los grandes van a Hugging Face
docs/          cómo se construye el corpus, las mediciones del tokenizador y el diseño del modelo
experiments/   plantilla para registrar experimentos
learn/         tutorial en español, desde cero, de lo que hacemos en este repositorio
notebooks/     exploración de los datos, los dialectos, el idioma y las tildes
DATA.md        corpus, revisiones fijadas, archivos y licencias
```

El bucle de entrenamiento vivirá en `src/training/`, y la versión en C y CUDA, junto al modelo de referencia.

## Instalación

El entorno de Python se administra con [uv](https://docs.astral.sh/uv/). Las dependencias están en grupos (`data`, `tokenizer`, `notebooks`, `train` y `dev`) para que cada máquina instale solo lo que necesita. `uv sync` es exacto: quita los grupos que no nombres, así que incluye todos los que uses:

```
uv sync --group data --group tokenizer --group notebooks --group train --group dev
```

Los datos nunca se suben al repositorio. Los scripts leen y escriben en `DATA_DIR` (por defecto `~/data`). Para descargar los corpus hace falta iniciar sesión en Hugging Face con acceso a LatamGPT-Corpus-1.0.

## Colaborar

Cualquier persona puede proponer cambios, reportar errores o tomar una tarea. Empieza por [CONTRIBUTING.md](CONTRIBUTING.md); el proyecto sigue un [Código de Conducta](CODE_OF_CONDUCT.md).

## Licencia

Apache 2.0 para el código. Los datos y los pesos del modelo tienen sus propios términos; ver [DATA.md](DATA.md).

Un andamiaje anterior de este repositorio (EigenCore Mini Lab, un plan de modelo de 4.6M de parámetros) se conserva en la rama `archive/eigencore-mini-lab`.
