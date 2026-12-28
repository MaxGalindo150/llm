# llm

**Un LLM de código abierto para español, con el de México como primer objetivo.**

Empezamos con un modelo de unos 125M de parámetros para validar todo el camino (datos, tokenizador, modelo, entrenamiento y evaluación) y después escalaremos a unos 1B. El código de entrenamiento se escribirá en C y CUDA, y el tokenizador en Rust cuando su diseño esté congelado.

Todo (código, pruebas, decisiones y procedencia de los datos) se documenta aquí, y también hay un [tutorial en español, desde cero](learn/) para quien quiera entender cómo se construye un LLM.

> **Estado:** trabajo inicial. El pipeline de datos y el tokenizador v1 están terminados como prototipo. Ahora estamos en el modelo de referencia en PyTorch.

## Hoja de ruta

| Hito | Qué | Estado |
|---|---|---|
| Datos | Descarga, filtros y conjunto de evaluación | Hecho (prototipo) |
| Tokenizador | BPE a nivel de bytes, 49,152 tokens | Hecho (v1) |
| M0 | Configuración del modelo de ~125M de parámetros | En curso |
| M1 | Modelo de referencia en PyTorch | En curso |
| M2 | Datos tokenizados en shards `uint16` | Pendiente |
| M3 | Bucle de entrenamiento y benchmark en una RTX 4060 | Pendiente |
| M4 | Evaluación: pérdida de validación y bits por byte | Pendiente |
| M5 | Port a C y CUDA, kernel por kernel, contra PyTorch | Pendiente |

## Aprende cómo se construye un LLM

La carpeta [`learn/`](learn/) es un tutorial paso a paso, en español y sin requisitos previos. Cada capítulo parte de una pregunta sencilla, explica la idea con ejemplos chicos y enlaza al código real del proyecto.

| Capítulo | Estado |
|---|---|
| 1. [Tokenización](learn/01_tokenizacion/): de texto a números | En preparación |
| 2 a 6. Datos, modelo, entrenamiento, evaluación y C/CUDA | Pendiente |

## El tokenizador

BPE a nivel de bytes con 49,152 tokens, pensado para el español de México:

- Los números se parten en grupos de 3 dígitos, y cada grupo de 1 a 3 dígitos es un solo token.
- 200 emojis de chat son un solo token.
- `¿` y `¡` nunca se pegan a la palabra siguiente, y no hay contracciones del inglés.
- Tokens especiales para chat y 26 reservados para uso futuro.

| Tokens por palabra (menos es mejor) | Este tokenizador | `o200k_base` (GPT-4o) |
|---|---|---|
| Español de web y prensa | **1.280** | 1.399 |
| Chat informal | 1.417 | 1.394 |
| Emoji (16 comunes) | **1.00** | 1.81 |

Las cifras de web vienen de las mismas fuentes que el entrenamiento; el chat informal se usó solo para medir. Los detalles y las advertencias están en [src/tokenizer/README.md](src/tokenizer/README.md), y cada experimento, en [docs/tokenizer_experiments.md](docs/tokenizer_experiments.md).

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
  data/        descarga, conjunto de evaluación, características por documento y corpus del tokenizador
  tokenizer/   entrenamiento, tokens forzados, evaluación y comprobaciones, con su propio README
artifacts/     artefactos pequeños y versionados (tokenizer/v1/tokenizer.json); los grandes van a Hugging Face
docs/          cómo se construye el corpus, las mediciones del tokenizador y el diseño del modelo
experiments/   plantilla para registrar experimentos
learn/         tutorial en español, desde cero, de lo que hacemos en este repositorio
notebooks/     exploración de los datos, los dialectos, el idioma y las tildes
DATA.md        corpus, revisiones fijadas, archivos y licencias
```

El código del modelo (referencia en PyTorch, C y CUDA) y el de entrenamiento vivirán en `src/model/` y `src/training/`.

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
