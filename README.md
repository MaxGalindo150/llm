# llm

LLM de código abierto optimizado para español, en particular el de México, con algo de inglés y sin código fuente en los datos de entrenamiento. Un primer modelo de unos 125M de parámetros valida todo el pipeline; un modelo de unos 1B vendrá después. El código de entrenamiento se escribirá en C y CUDA, y la implementación del tokenizador en Rust cuando el diseño esté congelado.

Estado: trabajo inicial. El pipeline de datos y el tokenizador (v1, 49,152 tokens) están terminados como prototipo. Siguiente: un modelo de referencia en PyTorch y un benchmark de rendimiento en una sola RTX 4060.

Todo (código, pruebas, decisiones y procedencia de los datos) se documenta en este repositorio.

## Estructura

```
src/
  data/        descarga, conjunto de evaluación, características por documento y constructor del corpus del tokenizador
  tokenizer/   entrenamiento, tokens forzados, evaluación y comprobaciones, con su propio README (diseño y resultados)
artifacts/     artefactos pequeños y versionados (tokenizer/v1/tokenizer.json); los grandes van a Hugging Face
docs/          corpus_design.md (cómo se construye el corpus del tokenizador) y tokenizer_experiments.md (todas las mediciones)
experiments/   plantilla para registrar experimentos: primero la predicción, después el resultado
notebooks/     notebooks de exploración de los datos, los dialectos, el idioma y las tildes
DATA.md        corpus, revisiones fijadas, archivos y licencias
```

El código del modelo (referencia en PyTorch, C, CUDA) y el de entrenamiento vivirán en `src/model/` y `src/training/` cuando existan.

## Instalación

El entorno de Python se administra con [uv](https://docs.astral.sh/uv/). Las dependencias están separadas en grupos para que las máquinas de entrenamiento no instalen lo que no necesitan:

```
uv sync --group data --group tokenizer --group notebooks
```

Los datos nunca se suben al repositorio. Los scripts leen y escriben en `DATA_DIR` (por defecto `~/data`). Para descargar los corpus hace falta iniciar sesión en Hugging Face con acceso a LatamGPT-Corpus-1.0.

## Tokenizador

BPE a nivel de bytes, 49,152 tokens, grupos de 3 dígitos, emojis de chat curados y tokens especiales de chat. Ver [src/tokenizer/README.md](src/tokenizer/README.md) y [docs/tokenizer_experiments.md](docs/tokenizer_experiments.md).

```
python src/tokenizer/check_tokenizer.py artifacts/tokenizer/v1/tokenizer.json
```

## Licencia

Apache 2.0 para el código. Los datos y los pesos del modelo tienen sus propios términos; ver [DATA.md](DATA.md).

Un andamiaje anterior de este repositorio (EigenCore Mini Lab, un plan de modelo de 4.6M de parámetros) se conserva en la rama `archive/eigencore-mini-lab`.
