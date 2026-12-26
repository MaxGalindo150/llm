# Cómo colaborar

Gracias por tu interés. Este es un proyecto abierto: un modelo de lenguaje optimizado para español, con el español de México como primer objetivo. Cualquier persona puede proponer cambios, reportar errores o tomar una tarea.

## Principios que aplican a cada aporte

1. **Predicción antes del experimento.** Si tu aporte incluye un experimento (un cambio en el tokenizador, en los datos, en la arquitectura o en los hiperparámetros), escribe tu predicción antes de correrlo. Ver [experiments/PLANTILLA.md](experiments/PLANTILLA.md).
2. **Resultados negativos cuentan.** No descartes ni escondas un experimento que no funcionó: documéntalo igual.
3. **Todo reproducible.** Si tu aporte no se puede reproducir con las instrucciones que dejaste, no está terminado.
4. **Honestidad sobre la fuente.** Si implementas algo de un artículo, di explícitamente "así lo describe el artículo y así me salió a mí". Nunca afirmes cómo funciona algo por dentro si no lo verificaste.
5. **Idioma.** Código, comentarios y mensajes de commit en inglés. Documentación, issues y discusión en español.

## Datos y privacidad

- Los datos no se suben al repositorio. Se descargan con los scripts de `src/data/` y se documentan en [DATA.md](DATA.md) con su revisión y su licencia.
- No subas credenciales, tokens ni información personal. Los datos privados (por ejemplo, conversaciones usadas solo para medir) se quedan fuera del repositorio.

## Antes de empezar

1. Abre un issue para avisar qué vas a hacer (evita duplicar trabajo).
2. Espera confirmación de un mantenedor antes de invertir mucho tiempo.

## Flujo de trabajo

1. Crea una rama a partir de `main` con el formato `tipo/descripcion-corta` (por ejemplo, `feat/tokenizer-v2`). Nunca se trabaja directo sobre `main`.
2. Si cambias el tokenizador, ejecuta `python src/tokenizer/check_tokenizer.py artifacts/tokenizer/v1/tokenizer.json` y registra el resultado en `docs/tokenizer_experiments.md`.
3. Cuando exista código del modelo, cada implementación se verifica contra una referencia (por ejemplo, C contra PyTorch y CUDA contra C).
4. Actualiza la documentación afectada en `docs/` y en `DATA.md`.
5. Antes de abrir el PR, pasa el linter y el formateador: `ruff check .` y `ruff format .`. Ruff vive en el grupo `dev`; como `uv sync` es exacto y quita los grupos que no nombres, incluye todos los que uses, por ejemplo `uv sync --group data --group tokenizer --group notebooks --group train --group dev`.
6. Commits con el formato `tipo(alcance): descripción`, en imperativo y de máximo 72 caracteres (por ejemplo, `feat(tokenizer): add tokenizer v2`). Commits pequeños y enfocados.
7. Abre un Pull Request con la plantilla: incluye predicción (si hay experimento), verificación y resultado.

## Crédito

Todo colaborador recibe crédito explícito en la documentación y en los reportes relacionados con su aporte.

## Código de conducta

Este proyecto sigue el [Código de Conducta](CODE_OF_CONDUCT.md). Al participar, aceptas cumplirlo.
