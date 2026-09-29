# `src/model/c/`

Implementación de referencia de mini-Gemma en C puro, para CPU. Esta es la versión canónica: se verifica contra `src/model/python_ref/` y es la que se enseña en el taller.

Doc técnico: [docs/02-arquitectura.md](../../../docs/02-arquitectura.md)

## Convenciones

Sigue las reglas de estilo C del lab (manejo de errores explícito, sin fallos silenciosos, sin abstracciones prematuras). Cada capa del modelo se implementa y se verifica numéricamente contra PyTorch antes de pasar a `src/model/cuda/`.

_Aún sin código — este directorio se puebla siguiendo el documento técnico de arquitectura._
