# Aprende cómo se construye un LLM

Esta carpeta es un tutorial, en español y desde cero, de lo que hacemos en este repositorio. No hace falta saber de modelos de lenguaje: cada capítulo parte de una pregunta sencilla, explica la idea con ejemplos chicos y termina con el código real del proyecto.

Está pensada para leerse en orden, aunque cada capítulo se puede leer solo.

## Capítulos

| # | Capítulo | Estado |
|---|---|---|
| 1 | [Tokenización](01_tokenizacion/): de texto a números | En preparación |
| 2 | Datos: de dónde sale el texto y cómo se limpia | Pendiente |
| 3 | El modelo: embeddings, atención, GQA, RoPE, RMSNorm y SwiGLU | Pendiente |
| 4 | Entrenamiento: pérdida, AdamW y precisión mixta | Pendiente |
| 5 | Evaluación: pérdida de validación y bits por byte | Pendiente |
| 6 | Del PyTorch al C y CUDA | Pendiente |

## Cómo se organiza cada capítulo

Cada capítulo es una carpeta con un `README.md` (la explicación) y uno o más notebooks (para probar las ideas con las manos).

El `README.md` sigue siempre el mismo orden:

1. La pregunta que motiva el tema.
2. La intuición, sin fórmulas.
3. Las fórmulas y los *shapes*, con un ejemplo numérico chico.
4. Nuestras decisiones: problema, opciones, qué medimos y qué decidimos.
5. Dudas comunes: los errores reales que se cometen al aprender esto.
6. Ejercicios con la predicción primero: escribe qué crees que va a pasar y después ejecútalo.
7. Dónde está el código real y qué leer después.

## Reglas

- La prosa va en español; el código y sus comentarios, en inglés.
- Las cifras y los resultados vienen de [docs/](../docs/) y se enlazan, no se copian, para que no se desactualicen.
- El código del proyecto no se duplica aquí: se enlaza a [src/](../src/). Los notebooks solo contienen ejemplos de juguete.
- Un notebook debe poder ejecutarse sin los datos del servidor.
- Los textos de ejemplo son propios o de dominio público, con su fuente indicada.
