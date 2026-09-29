# 🧪 EigenCore Mini Lab

> Un laboratorio de IA completo, a escala mini, construido en abierto desde Zacatecas.

## Misión

Reproducir cómo trabajan los grandes laboratorios de IA (según lo que publican), enseñarlo a Latinoamérica en español, y aprender en el proceso. Todo el trabajo —código, datos, decisiones y errores— se hace en público.

## Principios del lab

1. **Predicción antes del experimento.** Cada experimento tiene una predicción escrita antes de correrlo. Si falla, se publica el fallo.
2. **Resultados negativos cuentan.** "No ayudó a esta escala" es un resultado válido.
3. **Todo reproducible.** Código, datos y configuración abiertos.
4. **Honestidad sobre la fuente.** "Así lo describe su artículo y así me salió a mí", nunca "así lo hacen por dentro".
5. **Todo en español.** Contenido, reporte técnico y taller.

## El modelo: mini-Gemma (~4.6M parámetros)

- Dimensión 256, 6 capas (5 locales + 1 global al final), 4 cabezas de consulta y 1 KV (dimensión 64).
- RMSNorm antes y después, QK-norm, RoPE, MLP GeGLU (oculta 768), sin sesgos.
- Contexto 1024, ventana local 256, vocabulario de bytes más fin de documento y 4 tokens de rol (261), embeddings compartidos.
- **Implementación:** cada capa se escribe primero en C para CPU (verificada contra PyTorch) y luego en CUDA (verificada contra la CPU). La CPU es la referencia y la versión que se enseña en el taller.
- Versiones: v0 base → v1 estabilidad Gemma → v2 local/global + GQA → v3 experimentos (p-RoPE, valores = llaves).

## Datos

- **Preentrenamiento (~100 MB):** FineWeb-2 `spa_Latn` (~60 MB, priorizando `.mx`), Wikipedia en español (~30 MB), literatura de dominio público (~10 MB).
- **Afinado:** ~100 mil diálogos sintéticos de agendado de citas (generador programático + paráfrasis con modelo abierto). El modelo emite acciones que ejecuta un simulador de agenda.
- **Descontaminación:** ningún diálogo de prueba tiene gemelos en entrenamiento (8-gramas).
- **Formato:** binario `uint16` con encabezado, separador de fin de documento, lectura con `mmap`.
- **Métrica:** bits por byte, comparado contra el modelo Goldfish de español (100 MB).

## Departamentos

| Departamento | Versión mini | Referencia pública |
|---|---|---|
| Datos | 100 MB curados, deduplicados y descontaminados | FineWeb, reportes técnicos |
| Arquitectura | Mini-Gemma en C: CPU verificada contra PyTorch, luego kernels CUDA verificados contra la CPU | Reporte técnico de Gemma 4, llm.c |
| Leyes de escalamiento | Modelos de 0.1M–2M para predecir la corrida grande | Kaplan et al. 2020, Chinchilla 2022 |
| Preentrenamiento | Corrida principal con registro, checkpoints y ablaciones | nanoGPT, llm.c |
| Evaluaciones | Éxito de tarea en agendado de citas + bits por byte + español coloquial mexicano | Tarjetas de modelo |
| Post-entrenamiento | Ajuste con diálogos de citas + DPO con principios y juez | InstructGPT 2022, DPO 2023, IA Constitucional 2022 |
| Interpretabilidad | Autoencoder disperso sobre activaciones | Towards Monosemanticity (Anthropic, 2023) |
| Seguridad | Auditoría de memorización | Tarjetas de sistema |
| Inferencia | Motor propio: caché KV y cuantización | llama.cpp |
| Lanzamiento | Repo abierto, pesos, tarjeta de modelo y reporte técnico en español | Cualquier lanzamiento abierto |
| Divulgación | Serie de contenido, charlas y taller | — |

## Temporadas

- **Temporada 1 (oct 2026–feb 2027) · "Mi primer modelo fundacional"** — datos, arquitectura, leyes de escalamiento, preentrenamiento, evaluaciones y lanzamiento.
- **Temporada 2 (feb–abr 2027) · "Hacerlo útil y entenderlo"** — post-entrenamiento con principios, interpretabilidad, seguridad, tokenizer BPE.
- **Temporada 3 (abr–jul 2027) · "Servirlo"** — motor de inferencia propio, cuantización, escalado a 10M+ y, si da tiempo, mini-DiffusionGemma.

## Estructura del repositorio

```
.
├── docs/            # documentación técnica, una por departamento (ver docs/plantilla-documento-tecnico.md)
├── src/
│   ├── model/
│   │   ├── c/           # implementación de referencia en C (CPU) — la que se enseña en el taller
│   │   ├── cuda/        # kernels CUDA, verificados contra la implementación en C
│   │   └── python_ref/  # referencia en PyTorch usada para verificar el C
│   ├── data/         # pipeline de datos: descarga, limpieza, deduplicación, empaquetado
│   ├── training/     # loop de entrenamiento y leyes de escalamiento
│   ├── eval/         # evaluaciones: bits por byte, éxito de tarea, español coloquial mx
│   ├── inference/    # motor de inferencia propio (temporada 3)
│   └── interp/       # interpretabilidad: autoencoder disperso (temporada 2)
├── experiments/      # bitácora de experimentos: predicción antes, resultado después
└── scripts/          # utilidades de entorno, descarga de datos, atajos de desarrollo
```

Cada carpeta de `src/` tiene su propio `README.md` explicando qué va ahí y a qué documento técnico corresponde.

## Cómo colaborar

Este es un lab abierto: cualquier hito marcado como "abierto a colaborar" en el roadmap puede tomarlo alguien de fuera. Antes de empezar, lee [CONTRIBUTING.md](CONTRIBUTING.md).

Reglas para colaboradores:
- Todo se trabaja en público (issues, PRs, discusiones).
- Se da crédito en el reporte técnico y en el contenido.
- Cada aporte sigue los [principios del lab](#principios-del-lab).

## Documentación técnica

Cada documento técnico se escribe **antes** de implementar y se actualiza con lo que realmente pasó. Ver [docs/plantilla-documento-tecnico.md](docs/plantilla-documento-tecnico.md) para la convención completa.

| Documento | Estado |
|---|---|
| [01 · Datos](docs/01-datos.md) | En curso |
| [02 · Arquitectura](docs/02-arquitectura.md) | Siguiente |
| [03 · Leyes de escalamiento](docs/03-leyes-de-escalamiento.md) | Por hacer |
| [04 · Preentrenamiento](docs/04-preentrenamiento.md) | Por hacer |
| [05 · Evaluaciones](docs/05-evaluaciones.md) | Por hacer |
| [06 · Lanzamiento](docs/06-lanzamiento.md) | Por hacer |

## Licencia

Este proyecto está bajo licencia [MIT](LICENSE).
