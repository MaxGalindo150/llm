# Solapamiento con el entrenamiento y bpb fuera de distribución (d12, paso 2808)

## Issue relacionado

Ninguno.

## Predicción

**No se escribió antes de correr.** Las mediciones se hicieron para aclarar un resultado inesperado (bpb de validación de 0.824, muy por debajo de la predicción congelada de 1.2) y el registro se escribe después. Lo único que existía antes era esa predicción de `docs/model_design.md` y la sospecha, no escrita, de que la validación podía ser optimista por documentos repetidos. No se reconstruye ninguna predicción a posteriori.

## Fuente

El método de contaminación es el habitual en los informes de modelos de lenguaje: buscar n-gramas de la evaluación en los datos de entrenamiento. Aquí se usan ventanas de 13 tokens, de modo que mide repeticiones exactas, no paráfrasis.

## Setup

- Modelo: `d12_latam_v0`, paso 2808 (ver `docs/model_design.md`).
- Entrenamiento: `pretrain_latam_v0` (2.53B tokens, 25 shards).
- Conjuntos evaluados: la validación de `pretrain_latam_v0` (5,000 documentos, 3.86M tokens) y una muestra de Wikipedia en español (5,000 artículos, 4.83M tokens), tomada al azar (semilla 0) de un solo archivo de `wikimedia/wikipedia` (`20231101.es/train-00010-of-00013.parquet`), sin artículos de menos de 1,500 caracteres y recortada a 2048 tokens. El conjunto de Wikipedia no se guarda en el repositorio ni se usa para entrenar (licencia CC BY-SA).
- Cada documento se evalúa solo, recortado a 2048 tokens, en una RTX 4060, bf16.
- Comandos (desde la raíz del repositorio):

```
python -m src.evaluation.prepare_wikipedia --out ~/data/eval/wikipedia_es_val.npy
python -m src.evaluation.overlap --eval-set <conjunto.npy> --out <fracciones.npy>
python -m src.evaluation.doc_bpb --run-dir ~/data/runs/d12_latam_v0 --step 2808 \
    --eval-set <conjunto.npy> --seen-fraction <fracciones.npy>
```

## Resultado

| Conjunto | Ventanas vistas en el entrenamiento | bpb | bytes por token | nats por token |
|---|---|---|---|---|
| Validación de `pretrain_latam_v0` | 7.8% | 0.841 | 4.97 | 2.90 |
| Wikipedia en español | 0.4% | **1.005** | 4.26 | 2.97 |

bpb de la validación por fracción de ventanas vistas: nada, 0.903 (2,358 documentos, 35.0% de los tokens); hasta 0.1, 0.822 (1,985, 48.5%); de 0.1 a 0.5, 0.796 (496, 11.6%); de 0.5 a 0.9, 0.726 (130, 3.6%); más de 0.9, 0.637 (31, 1.4%). Con los documentos de solapamiento de hasta 0.1 (83.5% de los tokens): 0.855.

En Wikipedia, 4,959 de 5,000 documentos tienen un solapamiento de hasta 0.1 (99.2% de los tokens), y su bpb es 1.006.

Las cifras de 0.841 y 0.832 son distintas del 0.824 reportado durante el entrenamiento porque aquí se evalúan documentos completos recortados a 2048 tokens (0.841), o la validación completa empaquetada (0.832), y el entrenamiento usó un subconjunto de 2.1M tokens.

## Lectura

- La validación tiene un solapamiento real con el entrenamiento (7.8% de las ventanas), y los documentos más repetidos son los más fáciles, pero pesan poco: los documentos con más de la mitad de las ventanas vistas son el 5% de los tokens. La contaminación sube el resultado en unos 0.015 bpb (1.8%); no explica el 0.824.
- En un texto fuera de distribución y limpio (Wikipedia) el modelo da 1.005 bpb, por debajo del intervalo predicho (1.05 a 1.35). La predicción de 1.2 fue pesimista.
- La diferencia de 20% en bpb entre los dos conjuntos es de solo ~2% en nats por token: Wikipedia se divide en tokens más cortos (nombres, cifras), lo que sube el bpb sin que el modelo lo haga peor. No se debe leer como una brecha grande de generalización.
- Límites: solo texto enciclopédico formal; no se midió el español informal ni el voseo fuera de distribución. Una sola corrida y un solo conjunto externo. El método no detecta paráfrasis.
- Sigue: bpb por fuente en la validación, conjuntos fuera de distribución de otros registros, y comparar con modelos públicos pequeños con el mismo bpb sobre estos conjuntos.
