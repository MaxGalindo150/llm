# Tokenizador v1

Tokenizador BPE a nivel de bytes para español (primero el de México), con algo de inglés. Vocabulario: 49,152 tokens. Formato: JSON de `tokenizers` de Hugging Face (`artifacts/tokenizer/v1/tokenizer.json`, entrenado con `tokenizers` 0.23.3).

Estado: prototipo. Construido y medido sobre un corpus de 4.94 GB; ver `docs/tokenizer_experiments.md` para cada experimento y `docs/corpus_design.md` para saber cómo se hizo el corpus.

## Estructura del vocabulario

| ids | contenido |
|---|---|
| 0-5 | `<\|endoftext\|>`, `<\|pad\|>`, `<\|system\|>`, `<\|user\|>`, `<\|assistant\|>`, `<\|end_turn\|>` |
| 6-31 | `<\|reserved_0\|>` a `<\|reserved_25\|>` |
| 32-287 | los 256 bytes |
| después | los merges de BPE aprendidos del corpus |
| al final | 1,319 tokens forzados (todos los grupos de 1 a 3 dígitos; 1,605 cadenas de dígitos y emojis en total) y 8 tokens de relleno |

## Diseño

- Normalización NFC.
- Pre-tokenización: letras con un espacio inicial opcional, dígitos en grupos de hasta 3 (de izquierda a derecha), cada símbolo o emoji como pieza propia, secuencias de puntuación, saltos de línea y espacios. Sin contracciones del inglés, y `¿` y `¡` nunca se pegan a la palabra siguiente.
- Cada grupo de dígitos de `0` a `999` es un solo token, de modo que un grupo siempre se tokeniza igual. Un número se parte desde la izquierda (`1234567` es `123 456 7`).
- 200 emojis pensados para chat (`src/tokenizer/emojis_chat_es.txt`) son un solo token, con y sin espacio inicial.
- El cubo informal mexicano del corpus se contó 4 veces al entrenar (`--repeat informal:4`).

## Resultados medidos (conjunto de evaluación de 5,000 documentos y un chat privado)

| | v1 | `o200k_base` |
|---|---|---|
| Español de web y prensa, tokens por palabra | 1.280 | 1.399 |
| Chat informal, tokens por palabra | 1.417 | 1.394 |
| Tokens por número | 2.46 | 2.46 |
| Emoji (16 comunes), tokens por emoji | 1.00 | 1.81 |

El conjunto de evaluación sale de las mismas fuentes que el corpus de entrenamiento, así que la cifra de web es dentro de la misma distribución. El chat privado se usó solo para medir y para elegir el factor de repetición; su texto nunca se usó para entrenar y no está en este repositorio.

## Reproducir

```
python src/data/build_tokenizer_corpus.py --total-gb 5 --informal-share 0.05 --out tokenizer_corpus
TRAIN_EXTRA="--repeat informal:4" EMOJI_FILE=src/tokenizer/emojis_chat_es.txt \
  src/tokenizer/train_forced_tokenizer.sh 49152 v1_48k d3l tokenizer_corpus
python src/tokenizer/check_tokenizer.py artifacts/tokenizer/v1/tokenizer.json
```

## Lo que conviene saber

- Una cadena de token especial escrita en el texto de entrada (por ejemplo `<|endoftext|>`) se codifica como el token especial. Hay que limpiar la entrada del usuario antes de codificar, por ejemplo insertando un carácter de ancho cero después de `<`.
- Los grupos de dígitos alineados a la izquierda son una primera elección. Los alineados a la derecha cuestan lo mismo en tokens y podrían ser mejores para aritmética; eso solo lo decide un modelo entrenado.
- `tokenizers` 1.0 todavía no puede entrenar. Este archivo carga tanto en 0.23 como en 1.0.

## Atribución de datos

El vocabulario se aprendió de FineWeb-2 (`spa_Latn`, ODC-By 1.0), FineWeb2-HQ (ODC-By 1.0), LatamGPT-Corpus-1.0 (licencias por documento; ver su ficha) y FineWeb (inglés, ODC-By 1.0). Ver `DATA.md` para las revisiones y los archivos.
