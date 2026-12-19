## Qué cambia

<!-- Resumen breve del cambio. Enlaza el issue, por ejemplo: Closes #12 -->

## Predicción

<!-- Si hay un experimento: ¿cuál era la predicción escrita antes de correrlo? Copia o enlaza el registro en experiments/. -->

## Verificación

- [ ] Se puede reproducir con las instrucciones incluidas.
- [ ] Si cambia el tokenizador: `python src/tokenizer/check_tokenizer.py artifacts/tokenizer/v1/tokenizer.json` pasa.
- [ ] Si cambia el modelo: la implementación se verificó contra su referencia (PyTorch, C o CUDA según corresponda).
- [ ] La documentación afectada se actualizó (`docs/`, `DATA.md`).

## Resultado

<!-- ¿Qué pasó al correrlo? Un resultado negativo ("no ayudó a esta escala") es válido y debe documentarse igual. -->

## Checklist

- [ ] Código, comentarios y commits en inglés; documentación y discusión en español.
- [ ] No se incluyen secretos, credenciales, datos ni información personal identificable.
- [ ] Si se afirma algo sobre el funcionamiento interno de un modelo o artículo externo, se citó la fuente en vez de presentarlo como hecho verificado aquí.
