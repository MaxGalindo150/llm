# Cómo colaborar

Gracias por tu interés en EigenCore Mini Lab. Este es un laboratorio abierto: cualquier hito marcado como **"abierto a colaborar"** en el roadmap puede tomarlo alguien de fuera del equipo núcleo.

## Principios que aplican a cada aporte

1. **Predicción antes del experimento.** Si tu aporte incluye un experimento (un cambio de arquitectura, un ajuste de hiperparámetros, una ablación), escribe tu predicción antes de correrlo. Ver [experiments/PLANTILLA.md](experiments/PLANTILLA.md).
2. **Resultados negativos cuentan.** No descartes ni escondas un experimento que no funcionó — documéntalo igual.
3. **Todo reproducible.** Si tu aporte no se puede reproducir con las instrucciones que dejaste, no está terminado.
4. **Honestidad sobre la fuente.** Si implementas algo de un paper, di explícitamente "así lo describe el artículo y así me salió a mí". Nunca afirmes cómo funciona algo por dentro si no lo verificaste.
5. **Todo en español.** Código en inglés (nombres de variables, funciones), pero documentación, commits explicativos, issues y discusión en español.

## Antes de empezar

1. Revisa el roadmap del lab y busca un hito con **"Abierto a colaborar" = sí**.
2. Abre un issue usando la plantilla de [hito](.github/ISSUE_TEMPLATE/hito.md) para avisar que lo vas a tomar (evita duplicar trabajo).
3. Espera confirmación de un mantenedor antes de invertir tiempo grande en el hito.

## Flujo de trabajo

1. Crea una rama descriptiva a partir de `main`: `depto/nombre-del-hito` (por ejemplo, `datos/dedup-8gramas`).
2. Si tu cambio toca la implementación del modelo:
   - Primero en **C** (CPU), verificado contra la referencia en PyTorch (`src/model/python_ref/`).
   - Después, si aplica, el kernel **CUDA** equivalente, verificado contra la salida de la versión en C.
3. Actualiza el documento técnico del departamento correspondiente en `docs/` (sección "Registro de decisiones" y "Preguntas abiertas").
4. Sigue las convenciones de estilo del lenguaje que estés tocando (ver `docs/02-arquitectura.md` una vez publicado).
5. Commits con formato `tipo(alcance): descripción` (conventional commits), por ejemplo: `feat(datos): agregar deduplicación por 8-gramas`.
6. Abre un Pull Request usando la plantilla — incluye predicción, verificación y resultado.

## Crédito

Todo colaborador que aporte un hito recibe crédito explícito en:
- El reporte técnico de la temporada correspondiente.
- El contenido de divulgación (video, artículo o taller) relacionado con ese hito.

## Código de conducta

Este proyecto sigue el [Código de Conducta](CODE_OF_CONDUCT.md). Al participar, aceptas cumplirlo.
