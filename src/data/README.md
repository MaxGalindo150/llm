# `src/data/`

Pipeline de datos: descarga, limpieza, deduplicación, descontaminación y empaquetado binario para preentrenamiento y afinado.

Doc técnico: [docs/01-datos.md](../../docs/01-datos.md)

## Alcance

- Descarga y filtrado de FineWeb-2 `spa_Latn`, Wikipedia en español y literatura de dominio público.
- Generación del set sintético de diálogos de agendado de citas.
- Descontaminación por 8-gramas entre entrenamiento y prueba.
- Empaquetado a binario `uint16` con encabezado y separador de fin de documento, leído con `mmap`.

_Aún sin código — este directorio se puebla siguiendo el documento técnico de datos._
