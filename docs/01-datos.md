# 01 · Datos

**Estado:** en curso
**Departamento:** Datos
**Referencia pública:** FineWeb, reportes técnicos

> Ver [plantilla-documento-tecnico.md](plantilla-documento-tecnico.md) para la convención de este documento.

## 1. Objetivo y entregables

Curar, deduplicar y descontaminar ~100 MB de texto en español para el preentrenamiento de mini-Gemma, más el set de afinado de diálogos de agendado de citas.

## 2. Especificación

- Preentrenamiento: FineWeb-2 `spa_Latn` (~60 MB, priorizando `.mx` si trae URL), Wikipedia en español (~30 MB), literatura de dominio público (~10 MB).
- Afinado: ~100 mil diálogos sintéticos de agendado de citas (generador programático + paráfrasis con modelo abierto).
- Formato de empaquetado: binario `uint16` con encabezado, separador de fin de documento, lectura con `mmap`.
- Descontaminación: ningún diálogo de prueba con gemelos en entrenamiento (8-gramas).

## 3. Pasos de implementación

_Pendiente de completar._

## 4. Verificaciones

_Pendiente de completar._

## 5. Registro de decisiones

_Pendiente de completar._

## 6. Preguntas abiertas

_Pendiente de completar._
