# 02 · Arquitectura

**Estado:** siguiente
**Departamento:** Arquitectura
**Referencia pública:** Reporte técnico de Gemma 4, llm.c

> Ver [plantilla-documento-tecnico.md](plantilla-documento-tecnico.md) para la convención de este documento.

## 1. Objetivo y entregables

Implementar mini-Gemma (~4.6M parámetros): primero en C para CPU (verificada contra PyTorch), luego en CUDA (verificada contra la CPU).

## 2. Especificación

- Dimensión 256, 6 capas (5 locales + 1 global al final).
- 4 cabezas de consulta y 1 KV (dimensión 64) — Grouped Query Attention.
- RMSNorm antes y después, QK-norm, RoPE, MLP GeGLU (oculta 768), sin sesgos.
- Contexto 1024, ventana local 256.
- Vocabulario de bytes más fin de documento y 4 tokens de rol (261), embeddings compartidos.
- Versiones: v0 base → v1 estabilidad Gemma → v2 local/global + GQA → v3 experimentos (p-RoPE, valores = llaves).

## 3. Pasos de implementación

_Pendiente de completar._

## 4. Verificaciones

_Pendiente de completar._

## 5. Registro de decisiones

_Pendiente de completar._

## 6. Preguntas abiertas

_Pendiente de completar._
