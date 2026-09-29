# Plantilla de documento técnico

Cada documento técnico del lab (uno por departamento) se escribe **antes** de implementar y se actualiza con lo que realmente pasó. Usa esta estructura de seis secciones:

## 1. Objetivo y entregables

¿Qué problema resuelve este documento y qué se va a entregar concretamente?

## 2. Especificación

Qué se construye, con números concretos (dimensiones, formatos, tamaños, tipos de datos). Nada de descripciones vagas.

## 3. Pasos de implementación

Orden en el que se va a construir. Si aplica, recuerda la convención del lab: C (CPU) primero, verificado contra PyTorch; CUDA después, verificado contra la CPU.

## 4. Verificaciones

Cómo sabemos que está bien. Pruebas concretas, tolerancias numéricas, comparaciones contra la referencia.

## 5. Registro de decisiones

Qué decidimos y por qué. Se actualiza a medida que avanza el trabajo — incluye decisiones que se revirtieron y por qué.

## 6. Preguntas abiertas

Lo que no sabemos todavía o que depende de un experimento futuro.

---

Al usar esta plantilla para un documento nuevo, copia esta estructura y renómbrala según el número y nombre del departamento (por ejemplo, `07-post-entrenamiento.md`).
