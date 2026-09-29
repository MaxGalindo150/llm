# `src/model/cuda/`

Kernels CUDA de mini-Gemma, verificados contra la implementación de referencia en `src/model/c/`.

Doc técnico: [docs/02-arquitectura.md](../../../docs/02-arquitectura.md)

## Convenciones

Sigue las reglas de estilo CUDA del lab: `CUDA_CHECK` en cada llamada a la API, `CUDA_LAUNCH_CHECK` tras cada kernel, guardas de límites, sin asignación dinámica dentro de kernels, y `__restrict__` en punteros de solo lectura. Layout esperado una vez que haya código:

```
cuda/
├── include/mini_gemma/   # declaraciones __device__/__global__ (.cuh)
└── src/                  # definiciones de kernels y wrappers de lanzamiento (.cu)
```

_Aún sin código — este directorio se puebla después de que la versión en C esté verificada._
