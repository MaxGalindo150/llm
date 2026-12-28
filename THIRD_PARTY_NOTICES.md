# Avisos de terceros

Este proyecto es Apache 2.0 (ver [LICENSE](LICENSE)). Algunas partes de `src/model/` provienen de otros proyectos con licencia MIT, que exige conservar su aviso de copyright.

## nanochat

Repositorio: https://github.com/karpathy/nanochat

| Archivo | Relación con el original |
|---|---|
| `src/model/optim.py` | copia; solo cambia la ruta de un import |
| `src/model/flash_attention.py` | copia con cambios (versión del kernel, aviso en lugar de silencio, imports) |
| `src/model/common.py` | adaptado (la variable de entorno se llama `CUSTOM_DTYPE`; `get_dist_info` es de `nanochat/common.py`) |
| `src/training/loss_eval.py` | copia; solo cambia el nombre del token especial en el docstring |
| `src/training/dataloader.py` | adaptado de `nanochat/dataloader.py`: mismo empaquetado por mejor ajuste, sobre shards ya tokenizados |
| `src/model/model.py` | arquitectura propia con piezas tomadas de `nanochat/gpt.py` (RoPE, compuertas de value embeddings, smear, backout, inicialización, agrupación del optimizador) |

El `optim.py` de nanochat, a su vez, está adaptado de modded-nanoGPT (https://github.com/KellerJordan/modded-nanogpt); consulta la licencia de ese repositorio.

Texto de la licencia de nanochat:

    MIT License
    
    Copyright (c) 2025 Andrej Karpathy
    
    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    
    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.
    
    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
