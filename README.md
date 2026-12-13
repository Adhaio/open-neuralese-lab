# Open Neuralese Lab (`ONP-v1` / `ONP-v2` / `ONP-v3`) — `v0.3-alpha` (Research Preview)

**Arquitectura experimental de Sustrato Dinámico Continuo (`ONP-v3`), razonamiento recurrente en espacio latente puro, purga ortogonal de *outliers*, triple blindaje anti-alucinación OOD y puente MCP de `0 MB VRAM` para hardware doméstico (8–16 GB VRAM).**

> **Estado y alcance (`v0.3-alpha` Research Preview):** Repositorio abierto en desarrollo activo (**`63/63` tests unitarios en verde**). Los resultados de `100.0 %` Exact Match corresponden a benchmarks controlados *out-of-sample* (`32/32` muestras nunca vistas en entrenamiento) sobre dominios estructurados de telemetría física y visión de interfaz en silicio real local (`RTX 5070 Ti 16 GB` + `96 GB DDR5`). El siguiente hito abierto (`v0.4-alpha`) es escalar la validación hacia tareas abiertas y modelos MoE locales (`Qwen 4 35B-A3B`).

## Por qué existe este proyecto (De `v0.2` Estático a `ONP-v3` Vivo)
El lenguaje humano es un protocolo de compresión diseñado para cuerdas vocales y oídos biológicos, no para redes neuronales. Al mismo tiempo, nuestras mediciones demostraron que **inyectar cartuchos estáticos congelados (`ONP-v2`, `K=1`)** produce un techo de fidelidad (`59.4 %` EM en telemetría y `25.0 %` EM en visión) y que las métricas geométricas agregadas altas (`0.92` coseno) pueden ocultar alucinaciones graves —un riesgo sistémico documentado en auditorías como las de **UNICC**.

**Open Neuralese Lab (`ONP-v3`)** resuelve este límite sustituyendo los vectores muertos por un **Sustrato Dinámico Continuo**:
1. **Buffer de Estado Vivo (`src/buffer_vivo.py`):** Negocia impulsos direccionales (\(\Delta h\)) condicionados al estado activo de la sesión y actualiza centroides por *momentum* sin tocar los pesos del LLM base.
2. **Filtro Ortogonal de Outliers (`src/filtro_estabilidad.py`):** Purga tanto canales estructurales de activación masiva (`L6 RMS = 95.53` en `Qwen/Qwen3-14B`) como ejes de varianza anómala mediante base ortonormal híbrida (`Top-K energía + SVD + QR`).
3. **Bucle de Pensamiento Continuo + Orquestación Multi-Agente (`src/bucle_continuo.py` + `src/orquestador_neuralese.py`):** Ejecuta ciclos silenciosos en espacio continuo (`L39 -> L0` calibrado a `L0 RMS = 0.02421`) vigilados por un **Crítico de Atractores**.
4. **Triple Blindaje Anti-Alucinación (`src/sustrato_v3_mcp.py` + `mcp_neuralese.py` `v1.3.0`):** Combina filtro de varianza/saturación de sensor, **Doble Blindaje OOD (Coseno Centrado + Ratio de Energía)** y detección de disonancia interna en **`< 5 ms` y `0 MB VRAM`** vía MCP.

## Resultados Reales Medidos en Silicio (`RTX 5070 Ti 16 GB`)
* **Comparativa *Out-of-Sample* (`Qwen/Qwen3-14B` 4-bit, `32/32` muestras nunca vistas, `0 tokens`):**
  * **Telemetría Física:** `59.4 %` EM (`v0.2` estático) \(\rightarrow\) **`100.0 %` EM (`32/32`, `ONP-v3` dinámico)** | `0/32` trayectorias tóxicas | **`100.0 %` (`16/16`) abstención segura ante ruido OOD**.
  * **Visión Interfaz:** `25.0 %` EM (`v0.2` estático) \(\rightarrow\) **`100.0 %` EM (`32/32`, `ONP-v3` dinámico)** | `0/32` trayectorias tóxicas | **`100.0 %` (`16/16`) abstención segura ante ruido OOD**.
* **Puente MCP `v1.3.0` (`neuralese_ejecutar_pensamiento_continuo`, ejecución en CPU):**
  * Inferencia In-Domain (`sustrato_telemetria_onp_v3.pt` / `sustrato_vision_onp_v3.pt`): **`3.0–4.2 ms`**, **`0 MB VRAM`**.
  * Rechazo de sensor clavado / saturado (`ANOMALIA_ESTATICA_SENSOR_CLAVADO`): **`0.066 ms`**, **`0 MB VRAM`**.
* **Memoria AST Persistente (`ONP-v1` · `CodificadorZeroVRAM`):** `163` unidades AST indexadas en `< 0.2 s` y `0 MB VRAM` (Modo Mapa Dormido).

## Posicionamiento Técnico y Referencias Científicas
No existe un ecosistema previo que unifique transporte latente dinámico, purga ortogonal de *outliers*, triple blindaje OOD y puente MCP de `0 MB VRAM`. Para diseñar **`ONP-v1` / `ONP-v2` / `ONP-v3`** nos apoyamos en piezas clave de la investigación abierta y las integramos en un protocolo propio:
* **Meta FAIR & UC San Diego — COCONUT (*Chain of Continuous Thought*):** Inspiración directa para el razonamiento continuo en espacio latente (`hidden_state -> embed_tokens`) frente al cuello de botella sintáctico de los tokens discretos.
* **University of Maryland — Huginn / *Recurrent Depth*:** Referencia fundamental sobre la dinámica de atractores en profundidad recurrente, estabilidad lógica vs degeneración y comportamiento vivo de los vectores.
* **CLIP / SigLIP:** Paradigma de alineación contrastiva multimodal extendido aquí hacia **telemetría de hardware y estructuras AST de código**.
* **AKBASCORE:** Referencia para persistencia de estado latente entre sesiones, evolucionada en `ONP-v3` hacia operadores vivos negociados en tiempo real.
* **CodeRAG:** Principios de recuperación sobre grafos sintácticos AST proyectados a tensores latentes persistentes (`memoria_viva.pt`).
* **Literatura sobre *Massive Activation Outliers* e Inyección Intermedia:** Base empírica para `LayerProbe` (`src/layer_probe.py`) y `FiltroOrtogonalOutliers` (`src/filtro_estabilidad.py`).
* **Informes UNICC sobre Fidelidad vs Métricas Agregadas:** Motivación directa para diseñar nuestro **Triple Blindaje Anti-Alucinación (`ABSTENCION_SEGURA`)** en lugar de confiar en similitud coseno aislada.

## Demo Rápida (`0 MB VRAM`, `< 3 segundos`, sin descargar modelos)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q
python examples\demo_rapida_onp_v3.py
```
Consulta la especificación técnica en [docs/ONP_SPEC.md](docs/ONP_SPEC.md), las ecuaciones en [docs/MATH_AND_DYNAMICS.md](docs/MATH_AND_DYNAMICS.md) y la hoja de ruta en [ROADMAP.md](ROADMAP.md).

## Créditos y Arquitectura
* **Visión, impulso conceptual y experimentación en silicio real:** Iniciador del proyecto (`Adhaio`) y arquitecto del ecosistema local.
* **Diseño de motor recurrente, protocolo `ONP-v1/v2/v3`, matemáticas y benchmarks:** Co-desarrollado junto a Gemini (Google).
* **Modelos base validados:** `Qwen/Qwen3-14B` (`4-bit` NF4), `Qwen 4 35B-A3B MoE` (vía `PolyStrata :8080`) y `tomg-group-umd/huginn-0125`.

## Licencia (Dual Licensing)
**Open Neuralese Lab (`ONP-v1` / `ONP-v2` / `ONP-v3`)** se distribuye bajo **Licencia Dual**:
1. **Licencia Open Source (`GNU AGPL-3.0`):** Gratuita y abierta bajo [LICENSE](LICENSE). Si modificas el protocolo o el motor y los ofreces como servicio en red (API/SaaS/Cloud), debes liberar el código fuente completo bajo `AGPL-3.0`.
2. **Licencia Comercial Propietaria:** Para integrar el protocolo o sustratos calibrados dentro de productos comerciales cerrados, pilotos industriales o servicios SaaS sin obligaciones de copyleft, consulta [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).