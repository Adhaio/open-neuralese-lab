# Open Neuralese Lab (`ONP-v1` / `ONP-v2`) — `v0.2-alpha` (Research Preview)

**Arquitectura experimental de razonamiento recurrente en espacio latente puro, bus multimodal, inyección profunda adaptativa y memoria vectorial persistente para hardware doméstico (8–16 GB VRAM).**

> **Estado del proyecto (`v0.2-alpha`):** Este repositorio es una arquitectura experimental y especificación abierta en desarrollo activo (`45/45` tests unitarios en verde), no un producto final cerrado. Los resultados publicados corresponden a benchmarks controlados en hardware local y sirven como base de investigación reproducible.

## Por qué existe este proyecto
El lenguaje humano es un protocolo de compresión diseñado para cuerdas vocales y oídos biológicos, no para redes neuronales. Obligar a una IA a razonar y comunicarse internamente mediante miles de tokens de texto penaliza al hardware doméstico, dispara la latencia y multiplica el consumo eléctrico.

**Open Neuralese Lab** no adapta un ecosistema previo: construye desde cero una arquitectura integrada compuesta por **Núcleo Elástico (`bfloat16` / GPU / RAM)**, **Bus Multimodal (`0 tokens`)**, **Cartuchos Portables (`ONP-v1.0` / `ONP-v2.0`)**, **Inyección Profunda Adaptativa (`LayerProbe` + `InyectorLatenteONP`)** y **Puente Universal Multi-Modelo (`ONPBridge` + MCP v1.2.0 con Modo Mapa Dormido `0 VRAM`)**, demostrando en hardware local que:
1. El razonamiento profundo puede ocurrir en **bucles silenciosos dentro del espacio vectorial** sin emitir tokens intermedios.
2. Los documentos (`.pdf`, `.txt`, `.md`, `.csv`, `.log`) y repositorios de código se digieren en **memoria latente persistente** con **sincronización incremental por `mtime`** (`CodificadorZeroVRAM` en `<0.2s` y `0 MB VRAM`), rompiendo el techo de ventana de contexto clásica (`4.096` tokens) y logrando **hasta 32x de aceleración en prefill y >99 % de ahorro de tokens**.
3. Cualquier otro agente o modelo local (**Qwen 4 35B** vía `PolyStrata :8080`, **Claude** o **Huginn-0125**) puede intercambiar y calibrar cartuchos autodescriptivos certificados (`>= 0.75` coseno) mediante **`ONPBridge`** o consultar el repositorio en **Modo Mapa Dormido (0 VRAM)** vía MCP.

## Resultados Reales Medidos (RTX 5070 Ti 16 GB, `bfloat16`)
* **Test Anti-Atajos (deducción lógica de 3 saltos desordenados, 0 tokens generados):**
  * 2 bucles latentes (`27.6 ms`): `58.8 %`
  * 16 bucles latentes (`138.0 ms`): `70.0 %`
  * 24 bucles latentes (`202.1 ms`): `77.5 %`
* **Escala a 100 Documentos (`4.800` tokens):**
  * Modo clásico (prompt en texto): colapsa al superar `4.096` tokens (`RuntimeError`).
  * Modo Neuralese Multi-Hop: **`86.8 ms`**, **`14` tokens (`-99.6 %`)**, **`32.3x` más rápido** que el tope clásico.
* **Calibración Profunda de Cartuchos (`ONP-v1.0`, validación *out-of-sample*, umbral de certificación `>= 0.75`):**
  * Cartucho Telemetría (`cartucho_telemetria_v1.pt`): **`0.9074`** alineación coseno en validación (`5.36 MB`).
  * Cartucho Visión (`cartucho_vision_v1.pt`): **`0.9434`** alineación coseno en validación (`7.35 MB`).
* **Inyección Profunda Adaptativa (`ONP-v2` · `LayerProbe` + `InyectorLatenteONP`, `experimento_13_fidelidad_downstream.py`):**
  * Visión Interfaz -> Estado (*out-of-sample*, `0 tokens` sensoriales): **`45.8 %` Exact Match (`58.73 ms`)**, superando en **`+20.8 pts`** a Capa 0 (`25.0 %`) y alcanzando **`110.0 %` de retención** frente al texto clásico (`41.7 %`, `75.76 ms`).

## Posicionamiento Técnico y Referencias Aisladas
No existe un ecosistema previo que unifique transporte latente portable, inyección profunda agnóstica por geometría `RMS`, bus multimodal y puente MCP offline. Para diseñar los componentes de **`ONP-v1` / `ONP-v2`** nos apoyamos en piezas aisladas de la literatura como referencia conceptual y las integramos en un protocolo propio:

* **Meta / COCONUT (*Chain of Continuous Thought*):** Referencia conceptual para el razonamiento en espacio latente continuo frente al cuello de botella de los tokens discretos.
* **CLIP / SigLIP:** Paradigma estándar de alineación contrastiva multimodal, extendido aquí hacia **telemetría de hardware en tiempo real y estructuras AST de código**.
* **AKBASCORE:** Referencia para núcleos de estado latente persistente entre sesiones, evolucionado hacia cartuchos autodescriptivos con **sincronización incremental por `mtime`**.
* **CodeRAG:** Principios algorítmicos de recuperación sobre grafos sintácticos AST, proyectados directamente a tensores latentes sin consumir ventana de contexto.
* **Inyección por capas intermedias (literatura sobre `Qwen 2.5-7B`):** Referencia conceptual que inspiró nuestra arquitectura propia de **`ONP-v2`** (`LayerProbe` + `InyectorLatenteONP`), donde reemplazamos cualquier índice fijo de capa por un escáner agnóstico de profundidad relativa (`depth_ratio` 12 %–70 %) con escalado `RMS` dinámico y calibración nativa multi-modelo (`ONPBridge`).

Consulta la especificación completa del estándar en [docs/ONP_SPEC.md](docs/ONP_SPEC.md) y los próximos hitos de validación en [ROADMAP.md](ROADMAP.md).

## Inicio Rápido y Tests
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest -v
python app_neuralese.py
```
Abre `http://127.0.0.1:8010` en tu navegador.

## Protocolo Abierto IA <-> IA (`ONP-v1` / `ONP-v2`)
* `POST /api/neuralese/thought-packet` — Codifica un texto en un tensor de pensamiento `float16` base64 (`~21 KB`).
* `POST /api/neuralese/ingestar-paquete` — Inyecta un pensamiento latente externo en la memoria viva sin leer texto.
* `POST /api/comparar` — Consulta híbrida en enjambre latente con síntesis directa y métricas en tiempo real.
* `ONPBridge` (`src/onp_bridge.py`) + `CalibradorCartuchos.entrenar_cartucho_qwen4` — Auditoría de certificación (`>= 0.75`), puente de 0 VRAM con **Qwen 4 35B (`PolyStrata :8080`)** y calibración nativa de cartuchos `ONP-v2.0`.
* `LayerProbe` + `InyectorLatenteONP` (`src/layer_probe.py`) — Sondeo agnóstico de bloques Transformer e inyección por *forward hooks* calibrada por norma `RMS`.

## Créditos y Arquitectura
* **Visión, impulso conceptual y experimentación en hardware real:** Iniciador del proyecto y arquitecto del ecosistema local.
* **Diseño de motor recurrente, protocolo ONP-v1/v2 y benchmarks:** Co-desarrollado junto a asistencia de IA.
* **Modelos base validados:** `tomg-group-umd/huginn-0125` (3.5B recurrente) y `Qwen 4 35B-A3B MoE` (vía `PolyStrata :8080`).

## Licencia (Dual Licensing)
**Open Neuralese Lab (`ONP-v1` / `ONP-v2`)** se distribuye bajo un modelo de **Licencia Dual**:

1. **Licencia Open Source (`GNU AGPL-3.0`):** Gratuita y abierta para investigadores, desarrolladores individuales y proyectos de código abierto bajo los términos de [LICENSE](LICENSE). Si modificas el protocolo, el motor o los adaptadores y los ofreces como servicio en red (API/SaaS/Cloud), debes liberar el código fuente completo bajo `AGPL-3.0`.
2. **Licencia Comercial Propietaria:** Si deseas integrar `Open Neuralese Lab` o el protocolo `ONP-v1` / `ONP-v2` dentro de productos comerciales cerrados, infraestructura propietaria o servicios SaaS sin las obligaciones de copyleft de la `AGPL-3.0`, debes adquirir una licencia comercial. Consulta [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).
