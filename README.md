# Open Neuralese Lab (`ONP-v1`) — `v0.1-alpha` (Research Preview)

**Arquitectura experimental de razonamiento recurrente en espacio latente puro, bus multimodal y memoria vectorial persistente para hardware doméstico (8–16 GB VRAM).**

> **Estado del proyecto (`v0.1-alpha`):** Este repositorio es una arquitectura experimental y especificación abierta en desarrollo activo, no un producto final cerrado. Los resultados publicados corresponden a benchmarks controlados en hardware local y sirven como base de investigación reproducible.

## Por qué existe este proyecto
El lenguaje humano es un protocolo de compresión diseñado para cuerdas vocales y oídos biológicos, no para redes neuronales. Obligar a una IA a razonar y comunicarse internamente mediante miles de tokens de texto penaliza al hardware doméstico, dispara la latencia y multiplica el consumo eléctrico.

**Open Neuralese Lab** no adapta un ecosistema previo: construye desde cero una arquitectura integrada compuesta por **Núcleo Elástico (`bfloat16` / GPU / RAM)**, **Bus Multimodal (`0 tokens`)**, **Cartuchos Portables (`ONP-v1`)** y **Agente MCP con Modo Mapa Dormido (`0 VRAM`)**, demostrando sobre `Huginn-0125` (3.5B) que:
1. El razonamiento profundo puede ocurrir en **bucles silenciosos dentro del espacio vectorial** sin emitir tokens intermedios.
2. Los documentos (`.pdf`, `.txt`, `.md`, `.csv`, `.log`) y repositorios de código se digieren en **memoria latente persistente** con **sincronización incremental por `mtime`**, rompiendo el techo de ventana de contexto clásica (`4.096` tokens) y logrando **hasta 32x de aceleración en prefill y >99 % de ahorro de tokens**.
3. Cualquier otro agente de IA puede intercambiar pensamientos comprimidos mediante cartuchos autodescriptivos **`ONP-v1`** o consultar el repositorio en **Modo Mapa Dormido (0 VRAM)** vía MCP.

## Resultados Reales Medidos (RTX 5070 Ti 16 GB, `bfloat16`)
* **Test Anti-Atajos (deducción lógica de 3 saltos desordenados, 0 tokens generados):**
  * 2 bucles latentes (`27.6 ms`): `58.8 %`
  * 16 bucles latentes (`138.0 ms`): `70.0 %`
  * 24 bucles latentes (`202.1 ms`): `77.5 %`
* **Escala a 100 Documentos (`4.800` tokens):**
  * Modo clásico (prompt en texto): colapsa al superar `4.096` tokens (`RuntimeError`).
  * Modo Neuralese Multi-Hop: **`86.8 ms`**, **`14` tokens (`-99.6 %`)**, **`32.3x` más rápido** que el tope clásico.
* **Calibración Profunda de Cartuchos (`ONP-v1.0`, validación *out-of-sample*):**
  * Cartucho Telemetría (`cartucho_telemetria_v1.pt`): **`0.8417`** alineación coseno (`0.8791` train).
  * Cartucho Visión (`cartucho_vision_v1.pt`): **`0.9865`** alineación coseno (`0.9896` train).

## Posicionamiento Técnico y Referencias Aisladas
No existe un ecosistema previo que unifique transporte latente portable, bus multimodal y puente MCP offline. Para diseñar los componentes de **`ONP-v1`** nos apoyamos en piezas aisladas de la literatura como referencia conceptual y las integramos en un protocolo propio:

* **Meta / COCONUT (*Chain of Continuous Thought*):** Referencia conceptual para el razonamiento en espacio latente continuo frente al cuello de botella de los tokens discretos.
* **CLIP / SigLIP:** Paradigma estándar de alineación contrastiva multimodal, extendido aquí hacia **telemetría de hardware en tiempo real y estructuras AST de código**.
* **AKBASCORE:** Referencia para núcleos de estado latente persistente entre sesiones, evolucionado hacia cartuchos autodescriptivos con **sincronización incremental por `mtime`**.
* **CodeRAG:** Principios algorítmicos de recuperación sobre grafos sintácticos AST, proyectados directamente a tensores latentes sin consumir ventana de contexto.
* **Inyección por capas intermedias (literatura sobre `Qwen 2.5-7B`):** Referencia técnica para la evolución futura hacia inyección profunda (`CUT3` / capa $H_3$) en `ONP-v2`, mientras `ONP-v1` estandariza la portabilidad universal en Capa 0 (`inputs_embeds`).

Consulta la especificación completa del estándar en [docs/ONP_SPEC.md](docs/ONP_SPEC.md) y los próximos hitos de validación en [ROADMAP.md](ROADMAP.md).

## Inicio Rápido
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app_neuralese.py
```
Abre `http://127.0.0.1:8010` en tu navegador.

## Protocolo Abierto IA <-> IA (`ONP-v1`)
* `POST /api/neuralese/thought-packet` — Codifica un texto en un tensor de pensamiento `float16` base64 (`~21 KB`).
* `POST /api/neuralese/ingestar-paquete` — Inyecta un pensamiento latente externo en la memoria viva sin leer texto.
* `POST /api/comparar` — Consulta híbrida en enjambre latente con síntesis directa y métricas en tiempo real.

## Créditos y Arquitectura
* **Visión, impulso conceptual y experimentación en hardware real:** Iniciador del proyecto y arquitecto del ecosistema local.
* **Diseño de motor recurrente, protocolo ONP-v1 y benchmarks:** Co-desarrollado junto a asistencia de IA.
* **Modelo base recurrente:** `tomg-group-umd/huginn-0125` (Universidad de Maryland).

## Licencia (Dual Licensing)
**Open Neuralese Lab (`ONP-v1`)** se distribuye bajo un modelo de **Licencia Dual**:

1. **Licencia Open Source (`GNU AGPL-3.0`):** Gratuita y abierta para investigadores, desarrolladores individuales y proyectos de código abierto bajo los términos de [LICENSE](LICENSE). Si modificas el protocolo, el motor o los adaptadores y los ofreces como servicio en red (API/SaaS/Cloud), debes liberar el código fuente completo bajo `AGPL-3.0`.
2. **Licencia Comercial Propietaria:** Si deseas integrar `Open Neuralese Lab` o el protocolo `ONP-v1` dentro de productos comerciales cerrados, infraestructura propietaria o servicios SaaS sin las obligaciones de copyleft de la `AGPL-3.0`, debes adquirir una licencia comercial. Consulta [COMMERCIAL_LICENSE.md](COMMERCIAL_LICENSE.md).
