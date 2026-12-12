# Especificación del Estándar Open Neuralese Protocol (`ONP-v1`)

## 1. Arquitectura de Contenedor
Un cartucho `ONP-v1` (extensión `.pt` o `.onp`) no es un tensor crudo, sino un diccionario estructurado que separa la **semántica universal** de la **proyección específica del modelo**:

| Campo | Tipo | Descripción |
| :--- | :--- | :--- |
| `protocol_version` | `str` | Versión del estándar (`"ONP-v1.0"`). |
| `cartridge_id` | `str` | Identificador único UUID o slug (ej. `"telemetria_v1"`). |
| `modality` | `str` | `"telemetry"`, `"vision"`, `"repo_ast"`, `"hybrid"`. |
| `created_at` | `str` | Timestamp ISO-8601 de generación/calibración. |
| `universal_dim` | `int` | Dimensión del espacio latente agnóstico (estándar: `1024`). |
| `alignment_score` | `float` | Similitud coseno certificada en validación (ej. `0.81`). |
| `target_compatibility` | `dict` | Metadatos para autoselección del modelo cliente (ver sección 2). |
| `universal_payload` | `Tensor` | Tensor `bfloat16` de forma `[N_tokens, 1024]` independiente del LLM. |
| `projector_weights` | `dict` | Pesos ligeros (`1024 -> hidden_size`) indexados por familia de modelo. |
| `incremental_index` | `dict` | Mapa `{ruta_relativa: {"mtime": float, "sha256": str, "slice": tuple}}` para `memoria_viva.pt`. |

## 2. Autoselección y Validación del Modelo Cliente (`target_compatibility`)
Antes de inyectar en `inputs_embeds` (Capa 0), el motor verifica automáticamente:
1. **`preferred_families`**: Lista ordenada de arquitecturas recomendadas (ej. `["qwen3", "qwen2.5", "llama3"]`).
2. **`min_hidden_size`**: Dimensión mínima requerida para evitar cuello de botella.
3. **`norm_stats`**: `{"mean": float, "std": float}` para reescalar dinámicamente el vector proyectado a la distribución exacta de embeddings del modelo destino.
4. **Regla de Fallback (Cero Alucinación):** Si el modelo cargado en VRAM no tiene cabezal en `projector_weights` ni compatibilidad verificada, el puente MCP conmuta automáticamente al **Modo Mapa Dormido (0 VRAM / texto estructurado)** en lugar de inyectar ruido.

## 3. Métricas Oficiales y Límites del Protocolo
- **Reducción de contexto:** ~98% - 99% frente a serialización JSON/AST equivalente.
- **Aceleración:** Medida sobre **Time-To-First-Token (TTFT / Prefill)** en contextos > 2.048 tokens.

## 4. Fundamentos Científicos y Estado del Arte
El protocolo **ONP-v1** sintetiza, adapta y extiende cuatro líneas clave de investigación en IA para llevar el intercambio de estado latente a entornos locales de producción:

1. **Razonamiento Latente Continuo (Meta / COCONUT):** Valida conceptualmente el procesamiento en espacio continuo frente al cuello de botella de los tokens discretos. `ONP-v1` lleva este principio a producción desacoplando la memoria latente del entrenamiento del modelo base mediante cartuchos portables inyectables vía `inputs_embeds`.
2. **Alineación Multimodal Contrastiva (CLIP / SigLIP):** Adopta el estándar de proyección hacia un espacio latente compartido mediante alineación coseno/contrastiva, extendiéndolo más allá de imagen-texto hacia **telemetría de hardware en tiempo real** y **estructuras de código** como un bus multimodal unificado.
3. **Núcleos de Estado Latente Persistente (AKBASCORE):** Inspira la persistencia de memoria entre sesiones, evolucionando hacia cartuchos `.pt` autodescriptivos con **sincronización incremental por `mtime`** y lectura en **Modo Mapa Dormido (0 VRAM)**.
4. **Recuperación Estructural sobre Grafos de Código (CodeRAG):** Aporta los principios algorítmicos para descomponer repositorios en unidades sintácticas AST (clases, funciones y grafos de llamadas) y resolver dependencias multi-hop. `ONP-v1` sustituye la inyección textual de fragmentos por **tensores latentes pre-indexados (`memoria_viva.pt`)**, logrando navegación estructural en tiempo real con **0 tokens** de ventana de contexto.
5. **Inyección Adaptativa por Profundidad Relativa y Geometría del Residual Stream (referencia conceptual en técnicas de *activation steering* por capas como AkbasCore):** Demuestra que la intervención en capas intermedias requiere respetar la escala geométrica del *hidden state* y detenerse antes de las capas finales de decodificación (`~70%` de profundidad) para preservar las capacidades nativas del modelo. `ONP-v2` evoluciona este principio hacia un **descubrimiento automático por porcentaje de profundidad (`depth_ratio`) y normalización RMS dinámica**, evitando índices de capa fijos incompatibles entre arquitecturas de distinta profundidad.
