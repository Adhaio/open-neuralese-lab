# Roadmap: Open Neuralese Lab (`ONP-v1`)

## Principios Fundamentales
- **100% Autónomo y Abierto (MIT):** Cero dependencias propietarias, cero servidores externos, cero contadores de tokens.
- **Escalado Elástico de Hardware (8 GB -> 32 GB+ VRAM):** El motor detecta la VRAM real y ajusta dinámicamente el tamaño de lote paralelo, la precisión de memoria y la profundidad de bucles latentes sin poner techos artificiales al hardware potente.
- **Interoperabilidad Universal IA <-> IA (`ONP-v1`):** Cualquier agente o sistema puede intercambiar paquetes de pensamiento latente (`~21 KB`) sin pasar por lenguaje humano.

## Próximos Retos Técnicos
1. **Cuantización Selectiva (4-bit / 8-bit) para 8 GB VRAM:** Reducir la huella base de 6.6 GB a ~3.0 GB manteniendo el *Prelude* y la *Coda* en `bfloat16`.
2. **Parada Adaptativa Real (*Dynamic Halting*) en Generación:** Cortar bucles recurrentes por token según convergencia de entropía para acelerar también la síntesis final.
3. **Benchmarks Públicos Reproducibles:** Suite comparativa abierta sobre documentos largos (100 a 1.000 fragmentos) midiendo latencia, memoria y precisión híbrida.
4. **Lanzador Universal de 1 Click (`iniciar_neuralese.bat`):** Arranque automático con detección automática de GPU y entorno.
