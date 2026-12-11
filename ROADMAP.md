# Roadmap: Open Neuralese Lab (8 - 32 GB VRAM)

## Estado Actual (Hito 2 Completado)
- Motor base: `tomg-group-umd/huginn-0125` (`bfloat16`, ~6.6 GB VRAM).
- Memoria persistente en disco (`artifacts/memoria_viva.pt`), lectura de PDF/TXT/MD/CSV/LOG.
- Navegación multi-hop en espacio latente (`10.560d`): ~87-138 ms por consulta, ahorro >95% de tokens, rompe el límite clásico de 4.096 tokens.
- Protocolo abierto IA <-> IA (`ONP-v1`): paquetes de pensamiento `float16` de ~21 KB.
- Suite de tests offline: 20/20 passed.

## Próximos Retos Técnicos (Para hacerlo imprescindible)
1. **Modo Ultra-Ligero (8 GB VRAM):** Cuantización 4-bit/8-bit opcional para bajar el consumo base de 6.6 GB a ~3.2 GB VRAM.
2. **Precisión en Datos Exactos (Híbrido Léxico + Latente):** Combinar la resonancia vectorial con filtrado exacto de cifras, fechas y códigos (donde los vectores puros difuminan detalles).
3. **Integración Real con J.A.R.V.I.S.:** Crear una herramienta en `J:\jarvis_core` que use `127.0.0.1:8010` como memoria infinita de dossiers y búsquedas.
4. **Instalador de 1 Click (`iniciar_neuralese.bat`):** Arranque automático con comprobación de GPU y apertura del navegador.
