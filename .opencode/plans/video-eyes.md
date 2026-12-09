# Plan v2 — `video-eyes`: percepcion espacio-temporal local, coste 0 tokens

Objetivo: un agente recibe un video (link o archivo) y sabe **que** objetos/personas
aparecen, **donde**, **cuando**, **hacia donde** y **como** se mueven, ademas del
texto en pantalla (HUD, marcadores, subtitulos). Todo el reconocimiento corre local
en CPU; el agente solo gasta tokens en razonar y, si hace falta, en mirar 3-5 frames.

## Mediciones reales (ejecutadas en este equipo)

| Pieza | Version / prueba | Coste medido |
|---|---|---|
| ffmpeg / ffprobe | 9.0 gyan.dev (`-vsync` eliminado → `-fps_mode`) | — |
| yt-dlp | descarga YouTube OK: 284 frames 320x240 | — |
| **YOLOv8n ONNX** | `kshitijjjjjjjjjjjjjjjj/yolov8n-coco-onnx`, salida `[1,84,8400]` | **23 ms/frame @640** |
| **Flujo optico DIS ultrafast** | 320x240 | **0.6 ms/frame** |
| Farneback (descartado) | 320x240 / 640 | 10.8 / 63 ms |
| RapidOCR | 1280x720 | 370-630 ms/frame |
| SSDLite320 torchvision (alternativa) | CPU | 52 ms/frame, peor en objetos pequenos |
| GPU | `torch.cuda False`, `torch_directml` DLL roto, sin `nvidia-smi` | **CPU-only** |
| Dedupe perceptual | aHash 64b + Hamming | ~0.2 ms |

Conclusiones que cambian el diseno:
1. Deteccion densa es barata (43 fps) → **se puede muestrear a 2-5 fps** en zonas de accion.
2. OCR es lo caro (0.5 s) → **solo sobre frames de corte de escena**, nunca sobre todos.
3. Sin GPU, un VLM por frame queda fuera. La semantica fina la pone el agente mirando
   frames concretos con su propia vision.

## Arquitectura

**Pase 1 — barrido barato (0.5-1 fps):** muestreo + deteccion + flujo + cortes.
Salida: mapa de energia de movimiento por segundo. Aqui se ve donde pasa algo.

**Pase 2 — densificado adaptativo:** en las ventanas con movimiento alto (partido,
speedrun, pelea) se remuestrea a 3-5 fps solo en ese tramo. Es lo que permite
seguir un balon o un salto frame a frame sin procesar la pelicula entera.

**Capas por frame:**
- YOLOv8n → `[{cls, conf, bbox, track_id}]`
- Tracker IoU greedy → trayectoria por objeto: posiciones, velocidad, direccion
  dominante, tiempo en pantalla, area relativa
- DIS flow global → pan/tilt/zoom de camara y magnitud de movimiento
- Cortes de escena: diferencia media sobre frames reducidos a 320x240
- OCR sobre frames de corte → HUD, marcador, dialogos quemados
- Audio: solo subtitulos de YouTube (gratis). Si dan 429 (visto), se ignora

**Salida** en `out/<slug>/`:
- `frames/000123.jpg` + `detections.jsonl` (una linea por frame)
- `tracks.json` (resumen por trayectoria: id, clase, t0, t1, cajas, dir, vel)
- `index.md`: cabecera + linea de tiempo + tabla de trayectorias
- stdout: ese markdown (compacto), que es lo que lee el agente

## Archivos a crear

`D:\16. PROYECTOS DE SOFTWARE\visor de videos para ai\`

- `vidscan.py` — CLI:
  `python vidscan.py <url|archivo> [--fps 1] [--dense 4] [--range 00:30-02:10]
   [--ocr cuts|all|off] [--max-frames 20000] [--objects person,sports ball] [--selftest]`
- `mcp_server.py` — MCP stdio (SDK `mcp` 2.x ya instalado, `MCPServer`). Herramientas:
  - `video_index(source)` → ruta del indice + linea de tiempo
  - `video_events(source, t0, t1, kind)` → eventos filtrados por tipo y tramo
  - `video_tracks(source, label)` → trayectorias (donde estuvo, hacia donde fue)
  - `video_frames(source, t0, t1, n)` → rutas de imagenes para que el agente mire
  - Cache: indice guardado por source+parametros, se reutiliza sin reprocesar
- `README.md` — uso, registro en `opencode.json`, limites y coste
- `models/yolov8n.onnx` — 12.8 MB, ya descargado y verificado

## Criterio de aceptacion (verificable, no opinable)

1. `python vidscan.py --selftest`: clip sintetico con un objeto moviendose en diagonal
   conocida + 3 textos. Assert: trayectoria detectada, **direccion correcta**,
   velocidad dentro de tolerancia, **3/3 textos OCR**. Exit 0.
2. `python vidscan.py <youtube> --fps 1`: `index.md` con cortes, trayectorias y OCR;
   tiempo total reportado; <= 3 min para un video de 10 min.
3. `mcp_server.py` responde `initialize` + `tools/list` a un cliente de prueba stdio
   y queda dado de alta en `opencode.json`.
4. Segunda ejecucion sobre el mismo source: no reprocesa (cache hit, < 2 s).

## Limites reales (dichos, no escondidos)

- **No hay comprension semantica gratuita.** "Gol", "boss derrotado", "salto con giro"
  salen de: HUD OCR + trayectorias + que el agente mire los frames marcados.
- Balon de futbol a 1 fps no se sigue; necesita el pase denso y aun asi puede perderse
  (objeto de ~10 px). Se reporta como limite de seguimiento, no como fallo silencioso.
- Sin GPU: VLM local descartado. Si algun dia se quiere, es un flag, no un rediseno.
- Whisper local descartado (CPU). Voz = subtitulos de YouTube cuando existan.

## Fuera de alcance en esta entrega

Reconocimiento de acciones entrenado (clasificador de acciones), pose humano
(yolov8n-pose), segmentacion, y comparacion entre dos videos.
