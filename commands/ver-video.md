---
description: Analiza un vídeo (link o archivo) con vidscan y deja el resumen en la biblioteca
agent: Adeptus Vinictus II
---

Vídeo: $1

Analízalo con las herramientas MCP `vidscan` y deja constancia escrita. Pasos:

1. `video_context(source="$1")`. Si tarda, es la primera vez: está percibiendo el vídeo
   (objetos, trayectorias, movimiento, texto en pantalla) y lo cachea.
2. Según lo que pida el resto del mensaje, profundiza: `video_tracks` para movimiento,
   `video_text` para marcador/HUD/subtítulos quemados, `video_events` para un tramo.
3. `video_frames` sobre los 2-3 momentos que importen y **mira las imágenes** antes de
   afirmar nada semántico.
4. Cierra con `video_note`: 3-10 hallazgos, cada uno con su minuto (`12:34 ...`). Sin
   opiniones sin timestamp.

Si el vídeo ya estaba en la biblioteca, no lo reproceses: lee su `context.md` y sus notas.
Al terminar, resume en dos líneas qué quedó guardado y dónde.
