---
description: Guarda un hallazgo con su minuto en las notas de un vídeo ya analizado
agent: Adeptus Vinictus II
---

Vídeo: $1
Hallazgo: $ARGUMENTS

Usa `vidscan` para dejarlo escrito de forma permanente:

1. `video_notes(source="$1")` para ver qué hay ya anotado y no duplicar.
2. `video_note(source="$1", text="$ARGUMENTS", author="user")`.

Formato del texto: `mm:ss hecho observado`. Si el hallazgo no lleva minuto, deduce el
tramo con `video_events` antes de guardarlo; una nota sin momento no sirve para volver.

Confirma en una línea: qué se guardó y en qué fichero.
