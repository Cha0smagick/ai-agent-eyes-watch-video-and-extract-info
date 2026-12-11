# Plan: v2 del perfil skate — terreno y contexto

## Por qué
La v1 mide el salto (aire, pop, subida de tabla, desplazamiento, giro) y tira todo lo demás.
Pregunta del maestro de forja: *"el modelo también debería reconocer el terreno, qué obstáculo
es, y todo dato posible de lo visible."*

## Lo que el modelo puede y no puede
- COCO **no tiene** `rail`, `ledge`, `hubba`, `gap` ni `transition`. No se puede "reconocer" el
  obstáculo como se reconoce un perro: no existe la clase.
- Lo que sí hay: geometría del intento, líneas rectas en la imagen (Hough), el objeto `bench`
  como candidato a borde, y el rótulo OCR que nombra el truco (y el truco implica la familia).
- Imposible sin profundidad: kickflip vs heelflip, ledge vs hubba, altura real del obstáculo.

## Campos nuevos por intento
| campo | tipo | de dónde sale |
|---|---|---|
| `obstacle` | `flat` \| `edge` \| `gap` \| `bank` \| `transition` | reglas de geometría (abajo) |
| `obstacle_evidence` | objeto | las medidas que dispararon la regla, para poder rebatirla |
| `edge_lines` | int | líneas casi horizontales de ≥30% del ancho en la ventana del intento (Hough) |
| `context` | `[{cls, share, dy}]` | clases de COCO cerca del skater, con su altura relativa a los pies |
| `lower_third` | `{skater, trick, score}` \| null | OCR del rótulo inferior en el mismo pase |
| `board_face` | `front` \| `back` \| null | flujo óptico en el borde de la tabla (baja confianza, se declara) |

## Reglas de obstáculo (transparentes, cada una con su porqué)
1. `edge` si la tabla se mantiene ±0,03 alturas de frame de su altura de despegue mientras el
   desplazamiento horizontal supera 0,05 anchos (se desliza, no vuela) **y** hay ≥1 línea
   horizontal cerca de esa altura.
2. `gap` si el desplazamiento horizontal > 0,25 anchos y la caída final (y de aterrizaje − y de
   despegue) > 0,05 alturas.
3. `bank`/`transition` si la línea de suelo estimada cambia >0,04 alturas durante el intento (la
   rampa sube o baja) y el desplazamiento es pequeño.
4. `flat` si nada de lo anterior: pop vertical, poco desplazamiento, sin líneas.
5. Si el OCR trae nombre de truco, la familia del truco **manda sobre la geometría** y se guarda
   como `obstacle_source: "trick"` (un lipslide es borde, un 360 flip es plano).

## Coste y por qué no va en el mismo pase hoy
- Hough: ~2 ms/frame, despreciable.
- OCR por frame: ~0,4 s. En un video de 14 min a 5 fps son 5-6 min extra; en 79 videos, +8-10 h.
  Decisión: OCR solo en cortes + cada 5 s, o reutilizar `ocr-scoreboard` como pase aparte.
- **Un solo versionado**: los 79 videos deben pasar por la misma versión. Por eso la v2 se
  implementa cuando el lote v1 termine, y se reprocesa el corpus entero.

## Validación antes de reprocesar
- 2 videos cortos (14 y 24 min). Salida esperada: `obstacle` coherente con las menciones del
  transcript (un "front blunt" del transcript debe caer en un intento con `edge`), y `context`
  con las gradas/banners que se ven a ojo en un frame elegido al azar.
- Si `edge` aparece en más del 60% de los intentos, la regla 1 está laxa: se endurece antes de
  lanzar, no después.

## Criterio de aceptación
- `attempts.json` con los 6 campos nuevos, sin campos nulos en `obstacle` y `context`.
- `docs/skate-attempts.md` con la columna `obstacle` y el reparto por familia.
- Test: un intento sintético de grind (tabla plana + desplazamiento + línea) da `edge`; uno de
  pop vertical da `flat`.
