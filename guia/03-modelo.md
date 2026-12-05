# 3. El modelo: el "cerebro"

Este es el capítulo más difícil. Basta con que te quedes con la idea general.

## La idea

El modelo recibe una lista de números (tokens) y devuelve, para cada uno de los 6400 tokens posibles, una **puntuación**: cuánto cree que ese es el que viene después.

```
entrada: "La capital de España es"
salida:  Madrid -> puntuación alta
         bonita -> puntuación media
         zapato -> puntuación muy baja
```

(Es un ejemplo ilustrativo de un modelo que ya aprendió.)

## Las piezas, en orden

**1. Embedding: la ficha de cada token.**
Cada número se cambia por una lista de 256 números que describen ese token. Es como una ficha con sus características. El modelo rellena esas fichas mientras aprende.

**2. Posición (RoPE): el orden importa.**
"El perro muerde al niño" no es lo mismo que "el niño muerde al perro". Esta pieza marca en qué lugar está cada token.

**3. Atención: mirar el contexto.**
En "dejé el libro en la mesa porque **estaba** rota", ¿qué estaba rota? La mesa. La atención permite que cada token mire a los anteriores y decida cuáles le importan.

Solo puede mirar hacia atrás. Si pudiera ver la palabra siguiente, haría trampa en el juego de adivinar.

**4. Red feed-forward: pensar sobre cada token.**
Después de recoger el contexto, cada token se procesa por separado para sacar conclusiones.

**5. Se repite 8 veces.**
Las piezas 3 y 4 juntas forman un **bloque** o **capa**. Pandora apila 8. Cada una refina lo que entendió la anterior.

**6. Salida.**
Al final se obtienen las puntuaciones, llamadas **logits**.

Este diseño completo se llama **Transformer**.

```
números -> fichas -> [ atención -> pensar ] x 8 -> puntuaciones
```

## ¿Dónde está cada pieza en el código?

En [pandora/modelo.py](../pandora/modelo.py). Cada `class` es una pieza:

| Nombre en el código | Pieza |
|---|---|
| `Configuracion` | las medidas del modelo: cuántas capas, qué tamaño |
| `precalcular_rope`, `aplicar_rope` | la posición |
| `Atencion` | mirar el contexto |
| `FeedForward` | pensar sobre cada token |
| `Bloque` | atención + pensar |
| `Pandora` | el modelo entero |
| `RMSNorm` | mantiene los números en un tamaño manejable |
| `Pandora.pensar` | todo el recorrido salvo la puntuación final |
| `generar`, `generar_varias` | escribir una respuesta, o varios intentos a la vez |
| `log_probabilidades` | cuánta probabilidad da el modelo a un texto ya escrito (capítulos 14 a 16) |

Dos piezas opcionales viven aparte: [MoE](19-moe.md) y [YaRN](18-yarn.md).

Una `class` es como el plano de una pieza. Una función (`def`) es una receta con pasos.

No intentes entender cada línea. Empieza por la función `forward` de `Pandora`: se ve el recorrido de arriba abajo.

Siguiente: [4. El entrenamiento](04-entrenamiento.md)
