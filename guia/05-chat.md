# 5. Enseñarle a conversar

## Primero: mira qué sabe antes

Después del preentrenamiento, el modelo solo **continúa** textos. No responde preguntas.

```bash
uv run scripts/chatear.py --pesos salidas/pesos/preentrenado.pth --base --pruebas
```

Los **pesos** son el archivo donde quedan guardados los parámetros aprendidos.

## Ajuste de chat

Ahora practica con conversaciones. Solo se le corrige en lo que responde el asistente, no en las preguntas. En inglés se llama *SFT* (ajuste fino supervisado).

```bash
uv run scripts/entrenar_chat.py
```

Con unos 69.000 diálogos tardó alrededor de hora y media y la pérdida terminó rondando 2. Ahora hay unos 85.000, así que calcula algo menos de 2 horas, o la mitad con `--compilar`. Para una prueba rápida, añade `--max_pasos 200`. Si después quieres hacer el ajuste completo, añade `--sobrescribir`.

## Habla con Pandora

```bash
uv run scripts/chatear.py
```

Escribe `salir` para terminar.

## Cambia su forma de responder

El modelo no elige siempre el mismo token: hace un sorteo donde los más puntuados tienen más boletos.

| Opción | Qué hace | Prueba |
|---|---|---|
| `--temperatura` | baja: respuestas repetitivas y seguras. Alta: variadas y más disparatadas | `0.2` y `1.2` |
| `--top_p` | descarta del sorteo las opciones muy improbables | `0.5` |
| `--max_tokens` | longitud máxima de la respuesta | `50` |
| `--penalizacion` | castiga repetir tokens que ya escribió en esta respuesta, para que no entre en bucles; 1 = sin castigo. Lo que dijiste tú no se castiga: así puede repetir tu nombre | `1.3` |
| `--turnos` | cuántos intercambios anteriores recuerda; por defecto 3, y 0 para que olvide todo | `0` |
| `--lora` | pone un adaptador con un tema propio ([capítulo 8](08-lora.md)) | `salidas/pesos/lora.pth` |
| `--yarn` | ayuda con textos largos ([capítulo 18](18-yarn.md)) | `4` |

## Qué esperar

Con la prueba corta, las respuestas **no tendrán sentido**. Es normal.

Con el entrenamiento completo escribe un español reconocible, pero se equivoca mucho. Estas son respuestas reales.

**Antes del ajuste de chat** (`--base`), el modelo solo continúa el texto:

```
Tú: La fotosíntesis es
Pandora: La fotosíntesis es una técnica que se emplea en la capa de aminoácidos,
el cual puede ser usado para el tratamiento del aminoácido. Los principales
componentes de la proteína son el ADN, el ARN...
```

**Después del ajuste de chat:**

```
Tú: Hola
Pandora: ¡Hola! Soy Pandora. ¿En qué puedo ayudarte?

Tú: Dime un dato interesante
Pandora: El dato interesante es una parte esencial de la vida cotidiana...
```

Fíjate en lo que sale bien y en lo que sale mal:

- **La forma está bien:** la gramática es correcta y usa el tono de un asistente. También se sabe su nombre, porque `datos/identidad.jsonl` se repite muchas veces.
- **El contenido falla:** mezcla temas parecidos (fotosíntesis, aminoácidos, ADN) y toma las palabras al pie de la letra ("dato interesante").

### ¿Por qué se inventa cosas si leyó Wikipedia?

El modelo **no guarda los textos que leyó**. Cuando responde, no busca en Wikipedia. Solo tiene sus parámetros, que son un resumen de lo leído.

Y ese resumen es muy pequeño:

| | Tamaño |
|---|---|
| Textos de preentrenamiento | unos 830 MB |
| Todo lo que recuerda el modelo (`salidas/pesos/preentrenado.pth`) | unos 16 MB |

No cabe todo. Así que se queda con lo que **más se repite**: la gramática, el estilo y qué palabras suelen ir juntas. Los hechos concretos aparecen pocas veces y se pierden. Ha aprendido **cómo se escribe** un artículo, no **qué dice** cada uno.

Cuando un modelo escribe con seguridad algo falso, se dice que **alucina**.

El ajuste de chat no lo arregla: enseña a **presentar** lo que el modelo sabe, no le añade conocimiento. Es como enseñar modales a alguien que no ha estudiado la materia.

Los modelos grandes alucinan menos porque tienen miles de veces más parámetros. Si quieres mejorar el tuyo, prueba el [capítulo 13](13-destilacion.md), donde aprende de un modelo mayor, o el [capítulo 19](19-moe.md), que le da más capacidad.

Para que charle de verdad, recuerde tu nombre y entienda si escribes sin tildes, sigue con el [capítulo 22](22-charla.md).

El código está en [scripts/entrenar_chat.py](../scripts/entrenar_chat.py), [scripts/chatear.py](../scripts/chatear.py) y [pandora/conversacion.py](../pandora/conversacion.py), que comparten el chat, el servidor, la web y el agente.

Siguiente: [6. Optimizaciones](06-optimizaciones.md)

Cuando domines todo esto, sigue con los [temas avanzados](00-empieza-aqui.md#temas-avanzados).
