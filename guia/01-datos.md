# 1. Los datos: lo que el modelo va a leer

## La idea

Un modelo solo sabe lo que ha leído. Si lee en español, escribirá en español. Si lee poco, sabrá poco.

Usamos dos tipos de texto:

**Texto corrido**, para aprender el idioma. Son artículos de Wikipedia:

```
{"text": "Andorra, oficialmente Principado de Andorra () es un micro-Estado soberano..."}
```

**Conversaciones**, para aprender a responder:

```
{"conversations": [{"role": "user", "content": "¿Qué significa DNA?"},
                   {"role": "assistant", "content": "DNA significa ácido desoxirribonucleico."}]}
```

`user` es la persona que pregunta. `assistant` es quien responde, es decir, el modelo.

Cada pareja de pregunta y respuesta es un **turno**. Para aprender a charlar no basta con preguntas sueltas: también hay conversaciones de **varios turnos**, donde la respuesta depende de lo que se dijo antes:

```
{"conversations": [{"role": "user", "content": "Tengo un perro"},
                   {"role": "assistant", "content": "¡Qué bien! ¿Cómo se llama?"},
                   {"role": "user", "content": "Toby"},
                   {"role": "assistant", "content": "¡Hola, Toby! ¿Qué raza es?"}]}
```

Las conversaciones salen de cinco fuentes:

| Fuente | Qué aporta | Diálogos |
|---|---|---|
| Alpaca, Aya y Dolly | preguntas sueltas tipo examen: "¿Cuál es la capital de Francia?" | unos 68.500 |
| OpenAssistant | conversaciones escritas por voluntarios, algunas de 2 o 3 turnos | unos 12.700 |
| SmolTalk (charlas) | charla casual de varios turnos: saludos, gustos, planes | unos 300 (repetidas 5 veces) |
| `datos/identidad.jsonl` | quién es Pandora y cómo charla | 40 (repetidas 50 veces) |

Cada ejemplo ocupa una línea en un archivo. Ese formato se llama **JSONL**.

## Ejecútalo

```bash
uv run scripts/preparar_datos.py --max_caracteres 20000000
```

Ese número limita el texto de Wikipedia a 20 millones de letras, para hacer una prueba. Aun así, la primera vez descarga un archivo de unos 690 MB.

Al terminar tendrás dos archivos nuevos en la carpeta `datos/`. Ábrelos y mira algunas líneas.

## Qué hace el programa por dentro

1. **Descarga** los textos de internet.
2. **Trocea** los artículos largos, porque el modelo lee fragmentos cortos.
3. **Limpia**: quita textos repetidos, vacíos, demasiado largos o que parecen estar en otro idioma.
4. **Añade** los ejemplos de `datos/identidad.jsonl`, repetidos varias veces para que se le queden grabados.

## Pruébalo tú

Abre `datos/identidad.jsonl`. Ahí está escrito quién es Pandora y cómo charla. Puedes añadir una línea con el mismo formato, por ejemplo una charla sobre su color favorito. Una línea por conversación, con los turnos alternando `user` y `assistant`.

El código está en [scripts/preparar_datos.py](../scripts/preparar_datos.py).

Siguiente: [2. El tokenizador](02-tokenizador.md)
