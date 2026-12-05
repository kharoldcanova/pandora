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

Abre `datos/identidad.jsonl`. Ahí está escrito quién es Pandora. Puedes añadir una línea con el mismo formato, por ejemplo sobre su color favorito.

El código está en [scripts/preparar_datos.py](../scripts/preparar_datos.py).

Siguiente: [2. El tokenizador](02-tokenizador.md)
