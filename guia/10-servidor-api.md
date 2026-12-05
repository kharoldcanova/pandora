# 10. Servidor API: que otros programas le pregunten

## Para qué sirve

Hasta ahora solo tú hablas con el modelo, en la terminal. Un **servidor** es un programa que se queda esperando preguntas de otros programas.

Una **API** es el acuerdo sobre cómo pedir las cosas. Es la carta de un restaurante: pides con sus nombres y recibes el plato.

Se usa la misma carta que **OpenAI**, así que muchas herramientas ya saben hablar con ella.

## Qué le aporta al modelo

No lo hace más listo. Lo convierte en una pieza que puedes conectar a otras cosas.

## Cómo usarlo

En una terminal:

```bash
uv run scripts/servir_api.py
```

En **otra** terminal:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hola"}], "temperature": 0.5}'
```

`curl` envía la pregunta. La respuesta llega en **JSON**, un formato de texto con nombres y valores.

Para detener el servidor, pulsa `Ctrl+C`.

## Palabras de esta página

| Palabra | En sencillo |
|---|---|
| HTTP | el idioma con el que se comunican las páginas web |
| `127.0.0.1` | "este mismo ordenador" |
| Puerto (`8000`) | el número de puerta donde escucha el programa |
| *Streaming* (`"stream": true`) | la respuesta llega poco a poco, según se escribe |

## Seguridad

Por defecto solo responde a tu propio ordenador. **No tiene contraseña**: no uses `--direccion 0.0.0.0` en redes que no controles. No está pensado para publicarlo en internet.

Atiende una pregunta cada vez.

## En el código

[pandora/servidor.py](../pandora/servidor.py), hecho solo con lo que trae Python.

Para comparar con el original de MiniMind (comentado en chino): [serve_openai_api.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/scripts/serve_openai_api.py), [chat_api.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/scripts/chat_api.py).

## Lo aprendiste cuando

Otro programa envía una pregunta y recibe la respuesta de tu modelo.

Siguiente: [11. Web demo](11-web.md)
