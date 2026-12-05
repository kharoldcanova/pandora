# 11. Web demo: conversar desde el navegador

## Para qué sirve

Para chatear en una página, con burbujas, sin escribir comandos para cada pregunta. Es cómodo para enseñárselo a alguien en tu pantalla.

## Qué le aporta al modelo

Nada nuevo por dentro. Es la cara visible.

## Cómo usarlo

```bash
uv run scripts/web_demo.py
```

Abre en el navegador la dirección <http://127.0.0.1:8080>. Para terminar, pulsa `Ctrl+C` en la terminal.

Puedes usar otro modelo, o un adaptador:

```bash
uv run scripts/web_demo.py --lora salidas/pesos/lora.pth
```

El control de **temperatura** cambia cuánto se arriesga al elegir palabras.

La página recuerda la conversación hasta que la recargas. En cada pregunta envía los 6 últimos mensajes.

## Cómo funciona

```
navegador  ->  servidor (capítulo 10)  ->  modelo
           <-  respuesta, trozo a trozo <-
```

La página es el camarero que lleva tu pedido a la misma cocina del capítulo anterior.

MiniMind usa para esto *Streamlit*, una herramienta externa. Pandora usa una sola página sencilla para no instalar nada más.

## En el código

[pandora/web.py](../pandora/web.py). Reutiliza el servidor y solo añade la página.

Para comparar con el original de MiniMind (comentado en chino): [web_demo.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/scripts/web_demo.py).

## Lo aprendiste cuando

Conversas con Pandora desde el navegador.

Siguiente: [12. Razonamiento](12-razonamiento.md)
