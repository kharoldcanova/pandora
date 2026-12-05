# 12. Razonamiento: pensar antes de contestar

## Para qué sirve

Hay preguntas que salen mejor si primero se escriben los pasos. Como hacer una cuenta en un borrador antes de decir el resultado.

El modelo aprende a escribir así:

```
<think>
Tengo que sumar 47 y 38. 47 + 38 = 85.
</think>
La respuesta es 85.
```

`<think>` y `</think>` son **etiquetas**: marcas que dicen dónde empieza y acaba el borrador.

## Qué le aporta al modelo

En la prueba, escribir los pasos casi **duplicó** los aciertos en cuentas:

| Modelo | Aciertos en preguntas nuevas |
|---|---|
| chat sin practicar cuentas | 0 % |
| practicó responder directamente | unos 26 % |
| practicó razonar primero | unos 45 % |

Estos números salen de un modelo base muy flojo (entrenado pocos minutos). Con tu modelo serán distintos.

## Los datos de los temas avanzados

Desde aquí usaremos **cuentas** (sumas, restas y multiplicaciones). Tienen una ventaja: un programa sabe solo si la respuesta es correcta.

```bash
uv run scripts/preparar_datos_avanzados.py
```

Crea en `datos/` archivos para este capítulo y los siguientes. También un **examen**: 500 preguntas que se apartan y nunca se usan para entrenar. Así sabemos si aprendió o solo memorizó.

## Cómo usarlo

Se entrenan dos modelos iguales, cambiando **solo** los datos:

```bash
uv run scripts/entrenar_chat.py --datos datos/directo.jsonl --desde salidas/pesos/chat.pth \
  --nombre directo --max_len 128 --batch_size 64 --acumulacion 1 --lr 5e-4 --epocas 4 --compilar

uv run scripts/entrenar_chat.py --datos datos/razonamiento.jsonl --desde salidas/pesos/chat.pth \
  --nombre razonamiento --max_len 128 --batch_size 64 --acumulacion 1 --lr 5e-4 --epocas 4 --compilar
```

Cada uno tardó unos 2 minutos y medio. La barra `\` al final de línea significa "el comando sigue abajo".

Ponles el examen:

```bash
uv run scripts/evaluar_razonamiento.py --pesos salidas/pesos/directo.pth --cantidad 500
uv run scripts/evaluar_razonamiento.py --pesos salidas/pesos/razonamiento.pth --cantidad 500
```

Y habla con él para ver el borrador:

```bash
uv run scripts/chatear.py --pesos salidas/pesos/razonamiento.pth --temperatura 0
```

## Ojo

El modelo aprendió **cuentas de este tipo**. No sabe razonar sobre cualquier cosa.

## En el código

- Cómo se escriben las etiquetas: [pandora/tokenizador.py](../pandora/tokenizador.py).
- Fábrica de cuentas: [pandora/problemas.py](../pandora/problemas.py).
- Separar el borrador y corregir el examen: [pandora/razonamiento.py](../pandora/razonamiento.py).

Para comparar con el original de MiniMind (comentado en chino): [lm_dataset.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/dataset/lm_dataset.py).

## Lo aprendiste cuando

Comparas los dos exámenes y explicas por qué escribir los pasos ayuda.

Siguiente: [13. Destilación](13-destilacion.md)
