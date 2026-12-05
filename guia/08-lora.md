# 8. LoRA: enseñar un tema propio tocando muy poco

## Para qué sirve

Quieres que tu modelo sepa algo nuevo: datos de tu proyecto, un estilo, un tema. Volver a entrenarlo entero es lento y puede borrar lo que ya sabía.

**LoRA** deja el modelo original **congelado** (no cambia) y le pega unas tablas diminutas. Solo ellas aprenden.

Es como poner notas adhesivas en un libro en vez de reimprimirlo. Las quitas y el libro queda igual.

## Qué le aporta al modelo

| | Entrenar todo | LoRA |
|---|---|---|
| Números que se ajustan | 8,3 millones | unos 0,11 millones (1,4 %) |
| Tamaño de lo que se guarda | unos 16 MB | unos 0,5 MB |
| Se puede quitar | no | sí |

El archivo pequeño se llama **adaptador**. Puedes tener uno por tema.

## Los datos

[datos/tema_propio.jsonl](../datos/tema_propio.jsonl) trae 10 preguntas sobre una mascota inventada: Pixel, un ajolote. Es inventada a propósito: si el modelo la conoce, solo puede ser porque la aprendió ahora.

Cámbialas por las tuyas, con el mismo formato.

## Cómo usarlo

Necesitas el modelo de chat (capítulo 5).

```bash
uv run scripts/entrenar_lora.py
uv run scripts/chatear.py --lora salidas/pesos/lora.pth --temperatura 0
```

Pregunta: `¿Cómo se llama la mascota del proyecto?`. Después ejecuta `chatear.py` sin `--lora` y repite la pregunta.

## Qué esperar

En la prueba tardó cerca de un minuto. Con el adaptador contestó bien 4 de 4 preguntas sobre Pixel. Sin él, texto sin sentido.

Eran preguntas muy parecidas a las 10 de ejemplo. El modelo **memoriza** esos datos; no "entiende" a Pixel.

## Opciones útiles

| Opción | Qué hace |
|---|---|
| `--rango` | ancho de las tablas pequeñas. Más rango: aprende más y ocupa más |
| `--epocas` | cuántas veces repasa tus ejemplos. Con 30 no bastó; por defecto son 150 |
| `--datos` | tu propio archivo |

Para juntar el adaptador con el modelo en un solo archivo, usa la conversión del [capítulo 9](09-conversion.md).

## En el código

[pandora/lora.py](../pandora/lora.py) y [scripts/entrenar_lora.py](../scripts/entrenar_lora.py). La clase `CapaLoRA` suma dos cosas: el resultado original y una corrección pequeña. La corrección empieza en cero, así que al principio nada cambia.

Para comparar con el original de MiniMind (comentado en chino): [model_lora.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model/model_lora.py), [train_lora.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_lora.py).

## Lo aprendiste cuando

Tu modelo responde sobre tu tema con el adaptador y vuelve a ser el de antes sin él.

Siguiente: [9. Conversión de formatos](09-conversion.md)
