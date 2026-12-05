# 13. Destilación: aprender de un maestro

## Para qué sirve

Los modelos grandes aprenden más, pero ocupan más. La **destilación** usa uno grande (**maestro**) para enseñar a uno pequeño (**alumno**).

En los datos, el alumno solo ve "la respuesta correcta era *Madrid*". El maestro le cuenta además lo que opina de las otras: "*Madrid* 90 %, *Barcelona* 7 %, *zapato* casi 0". Esa opinión enseña qué opciones se parecen.

Es la diferencia entre ver la solución de un examen y que un profesor te explique qué errores estaban "casi bien".

## Qué le aporta al modelo

En teoría, un alumno mejor que si estudiara solo, sin aumentar su tamaño.

**Aquí no se ha comprobado esa mejora.** Se comprobó que el entrenamiento funciona (100 pasos). Te toca medirlo.

## Cómo usarlo

**1. Crear el maestro.** El doble de ancho: 30 millones de parámetros frente a 8,3.

```bash
uv run scripts/preentrenar.py --nombre maestro --hidden_size 512 --batch_size 16 --acumulacion 4 --compilar
uv run scripts/entrenar_chat.py --desde salidas/pesos/maestro.pth --nombre maestro_chat \
  --batch_size 8 --acumulacion 8 --compilar
```

Es lo más lento de esta guía: bastante más que entrenar Pandora. En la prueba corta el maestro procesó unos 19.000 tokens por segundo sin compilar.

**2. Destilar.** El alumno parte de tu modelo preentrenado:

```bash
uv run scripts/destilar.py --maestro salidas/pesos/maestro_chat.pth --compilar
```

**3. Comparar.** Haz las mismas preguntas a los dos:

```bash
uv run scripts/chatear.py --pesos salidas/pesos/destilado.pth --pruebas
uv run scripts/chatear.py --pesos salidas/pesos/chat.pth --pruebas
```

Para que sea justo, usa en ambos las mismas épocas, lote y *learning rate*: `chat` tiene por defecto 4 épocas y la destilación 2.

## Opciones

| Opción | En sencillo |
|---|---|
| `--alfa` | cuánto pesan los datos frente al maestro. `1`: solo datos. `0`: solo maestro |
| `--temperatura` | mayor que 1: se escuchan más las opciones secundarias del maestro |

En pantalla verás `datos` (error con la respuesta correcta) e `imitacion` (distancia a la opinión del maestro). La medida de esa distancia se llama **divergencia KL**.

Maestro y alumno deben usar el **mismo tokenizador**.

## En el código

[pandora/destilacion.py](../pandora/destilacion.py) y [scripts/destilar.py](../scripts/destilar.py). El bucle de entrenamiento es el de siempre; solo cambia cómo se mide el error.

Para comparar con el original de MiniMind (comentado en chino): [train_distillation.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/trainer/train_distillation.py).

## Lo aprendiste cuando

Comparas el alumno con el mismo modelo entrenado sin maestro y dices si ganó algo.

Siguiente: [14. DPO](14-dpo.md)
