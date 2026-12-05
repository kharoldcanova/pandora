# 18. YaRN: leer textos más largos

## Para qué sirve

El modelo entrenó con textos de hasta cierta longitud (512 tokens al preentrenar). Con textos más largos aparecen **posiciones** que nunca vio y se despista.

Recuerda que **RoPE** marca la posición girando números, como las agujas de un reloj. Unas giran deprisa y otras despacio. En textos largos, las lentas llegan a lugares desconocidos.

**YaRN** frena las agujas lentas para que se queden en zona conocida. Las rápidas no se tocan.

## Qué le aporta al modelo

Aguanta algo mejor los textos largos. **No hace falta volver a entrenar**: se activa al usarlo.

## Cómo usarlo

Medir el error en textos largos:

```bash
uv run scripts/comparar_yarn.py --longitud 1536 --factores 1 2 4
```

El **factor** dice cuánto se estira. `1` es sin YaRN.

Usarlo al conversar:

```bash
uv run scripts/chatear.py --yarn 4
```

## Qué esperar (resultado real)

Error en la segunda mitad de textos de 1536 tokens (más bajo es mejor):

| Factor | Pérdida |
|---|---|
| 1 | 5,707 |
| 2 | 5,684 |
| 4 | 5,674 |

La mejora es **pequeña**. No convierte un modelo pequeño en uno con mucha memoria.

## En el código

[pandora/yarn.py](../pandora/yarn.py) y [scripts/comparar_yarn.py](../scripts/comparar_yarn.py).

Para comparar con el original de MiniMind (comentado en chino): [model_minimind.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model/model_minimind.py).

## Lo aprendiste cuando

Comparas la pérdida en textos largos con y sin YaRN.

Siguiente: [19. MoE](19-moe.md)
