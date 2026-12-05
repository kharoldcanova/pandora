# 19. MoE: un equipo de expertos

## Para qué sirve

Cada bloque tiene una red *feed-forward* que piensa sobre cada token. Con **MoE** (*Mixture of Experts*, mezcla de expertos) hay cuatro.

Un **enrutador** decide cuál atiende cada token. Como la recepción de un hospital: te manda a un médico, no a todos.

"Experto" es solo un nombre. No hay uno de historia y otro de cocina: el modelo decide solo cómo repartir.

## Qué le aporta al modelo

Más capacidad sin que cada token cueste cuatro veces más.

| | Normal (denso) | MoE |
|---|---|---|
| Parámetros | 8,3 millones | 23,7 millones |
| Parámetros que trabajan en cada token | 8,3 millones | unos 8,3 millones |
| Memoria y disco | menos | casi el triple |

Un riesgo es que el enrutador use siempre al mismo. Un castigo extra, la **pérdida auxiliar**, le empuja a repartir.

## Cómo usarlo

MoE cambia el diseño, así que **se entrena desde cero**:

```bash
uv run scripts/preentrenar.py --nombre denso --max_pasos 200 --mostrar_cada 20
uv run scripts/preentrenar.py --nombre moe --moe --max_pasos 200 --mostrar_cada 20
uv run scripts/graficar.py denso moe
```

## Qué esperar (resultado real)

Tras 200 pasos: pérdida 6,31 con MoE y cerca de 6,26 sin él. **En tan poco tiempo no ganó**: tiene más números que aprender.

Además va más lento (unos 37.500 tokens por segundo): no admite `--compilar`, porque el camino de cada token cambia constantemente.

Para seguir entrenando un modelo MoE o conversar con él se usan los mismos comandos. No se puede exportar ([capítulo 9](09-conversion.md)).

## En el código

[pandora/moe.py](../pandora/moe.py).

Para comparar con el original de MiniMind (comentado en chino): [model_minimind.py](https://github.com/jingyaogong/minimind/blob/96de8920ad12d888fb5c1c8ab4a42065f4c2ed98/model/model_minimind.py).

## Lo aprendiste cuando

Comparas un modelo denso y uno MoE con los mismos datos.

Siguiente: [20. Varias tarjetas gráficas](20-varias-gpu.md)
